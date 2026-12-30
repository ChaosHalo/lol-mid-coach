from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from lol_coach.capture import (
    DemoScenarioProvider,
    LiveClientAPIClient,
    ScreenMinimapSource,
    VideoMinimapSource,
)
from lol_coach.config import AppConfig, MinimapROI
from lol_coach.data import DataDragonIconCache
from lol_coach.engine import CoachCoordinator
from lol_coach.models import CoachSnapshot, GameState
from lol_coach.output.voice import VoiceAlertEngine
from lol_coach.updater import AppUpdater, UpdateCheckResult
from lol_coach.vision import MinimapTracker

logger = logging.getLogger(__name__)


class ROIUpdateRequest(BaseModel):
    left: int
    top: int
    width: int
    height: int


class VoiceToggleRequest(BaseModel):
    enabled: bool


class ModeSwitchRequest(BaseModel):
    mode: str  # "demo" | "live" | "video"


class DemoChampRequest(BaseModel):
    champ_id: str  # e.g., "Kled", "Galio", "Pantheon"


class UpdateConfigRequest(BaseModel):
    github_repo: str = ""
    manifest_url: str = ""


class CoachRuntime:
    """Background execution engine coordinating capture, CV, decisions, and voice alerts."""

    def __init__(
        self,
        config: AppConfig,
        config_path: Path,
        mode: str = "demo",
        video_path: Optional[str] = None,
        app_dir: Optional[Path] = None,
        on_request_restart: Optional[Callable[[], None]] = None,
    ) -> None:
        self.config = config
        self.config_path = config_path
        self.mode = mode
        self.video_path = video_path
        self.app_dir = (app_dir or Path(__file__).resolve().parents[2]).resolve()
        self.on_request_restart = on_request_restart

        self.updater = AppUpdater(config.update, app_dir=self.app_dir)
        self._last_update_check: Optional[UpdateCheckResult] = None
        self._update_busy = False

        # Resolve icon cache dir relative to portable root so cached icons survive updates
        icon_dir = Path(config.vision.icon_cache_dir)
        if not icon_dir.is_absolute():
            icon_dir = self.updater.root_dir / icon_dir

        self.icon_cache = DataDragonIconCache(
            cache_dir=icon_dir,
            enabled=config.vision.use_ddragon_icons and mode != "demo",
        )
        self.tracker = MinimapTracker(config.vision, icon_cache=self.icon_cache)
        self.coordinator = CoachCoordinator(config, self.tracker)
        self.voice = VoiceAlertEngine(config.voice)

        self.live_api = LiveClientAPIClient(config.live_api)
        self.screen_source = ScreenMinimapSource(config.capture.minimap_roi)
        self.demo_provider = DemoScenarioProvider(
            size=280,
            demo_champion=config.player.demo_champion or "Pantheon",
        )
        self.video_source: Optional[VideoMinimapSource] = (
            VideoMinimapSource(video_path, roi=config.capture.minimap_roi)
            if video_path
            else None
        )

        # Register synthetic demo templates immediately so Demo mode works 100% offline
        if mode == "demo":
            self.tracker.register_custom_templates(self.demo_provider.get_synthetic_templates())

        self._lock = threading.Lock()
        self._latest_snapshot: Optional[Dict[str, Any]] = None
        self._status_message: str = "启动中..."
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_api_poll: float = 0.0
        self._cached_live_state: Optional[GameState] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.updater.clear_just_updated_flag()
        self.voice.start()
        self._thread = threading.Thread(target=self._loop, name="coach-runtime", daemon=True)
        self._thread.start()
        if (
            self.config.update.enabled
            and self.config.update.auto_check_on_startup
            and self.updater.resolve_manifest_url()
        ):
            threading.Thread(target=self._bg_check_update, name="update-check", daemon=True).start()

    def _bg_check_update(self) -> None:
        try:
            res = self.updater.check_for_updates()
            with self._lock:
                self._last_update_check = res
        except Exception as exc:
            logger.debug("Startup update check skipped: %s", exc)

    def check_updates_now(self) -> Dict[str, Any]:
        res = self.updater.check_for_updates()
        with self._lock:
            self._last_update_check = res
        return res.to_dict()

    def update_source_config(self, github_repo: str, manifest_url: str) -> Dict[str, Any]:
        with self._lock:
            self.config.update.github_repo = github_repo.strip()
            self.config.update.manifest_url = manifest_url.strip()
            self.updater.config = self.config.update
            self.config.save(self.config_path)
        return {
            "ok": True,
            "github_repo": self.config.update.github_repo,
            "manifest_url": self.config.update.manifest_url,
            "resolved_manifest_url": self.updater.resolve_manifest_url(),
        }

    def apply_update_now(self) -> Dict[str, Any]:
        with self._lock:
            if self._update_busy:
                return {"ok": False, "error": "正在下载更新中，请稍候..."}
            self._update_busy = True
        try:
            result = self.updater.stage_update(self._last_update_check)
            if result.get("ok") and result.get("restart_required") and self.on_request_restart:
                # Delay exit briefly so HTTP JSON response finishes flushing to the browser
                def _delayed_restart() -> None:
                    time.sleep(0.6)
                    if self.on_request_restart:
                        self.on_request_restart()

                threading.Thread(target=_delayed_restart, name="update-restart", daemon=True).start()
                result["auto_restarting"] = True
            return result
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            with self._lock:
                self._update_busy = False

    def stop(self) -> None:
        self._running = False
        self.voice.stop()
        self.screen_source.close()
        if self.video_source is not None:
            self.video_source.close()

    def switch_mode(self, new_mode: str) -> None:
        if new_mode not in ("demo", "live", "video"):
            raise ValueError(f"Unsupported mode: {new_mode}")
        if new_mode == "video" and self.video_source is None:
            raise ValueError("Video mode requires --video path at startup")
        with self._lock:
            self.mode = new_mode
            self.tracker.reset()
            self.coordinator.reset_state()
            self.icon_cache.enabled = self.config.vision.use_ddragon_icons and (new_mode != "demo")
            if new_mode == "demo":
                self.tracker.register_custom_templates(self.demo_provider.get_synthetic_templates())

    def update_roi(self, roi: MinimapROI) -> None:
        with self._lock:
            self.config.capture.minimap_roi = roi
            self.screen_source.update_roi(roi)
            if self.video_source is not None:
                self.video_source.update_roi(roi)
            self.config.save(self.config_path)

    def set_demo_champion(self, champ_id: str) -> None:
        with self._lock:
            self.demo_provider.set_demo_champion(champ_id)
            self.config.player.demo_champion = champ_id
            self.tracker._tracks.clear()
            self.coordinator.reset_state()
            self.tracker.register_custom_templates(self.demo_provider.get_synthetic_templates())
            self.config.save(self.config_path)

    def get_latest_payload(self) -> Dict[str, Any]:
        ver_info = self.updater.current_version_info()
        with self._lock:
            upd = self._last_update_check
            return {
                "mode": self.mode,
                "status": self._status_message,
                "voice_enabled": self.voice.enabled,
                "demo_champion": self.demo_provider.demo_champion,
                "favorite_champions": list(self.config.player.favorite_champions),
                "version": ver_info["version"],
                "portable_mode": ver_info["portable_mode"],
                "update_available": bool(upd and upd.update_available),
                "latest_version": upd.latest_version if upd else ver_info["version"],
                "roi": self.config.capture.minimap_roi.to_mss_region(),
                "snapshot": self._latest_snapshot,
            }

    def _loop(self) -> None:
        while self._running:
            tick_start = time.perf_counter()
            fps = max(1.0, float(self.config.capture.fps))
            interval = 1.0 / fps

            try:
                mode = self.mode
                if mode == "demo":
                    gs, frame = self.demo_provider.step(dt_sec=1.0)
                    snap, alerts = self.coordinator.process_tick(gs, frame, include_preview=True)
                    self._publish(snap, alerts, status="演示模式运行中（模拟中单完整对局节奏）")

                elif mode == "video" and self.video_source is not None:
                    frame = self.video_source.grab()
                    t = self.video_source.estimated_game_time
                    # Use demo lineup template for offline video verification if no live API is running
                    gs, _ = self.demo_provider.build_at_time(t)
                    gs.source = "video"
                    snap, alerts = self.coordinator.process_tick(gs, frame, include_preview=True)
                    self._publish(snap, alerts, status=f"录像分析模式：{Path(self.video_path or '').name}")

                else:  # live mode
                    now = time.monotonic()
                    if (now - self._last_api_poll) >= self.config.live_api.poll_interval_sec:
                        self._last_api_poll = now
                        self._cached_live_state = self.live_api.poll()

                    frame = self.screen_source.grab()
                    if self._cached_live_state is None:
                        # Still publish minimap preview so user can calibrate ROI before game starts!
                        preview = self.coordinator._encode_jpeg_b64(frame) if frame is not None else None
                        with self._lock:
                            self._status_message = "等待英雄联盟对局启动（未检测到 127.0.0.1:2999，可在左侧先校准小地图区域）"
                            self._latest_snapshot = {
                                "waiting_for_game": True,
                                "minimap_jpeg_b64": preview,
                            }
                    else:
                        snap, alerts = self.coordinator.process_tick(
                            self._cached_live_state, frame, include_preview=True
                        )
                        self._publish(snap, alerts, status="实时对局已连接（Live Client API + 小地图视觉）")
            except Exception as exc:
                logger.exception("Runtime tick error: %s", exc)
                with self._lock:
                    self._status_message = f"运行异常: {exc}"

            elapsed = time.perf_counter() - tick_start
            # In demo mode, run at ~2 ticks/sec (each tick = 1s simulated game time -> 2x readable pace)
            target_sleep = 0.55 if self.mode == "demo" else interval
            sleep_for = max(0.05, target_sleep - elapsed)
            time.sleep(sleep_for)

    def _publish(self, snap: CoachSnapshot, alerts: List[Any], status: str) -> None:
        for al in alerts:
            self.voice.enqueue(al)
        snap_dict = snap.to_dict()
        with self._lock:
            self._latest_snapshot = snap_dict
            self._status_message = status


def create_app(runtime: CoachRuntime) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        runtime.start()
        try:
            yield
        finally:
            runtime.stop()

    app = FastAPI(title="LoL Mid-Lane Macro Coach", version="0.1.0", lifespan=lifespan)
    web_index = Path(__file__).resolve().parent.parent / "web" / "index.html"
    clients: Set[WebSocket] = set()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(web_index.read_text(encoding="utf-8"))

    @app.get("/api/state")
    async def get_state() -> JSONResponse:
        return JSONResponse(runtime.get_latest_payload())

    @app.get("/api/config")
    async def get_config() -> JSONResponse:
        return JSONResponse(runtime.config.to_dict())

    @app.post("/api/roi")
    async def update_roi(req: ROIUpdateRequest) -> JSONResponse:
        roi = MinimapROI(left=req.left, top=req.top, width=req.width, height=req.height)
        runtime.update_roi(roi)
        return JSONResponse({"ok": True, "roi": roi.to_mss_region()})

    @app.post("/api/voice/toggle")
    async def toggle_voice(req: VoiceToggleRequest) -> JSONResponse:
        runtime.voice.set_enabled(req.enabled)
        return JSONResponse({"ok": True, "voice_enabled": runtime.voice.enabled})

    @app.post("/api/voice/test")
    async def test_voice() -> JSONResponse:
        runtime.voice.speak_now("中单助手语音正常，祝你对线顺利")
        return JSONResponse({"ok": True})

    @app.post("/api/mode")
    async def switch_mode(req: ModeSwitchRequest) -> JSONResponse:
        try:
            runtime.switch_mode(req.mode)
            return JSONResponse({"ok": True, "mode": runtime.mode})
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    @app.post("/api/demo_champ")
    async def switch_demo_champ(req: DemoChampRequest) -> JSONResponse:
        runtime.set_demo_champion(req.champ_id)
        return JSONResponse({"ok": True, "demo_champion": runtime.demo_provider.demo_champion})

    @app.get("/api/update/status")
    async def update_status() -> JSONResponse:
        ver_info = runtime.updater.current_version_info()
        return JSONResponse(
            {
                "current": ver_info,
                "github_repo": runtime.config.update.github_repo,
                "manifest_url": runtime.config.update.manifest_url,
                "resolved_manifest_url": runtime.updater.resolve_manifest_url(),
                "last_check": runtime._last_update_check.to_dict() if runtime._last_update_check else None,
            }
        )

    @app.post("/api/update/check")
    async def update_check() -> JSONResponse:
        res = await asyncio.to_thread(runtime.check_updates_now)
        return JSONResponse(res)

    @app.post("/api/update/config")
    async def update_config(req: UpdateConfigRequest) -> JSONResponse:
        res = runtime.update_source_config(req.github_repo, req.manifest_url)
        return JSONResponse(res)

    @app.post("/api/update/apply")
    async def update_apply() -> JSONResponse:
        res = await asyncio.to_thread(runtime.apply_update_now)
        status_code = 200 if res.get("ok") else 400
        return JSONResponse(res, status_code=status_code)

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        clients.add(ws)
        try:
            while True:
                payload = runtime.get_latest_payload()
                await ws.send_json(payload)
                await asyncio.sleep(0.35)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            clients.discard(ws)

    return app
