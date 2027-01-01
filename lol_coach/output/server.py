from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import ctypes
import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Set

import cv2
import mss
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from lol_coach.capture import (
    DemoScenarioProvider,
    LiveClientAPIClient,
    ScreenHUDSource,
    ScreenMinimapSource,
    VideoMinimapSource,
)
from lol_coach.config import AppConfig, LLMConfig, MinimapROI, OverlayConfig
from lol_coach.data import DataDragonIconCache
from lol_coach.engine import CoachCoordinator
from lol_coach.engine.evolution import reload_adaptive_params
from lol_coach.engine.pro_ml_model import reload_pro_ml_models
from lol_coach.llm import PROVIDER_PRESETS, DualBrainCoach, LLMClient
from lol_coach.llm.providers import mask_api_key
from lol_coach.models import CoachSnapshot, GameState
from lol_coach.output.overlay import Win32ScreenOverlay
from lol_coach.output.voice import VoiceAlertEngine
from lol_coach.updater import AppUpdater, UpdateCheckResult
from lol_coach.vision import MinimapTracker
from lol_coach.vision.auto_calibrate import (
    auto_calibrate_rois,
    find_game_viewport,
    is_roi_mismatched_with_viewport,
)

logger = logging.getLogger(__name__)


class ROIUpdateRequest(BaseModel):
    left: int
    top: int
    width: int
    height: int


class HUDROIUpdateRequest(BaseModel):
    ability_bar_roi: ROIUpdateRequest
    teammates_hud_roi: ROIUpdateRequest
    hud_scan_enabled: bool = True


class VoiceToggleRequest(BaseModel):
    enabled: bool


class ModeSwitchRequest(BaseModel):
    mode: str  # "demo" | "live" | "video"


class DemoChampRequest(BaseModel):
    champ_id: str  # e.g., "Kled", "Galio", "Pantheon"


class UpdateConfigRequest(BaseModel):
    github_repo: Optional[str] = None
    manifest_url: Optional[str] = None
    policy: Optional[str] = None  # manual | scheduled_notify | scheduled_auto_idle
    check_interval_min: Optional[int] = None


class LLMConfigRequest(BaseModel):
    enabled: bool = False
    provider: str = "gemini"
    api_key: Optional[str] = None  # None or empty keeps existing key unless clear_api_key=True
    clear_api_key: bool = False
    base_url: str = ""
    model: str = ""
    thinking_level: str = "low"
    fallback_model: str = ""
    send_screenshot: bool = True
    opening_plan_enabled: bool = True
    auto_interval_sec: float = 35.0
    voice_announce: bool = True


class LLMModelsFetchRequest(BaseModel):
    provider: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None


class OverlayConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    show_minimap_guide: Optional[bool] = None
    show_top_banner: Optional[bool] = None
    show_wards: Optional[bool] = None
    show_move_path: Optional[bool] = None
    banner_top_offset: Optional[int] = None


class FlashMarkRequest(BaseModel):
    role: str
    cooldown_sec: Optional[float] = None
    used_ago_sec: float = 0.0


def _is_tab_key_down() -> bool:
    """Passive read-only Windows key-state check for VK_TAB (0x09); never hooks or intercepts keys."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x09) & 0x8000)
    except Exception:
        return False


def _capture_tab_scoreboard_crop(monitor_index: int = 1) -> tuple:
    """Capture the central Tab scoreboard crop of the game screen. Returns (jpeg_bytes, preview_b64)."""
    try:
        with mss.mss() as sct:
            monitors = sct.monitors
            idx = monitor_index if 0 < monitor_index < len(monitors) else 1
            mon = monitors[idx]
            w, h = int(mon["width"]), int(mon["height"])
            region = {
                "left": int(mon["left"] + w * 0.16),
                "top": int(mon["top"] + h * 0.16),
                "width": max(160, int(w * 0.68)),
                "height": max(120, int(h * 0.64)),
            }
            raw = sct.grab(region)
            bgr = cv2.cvtColor(np.asarray(raw, dtype=np.uint8), cv2.COLOR_BGRA2BGR)
            # Full-ish JPEG for Gemini VLM (max 768px wide)
            bh, bw = bgr.shape[:2]
            vlm_img = cv2.resize(bgr, (768, int(bh * 768 / bw)), interpolation=cv2.INTER_AREA) if bw > 768 else bgr
            ok1, buf1 = cv2.imencode(".jpg", vlm_img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            jpeg_bytes = buf1.tobytes() if ok1 else None

            # Compact thumbnail for dashboard card
            prev_img = cv2.resize(bgr, (420, int(bh * 420 / bw)), interpolation=cv2.INTER_AREA) if bw > 420 else bgr
            ok2, buf2 = cv2.imencode(".jpg", prev_img, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
            prev_b64 = base64.b64encode(buf2.tobytes()).decode("ascii") if ok2 else None
            return jpeg_bytes, prev_b64
    except Exception:
        return None, None


def _build_live_match_key(gs: GameState) -> str:
    parts = sorted(f"{p.team}:{p.role}:{p.champ_id}:{p.summoner_name}" for p in gs.players)
    return f"{gs.ally_team}|" + ",".join(parts)


class FlashAdjustRequest(BaseModel):
    role: str
    delta_sec: float = -40.0


class FlashClearRequest(BaseModel):
    role: str


class EvolutionRunRequest(BaseModel):
    generations: int = 1
    params_only: bool = False


class EvolutionConfigRequest(BaseModel):
    auto_evolve_after_match: Optional[bool] = None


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
        auto_switch_live: bool = False,
    ) -> None:
        self.config = config
        self.config_path = config_path
        self.mode = mode
        self.video_path = video_path
        self.app_dir = (app_dir or Path(__file__).resolve().parents[2]).resolve()
        self.on_request_restart = on_request_restart
        self.auto_switch_live = bool(auto_switch_live)
        self._manual_demo_override = False
        self._live_probe_thread: Optional[threading.Thread] = None

        self.updater = AppUpdater(config.update, app_dir=self.app_dir)
        self._last_update_check: Optional[UpdateCheckResult] = None
        self._last_update_check_ts: Optional[float] = None
        self._next_scheduled_check_mono: float = 0.0
        self._deferred_auto_update: bool = False
        self._auto_update_attempted_ver: str = ""
        self._update_busy = False
        self._update_scheduler_thread: Optional[threading.Thread] = None

        # Resolve icon cache dir relative to portable root so cached icons survive updates
        icon_dir = Path(config.vision.icon_cache_dir)
        if not icon_dir.is_absolute():
            icon_dir = self.updater.root_dir / icon_dir

        self.icon_cache = DataDragonIconCache(
            cache_dir=icon_dir,
            enabled=config.vision.use_ddragon_icons and mode != "demo",
        )
        yolo_path = self.updater.root_dir / "assets" / "models" / "yolo11n-minimap.onnx"
        self.tracker = MinimapTracker(
            config.vision,
            icon_cache=self.icon_cache,
            yolo_model_path=yolo_path,
            auto_download_yolo=(mode != "demo"),
        )
        self.voice = VoiceAlertEngine(config.voice)
        self.overlay = Win32ScreenOverlay(
            config.overlay,
            config.capture.minimap_roi,
            on_flash_hotkey=self._on_flash_hotkey,
        )
        self.dual_brain = DualBrainCoach(
            config.llm,
            monitor_index=config.capture.monitor_index,
            on_voice_alert=self.voice.enqueue,
        )
        self.coordinator = CoachCoordinator(config, self.tracker, dual_brain=self.dual_brain)

        self.live_api = LiveClientAPIClient(config.live_api)
        self.screen_source = ScreenMinimapSource(config.capture.minimap_roi)
        self.hud_source = ScreenHUDSource(
            config.capture.ability_bar_roi,
            config.capture.teammates_hud_roi,
        )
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
        self.boot_id: str = f"{int(time.time() * 1000)}"
        self._latest_snapshot: Optional[Dict[str, Any]] = None
        self._latest_tick_objs: Optional[tuple] = None
        self._status_message: str = "启动中..."
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_api_poll: float = 0.0
        self._cached_live_state: Optional[GameState] = None
        self._active_match_key: str = ""
        self._last_live_game_time: float = 0.0
        self._last_probe_match_key: str = ""
        self._tab_captured_at: Optional[float] = None
        self._tab_preview_b64: Optional[str] = None
        self._tab_jpeg_bytes: Optional[bytes] = None
        self._tab_jpeg_mono: float = 0.0
        self._last_tab_capture_mono: float = 0.0
        self._last_viewport_tuple: Optional[tuple] = None
        self._last_viewport_check_mono: float = 0.0
        self._visual_calibrated_match_key: str = ""
        self._last_auto_calib_msg: str = ""
        self._evolution_busy: bool = False
        self._evolution_last_msg: str = ""
        self._evolution_cache_mono: float = 0.0
        self._evolution_cached_summary: Dict[str, Any] = {}

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.updater.clear_just_updated_flag()
        if self.mode == "live":
            try:
                vp0 = find_game_viewport(preferred_monitor=self.config.capture.monitor_index)
                self._last_viewport_tuple = vp0.as_tuple()
                self.overlay.update_viewport(*vp0.as_tuple())
                if is_roi_mismatched_with_viewport(self.config.capture.minimap_roi, vp0):
                    res = self.auto_calibrate_display(allow_visual_scan=True)
                    logger.info("启动检测到显示器/分辨率变化，已自动校正：%s", res.get("message", ""))
            except Exception as exc:
                logger.debug("Startup viewport auto-check skipped: %s", exc)
        self.voice.start()
        self.overlay.start()
        self._thread = threading.Thread(target=self._loop, name="coach-runtime", daemon=True)
        self._thread.start()
        self._update_scheduler_thread = threading.Thread(
            target=self._update_scheduler_loop,
            name="update-scheduler",
            daemon=True,
        )
        self._update_scheduler_thread.start()
        if self.auto_switch_live:
            self._live_probe_thread = threading.Thread(
                target=self._live_probe_loop,
                name="live-auto-probe",
                daemon=True,
            )
            self._live_probe_thread.start()

    def _live_probe_loop(self) -> None:
        """Background detector: if user is in Demo mode and enters a real LoL match, auto-switch to LIVE."""
        while self._running:
            for _ in range(4):
                if not self._running:
                    return
                time.sleep(0.5)
            if not self._running or self.mode != "demo":
                continue
            live_gs = self.live_api.poll()
            if live_gs is None:
                # Match ended (or not started); allow auto-switch next time a match starts
                self._manual_demo_override = False
                self._last_probe_match_key = ""
                continue
            probe_key = _build_live_match_key(live_gs)
            if self._last_probe_match_key and probe_key != self._last_probe_match_key:
                # A brand new match started -> clear any prior manual demo override!
                self._manual_demo_override = False
            self._last_probe_match_key = probe_key
            if not self._manual_demo_override and self.mode == "demo":
                ap = live_gs.active_player()
                champ = ap.zh_name if ap else "中单"
                logger.info("检测到英雄联盟新对局（%s Lv.%d），自动切换为【实时对局 LIVE】模式", champ, live_gs.effective_active_level())
                self.switch_mode("live", manual=False, initial_live_state=live_gs)

    def is_in_active_match(self) -> bool:
        """True only while a live League of Legends match is actively connected."""
        return self.mode == "live" and self._cached_live_state is not None

    def _effective_update_policy(self) -> str:
        pol = (self.config.update.policy or "scheduled_notify").strip()
        if pol not in ("manual", "scheduled_notify", "scheduled_auto_idle"):
            return "scheduled_notify"
        return pol

    def _update_scheduler_loop(self) -> None:
        """Periodic update checker + safe idle-time auto-updater (never interrupts active matches)."""
        # Small initial delay so web server finishes binding first
        for _ in range(4):
            if not self._running:
                return
            time.sleep(0.5)

        policy = self._effective_update_policy()
        if (
            self.config.update.enabled
            and policy != "manual"
            and self.config.update.auto_check_on_startup
            and self.updater.resolve_manifest_url()
        ):
            self._run_scheduled_check_once()

        while self._running:
            time.sleep(5.0)
            if not self._running or not self.config.update.enabled:
                continue

            policy = self._effective_update_policy()
            if policy == "manual":
                with self._lock:
                    self._deferred_auto_update = False
                continue

            # 1) If an idle auto-update was deferred during a match and the match has now ended, apply it!
            if policy == "scheduled_auto_idle":
                with self._lock:
                    deferred = self._deferred_auto_update
                    last_res = self._last_update_check
                if deferred and not self.is_in_active_match() and last_res and last_res.update_available:
                    self._maybe_auto_apply(last_res)
                    continue

            # 2) Periodic scheduled check
            interval_sec = max(5, int(self.config.update.check_interval_min or 30)) * 60.0
            now = time.monotonic()
            if self._next_scheduled_check_mono <= 0.0:
                self._next_scheduled_check_mono = now + interval_sec
                continue
            if now >= self._next_scheduled_check_mono and self.updater.resolve_manifest_url():
                self._run_scheduled_check_once()

    def _run_scheduled_check_once(self) -> None:
        interval_sec = max(5, int(self.config.update.check_interval_min or 30)) * 60.0
        self._next_scheduled_check_mono = time.monotonic() + interval_sec
        try:
            res = self.updater.check_for_updates()
            with self._lock:
                self._last_update_check = res
                self._last_update_check_ts = time.time()
            if (
                self._effective_update_policy() == "scheduled_auto_idle"
                and res.ok
                and res.update_available
                and not res.requires_full_reinstall
            ):
                self._maybe_auto_apply(res)
        except Exception as exc:
            logger.debug("Scheduled update check error: %s", exc)

    def _maybe_auto_apply(self, res: UpdateCheckResult) -> None:
        """Apply update automatically ONLY when portable mode + not inside an active LoL match."""
        if not self.updater.portable_mode:
            return
        if res.latest_version == self._auto_update_attempted_ver:
            return
        if self.is_in_active_match():
            with self._lock:
                self._deferred_auto_update = True
            logger.info("发现新版 v%s，当前对局中，已推迟至对局结束后自动更新", res.latest_version)
            return

        self._auto_update_attempted_ver = res.latest_version
        with self._lock:
            self._deferred_auto_update = False
        logger.info("当前处于闲时状态，正在自动静默更新到 v%s ...", res.latest_version)
        self.apply_update_now()

    def check_updates_now(self) -> Dict[str, Any]:
        res = self.updater.check_for_updates()
        interval_sec = max(5, int(self.config.update.check_interval_min or 30)) * 60.0
        with self._lock:
            self._last_update_check = res
            self._last_update_check_ts = time.time()
            self._next_scheduled_check_mono = time.monotonic() + interval_sec
        return res.to_dict()

    def update_source_config(self, req: UpdateConfigRequest) -> Dict[str, Any]:
        with self._lock:
            if req.github_repo is not None:
                self.config.update.github_repo = req.github_repo.strip()
            if req.manifest_url is not None:
                self.config.update.manifest_url = req.manifest_url.strip()
            if req.policy is not None and req.policy.strip() in ("manual", "scheduled_notify", "scheduled_auto_idle"):
                self.config.update.policy = req.policy.strip()
                self.config.update.auto_check_on_startup = self.config.update.policy != "manual"
                if self.config.update.policy != "scheduled_auto_idle":
                    self._deferred_auto_update = False
            if req.check_interval_min is not None:
                self.config.update.check_interval_min = max(5, min(1440, int(req.check_interval_min)))
            interval_sec = max(5, int(self.config.update.check_interval_min or 30)) * 60.0
            self._next_scheduled_check_mono = time.monotonic() + interval_sec
            self.updater.config = self.config.update
            self.config.save(self.config_path)
        return {
            "ok": True,
            "policy": self._effective_update_policy(),
            "check_interval_min": self.config.update.check_interval_min,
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
        self.overlay.stop()
        self.screen_source.close()
        self.hud_source.close()
        if self.video_source is not None:
            self.video_source.close()

    def switch_mode(
        self,
        new_mode: str,
        manual: bool = True,
        initial_live_state: Optional[GameState] = None,
    ) -> None:
        if new_mode not in ("demo", "live", "video"):
            raise ValueError(f"Unsupported mode: {new_mode}")
        if new_mode == "video" and self.video_source is None:
            raise ValueError("Video mode requires --video path at startup")
        with self._lock:
            if manual:
                self._manual_demo_override = new_mode == "demo"
            self.mode = new_mode
            self._cached_live_state = initial_live_state
            self._last_api_poll = time.monotonic() if initial_live_state is not None else 0.0
            self._active_match_key = _build_live_match_key(initial_live_state) if initial_live_state is not None else ""
            self._last_live_game_time = float(initial_live_state.game_time) if initial_live_state is not None else 0.0
            self._tab_captured_at = None
            self._tab_preview_b64 = None
            self._tab_jpeg_bytes = None
            self._tab_jpeg_mono = 0.0
            self.tracker.reset()
            self.coordinator.reset_state()
            self.icon_cache.enabled = self.config.vision.use_ddragon_icons and (new_mode != "demo")
            if new_mode == "demo":
                self.tracker.register_custom_templates(self.demo_provider.get_synthetic_templates())
        self.overlay.update_snapshot(None)

    def update_roi(self, roi: MinimapROI) -> None:
        with self._lock:
            self.config.capture.minimap_roi = roi
            self.screen_source.update_roi(roi)
            self.overlay.update_roi(roi)
            if self.video_source is not None:
                self.video_source.update_roi(roi)
            self.config.save(self.config_path)

    def auto_calibrate_display(self, allow_visual_scan: bool = True) -> Dict[str, Any]:
        """Auto-detect monitor / LoL window geometry + golden minimap border and update all ROIs + overlay."""
        res = auto_calibrate_rois(
            preferred_monitor=self.config.capture.monitor_index,
            allow_visual_scan=allow_visual_scan,
        )
        with self._lock:
            self.config.capture.monitor_index = res.viewport.monitor_index
            self.config.capture.minimap_roi = res.minimap_roi
            self.config.capture.teammates_hud_roi = res.teammates_hud_roi
            self.config.capture.ability_bar_roi = res.ability_bar_roi
            self.screen_source.update_roi(res.minimap_roi)
            self.hud_source.update_rois(res.ability_bar_roi, res.teammates_hud_roi)
            self.overlay.update_roi(res.minimap_roi)
            self.overlay.update_viewport(*res.viewport.as_tuple())
            self.dual_brain.monitor_index = res.viewport.monitor_index
            if self.video_source is not None:
                self.video_source.update_roi(res.minimap_roi)
            self.coordinator.hud_scanner.reset()
            self._last_viewport_tuple = res.viewport.as_tuple()
            self._last_auto_calib_msg = res.message
            if res.method == "visual_frame" and self._active_match_key:
                self._visual_calibrated_match_key = self._active_match_key
            self.config.save(self.config_path)
        return res.to_dict()

    def update_overlay_config(self, req: OverlayConfigRequest) -> Dict[str, Any]:
        with self._lock:
            cur = self.config.overlay
            new_cfg = OverlayConfig(
                enabled=cur.enabled if req.enabled is None else bool(req.enabled),
                show_minimap_guide=cur.show_minimap_guide if req.show_minimap_guide is None else bool(req.show_minimap_guide),
                show_top_banner=cur.show_top_banner if req.show_top_banner is None else bool(req.show_top_banner),
                show_wards=cur.show_wards if req.show_wards is None else bool(req.show_wards),
                show_move_path=cur.show_move_path if req.show_move_path is None else bool(req.show_move_path),
                banner_top_offset=cur.banner_top_offset if req.banner_top_offset is None else max(0, min(600, int(req.banner_top_offset))),
            )
            self.config.overlay = new_cfg
            self.overlay.update_config(new_cfg, self.config.capture.minimap_roi)
            self.config.save(self.config_path)
            return {"ok": True, "overlay": self.config.overlay.__dict__}

    def _on_flash_hotkey(self, role: str) -> None:
        self.mark_enemy_flash(role)

    def mark_enemy_flash(
        self,
        role: str,
        cooldown_sec: Optional[float] = None,
        used_ago_sec: float = 0.0,
    ) -> Dict[str, Any]:
        item = self.coordinator.flash_tracker.mark_used(
            role=role,
            cooldown_sec=cooldown_sec,
            used_ago_sec=used_ago_sec,
        )
        if item is not None:
            from lol_coach.models import VoiceAlert
            self.voice.enqueue(
                VoiceAlert(
                    category="flash_mark",
                    priority=82,
                    text=f"已记录敌方{item.role_zh}{item.zh_name}交闪",
                    game_time=item.used_at or 0.0,
                )
            )
            return {"ok": True, "timer": item.__dict__}
        return {"ok": True, "timer": None}

    def adjust_enemy_flash(self, role: str, delta_sec: float) -> Dict[str, Any]:
        changed = self.coordinator.flash_tracker.adjust_cooldown(role, delta_sec)
        return {"ok": changed}

    def clear_enemy_flash(self, role: str) -> Dict[str, Any]:
        cleared = self.coordinator.flash_tracker.clear_timer(role)
        return {"ok": cleared}

    def update_hud_rois(
        self,
        ability_roi: MinimapROI,
        teammates_roi: MinimapROI,
        enabled: bool = True,
    ) -> None:
        with self._lock:
            self.config.capture.ability_bar_roi = ability_roi
            self.config.capture.teammates_hud_roi = teammates_roi
            self.config.capture.hud_scan_enabled = bool(enabled)
            self.hud_source.update_rois(ability_roi, teammates_roi)
            self.coordinator.hud_scanner.reset()
            self.config.save(self.config_path)

    def set_demo_champion(self, champ_id: str) -> None:
        with self._lock:
            self.demo_provider.set_demo_champion(champ_id)
            self.config.player.demo_champion = champ_id
            self.tracker._tracks.clear()
            self.coordinator.reset_state()
            self.tracker.register_custom_templates(self.demo_provider.get_synthetic_templates())
            self.config.save(self.config_path)

    def get_llm_status(self) -> Dict[str, Any]:
        cfg = self.config.llm
        _, _, busy = self.dual_brain.get_state()
        return {
            "enabled": cfg.enabled,
            "provider": cfg.provider,
            "base_url": cfg.base_url,
            "model": cfg.model,
            "thinking_level": cfg.thinking_level,
            "fallback_model": cfg.fallback_model,
            "has_api_key": bool(cfg.api_key.strip()),
            "api_key_masked": mask_api_key(cfg.api_key),
            "send_screenshot": cfg.send_screenshot,
            "opening_plan_enabled": cfg.opening_plan_enabled,
            "auto_interval_sec": cfg.auto_interval_sec,
            "voice_announce": cfg.voice_announce,
            "ready": self.dual_brain.client.is_ready(),
            "busy": busy,
            "presets": list(PROVIDER_PRESETS.values()),
        }

    def fetch_llm_models(self, req: Optional[LLMModelsFetchRequest] = None) -> Dict[str, Any]:
        cur = self.config.llm
        prov = (req.provider.strip() if (req and req.provider) else cur.provider) or "gemini"
        preset = PROVIDER_PRESETS.get(prov, PROVIDER_PRESETS["custom"])
        base = (req.base_url.strip() if (req and req.base_url) else cur.base_url) or preset["default_base_url"]
        key = (req.api_key.strip() if (req and req.api_key and req.api_key.strip()) else cur.api_key)
        tmp_cfg = LLMConfig(
            enabled=True,
            provider=prov,
            api_key=key,
            base_url=base,
            model=cur.model or preset["default_model"],
            timeout_sec=12.0,
        )
        return LLMClient(tmp_cfg).list_models()

    def update_llm_config(self, req: LLMConfigRequest) -> Dict[str, Any]:
        with self._lock:
            cur = self.config.llm
            if req.clear_api_key:
                new_key = ""
            elif req.api_key is not None and req.api_key.strip():
                new_key = req.api_key.strip()
            else:
                new_key = cur.api_key

            preset = PROVIDER_PRESETS.get(req.provider, PROVIDER_PRESETS["custom"])
            tl = (req.thinking_level or "low").strip().lower()
            if tl not in ("auto", "low", "medium", "high"):
                tl = "low"
            new_cfg = LLMConfig(
                enabled=bool(req.enabled),
                provider=req.provider.strip() or "gemini",
                api_key=new_key,
                base_url=(req.base_url.strip() or preset["default_base_url"]),
                model=(req.model.strip() or preset["default_model"]),
                thinking_level=tl,
                fallback_model=(req.fallback_model or "").strip(),
                send_screenshot=bool(req.send_screenshot),
                opening_plan_enabled=bool(req.opening_plan_enabled),
                auto_interval_sec=max(0.0, float(req.auto_interval_sec)),
                voice_announce=bool(req.voice_announce),
                timeout_sec=max(20.0, float(cur.timeout_sec or 28.0)),
            )
            self.config.llm = new_cfg
            self.dual_brain.update_config(new_cfg)
            self.config.save(self.config_path)
        return {"ok": True, "llm": self.get_llm_status()}

    def test_llm_connection(self) -> Dict[str, Any]:
        resp = self.dual_brain.client.test_connection()
        return {
            "ok": resp.ok,
            "provider": resp.provider,
            "model": resp.model,
            "latency_ms": resp.latency_ms,
            "reply": (resp.parsed_json or {}).get("reply") if resp.parsed_json else resp.text[:160],
            "error": resp.error,
        }

    def analyze_with_llm_now(self) -> Dict[str, Any]:
        with self._lock:
            ctx = self._latest_tick_objs
            fresh_tab = self._tab_jpeg_bytes if (time.monotonic() - self._tab_jpeg_mono) <= 45.0 else None
        if ctx is None:
            return {"ok": False, "error": "当前暂无对局画面数据，请先进入演示模式或实时对局"}
        gs, snap, frame = ctx
        advice = self.dual_brain.trigger_manual_analysis(
            game_state=gs,
            minimap=snap.minimap,
            wave_clock=snap.wave_clock,
            gank=snap.gank,
            wave=snap.wave,
            roam_top=snap.roam_top,
            roam_bot=snap.roam_bot,
            fallback_frame=frame,
            hud=snap.hud,
            enemy_flashes=snap.enemy_flashes,
            tab_jpeg_bytes=fresh_tab,
            battlefield=snap.battlefield,
        )
        return {
            "ok": not bool(advice.error),
            "advice": {
                "game_time": advice.game_time,
                "wave_action": advice.wave_action,
                "priority_call": advice.priority_call,
                "reasoning": advice.reasoning,
                "confidence": advice.confidence,
                "used_screenshot": advice.used_screenshot,
                "provider": advice.provider,
                "model": advice.model,
                "latency_ms": advice.latency_ms,
                "error": advice.error,
            },
        }

    def force_refresh_now(self) -> Dict[str, Any]:
        """Immediately force-poll Riot Live API and re-sync tracker/HUD/overlay without waiting."""
        polled = self.live_api.poll()
        now = time.monotonic()
        with self._lock:
            self._last_api_poll = now
            if self.mode != "live":
                self.mode = "live"
                self._manual_demo_override = False
                self.icon_cache.enabled = self.config.vision.use_ddragon_icons
            if polled is None:
                self._cached_live_state = None
                self._active_match_key = ""
                self._last_live_game_time = 0.0
                self._status_message = "已刷新：当前未检测到英雄联盟对局（自动监听 127.0.0.1:2999）"
                self._latest_tick_objs = None
                self.overlay.update_snapshot(None)
                return {"ok": True, "connected": False, "message": "未检测到进行中的对局，已刷新监听状态"}

            new_key = _build_live_match_key(polled)
            if (not self._active_match_key) or (new_key != self._active_match_key) or (polled.game_time + 15.0 < self._last_live_game_time):
                self._active_match_key = new_key
                self._tab_captured_at = None
                self._tab_preview_b64 = None
                self._tab_jpeg_bytes = None
                self._tab_jpeg_mono = 0.0
                self.tracker.reset()
                self.coordinator.reset_state()
            self._last_live_game_time = float(polled.game_time)
            self._cached_live_state = polled

        ap = polled.active_player()
        return {
            "ok": True,
            "connected": True,
            "game_time": round(float(polled.game_time), 1),
            "champ": ap.zh_name if ap else "",
            "level": polled.effective_active_level(),
            "message": f"已刷新实时对局：{ap.zh_name if ap else '中单'} Lv.{polled.effective_active_level()}",
        }

    def reset_match_now(self) -> Dict[str, Any]:
        """Clear all match caches, timers, AI advice, and tracker memory, then re-poll immediately."""
        with self._lock:
            self._active_match_key = ""
            self._last_live_game_time = 0.0
            self._tab_captured_at = None
            self._tab_preview_b64 = None
            self._tab_jpeg_bytes = None
            self._tab_jpeg_mono = 0.0
            self._cached_live_state = None
            self._latest_tick_objs = None
            self.tracker.reset()
            self.coordinator.reset_state()
        self.overlay.update_snapshot(None)
        refreshed = self.force_refresh_now()
        return {
            "ok": True,
            "connected": refreshed.get("connected", False),
            "message": "已重置本局追踪与计时状态" + ("并重新同步当前对局" if refreshed.get("connected") else "，等待新对局"),
        }

    def request_restart_now(self) -> Dict[str, Any]:
        """Trigger a clean graceful restart of the assistant runtime & HTTP/WS server."""
        if self.on_request_restart is None:
            return {"ok": False, "error": "当前运行环境未绑定重启钩子"}

        def _delayed_restart() -> None:
            time.sleep(0.35)
            if self.on_request_restart:
                self.on_request_restart()

        threading.Thread(target=_delayed_restart, name="manual-restart", daemon=True).start()
        return {
            "ok": True,
            "restarting": True,
            "portable_mode": self.updater.portable_mode,
            "message": "正在重启中单助手服务，约 2 秒后自动刷新页面...",
        }

    def _has_local_evolver_assets(self) -> tuple:
        script_path = self.app_dir / "scripts" / "auto_evolve.py"
        shard_dir = self.app_dir / "build_cache" / "ml_assets"
        has_shards = shard_dir.exists() and any(
            p.stat().st_size > 20_000_000 for p in shard_dir.glob("shard-*.tar")
        )
        trainer_py = self.app_dir / "build_cache" / "trainer_venv" / "Scripts" / "python.exe"
        return script_path.exists() and has_shards, script_path, trainer_py

    def get_evolution_status(self, force: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        if not force and self._evolution_cached_summary and (now - self._evolution_cache_mono) < 3.0:
            out = dict(self._evolution_cached_summary)
            out["busy"] = self._evolution_busy
            out["auto_evolve_after_match"] = bool(self.config.evolution.auto_evolve_after_match)
            out["last_message"] = self._evolution_last_msg
            return out

        summary = self.coordinator.experience_recorder.get_summary()
        has_assets, _, trainer_py = self._has_local_evolver_assets()
        summary["busy"] = self._evolution_busy
        summary["auto_evolve_after_match"] = bool(self.config.evolution.auto_evolve_after_match)
        summary["last_message"] = self._evolution_last_msg
        summary["gpu_trainer_available"] = bool(has_assets and trainer_py.exists())
        summary["local_evolver_ready"] = bool(has_assets)
        self._evolution_cached_summary = dict(summary)
        self._evolution_cache_mono = now
        return summary

    def update_evolution_config(self, req: EvolutionConfigRequest) -> Dict[str, Any]:
        with self._lock:
            if req.auto_evolve_after_match is not None:
                self.config.evolution.auto_evolve_after_match = bool(req.auto_evolve_after_match)
                self.config.save(self.config_path)
        return {"ok": True, "evolution": self.get_evolution_status(force=True)}

    def run_evolution_now(self, generations: int = 1, params_only: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self._evolution_busy:
                return {"ok": False, "busy": True, "error": "自进化任务正在运行中，请稍候..."}
            self._evolution_busy = True
            self._evolution_last_msg = "正在 RTX 4070 + 影子门禁执行自进化评估..."
        try:
            has_assets, script_path, trainer_py = self._has_local_evolver_assets()
            if not has_assets:
                msg = "便携客户端已持续积累你的个人实战样本与错题本；完整 GPU 进化请在开发端运行或通过一键更新获取最新权重。"
                self._evolution_last_msg = msg
                return {
                    "ok": True,
                    "promoted": False,
                    "message": msg,
                    "evolution": self.get_evolution_status(force=True),
                }

            py_exe = str(trainer_py) if trainer_py.exists() else sys.executable
            cmd = [py_exe, "-u", str(script_path), "--generations", str(max(1, min(5, int(generations))))]
            if params_only or not trainer_py.exists():
                cmd.append("--params-only")

            proc = subprocess.run(
                cmd,
                cwd=str(self.app_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=360,
            )
            lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            parsed: Optional[Dict[str, Any]] = None
            for ln in reversed(lines):
                if ln.startswith("{") and ln.endswith("}"):
                    try:
                        parsed = json.loads(ln)
                        break
                    except Exception:
                        pass

            # Always hot-reload both models and adaptive params after an evolution cycle!
            reload_adaptive_params()
            reload_pro_ml_models()

            if parsed and parsed.get("ok"):
                msg = parsed.get("message") or (
                    f"进化晋级 Gen {parsed.get('generation')}（{parsed.get('after_score')}/100）"
                    if parsed.get("promoted")
                    else f"Gen {parsed.get('generation')}（{parsed.get('after_score')}/100）已处局部最优"
                )
                self._evolution_last_msg = msg
                parsed["evolution"] = self.get_evolution_status(force=True)
                logger.info("自进化完成：%s", msg)
                return parsed

            err = (proc.stderr or proc.stdout or "未知进化错误").strip()[-240:]
            self._evolution_last_msg = f"进化异常：{err}"
            return {
                "ok": False,
                "error": err,
                "evolution": self.get_evolution_status(force=True),
            }
        except Exception as exc:
            self._evolution_last_msg = f"进化失败：{exc}"
            return {"ok": False, "error": str(exc), "evolution": self.get_evolution_status(force=True)}
        finally:
            with self._lock:
                self._evolution_busy = False

    def trigger_evolution_async(self, generations: int = 1, params_only: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self._evolution_busy:
                return {"ok": False, "busy": True, "message": "自进化正在后台运行中..."}
        threading.Thread(
            target=self.run_evolution_now,
            args=(generations, params_only),
            name="auto-evolver",
            daemon=True,
        ).start()
        return {"ok": True, "started": True, "message": "已启动后台自进化评估，完成后自动热重载权重"}

    def get_latest_payload(self) -> Dict[str, Any]:
        ver_info = self.updater.current_version_info()
        _, _, llm_busy = self.dual_brain.get_state()
        evo_summary = self.get_evolution_status(force=False)
        with self._lock:
            upd = self._last_update_check
            return {
                "boot_id": self.boot_id,
                "mode": self.mode,
                "status": self._status_message,
                "voice_enabled": self.voice.enabled,
                "demo_champion": self.demo_provider.demo_champion,
                "favorite_champions": list(self.config.player.favorite_champions),
                "version": ver_info["version"],
                "portable_mode": ver_info["portable_mode"],
                "update_available": bool(upd and upd.update_available),
                "latest_version": upd.latest_version if upd else ver_info["version"],
                "update_policy": self._effective_update_policy(),
                "update_deferred": self._deferred_auto_update,
                "llm_enabled": self.config.llm.enabled,
                "llm_provider": self.config.llm.provider,
                "llm_model": self.config.llm.model,
                "llm_ready": self.dual_brain.client.is_ready(),
                "llm_busy": llm_busy,
                "roi": self.config.capture.minimap_roi.to_mss_region(),
                "ability_bar_roi": self.config.capture.ability_bar_roi.to_mss_region(),
                "teammates_hud_roi": self.config.capture.teammates_hud_roi.to_mss_region(),
                "hud_scan_enabled": self.config.capture.hud_scan_enabled,
                "overlay": self.config.overlay.__dict__,
                "evolution": evo_summary,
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
                    ab_frame, tm_frame = self.demo_provider.build_hud_frames(gs.game_time, gs)
                    snap, alerts = self.coordinator.process_tick(
                        gs,
                        frame,
                        include_preview=True,
                        ability_frame=ab_frame,
                        teammates_frame=tm_frame,
                    )
                    self._publish(gs, frame, snap, alerts, status="演示模式运行中（模拟中单完整对局节奏 + 技能CD与队友血量）")

                elif mode == "video" and self.video_source is not None:
                    frame = self.video_source.grab()
                    t = self.video_source.estimated_game_time
                    # Use demo lineup template for offline video verification if no live API is running
                    gs, _ = self.demo_provider.build_at_time(t)
                    gs.source = "video"
                    snap, alerts = self.coordinator.process_tick(gs, frame, include_preview=True)
                    self._publish(gs, frame, snap, alerts, status=f"录像分析模式：{Path(self.video_path or '').name}")

                else:  # live mode
                    now = time.monotonic()
                    tab_held = _is_tab_key_down()
                    should_poll = (now - self._last_api_poll) >= self.config.live_api.poll_interval_sec or (
                        tab_held and (now - self._last_tab_capture_mono) >= 4.0
                    )
                    if should_poll:
                        self._last_api_poll = now
                        polled = self.live_api.poll()
                        if polled is None:
                            if self._active_match_key:
                                ended_gs = self._cached_live_state
                                ended_dur = float(self._last_live_game_time)
                                flushed_win = self.coordinator.experience_recorder.finalize_match(ended_gs)
                                logger.info(
                                    "上一场对局已结束（时长 %.0fs，结算写入 %d 条胜率经验），已重置状态并继续监听新对局...",
                                    ended_dur,
                                    flushed_win,
                                )
                                self._active_match_key = ""
                                self._last_live_game_time = 0.0
                                self._tab_captured_at = None
                                self._tab_preview_b64 = None
                                self._tab_jpeg_bytes = None
                                self._tab_jpeg_mono = 0.0
                                self.tracker.reset()
                                self.coordinator.reset_state()
                                if (
                                    self.config.evolution.auto_evolve_after_match
                                    and ended_dur >= float(self.config.evolution.min_match_sec)
                                ):
                                    logger.info("触发赛后自动进化评估（后台执行，完成后自动热重载）...")
                                    self.trigger_evolution_async(generations=1)
                            self._cached_live_state = None
                        else:
                            new_key = _build_live_match_key(polled)
                            is_new_match = (
                                (not self._active_match_key)
                                or (new_key != self._active_match_key)
                                or (polled.game_time + 15.0 < self._last_live_game_time)
                            )
                            if is_new_match:
                                ap = polled.active_player()
                                champ_nm = ap.zh_name if ap else "中单"
                                logger.info("检测到新对局开始（自动识别英雄：%s Lv.%d），已重置全部模型", champ_nm, polled.effective_active_level())
                                self._active_match_key = new_key
                                self._tab_captured_at = None
                                self._tab_preview_b64 = None
                                self._tab_jpeg_bytes = None
                                self._tab_jpeg_mono = 0.0
                                self.tracker.reset()
                                self.coordinator.reset_state()
                            self._last_live_game_time = float(polled.game_time)
                            self._cached_live_state = polled

                    # When player presses Tab in-game, capture the scoreboard crop for dashboard & Gemini VLM!
                    if (
                        tab_held
                        and self._cached_live_state is not None
                        and (now - self._last_tab_capture_mono) >= 4.0
                    ):
                        self._last_tab_capture_mono = now
                        tab_jpg, tab_b64 = _capture_tab_scoreboard_crop(self.config.capture.monitor_index)
                        if tab_jpg or tab_b64:
                            self._tab_captured_at = round(float(self._cached_live_state.game_time), 1)
                            self._tab_jpeg_bytes = tab_jpg
                            self._tab_jpeg_mono = now
                            self._tab_preview_b64 = tab_b64

                    # Periodic monitor/resolution change & live visual minimap auto-calibration watchdog
                    if (now - self._last_viewport_check_mono) >= 6.0:
                        self._last_viewport_check_mono = now
                        try:
                            vp_cur = find_game_viewport(preferred_monitor=self.config.capture.monitor_index)
                            vp_tup = vp_cur.as_tuple()
                            self.overlay.update_viewport(*vp_tup)
                            vp_changed = (
                                self._last_viewport_tuple is not None and vp_tup != self._last_viewport_tuple
                            )
                            roi_mismatch = is_roi_mismatched_with_viewport(self.config.capture.minimap_roi, vp_cur)
                            needs_visual_lock = bool(
                                self._active_match_key
                                and self._visual_calibrated_match_key != self._active_match_key
                                and vp_cur.from_lol_window
                                and vp_cur.is_foreground
                            )
                            if vp_changed or roi_mismatch or needs_visual_lock:
                                res_auto = self.auto_calibrate_display(allow_visual_scan=True)
                                logger.info("实时自动屏幕/小地图校正触发：%s", res_auto.get("message", ""))
                            else:
                                self._last_viewport_tuple = vp_tup
                        except Exception:
                            pass

                    frame = self.screen_source.grab()
                    ab_frame, tm_frame = (
                        self.hud_source.grab_both()
                        if self.config.capture.hud_scan_enabled
                        else (None, None)
                    )
                    if self._cached_live_state is None:
                        # Still publish minimap & HUD previews so user can calibrate ROIs before game starts!
                        self.overlay.update_snapshot(None)
                        preview = self.coordinator._encode_jpeg_b64(frame) if frame is not None else None
                        ab_prev = self.coordinator.hud_scanner._encode_ability_preview(ab_frame)
                        tm_prev = self.coordinator.hud_scanner._encode_teammates_preview(tm_frame)
                        with self._lock:
                            self._status_message = "等待新对局启动（自动监听 127.0.0.1:2999，进入游戏后自动识别英雄与双方阵容）"
                            self._latest_tick_objs = None
                            self._latest_snapshot = {
                                "waiting_for_game": True,
                                "minimap_jpeg_b64": preview,
                                "hud": {
                                    "ability_preview_b64": ab_prev,
                                    "teammates_preview_b64": tm_prev,
                                },
                            }
                    else:
                        fresh_tab_jpg = (
                            self._tab_jpeg_bytes
                            if (self._tab_jpeg_bytes is not None and (now - self._tab_jpeg_mono) <= 45.0)
                            else None
                        )
                        snap, alerts = self.coordinator.process_tick(
                            self._cached_live_state,
                            frame,
                            include_preview=True,
                            ability_frame=ab_frame,
                            teammates_frame=tm_frame,
                            tab_captured_at=self._tab_captured_at,
                            tab_preview_b64=self._tab_preview_b64,
                            tab_jpeg_bytes=fresh_tab_jpg,
                        )
                        ap = self._cached_live_state.active_player()
                        auto_hero = f"{ap.zh_name} Lv.{self._cached_live_state.effective_active_level()}" if ap else "已自动识别"
                        self._publish(
                            self._cached_live_state,
                            frame,
                            snap,
                            alerts,
                            status=f"实时对局已连接（自动识别：{auto_hero} · 双方出装/Tab 阵容实时同步中）",
                        )
            except Exception as exc:
                logger.exception("Runtime tick error: %s", exc)
                with self._lock:
                    self._status_message = f"运行异常: {exc}"

            elapsed = time.perf_counter() - tick_start
            # In demo mode, run at ~2 ticks/sec (each tick = 1s simulated game time -> 2x readable pace)
            target_sleep = 0.55 if self.mode == "demo" else interval
            sleep_for = max(0.05, target_sleep - elapsed)
            time.sleep(sleep_for)

    def _publish(
        self,
        gs: GameState,
        frame: Any,
        snap: CoachSnapshot,
        alerts: List[Any],
        status: str,
    ) -> None:
        for al in alerts:
            self.voice.enqueue(al)
        self.overlay.update_snapshot(snap)
        snap_dict = snap.to_dict()
        with self._lock:
            self._latest_tick_objs = (gs, snap, frame)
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
        cfg_dict = runtime.config.to_dict()
        if "llm" in cfg_dict:
            cfg_dict["llm"]["api_key"] = ""
        return JSONResponse(cfg_dict)

    @app.post("/api/roi")
    async def update_roi(req: ROIUpdateRequest) -> JSONResponse:
        roi = MinimapROI(left=req.left, top=req.top, width=req.width, height=req.height)
        runtime.update_roi(roi)
        return JSONResponse({"ok": True, "roi": roi.to_mss_region()})

    @app.post("/api/roi/auto_calibrate")
    async def api_auto_calibrate_roi() -> JSONResponse:
        res = runtime.auto_calibrate_display(allow_visual_scan=True)
        return JSONResponse(res)

    @app.post("/api/hud_roi")
    async def update_hud_roi(req: HUDROIUpdateRequest) -> JSONResponse:
        ab_roi = MinimapROI(
            left=req.ability_bar_roi.left,
            top=req.ability_bar_roi.top,
            width=req.ability_bar_roi.width,
            height=req.ability_bar_roi.height,
        )
        tm_roi = MinimapROI(
            left=req.teammates_hud_roi.left,
            top=req.teammates_hud_roi.top,
            width=req.teammates_hud_roi.width,
            height=req.teammates_hud_roi.height,
        )
        runtime.update_hud_rois(ab_roi, tm_roi, enabled=req.hud_scan_enabled)
        return JSONResponse(
            {
                "ok": True,
                "ability_bar_roi": ab_roi.to_mss_region(),
                "teammates_hud_roi": tm_roi.to_mss_region(),
                "hud_scan_enabled": runtime.config.capture.hud_scan_enabled,
            }
        )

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
        next_in = (
            max(0, int(runtime._next_scheduled_check_mono - time.monotonic()))
            if runtime._effective_update_policy() != "manual" and runtime._next_scheduled_check_mono > 0
            else None
        )
        return JSONResponse(
            {
                "current": ver_info,
                "policy": runtime._effective_update_policy(),
                "check_interval_min": runtime.config.update.check_interval_min,
                "last_check_ts": runtime._last_update_check_ts,
                "next_check_in_sec": next_in,
                "deferred_auto_update": runtime._deferred_auto_update,
                "in_active_match": runtime.is_in_active_match(),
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
        res = runtime.update_source_config(req)
        return JSONResponse(res)

    @app.post("/api/update/apply")
    async def update_apply() -> JSONResponse:
        res = await asyncio.to_thread(runtime.apply_update_now)
        status_code = 200 if res.get("ok") else 400
        return JSONResponse(res, status_code=status_code)

    @app.get("/api/llm/config")
    async def get_llm_config() -> JSONResponse:
        return JSONResponse(runtime.get_llm_status())

    @app.post("/api/llm/config")
    async def save_llm_config(req: LLMConfigRequest) -> JSONResponse:
        return JSONResponse(runtime.update_llm_config(req))

    @app.post("/api/llm/test")
    async def test_llm() -> JSONResponse:
        res = await asyncio.to_thread(runtime.test_llm_connection)
        return JSONResponse(res)

    @app.post("/api/llm/models")
    async def fetch_llm_models(req: Optional[LLMModelsFetchRequest] = None) -> JSONResponse:
        res = await asyncio.to_thread(runtime.fetch_llm_models, req)
        return JSONResponse(res)

    @app.post("/api/llm/analyze_now")
    async def llm_analyze_now() -> JSONResponse:
        res = await asyncio.to_thread(runtime.analyze_with_llm_now)
        return JSONResponse(res)

    @app.post("/api/overlay/config")
    async def overlay_config(req: OverlayConfigRequest) -> JSONResponse:
        return JSONResponse(runtime.update_overlay_config(req))

    @app.post("/api/flash/mark")
    async def flash_mark(req: FlashMarkRequest) -> JSONResponse:
        return JSONResponse(runtime.mark_enemy_flash(req.role, req.cooldown_sec, req.used_ago_sec))

    @app.post("/api/flash/adjust")
    async def flash_adjust(req: FlashAdjustRequest) -> JSONResponse:
        return JSONResponse(runtime.adjust_enemy_flash(req.role, req.delta_sec))

    @app.post("/api/flash/clear")
    async def flash_clear(req: FlashClearRequest) -> JSONResponse:
        return JSONResponse(runtime.clear_enemy_flash(req.role))

    @app.post("/api/system/refresh")
    async def system_refresh() -> JSONResponse:
        res = await asyncio.to_thread(runtime.force_refresh_now)
        return JSONResponse(res)

    @app.post("/api/system/reset")
    async def system_reset() -> JSONResponse:
        res = await asyncio.to_thread(runtime.reset_match_now)
        return JSONResponse(res)

    @app.post("/api/system/restart")
    async def system_restart() -> JSONResponse:
        return JSONResponse(runtime.request_restart_now())

    @app.get("/api/evolution/status")
    async def evolution_status() -> JSONResponse:
        return JSONResponse(runtime.get_evolution_status(force=True))

    @app.post("/api/evolution/run")
    async def evolution_run(req: Optional[EvolutionRunRequest] = None) -> JSONResponse:
        gens = req.generations if req else 1
        po = req.params_only if req else False
        return JSONResponse(runtime.trigger_evolution_async(generations=gens, params_only=po))

    @app.post("/api/evolution/config")
    async def evolution_config(req: EvolutionConfigRequest) -> JSONResponse:
        return JSONResponse(runtime.update_evolution_config(req))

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
