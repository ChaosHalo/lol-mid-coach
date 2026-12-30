from __future__ import annotations

import base64
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from lol_coach.config import AppConfig
from lol_coach.engine.gank_model import evaluate_gank_risk
from lol_coach.engine.roam_advisor import evaluate_roam_opportunities
from lol_coach.engine.wave_advisor import evaluate_wave_decision
from lol_coach.engine.wave_clock import compute_wave_clock
from lol_coach.models import CoachSnapshot, GameState, VoiceAlert
from lol_coach.vision.minimap_tracker import MinimapTracker


class CoachCoordinator:
    """Runs one end-to-end decision tick: frame + GameState -> CV -> Gank/Wave/Roam -> CoachSnapshot + Alerts."""

    def __init__(self, config: AppConfig, tracker: MinimapTracker) -> None:
        self.config = config
        self.tracker = tracker
        self._alerts_log: Deque[Dict[str, Any]] = deque(maxlen=25)
        self._last_gank_level: str = "LOW"
        self._last_wave_key: str = ""
        self._last_roam_lane: Optional[str] = None
        self._last_obj_notified: Optional[str] = None

    def reset_state(self) -> None:
        self._last_gank_level = "LOW"
        self._last_wave_key = ""
        self._last_roam_lane = None
        self._last_obj_notified = None

    def process_tick(
        self,
        game_state: GameState,
        minimap_frame: Optional[np.ndarray],
        include_preview: bool = True,
    ) -> Tuple[CoachSnapshot, List[VoiceAlert]]:
        minimap_snap = self.tracker.update(minimap_frame, game_state)
        wave_clock = compute_wave_clock(game_state)
        gank = evaluate_gank_risk(game_state, minimap_snap)
        roam_top, roam_bot = evaluate_roam_opportunities(game_state, minimap_snap, wave_clock)

        best_roam = None
        if roam_top.recommended or roam_bot.recommended:
            best_roam = roam_top if roam_top.score >= roam_bot.score else roam_bot

        wave_decision = evaluate_wave_decision(
            game_state=game_state,
            minimap=minimap_snap,
            wave_clock=wave_clock,
            gank=gank,
            best_roam=best_roam,
        )

        alerts = self._generate_alerts(game_state.game_time, gank, wave_decision, best_roam, wave_clock)
        for al in alerts:
            self._alerts_log.appendleft(
                {
                    "game_time": round(al.game_time, 1),
                    "category": al.category,
                    "priority": al.priority,
                    "text": al.text,
                }
            )

        preview_b64: Optional[str] = None
        if include_preview and minimap_frame is not None and minimap_frame.size > 0:
            preview_b64 = self._encode_jpeg_b64(minimap_frame)

        snapshot = CoachSnapshot(
            timestamp=time.time(),
            game_state=game_state,
            minimap=minimap_snap,
            wave_clock=wave_clock,
            gank=gank,
            wave=wave_decision,
            roam_top=roam_top,
            roam_bot=roam_bot,
            best_roam=best_roam,
            alerts_log=list(self._alerts_log),
            minimap_jpeg_b64=preview_b64,
        )
        return snapshot, alerts

    def _generate_alerts(
        self,
        game_time: float,
        gank: Any,
        wave: Any,
        best_roam: Any,
        wave_clock: Any,
    ) -> List[VoiceAlert]:
        alerts: List[VoiceAlert] = []

        # 1) Gank escalation alert (highest priority)
        if gank.level in ("HIGH", "CRITICAL") and (
            self._last_gank_level not in ("HIGH", "CRITICAL")
            or (gank.level == "CRITICAL" and self._last_gank_level != "CRITICAL")
        ):
            alerts.append(
                VoiceAlert(
                    category="gank",
                    priority=95 if gank.level == "CRITICAL" else 80,
                    text=gank.callout,
                    game_time=game_time,
                )
            )
        self._last_gank_level = gank.level

        # 2) Side-lane Roam opportunity opens
        if best_roam is not None and best_roam.recommended and best_roam.callout:
            if self._last_roam_lane != best_roam.lane:
                alerts.append(
                    VoiceAlert(
                        category="roam",
                        priority=75,
                        text=best_roam.callout,
                        game_time=game_time,
                    )
                )
            self._last_roam_lane = best_roam.lane
        else:
            self._last_roam_lane = None

        # 3) Upcoming Objective 30-40s warning
        if (
            wave_clock.upcoming_objective
            and wave_clock.seconds_to_objective is not None
            and 20.0 <= wave_clock.seconds_to_objective <= 40.0
        ):
            obj_key = f"{wave_clock.upcoming_objective}_{int(game_time // 120)}"
            if obj_key != self._last_obj_notified:
                self._last_obj_notified = obj_key
                alerts.append(
                    VoiceAlert(
                        category="objective",
                        priority=70,
                        text=f"{wave_clock.upcoming_objective}还有约{int(wave_clock.seconds_to_objective)}秒刷新，提前抢推中路线权",
                        game_time=game_time,
                    )
                )

        # 4) Per-wave action change alert (only for actionable HIGH/MEDIUM wave calls)
        wave_key = f"{wave.wave_number}:{wave.action}"
        if wave.urgency in ("HIGH", "MEDIUM") and wave_key != self._last_wave_key and wave.callout:
            self._last_wave_key = wave_key
            alerts.append(
                VoiceAlert(
                    category="wave",
                    priority=60 if wave.urgency == "HIGH" else 45,
                    text=wave.callout,
                    game_time=game_time,
                )
            )

        return alerts

    @staticmethod
    def _encode_jpeg_b64(frame: np.ndarray) -> Optional[str]:
        try:
            resized = cv2.resize(frame, (240, 240), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ok:
                return None
            return base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception:
            return None
