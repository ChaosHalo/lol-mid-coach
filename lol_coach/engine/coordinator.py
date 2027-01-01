from __future__ import annotations

import base64
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from lol_coach.config import AppConfig
from lol_coach.data.matchups import get_matchup_guide
from lol_coach.engine.accuracy_auditor import LiveAccuracyAuditor
from lol_coach.engine.battlefield_adapter import BattlefieldAdapter
from lol_coach.engine.evolution import MatchExperienceRecorder, get_adaptive_params
from lol_coach.engine.flash_tracker import ROLE_ORDER, ROLE_ZH, EnemyFlashTracker
from lol_coach.engine.gank_model import build_gank_callout, evaluate_gank_risk
from lol_coach.engine.pro_ml_model import get_pro_ml_models
from lol_coach.engine.roam_advisor import evaluate_roam_opportunities
from lol_coach.engine.tactical_guide import TacticalGuideStabilizer
from lol_coach.engine.wave_advisor import evaluate_wave_decision
from lol_coach.engine.wave_clock import compute_wave_clock
from lol_coach.llm.brain import DualBrainCoach
from lol_coach.models import (
    CoachSnapshot,
    GameState,
    HUDSnapshot,
    PlayerInfo,
    ScoreboardRow,
    TabScoreboardSnapshot,
    VoiceAlert,
)
from lol_coach.vision.hud_scanner import HUDScanner
from lol_coach.vision.minimap_tracker import MinimapTracker


def _build_scoreboard_snapshot(
    game_state: GameState,
    tab_captured_at: Optional[float] = None,
    tab_preview_b64: Optional[str] = None,
) -> TabScoreboardSnapshot:
    role_idx = {r: i for i, r in enumerate(ROLE_ORDER)}

    def _to_row(p: PlayerInfo) -> ScoreboardRow:
        return ScoreboardRow(
            champ_id=p.champ_id,
            zh_name=p.zh_name,
            team=p.team,
            role=p.role,
            role_zh=ROLE_ZH.get(p.role, p.role),
            level=p.level,
            kills=p.kills,
            deaths=p.deaths,
            assists=p.assists,
            cs=p.cs,
            is_dead=p.is_dead,
            is_active_player=p.is_active_player,
            keystone=p.keystone,
            items=list(p.items[:6]),
            completed_items=p.completed_items,
            has_defensive_active=p.has_defensive_active,
            has_lucidity_boots=p.has_lucidity_boots,
            power_score=p.power_score,
        )

    allies = sorted((_to_row(p) for p in game_state.allies()), key=lambda r: role_idx.get(r.role, 9))
    enemies = sorted((_to_row(p) for p in game_state.enemies()), key=lambda r: role_idx.get(r.role, 9))

    ally_map = {r.role: r for r in allies}
    enemy_map = {r.role: r for r in enemies}
    lane_diffs: Dict[str, float] = {}
    for lane, roles in (
        ("TOP", ("TOP",)),
        ("JUNGLE", ("JUNGLE",)),
        ("MIDDLE", ("MIDDLE",)),
        ("BOTTOM", ("BOTTOM", "UTILITY")),
    ):
        a_sum = sum(ally_map[r].power_score for r in roles if r in ally_map)
        e_sum = sum(enemy_map[r].power_score for r in roles if r in enemy_map)
        lane_diffs[lane] = round(a_sum - e_sum, 2)

    team_diff = round(sum(r.power_score for r in allies) - sum(r.power_score for r in enemies), 2)
    return TabScoreboardSnapshot(
        game_time=round(game_state.game_time, 1),
        allies=allies,
        enemies=enemies,
        lane_diffs=lane_diffs,
        team_power_diff=team_diff,
        tab_captured_at=tab_captured_at,
        tab_preview_b64=tab_preview_b64,
    )


class CoachCoordinator:
    """Runs one end-to-end decision tick: frame + GameState -> CV -> HUD -> Flash -> Gank/Wave/Roam -> CoachSnapshot + Alerts."""

    def __init__(
        self,
        config: AppConfig,
        tracker: MinimapTracker,
        dual_brain: Optional[DualBrainCoach] = None,
        hud_scanner: Optional[HUDScanner] = None,
        flash_tracker: Optional[EnemyFlashTracker] = None,
    ) -> None:
        self.config = config
        self.tracker = tracker
        self.dual_brain = dual_brain
        self.hud_scanner = hud_scanner or HUDScanner()
        self.flash_tracker = flash_tracker or EnemyFlashTracker()
        self.guide_stabilizer = TacticalGuideStabilizer()
        self.accuracy_auditor = LiveAccuracyAuditor()
        self.battlefield_adapter = BattlefieldAdapter()
        self.experience_recorder = MatchExperienceRecorder()
        self._last_audit_snap = None
        self._alerts_log: Deque[Dict[str, Any]] = deque(maxlen=25)
        self._last_gank_level: str = "LOW"
        self._last_wave_key: str = ""
        self._last_roam_lane: Optional[str] = None
        self._last_obj_notified: Optional[str] = None

    def reset_state(self) -> None:
        self._alerts_log.clear()
        self._last_gank_level = "LOW"
        self._last_wave_key = ""
        self._last_roam_lane = None
        self._last_obj_notified = None
        self.hud_scanner.reset()
        self.flash_tracker.reset()
        self.guide_stabilizer.reset()
        self.accuracy_auditor.reset()
        self.battlefield_adapter.reset()
        self.experience_recorder.reset_match()
        self._last_audit_snap = None
        if self.dual_brain is not None:
            self.dual_brain.reset_match()

    def process_tick(
        self,
        game_state: GameState,
        minimap_frame: Optional[np.ndarray],
        include_preview: bool = True,
        ability_frame: Optional[np.ndarray] = None,
        teammates_frame: Optional[np.ndarray] = None,
        tab_captured_at: Optional[float] = None,
        tab_preview_b64: Optional[str] = None,
        tab_jpeg_bytes: Optional[bytes] = None,
    ) -> Tuple[CoachSnapshot, List[VoiceAlert]]:
        minimap_snap = self.tracker.update(minimap_frame, game_state)
        hud_snap: Optional[HUDSnapshot] = None
        if self.config.capture.hud_scan_enabled:
            hud_snap = self.hud_scanner.update(
                ability_frame=ability_frame,
                teammates_frame=teammates_frame,
                game_state=game_state,
                minimap=minimap_snap,
                include_preview=include_preview,
            )

        enemy_flashes, flash_alerts = self.flash_tracker.update(game_state)
        wave_clock = compute_wave_clock(game_state)
        scoreboard_snap = _build_scoreboard_snapshot(
            game_state,
            tab_captured_at=tab_captured_at,
            tab_preview_b64=tab_preview_b64 if include_preview else None,
        )

        pro_ml = get_pro_ml_models()
        win_prob = pro_ml.predict_win_probability(game_state) if pro_ml.loaded else None
        hp_drop_5s = self.battlefield_adapter.record_vitals_and_get_hp_drop_5s(game_state)
        battlefield = self.battlefield_adapter.evaluate(
            game_state=game_state,
            wave_clock=wave_clock,
            win_probability=win_prob,
            scoreboard=scoreboard_snap,
            audit=self._last_audit_snap,
        )

        gank = evaluate_gank_risk(
            game_state,
            minimap_snap,
            hud=hud_snap,
            wave_clock=wave_clock,
            hp_drop_5s=hp_drop_5s,
        )
        roam_top, roam_bot = evaluate_roam_opportunities(
            game_state,
            minimap_snap,
            wave_clock,
            hud=hud_snap,
            enemy_flashes=enemy_flashes,
            roam_threshold=battlefield.roam_threshold,
        )

        # Combine Slow-Brain opening biases + Real-Time Battlefield Adaptive offsets
        opening_plan = None
        ai_advice = None
        g_bias, top_bias, bot_bias = (
            self.dual_brain.get_fast_brain_biases() if self.dual_brain is not None else (0.0, 0.0, 0.0)
        )
        enemy_team = "CHAOS" if game_state.ally_team == "ORDER" else "ORDER"
        enemy_jg = game_state.get_by_role(enemy_team, "JUNGLE")
        ejg_alive = bool(enemy_jg is not None and not enemy_jg.is_dead)

        # Only apply live gank sensitivity offset after minions spawn, when enemy JG is alive,
        # Mid is NOT in fountain/dead, AND enemy JG isn't already confirmed spotted far across the map!
        ally_mid_now = game_state.active_player()
        mid_tr_now = minimap_snap.champions.get(ally_mid_now.champ_id) if ally_mid_now else None
        fx_now, fy_now = (0.06, 0.94) if game_state.ally_team == "ORDER" else (0.94, 0.06)
        in_fountain_now = bool(
            (ally_mid_now and ally_mid_now.is_dead)
            or (
                mid_tr_now
                and mid_tr_now.visible
                and mid_tr_now.x is not None
                and mid_tr_now.y is not None
                and ((mid_tr_now.x - fx_now) ** 2 + (mid_tr_now.y - fy_now) ** 2) ** 0.5 <= 0.14
            )
        )
        ejg_tr_now = minimap_snap.champions.get(enemy_jg.champ_id) if enemy_jg else None
        ejg_spotted_far_now = bool(
            ejg_tr_now is not None
            and (
                (
                    ejg_tr_now.visible
                    and ejg_tr_now.x is not None
                    and ejg_tr_now.y is not None
                    and ((ejg_tr_now.x - 0.5) ** 2 + (ejg_tr_now.y - 0.5) ** 2) ** 0.5 >= 0.36
                )
                or (
                    not ejg_tr_now.visible
                    and ejg_tr_now.last_seen_x is not None
                    and ejg_tr_now.last_seen_y is not None
                    and ejg_tr_now.missing_seconds(game_state.game_time) <= 5.0
                    and ((ejg_tr_now.last_seen_x - 0.5) ** 2 + (ejg_tr_now.last_seen_y - 0.5) ** 2) ** 0.5 >= 0.38
                )
            )
        )
        suppress_gank_bias = (
            in_fountain_now
            or game_state.is_mid_late_game()
            or (ejg_spotted_far_now and gank.primary_threat is None)
        )
        bf_gank_bias = (
            battlefield.gank_sensitivity_offset
            if (game_state.game_time >= 115.0 and ejg_alive and not suppress_gank_bias)
            else 0.0
        )
        total_g_bias = (0.0 if suppress_gank_bias else g_bias) + bf_gank_bias
        if total_g_bias != 0.0:
            ap_evo = get_adaptive_params()
            gank.probability = round(max(2.0, min(98.0, gank.probability + total_g_bias)), 1)
            if gank.probability >= ap_evo.gank_critical_threshold:
                gank.level = "CRITICAL"
            elif gank.probability >= ap_evo.gank_high_threshold:
                gank.level = "HIGH"
            elif gank.probability >= 32.0:
                gank.level = "MEDIUM"
            else:
                gank.level = "LOW"
            threat_vis_now = bool(ejg_tr_now and ejg_tr_now.visible and gank.primary_threat and enemy_jg and enemy_jg.zh_name in gank.primary_threat)
            gank.callout = build_gank_callout(
                level=gank.level,
                lean_label=gank.lean_label,
                primary_threat=gank.primary_threat,
                enemy_jg_name=enemy_jg.zh_name if enemy_jg else None,
                threat_visible=threat_vis_now,
            )

        total_top_bias = top_bias + battlefield.roam_top_offset
        if total_top_bias != 0.0:
            roam_top.score = round(max(0.0, min(100.0, roam_top.score + total_top_bias)), 1)
            roam_top.recommended = roam_top.score >= battlefield.roam_threshold and (
                roam_top.enemy_overextended or roam_top.ally_jg_nearby
            )

        total_bot_bias = bot_bias + battlefield.roam_bot_offset
        if total_bot_bias != 0.0:
            roam_bot.score = round(max(0.0, min(100.0, roam_bot.score + total_bot_bias)), 1)
            roam_bot.recommended = roam_bot.score >= battlefield.roam_threshold and (
                roam_bot.enemy_overextended or roam_bot.ally_jg_nearby
            )

        best_roam = None
        if roam_top.recommended or roam_bot.recommended:
            best_roam = roam_top if roam_top.score >= roam_bot.score else roam_bot

        wave_decision = evaluate_wave_decision(
            game_state=game_state,
            minimap=minimap_snap,
            wave_clock=wave_clock,
            gank=gank,
            best_roam=best_roam,
            hud=hud_snap,
            battlefield=battlefield,
        )

        if self.dual_brain is not None:
            self.dual_brain.maybe_schedule(
                game_state=game_state,
                minimap=minimap_snap,
                wave_clock=wave_clock,
                gank=gank,
                wave=wave_decision,
                roam_top=roam_top,
                roam_bot=roam_bot,
                fallback_frame=minimap_frame,
                hud=hud_snap,
                enemy_flashes=enemy_flashes,
                tab_jpeg_bytes=tab_jpeg_bytes,
                battlefield=battlefield,
            )
            opening_plan, ai_advice, _ = self.dual_brain.get_state()

        guide = self.guide_stabilizer.update(
            game_state=game_state,
            minimap=minimap_snap,
            wave_clock=wave_clock,
            gank=gank,
            wave=wave_decision,
            best_roam=best_roam,
            hud=hud_snap,
            ai_advice=ai_advice,
            minimap_frame=minimap_frame,
            battlefield=battlefield,
        )

        alerts = flash_alerts + self._generate_alerts(game_state.game_time, gank, wave_decision, best_roam, wave_clock)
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

        ml_meta = None
        if pro_ml.loaded:
            ml_meta = {
                "games": pro_ml.meta.get("trained_games", 0),
                "patches": pro_ml.meta.get("patches", []),
                "win_auc": pro_ml.win_prob_model.val_auc if pro_ml.win_prob_model else 0.0,
                "gank_auc": pro_ml.gank_model.val_auc if pro_ml.gank_model else 0.0,
                "roam_auc": pro_ml.roam_model.val_auc if pro_ml.roam_model else 0.0,
            }

        ally_mid = game_state.active_player()
        enemy_mid = game_state.get_by_role(enemy_team, "MIDDLE")
        mg = get_matchup_guide(ally_mid.champ_id, enemy_mid.champ_id) if (ally_mid and enemy_mid) else None

        audit_snap = self.accuracy_auditor.update(
            game_state=game_state,
            minimap=minimap_snap,
            gank=gank,
            best_roam=best_roam,
            hud=hud_snap,
            ai_advice=ai_advice,
        )
        self._last_audit_snap = audit_snap

        # Silently record delayed-ground-truth SoloQ experiences & failure cases for self-evolution
        self.experience_recorder.observe_tick(
            game_state=game_state,
            minimap=minimap_snap,
            gank=gank,
            wave=wave_decision,
            roam_top=roam_top,
            roam_bot=roam_bot,
            guide=guide,
            hud=hud_snap,
            gank_features=pro_ml.last_gank_vec,
            gank_ml_score=pro_ml.last_gank_score,
            roam_top_features=pro_ml.last_roam_vecs.get("TOP"),
            roam_top_ml=pro_ml.last_roam_scores.get("TOP"),
            roam_bot_features=pro_ml.last_roam_vecs.get("BOT"),
            roam_bot_ml=pro_ml.last_roam_scores.get("BOT"),
            win_features=pro_ml.last_win_vec,
        )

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
            hud=hud_snap,
            guide=guide,
            enemy_flashes=enemy_flashes,
            scoreboard=scoreboard_snap,
            opening_plan=opening_plan,
            ai_advice=ai_advice,
            win_probability=win_prob,
            ml_model_meta=ml_meta,
            yolo_active=bool(getattr(self.tracker, "yolo_active", False)),
            matchup_guide=mg.to_dict() if mg is not None else None,
            accuracy_audit=audit_snap,
            battlefield=battlefield,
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
