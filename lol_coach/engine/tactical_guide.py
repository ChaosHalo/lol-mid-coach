from __future__ import annotations

import math
from typing import List, Optional, Tuple

from lol_coach.data.champions import get_champion_profile
from lol_coach.models import (
    AITacticalAdvice,
    GankAssessment,
    GameState,
    HUDSnapshot,
    MinimapSnapshot,
    MoveGuidance,
    RoamOpportunity,
    TacticalGuide,
    WardSpot,
    WaveClockState,
    WaveDecision,
)


def _side_pt(order_pt: Tuple[float, float], ally_team: str) -> Tuple[float, float]:
    """Mirror Summoner's Rift minimap coordinates cleanly between ORDER (Blue) and CHAOS (Red)."""
    if ally_team == "ORDER":
        return order_pt
    return (round(1.0 - order_pt[0], 3), round(1.0 - order_pt[1], 3))


def _ally_mid_origin(game_state: GameState, minimap: MinimapSnapshot) -> Tuple[float, float]:
    ally_mid = game_state.active_player()
    if ally_mid:
        tr = minimap.champions.get(ally_mid.champ_id)
        if tr and tr.visible and tr.x is not None and tr.y is not None:
            return (tr.x, tr.y)
    return _side_pt((0.48, 0.52), game_state.ally_team)


def evaluate_tactical_guide(
    game_state: GameState,
    minimap: MinimapSnapshot,
    wave_clock: WaveClockState,
    gank: GankAssessment,
    wave: WaveDecision,
    best_roam: Optional[RoamOpportunity],
    hud: Optional[HUDSnapshot] = None,
    ai_advice: Optional[AITacticalAdvice] = None,
    preferred_ward_side: Optional[str] = None,
    origin_override: Optional[Tuple[float, float]] = None,
) -> TacticalGuide:
    """Compute exact on-minimap movement arrows, semi-global R launch spots, and optimal ward placements."""
    ally_team = game_state.ally_team
    ally_mid = game_state.active_player()
    mid_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Pantheon", "MIDDLE")
    origin = origin_override if origin_override is not None else _ally_mid_origin(game_state, minimap)

    r_state = hud.abilities.get("R") if hud is not None else None
    r_ready = bool(
        ally_mid
        and game_state.is_ult_learned()
        and mid_prof.semi_global_ult
        and not (r_state is not None and r_state.status in ("UNLEARNED", "ON_COOLDOWN"))
    )

    # ------------------------------------------------------------------
    # 1) Movement / Rotation Guidance (where to walk or launch R!)
    # ------------------------------------------------------------------
    if gank.level == "CRITICAL":
        safe_back = _side_pt((0.39, 0.61), ally_team)
        if gank.lean_side == "TOP":
            safe_back = (max(0.28, origin[0] - 0.08), max(0.32, origin[1] - 0.06)) if ally_team == "ORDER" else (min(0.72, origin[0] + 0.02), max(0.28, origin[1] - 0.08))
        elif gank.lean_side == "BOT":
            safe_back = (min(0.64, origin[0] + 0.04), min(0.68, origin[1] + 0.08)) if ally_team == "ORDER" else (min(0.72, origin[0] + 0.08), min(0.68, origin[1] + 0.06))
        move = MoveGuidance(
            action_type="LEAN_TOP" if gank.lean_side == "TOP" else ("LEAN_BOT" if gank.lean_side == "BOT" else "HOLD_MID"),
            label=f"高危立刻后撤 · {gank.lean_label}",
            color="red",
            waypoints=[origin, safe_back],
        )
    elif wave.action == "CRASH_RECALL":
        base_pt = _side_pt((0.32, 0.68), ally_team)
        move = MoveGuidance(
            action_type="RECALL",
            label="推完线回塔下回城补装",
            color="gold",
            waypoints=[origin, base_pt],
        )
    elif best_roam is not None and best_roam.recommended:
        if best_roam.lane == "TOP":
            river_mid = (0.37, 0.35)
            target_lane = (0.16, 0.17)
            ult_pt = (0.36, 0.33) if r_ready else None
            verb = f"{mid_prof.ult_verb}上路" if (r_ready and mid_prof.ult_verb) else "游走抓上路"
            move = MoveGuidance(
                action_type="ROAM_TOP",
                label=f"走上河道 → {verb}",
                color="gold" if r_ready else "green",
                waypoints=[origin, river_mid, target_lane],
                ult_launch_point=ult_pt,
            )
        else:
            river_mid = (0.63, 0.66)
            target_lane = (0.83, 0.85)
            ult_pt = (0.64, 0.67) if r_ready else None
            verb = f"{mid_prof.ult_verb}下路" if (r_ready and mid_prof.ult_verb) else "游走抓下路"
            move = MoveGuidance(
                action_type="ROAM_BOT",
                label=f"走下河道 → {verb}",
                color="gold" if r_ready else "green",
                waypoints=[origin, river_mid, target_lane],
                ult_launch_point=ult_pt,
            )
    elif wave_clock.upcoming_objective in ("小龙",) and wave_clock.seconds_to_objective is not None and wave_clock.seconds_to_objective <= 42.0:
        move = MoveGuidance(
            action_type="OBJECTIVE_BOT",
            label="推线靠下河道抢小龙先手",
            color="green",
            waypoints=[origin, (0.60, 0.62), (0.66, 0.70)],
        )
    elif wave_clock.upcoming_objective in ("巢虫", "峡谷先锋") and wave_clock.seconds_to_objective is not None and wave_clock.seconds_to_objective <= 42.0:
        move = MoveGuidance(
            action_type="OBJECTIVE_TOP",
            label=f"推线靠上河道抢{wave_clock.upcoming_objective}先手",
            color="green",
            waypoints=[origin, (0.40, 0.38), (0.34, 0.30)],
        )
    elif gank.lean_side == "TOP":
        move = MoveGuidance(
            action_type="LEAN_TOP",
            label="中路靠上半区站位",
            color="cyan",
            waypoints=[origin, (max(0.32, origin[0] - 0.09), max(0.32, origin[1] - 0.09))],
        )
    elif gank.lean_side == "BOT":
        move = MoveGuidance(
            action_type="LEAN_BOT",
            label="中路靠下半区站位",
            color="cyan",
            waypoints=[origin, (min(0.68, origin[0] + 0.09), min(0.68, origin[1] + 0.09))],
        )
    else:
        move = MoveGuidance(
            action_type="HOLD_MID",
            label="站中线偏有视野侧控线",
            color="cyan",
            waypoints=[origin, _side_pt((0.50, 0.50), ally_team)],
        )

    # ------------------------------------------------------------------
    # 2) Context-Aware Mid-Lane Ward Placement Recommendations (1-2 spots)
    # ------------------------------------------------------------------
    wards: List[WardSpot] = []
    t = game_state.game_time

    # Key canonical Summoner's Rift Mid ward coordinates (ORDER / Blue perspective, auto-mirrored for Red)
    enemy_raptors = _side_pt((0.56, 0.45), ally_team)   # 敌方 F6 入口神眼
    enemy_blue_ent = _side_pt((0.63, 0.34), ally_team)  # 敌方蓝区路口深眼
    top_pixel_bush = (0.43, 0.41)                       # 上河道像素草
    bot_pixel_bush = (0.57, 0.59)                       # 下河道像素草
    top_side_bush = (0.45, 0.45)                        # 中路上河道草
    bot_side_bush = (0.55, 0.55)                        # 中路下河道草
    ally_top_flank = _side_pt((0.40, 0.50), ally_team)  # 己方上半区防绕后真眼
    ally_bot_flank = _side_pt((0.50, 0.60), ally_team)  # 己方下半区防绕后真眼

    # Priority 1: Objective-specific vision
    if wave_clock.upcoming_objective == "小龙" and wave_clock.seconds_to_objective is not None and wave_clock.seconds_to_objective <= 50.0:
        wards.append(
            WardSpot(
                x=bot_pixel_bush[0],
                y=bot_pixel_bush[1],
                name="下河道像素草",
                ward_type="CONTROL",
                priority=1,
                reason="小龙即将刷新，真眼控下河道视野",
            )
        )
        wards.append(
            WardSpot(
                x=0.69,
                y=0.66,
                name="龙坑入口眼",
                ward_type="STEALTH",
                priority=2,
                reason="提前侦测敌方野辅进龙坑动向",
            )
        )
    elif wave_clock.upcoming_objective in ("巢虫", "峡谷先锋") and wave_clock.seconds_to_objective is not None and wave_clock.seconds_to_objective <= 50.0:
        wards.append(
            WardSpot(
                x=top_pixel_bush[0],
                y=top_pixel_bush[1],
                name="上河道像素草",
                ward_type="CONTROL",
                priority=1,
                reason=f"{wave_clock.upcoming_objective}快刷，真眼控上河道",
            )
        )
        wards.append(
            WardSpot(
                x=0.31,
                y=0.34,
                name="巢虫坑口眼",
                ward_type="STEALTH",
                priority=2,
                reason="防敌方偷资源或先手蹲伏",
            )
        )
    # Priority 2: High/Critical gank threat -> ward the threatened flank (using sticky deadband side!)
    elif gank.level in ("HIGH", "CRITICAL"):
        danger_diff = gank.danger_radius_top - gank.danger_radius_bot
        if danger_diff >= 0.12:
            threat_side = "TOP"
        elif danger_diff <= -0.12:
            threat_side = "BOT"
        elif preferred_ward_side in ("TOP", "BOT"):
            threat_side = preferred_ward_side
        else:
            threat_side = "TOP" if gank.danger_radius_top >= gank.danger_radius_bot else "BOT"

        if threat_side == "TOP":
            wards.append(
                WardSpot(
                    x=top_side_bush[0],
                    y=top_side_bush[1],
                    name="上河道草丛",
                    ward_type="STEALTH",
                    priority=1,
                    reason="敌方上半区威胁大，补上河道防抓眼",
                )
            )
            wards.append(
                WardSpot(
                    x=ally_top_flank[0],
                    y=ally_top_flank[1],
                    name="己方上侧翼真眼",
                    ward_type="CONTROL",
                    priority=2,
                    reason="防打野绕F6/后侧强抓",
                )
            )
        else:
            wards.append(
                WardSpot(
                    x=bot_side_bush[0],
                    y=bot_side_bush[1],
                    name="下河道草丛",
                    ward_type="STEALTH",
                    priority=1,
                    reason="敌方下半区/辅助威胁大，补下河道眼",
                )
            )
            wards.append(
                WardSpot(
                    x=ally_bot_flank[0],
                    y=ally_bot_flank[1],
                    name="己方下侧翼真眼",
                    ward_type="CONTROL",
                    priority=2,
                    reason="防敌方下路野辅联动游中",
                )
            )
    # Priority 3: Early game (1:15 - 3:45) -> Classic Mid Raptor Ward!
    elif t < 225.0:
        wards.append(
            WardSpot(
                x=enemy_raptors[0],
                y=enemy_raptors[1],
                name="敌方F6入口眼",
                ward_type="STEALTH",
                priority=1,
                reason="中单前期神眼：直接看穿敌方打野半区动向",
            )
        )
        danger_diff = gank.danger_radius_top - gank.danger_radius_bot
        if danger_diff >= 0.14:
            early_side = "TOP"
        elif danger_diff <= -0.14:
            early_side = "BOT"
        elif preferred_ward_side in ("TOP", "BOT"):
            early_side = preferred_ward_side
        else:
            early_side = "TOP"
        pix = top_pixel_bush if early_side == "TOP" else bot_pixel_bush
        pix_name = "上河道像素草" if early_side == "TOP" else "下河道像素草"
        wards.append(
            WardSpot(
                x=pix[0],
                y=pix[1],
                name=pix_name,
                ward_type="STEALTH",
                priority=2,
                reason="覆盖河蟹与打野过河路线",
            )
        )
    # Priority 4: Mid wave pushed safely -> Deep Jungle Ward + Control Ward on lean side
    elif minimap.waves.mid >= 0.58 and gank.level == "LOW":
        wards.append(
            WardSpot(
                x=enemy_raptors[0],
                y=enemy_raptors[1],
                name="敌方F6深眼",
                ward_type="STEALTH",
                priority=1,
                reason="趁推完线安全做深眼，提前15秒掌握打野位置",
            )
        )
        wards.append(
            WardSpot(
                x=enemy_blue_ent[0],
                y=enemy_blue_ent[1],
                name="敌方野区路口深眼",
                ward_type="STEALTH",
                priority=2,
                reason="监控敌方打野刷野与支援路径",
            )
        )
    else:
        # Balanced default: keep river pixel bush steady using sticky side instead of flipping on CENTER!
        if gank.lean_side == "TOP":
            bal_side = "TOP"
        elif gank.lean_side == "BOT":
            bal_side = "BOT"
        elif preferred_ward_side in ("TOP", "BOT"):
            bal_side = preferred_ward_side
        else:
            bal_side = "TOP"
        if bal_side == "TOP":
            wards.append(WardSpot(top_pixel_bush[0], top_pixel_bush[1], "上河道像素草", "CONTROL", 1, "放真眼保上半区站位"))
        else:
            wards.append(WardSpot(bot_pixel_bush[0], bot_pixel_bush[1], "下河道像素草", "CONTROL", 1, "放真眼保下半区站位"))
        wards.append(WardSpot(enemy_raptors[0], enemy_raptors[1], "敌方F6入口眼", "STEALTH", 2, "监控敌方打野进出中路"))

    # ------------------------------------------------------------------
    # 3) Ultra-Compact On-Screen Top Banner Strings
    # ------------------------------------------------------------------
    primary_ward = wards[0] if wards else None
    has_cward_bag = bool(ally_mid and ally_mid.has_control_ward)
    if primary_ward:
        wtype_txt = "包里有真眼!" if (primary_ward.ward_type == "CONTROL" and has_cward_bag) else ("真眼" if primary_ward.ward_type == "CONTROL" else "饰品眼")
        ward_tag = f"插眼:{primary_ward.name}({wtype_txt})"
    else:
        ward_tag = ""
    mode_tag = "实时" if game_state.source == "live" else ("录像" if game_state.source == "video" else "演示")
    sec_i = max(0, int(game_state.game_time))
    clock_str = f"{sec_i // 60:02d}:{sec_i % 60:02d}"
    lv_num = game_state.effective_active_level()
    champ_tag = f"{mid_prof.zh_name}Lv.{lv_num}"
    banner_line1 = f"[{mode_tag} {clock_str} {champ_tag}] 防抓{int(gank.probability)}%({gank.level}) | {wave.label} | {move.label}"
    if ai_advice and ai_advice.priority_call and not ai_advice.error:
        banner_line2 = f"AI: {ai_advice.priority_call}  |  {ward_tag}"
    else:
        banner_line2 = f"{ward_tag} — {primary_ward.reason}" if primary_ward else gank.callout

    return TacticalGuide(
        move=move,
        wards=wards[:2],
        banner_line1=banner_line1,
        banner_line2=banner_line2,
    )


def _ward_signature(wards: List[WardSpot]) -> Tuple[Tuple[str, str], ...]:
    return tuple((w.name, w.ward_type) for w in wards)


def _infer_ward_side(wards: List[WardSpot], fallback: str) -> str:
    for w in wards:
        if "上" in w.name:
            return "TOP"
        if "下" in w.name or "龙" in w.name:
            return "BOT"
    return fallback


class TacticalGuideStabilizer:
    """Temporal smoothing + hysteresis filter eliminating arrow jitter and river-ward top/bot ping-pong.

    - Smooths active Mid origin with EMA + 2.5s occlusion grace + 1-frame teleport rejection + deadzone lock.
    - Enforces minimum hold times & consecutive-tick debounce on both movement arrows and ward spots.
    - Allows urgent CRITICAL retreat / Objective alerts to preempt after a brief 2-tick debounce.
    """

    def __init__(
        self,
        move_hold_sec: float = 4.0,
        ward_hold_sec: float = 8.0,
        origin_alpha: float = 0.22,
        origin_deadzone: float = 0.022,
    ) -> None:
        self.move_hold_sec = move_hold_sec
        self.ward_hold_sec = ward_hold_sec
        self.origin_alpha = origin_alpha
        self.origin_deadzone = origin_deadzone
        self.reset()

    def reset(self) -> None:
        self._origin: Optional[Tuple[float, float]] = None
        self._origin_last_seen_t: float = -999.0
        self._pending_jump_pt: Optional[Tuple[float, float]] = None
        self._pending_jump_hits: int = 0

        self._cur_move: Optional[MoveGuidance] = None
        self._cur_move_since_t: float = -999.0
        self._cand_move_key: Optional[str] = None
        self._cand_move_hits: int = 0

        self._cur_wards: Optional[List[WardSpot]] = None
        self._cur_wards_since_t: float = -999.0
        self._cand_wards_sig: Optional[Tuple[Tuple[str, str], ...]] = None
        self._cand_wards_hits: int = 0
        self._sticky_ward_side: str = "TOP"

    def _stabilize_origin(self, game_state: GameState, minimap: MinimapSnapshot) -> Tuple[float, float]:
        t = float(game_state.game_time)
        default_pt = _side_pt((0.48, 0.52), game_state.ally_team)
        ally_mid = game_state.active_player()
        raw_pt: Optional[Tuple[float, float]] = None
        if ally_mid:
            tr = minimap.champions.get(ally_mid.champ_id)
            if tr and tr.visible and tr.x is not None and tr.y is not None:
                raw_pt = (float(tr.x), float(tr.y))

        if raw_pt is None:
            # Keep last smooth origin for up to 3.0s if CV briefly loses sight of our icon
            if self._origin is not None and (t - self._origin_last_seen_t) <= 3.0:
                return self._origin
            if self._origin is None:
                self._origin = default_pt
            return self._origin

        self._origin_last_seen_t = t
        if self._origin is None:
            self._origin = (round(raw_pt[0], 3), round(raw_pt[1], 3))
            return self._origin

        dist = math.hypot(raw_pt[0] - self._origin[0], raw_pt[1] - self._origin[1])

        # Reject 1-frame CV false-match teleports (> 28% of map in one tick) unless confirmed 2 ticks in a row
        if dist > 0.28:
            if self._pending_jump_pt is not None and math.hypot(raw_pt[0] - self._pending_jump_pt[0], raw_pt[1] - self._pending_jump_pt[1]) < 0.10:
                self._pending_jump_hits += 1
            else:
                self._pending_jump_pt = raw_pt
                self._pending_jump_hits = 1
            if self._pending_jump_hits < 2:
                return self._origin
            self._pending_jump_pt = None
            self._pending_jump_hits = 0
            self._origin = (round(raw_pt[0], 3), round(raw_pt[1], 3))
            return self._origin

        self._pending_jump_pt = None
        self._pending_jump_hits = 0

        # Deadzone: ignore tiny micro-jitter (< ~6px on 280px minimap) so the arrow stays rock-steady!
        if dist < self.origin_deadzone:
            return self._origin

        a = self.origin_alpha
        nx = self._origin[0] + a * (raw_pt[0] - self._origin[0])
        ny = self._origin[1] + a * (raw_pt[1] - self._origin[1])
        self._origin = (round(nx, 3), round(ny, 3))
        return self._origin

    def update(
        self,
        game_state: GameState,
        minimap: MinimapSnapshot,
        wave_clock: WaveClockState,
        gank: GankAssessment,
        wave: WaveDecision,
        best_roam: Optional[RoamOpportunity],
        hud: Optional[HUDSnapshot] = None,
        ai_advice: Optional[AITacticalAdvice] = None,
    ) -> TacticalGuide:
        t = float(game_state.game_time)
        # If match clock wrapped backwards, reset temporal state
        if self._cur_move_since_t > t + 5.0 or self._cur_wards_since_t > t + 5.0:
            self.reset()

        origin = self._stabilize_origin(game_state, minimap)
        raw = evaluate_tactical_guide(
            game_state=game_state,
            minimap=minimap,
            wave_clock=wave_clock,
            gank=gank,
            wave=wave,
            best_roam=best_roam,
            hud=hud,
            ai_advice=ai_advice,
            preferred_ward_side=self._sticky_ward_side,
            origin_override=origin,
        )

        # ------------------------------------------------------------------
        # 1) Stabilize MoveGuidance (prevent arrow whipping between actions)
        # ------------------------------------------------------------------
        raw_move_key = f"{raw.move.action_type}:{raw.move.color}"
        urgent_move = gank.level == "CRITICAL" or raw.move.action_type in ("ROAM_TOP", "ROAM_BOT")
        if self._cur_move is None:
            self._cur_move = raw.move
            self._cur_move_since_t = t
        else:
            cur_key = f"{self._cur_move.action_type}:{self._cur_move.color}"
            if raw_move_key == cur_key:
                self._cand_move_key = None
                self._cand_move_hits = 0
                # Smoothly keep the current action while updating start/end gently from smoothed origin
                self._cur_move = raw.move
            else:
                if raw_move_key == self._cand_move_key:
                    self._cand_move_hits += 1
                else:
                    self._cand_move_key = raw_move_key
                    self._cand_move_hits = 1

                held_for = t - self._cur_move_since_t
                needed_hits = 2 if urgent_move else 3
                needed_hold = 0.8 if urgent_move else self.move_hold_sec
                if self._cand_move_hits >= needed_hits and held_for >= needed_hold:
                    self._cur_move = raw.move
                    self._cur_move_since_t = t
                    self._cand_move_key = None
                    self._cand_move_hits = 0
                else:
                    # Keep current move action & destination rock-steady; only gently keep origin aligned
                    if len(self._cur_move.waypoints) >= 2:
                        self._cur_move = MoveGuidance(
                            action_type=self._cur_move.action_type,
                            label=self._cur_move.label,
                            color=self._cur_move.color,
                            waypoints=[origin, *self._cur_move.waypoints[1:]],
                            ult_launch_point=self._cur_move.ult_launch_point,
                        )

        # ------------------------------------------------------------------
        # 2) Stabilize WardSpots (stop river wards flipping Top <-> Bot!)
        # ------------------------------------------------------------------
        raw_wsig = _ward_signature(raw.wards)
        urgent_ward = (
            gank.level == "CRITICAL"
            or (
                wave_clock.upcoming_objective in ("小龙", "巢虫", "峡谷先锋")
                and wave_clock.seconds_to_objective is not None
                and wave_clock.seconds_to_objective <= 45.0
            )
        )
        if self._cur_wards is None:
            self._cur_wards = list(raw.wards)
            self._cur_wards_since_t = t
            self._sticky_ward_side = _infer_ward_side(raw.wards, self._sticky_ward_side)
        else:
            cur_wsig = _ward_signature(self._cur_wards)
            if raw_wsig == cur_wsig:
                self._cand_wards_sig = None
                self._cand_wards_hits = 0
            else:
                if raw_wsig == self._cand_wards_sig:
                    self._cand_wards_hits += 1
                else:
                    self._cand_wards_sig = raw_wsig
                    self._cand_wards_hits = 1

                held_w = t - self._cur_wards_since_t
                needed_w_hits = 2 if urgent_ward else 4
                needed_w_hold = 1.5 if urgent_ward else self.ward_hold_sec
                if self._cand_wards_hits >= needed_w_hits and held_w >= needed_w_hold:
                    self._cur_wards = list(raw.wards)
                    self._cur_wards_since_t = t
                    self._sticky_ward_side = _infer_ward_side(raw.wards, self._sticky_ward_side)
                    self._cand_wards_sig = None
                    self._cand_wards_hits = 0

        # Rebuild banner lines cleanly from the stabilized move + wards
        ally_mid = game_state.active_player()
        mid_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Pantheon", "MIDDLE")
        stable_move = self._cur_move or raw.move
        stable_wards = self._cur_wards if self._cur_wards is not None else raw.wards
        primary_ward = stable_wards[0] if stable_wards else None
        has_cward_bag = bool(ally_mid and ally_mid.has_control_ward)
        if primary_ward:
            wtype_txt = (
                "包里有真眼!"
                if (primary_ward.ward_type == "CONTROL" and has_cward_bag)
                else ("真眼" if primary_ward.ward_type == "CONTROL" else "饰品眼")
            )
            ward_tag = f"插眼:{primary_ward.name}({wtype_txt})"
        else:
            ward_tag = ""

        mode_tag = "实时" if game_state.source == "live" else ("录像" if game_state.source == "video" else "演示")
        sec_i = max(0, int(game_state.game_time))
        clock_str = f"{sec_i // 60:02d}:{sec_i % 60:02d}"
        lv_num = game_state.effective_active_level()
        banner_line1 = f"[{mode_tag} {clock_str} {mid_prof.zh_name}Lv.{lv_num}] 防抓{int(gank.probability)}%({gank.level}) | {wave.label} | {stable_move.label}"
        if ai_advice and ai_advice.priority_call and not ai_advice.error:
            banner_line2 = f"AI: {ai_advice.priority_call}  |  {ward_tag}"
        else:
            banner_line2 = f"{ward_tag} — {primary_ward.reason}" if primary_ward else gank.callout

        return TacticalGuide(
            move=stable_move,
            wards=stable_wards[:2],
            banner_line1=banner_line1,
            banner_line2=banner_line2,
        )
