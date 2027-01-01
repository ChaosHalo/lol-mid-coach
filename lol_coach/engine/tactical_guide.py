from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from lol_coach.data.champions import get_champion_profile
from lol_coach.models import (
    AITacticalAdvice,
    BattlefieldState,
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


def _is_in_fountain(origin: Tuple[float, float], ally_team: str) -> bool:
    fx, fy = (0.06, 0.94) if ally_team == "ORDER" else (0.94, 0.06)
    return math.hypot(origin[0] - fx, origin[1] - fy) <= 0.14


def _spot_already_has_ally_ward(
    minimap_frame: Optional[np.ndarray],
    x_norm: float,
    y_norm: float,
) -> bool:
    """Detect if an ally stealth ward (bright green/cyan icon) or control ward (bright pink/magenta icon)
    is already visibly placed right at (x_norm, y_norm) on the live minimap frame."""
    if minimap_frame is None or minimap_frame.size == 0 or minimap_frame.ndim != 3:
        return False
    h, w = minimap_frame.shape[:2]
    if h < 100 or w < 100:
        return False
    cx, cy = int(round(x_norm * w)), int(round(y_norm * h))
    rad = max(7, int(round(min(h, w) * 0.032)))
    x1, y1 = max(0, cx - rad), max(0, cy - rad)
    x2, y2 = min(w, cx + rad), min(h, cy + rad)
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return False
    patch = minimap_frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Ally stealth ward icon: vivid green-cyan dot (H 42..92, S>=135, V>=150)
    green_px = int(np.count_nonzero((hsv[:, :, 0] >= 42) & (hsv[:, :, 0] <= 92) & (hsv[:, :, 1] >= 135) & (hsv[:, :, 2] >= 150)))
    # Ally control ward icon: vivid pink/magenta dot (H 138..172, S>=120, V>=150)
    pink_px = int(np.count_nonzero((hsv[:, :, 0] >= 138) & (hsv[:, :, 0] <= 172) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 150)))
    return green_px >= 9 or pink_px >= 9


def _is_fresh_non_stale_ai(
    ai_advice: Optional[AITacticalAdvice],
    game_state: GameState,
) -> bool:
    """Reject stale (>50s old) or self-contradictory AI callouts (e.g. telling you to buy an item you already own)."""
    if ai_advice is None or ai_advice.error or not ai_advice.priority_call:
        return False
    age = float(game_state.game_time) - float(ai_advice.game_time)
    if age > 50.0 or age < -10.0:
        return False
    call = ai_advice.priority_call
    ally_mid = game_state.active_player()
    # Reject stale "update/buy <Item>" advice when the player ALREADY owns that item!
    if ally_mid and ally_mid.items and any(k in call for k in ("买", "更新", "补出", "做")):
        for owned in ally_mid.items:
            if len(owned) >= 3 and owned in call:
                return False
    # Reject unlearned-ult hallucination
    if not game_state.is_ult_learned():
        if any(w in call for w in ("开大", "跳大", "大荒星陨", "英雄登场")) and not any(
            nw in call for nw in ("未学", "没大", "别开大", "无大")
        ):
            return False
    return True


def _build_unified_banners(
    game_state: GameState,
    mid_prof_zh: str,
    gank: GankAssessment,
    wave: WaveDecision,
    move: MoveGuidance,
    wards: List[WardSpot],
    best_roam: Optional[RoamOpportunity],
    ai_advice: Optional[AITacticalAdvice],
    battlefield: Optional[BattlefieldState] = None,
) -> Tuple[str, str]:
    """Produce a single, crystal-clear, zero-contradiction 2-line HUD banner.

    Line 1 = ONE unmistakable primary command (never simultaneously yelling 'freeze' and 'roam'!).
    Line 2 = ONE actionable detail: either an un-warded spot that actually needs vision now,
             OR fresh AI tactical callout / key evidence (no repetitive ward nagging!).
    """
    mode_tag = "实时" if game_state.source == "live" else ("录像" if game_state.source == "video" else "演示")
    sec_i = max(0, int(game_state.game_time))
    clock_str = f"{sec_i // 60:02d}:{sec_i % 60:02d}"
    lv_num = game_state.effective_active_level()
    header = f"[{mode_tag} {clock_str} {mid_prof_zh}Lv.{lv_num}]"

    # Unified single primary directive (Line 1)
    if move.action_type == "LEAVE_BASE":
        line1 = f"{header} ▶ {move.label}"
    elif gank.level == "CRITICAL":
        who = (gank.primary_threat or "敌方野辅").replace("敌方打野 ", "").replace("敌方辅助 ", "")
        line1 = f"{header} ⚠ 高危{int(gank.probability)}%防{who} → 立刻后撤 · {gank.lean_label}"
    elif move.action_type in ("ROAM_TOP", "ROAM_BOT") and best_roam is not None:
        line1 = f"{header} ▶ 抓{best_roam.lane_zh}({int(best_roam.score)}分) → {move.label}"
    elif move.action_type in ("OBJECTIVE_TOP", "OBJECTIVE_BOT"):
        line1 = f"{header} ▶ {move.label}（{wave.label}）"
    elif move.action_type == "RECALL":
        gold = int(game_state.active_vitals.current_gold)
        line1 = f"{header} ▶ {move.label}（{gold}g）"
    elif gank.level == "HIGH":
        who = (gank.primary_threat or "敌方野辅").replace("敌方打野 ", "").replace("敌方辅助 ", "")
        line1 = f"{header} ⚠ 防抓{int(gank.probability)}%({who}) → 控线 · {gank.lean_label}"
    else:
        bf_tag = f" · {battlefield.regime_zh}" if (battlefield and battlefield.regime != "EVEN_LANING") else ""
        line1 = f"{header} ▶ {wave.label} → {move.label}{bf_tag}"

    # Secondary crisp actionable detail (Line 2)
    ally_mid = game_state.active_player()
    has_cward_bag = bool(ally_mid and ally_mid.has_control_ward)
    primary_ward = wards[0] if wards else None
    ward_tag = ""
    if primary_ward is not None:
        wtype_txt = (
            "包里有真眼!"
            if (primary_ward.ward_type == "CONTROL" and has_cward_bag)
            else ("真眼" if primary_ward.ward_type == "CONTROL" else "饰品眼")
        )
        ward_tag = f"👁 {primary_ward.name}({wtype_txt})"

    fresh_ai = _is_fresh_non_stale_ai(ai_advice, game_state)
    # Pick the single sharpest concrete reason (prefer Jungle ETA / Roam reason / Wave reason)
    eta_factor = next((f for f in (gank.factors or []) if "野区路径推演" in f), "")
    if fresh_ai and ai_advice is not None:
        line2 = f"AI: {ai_advice.priority_call}" + (f"  |  {ward_tag}" if ward_tag else "")
    elif ward_tag and primary_ward is not None:
        line2 = f"{ward_tag} — {primary_ward.reason}"
    elif eta_factor:
        line2 = eta_factor
    elif move.action_type in ("ROAM_TOP", "ROAM_BOT") and best_roam is not None and best_roam.reasons:
        line2 = f"依据: {'；'.join(best_roam.reasons[:2])}"
    elif gank.factors:
        line2 = f"依据: {gank.factors[0]}"
    else:
        line2 = wave.reasons[0] if wave.reasons else gank.callout

    return line1, line2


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
    suppressed_ward_names: Optional[Set[str]] = None,
    minimap_frame: Optional[np.ndarray] = None,
    battlefield: Optional[BattlefieldState] = None,
) -> TacticalGuide:
    """Compute unified, zero-contradiction movement guidance and non-repetitive ward recommendations."""
    ally_team = game_state.ally_team
    ally_mid = game_state.active_player()
    mid_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Pantheon", "MIDDLE")
    origin = origin_override if origin_override is not None else _ally_mid_origin(game_state, minimap)
    suppressed = suppressed_ward_names or set()

    r_state = hud.abilities.get("R") if hud is not None else None
    r_ready = bool(
        ally_mid
        and game_state.is_ult_learned()
        and mid_prof.semi_global_ult
        and not (r_state is not None and r_state.status in ("UNLEARNED", "ON_COOLDOWN"))
    )

    in_fountain = bool((ally_mid and ally_mid.is_dead) or _is_in_fountain(origin, ally_team))

    # ------------------------------------------------------------------
    # 1) Unified Single-Action Movement Guidance (100% aligned with Gank & Wave!)
    # ------------------------------------------------------------------
    if in_fountain:
        mid_pt = _side_pt((0.48, 0.52), ally_team)
        if wave_clock.upcoming_objective in ("小龙", "龙魂团", "远古龙") and (wave_clock.seconds_to_objective or 999.0) <= 60.0:
            move = MoveGuidance(
                action_type="LEAVE_BASE",
                label=f"泉水出门 → 直接靠下河道抢{wave_clock.upcoming_objective}先手",
                color="green",
                waypoints=[origin, (0.60, 0.65), (0.66, 0.70)],
            )
        elif wave_clock.upcoming_objective in ("巢虫", "峡谷先锋", "大龙") and (wave_clock.seconds_to_objective or 999.0) <= 60.0:
            move = MoveGuidance(
                action_type="LEAVE_BASE",
                label=f"泉水出门 → 直接靠上河道抢{wave_clock.upcoming_objective}",
                color="green",
                waypoints=[origin, (0.38, 0.36), (0.34, 0.30)],
            )
        elif best_roam is not None and best_roam.recommended:
            dst = (0.20, 0.22) if best_roam.lane == "TOP" else (0.78, 0.80)
            move = MoveGuidance(
                action_type="LEAVE_BASE",
                label=f"泉水出门 → 靠向{best_roam.lane_zh}打联动",
                color="green",
                waypoints=[origin, dst],
            )
        else:
            move = MoveGuidance(
                action_type="LEAVE_BASE",
                label="泉水出门 → 接管中线/转边运营" if game_state.is_mid_late_game() else "泉水出门 → 直奔中路接兵线",
                color="cyan",
                waypoints=[origin, mid_pt],
            )
    elif gank.level == "CRITICAL":
        if game_state.is_mid_late_game():
            safe_back = _side_pt((0.28, 0.72), ally_team)
            move = MoveGuidance(
                action_type="RETREAT",
                label=f"防抓单立刻后撤 · {gank.lean_label}",
                color="red",
                waypoints=[origin, safe_back],
            )
        else:
            safe_back = _side_pt((0.39, 0.61), ally_team)
            if gank.lean_side == "TOP":
                safe_back = (
                    (max(0.28, origin[0] - 0.08), max(0.32, origin[1] - 0.06))
                    if ally_team == "ORDER"
                    else (min(0.72, origin[0] + 0.02), max(0.28, origin[1] - 0.08))
                )
            elif gank.lean_side == "BOT":
                safe_back = (
                    (min(0.64, origin[0] + 0.04), min(0.68, origin[1] + 0.08))
                    if ally_team == "ORDER"
                    else (min(0.72, origin[0] + 0.08), min(0.68, origin[1] + 0.06))
                )
            move = MoveGuidance(
                action_type="LEAN_TOP" if gank.lean_side == "TOP" else ("LEAN_BOT" if gank.lean_side == "BOT" else "HOLD_MID"),
                label=f"高危立刻后撤 · {gank.lean_label}",
                color="red",
                waypoints=[origin, safe_back],
            )
    elif wave.action == "DEFEND_BASE":
        def_pt = _side_pt((0.25, 0.75), ally_team)
        move = MoveGuidance(
            action_type="DEFEND_BASE",
            label="回防高地/二塔清线 · 绝不接团",
            color="red",
            waypoints=[origin, def_pt],
        )
    elif wave.action == "SIEGE_PUSH":
        push_pt = _side_pt((0.76, 0.24), ally_team)
        move = MoveGuidance(
            action_type="SIEGE_PUSH",
            label=wave.label,
            color="green",
            waypoints=[origin, push_pt],
        )
    elif wave.action == "OBJECTIVE_BARON":
        obj_lbl = wave_clock.upcoming_objective if wave_clock.upcoming_objective in ("大龙", "峡谷先锋", "巢虫") else "大龙"
        move = MoveGuidance(
            action_type="OBJECTIVE_TOP",
            label=f"集结{obj_lbl}坑抢视野/逼团",
            color="gold",
            waypoints=[origin, (0.39, 0.36), (0.34, 0.30)],
        )
    elif wave.action == "OBJECTIVE_DRAKE":
        obj_lbl = wave_clock.upcoming_objective if wave_clock.upcoming_objective in ("小龙", "龙魂团", "远古龙") else "小龙"
        move = MoveGuidance(
            action_type="OBJECTIVE_BOT",
            label=f"集结{obj_lbl}坑抢视野/接团",
            color="gold",
            waypoints=[origin, (0.61, 0.64), (0.66, 0.70)],
        )
    elif gank.level == "HIGH" and wave.action in ("FREEZE_HOLD", "PLAY_SAFE"):
        if game_state.is_mid_late_game():
            ret_pt = _side_pt((0.32, 0.68), ally_team)
            move = MoveGuidance("RETREAT", "边带防抓单 · 收完安全线立刻后撤", "gold", [origin, ret_pt])
        elif gank.lean_side == "TOP":
            dst = (max(0.32, origin[0] - 0.08), max(0.32, origin[1] - 0.08))
            move = MoveGuidance("LEAN_TOP", "防抓控线 · 靠上半区站位", "gold", [origin, dst])
        elif gank.lean_side == "BOT":
            dst = (min(0.68, origin[0] + 0.08), min(0.68, origin[1] + 0.08))
            move = MoveGuidance("LEAN_BOT", "防抓控线 · 靠下半区站位", "gold", [origin, dst])
        else:
            move = MoveGuidance("HOLD_MID", "防抓控线 · 靠己方塔前修兵", "gold", [origin, _side_pt((0.44, 0.56), ally_team)])
    elif wave.action == "CRASH_RECALL":
        base_pt = _side_pt((0.32, 0.68), ally_team)
        move = MoveGuidance(
            action_type="RECALL",
            label="清完安全线回城补大件/真眼" if game_state.is_mid_late_game() else "推完线回塔下回城补装",
            color="gold",
            waypoints=[origin, base_pt],
        )
    elif wave.action == "SPLIT_TOP":
        top_pt = (0.18, 0.16)
        ult_pt = (0.35, 0.33) if r_ready else None
        move = MoveGuidance(
            action_type="SPLIT_TOP",
            label=wave.label,
            color="cyan",
            waypoints=[origin, top_pt],
            ult_launch_point=ult_pt,
        )
    elif wave.action == "SPLIT_BOT":
        bot_pt = (0.84, 0.82)
        ult_pt = (0.65, 0.67) if r_ready else None
        move = MoveGuidance(
            action_type="SPLIT_BOT",
            label=wave.label,
            color="cyan",
            waypoints=[origin, bot_pt],
            ult_launch_point=ult_pt,
        )
    elif best_roam is not None and best_roam.recommended:
        if best_roam.lane == "TOP":
            river_mid = (0.37, 0.35)
            target_lane = (0.18, 0.18)
            ult_pt = (0.36, 0.33) if r_ready else None
            tgt_lbl = "上半区" if game_state.is_mid_late_game() else "上路"
            verb = f"{mid_prof.ult_verb}{tgt_lbl}" if (r_ready and mid_prof.ult_verb) else ("靠上抓单/支援" if game_state.is_mid_late_game() else "游走抓上路")
            move = MoveGuidance(
                action_type="ROAM_TOP",
                label=f"走上河道 → {verb}",
                color="gold" if r_ready else "green",
                waypoints=[origin, river_mid, target_lane],
                ult_launch_point=ult_pt,
            )
        else:
            river_mid = (0.63, 0.66)
            target_lane = (0.82, 0.84)
            ult_pt = (0.64, 0.67) if r_ready else None
            tgt_lbl = "下半区" if game_state.is_mid_late_game() else "下路"
            verb = f"{mid_prof.ult_verb}{tgt_lbl}" if (r_ready and mid_prof.ult_verb) else ("靠下抓单/支援" if game_state.is_mid_late_game() else "游走抓下路")
            move = MoveGuidance(
                action_type="ROAM_BOT",
                label=f"走下河道 → {verb}",
                color="gold" if r_ready else "green",
                waypoints=[origin, river_mid, target_lane],
                ult_launch_point=ult_pt,
            )
    elif wave_clock.upcoming_objective in ("小龙", "龙魂团", "远古龙") and wave_clock.seconds_to_objective is not None and wave_clock.seconds_to_objective <= 55.0:
        move = MoveGuidance(
            action_type="OBJECTIVE_BOT",
            label=f"推线靠下河道抢{wave_clock.upcoming_objective}先手",
            color="green",
            waypoints=[origin, (0.60, 0.62), (0.66, 0.70)],
        )
    elif wave_clock.upcoming_objective in ("巢虫", "峡谷先锋", "大龙") and wave_clock.seconds_to_objective is not None and wave_clock.seconds_to_objective <= 55.0:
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
    # 2) Smart, Phase-Aware, Inventory-Aware, Non-Repetitive Ward Spots
    # ------------------------------------------------------------------
    candidates: List[WardSpot] = []
    t = float(game_state.game_time)
    has_cward = bool(ally_mid and ally_mid.has_control_ward)
    # Six non-trinket items full & no Control Ward in bag -> player CANNOT hold/place a Control Ward!
    full_bag_no_cward = bool(ally_mid and len(ally_mid.items) >= 6 and not has_cward)
    is_obj_contest = bool(
        wave_clock.upcoming_objective in ("小龙", "龙魂团", "远古龙", "巢虫", "峡谷先锋", "大龙")
        and wave_clock.seconds_to_objective is not None
        and wave_clock.seconds_to_objective <= 55.0
    )

    if not in_fountain:
        enemy_raptors = _side_pt((0.56, 0.45), ally_team)    # 敌方 F6 入口眼
        enemy_blue_ent = _side_pt((0.63, 0.34), ally_team)   # 敌方蓝区路口深眼
        enemy_red_cross = _side_pt((0.68, 0.54), ally_team)  # 敌方下半野区十字路口
        top_pixel_bush = (0.43, 0.41)                        # 上河道像素草
        bot_pixel_bush = (0.57, 0.59)                        # 下河道像素草
        top_side_bush = (0.45, 0.45)                         # 中路上河道草
        bot_side_bush = (0.55, 0.55)                         # 中路下河道草
        ally_top_flank = _side_pt((0.40, 0.50), ally_team)   # 己方上半区防绕后
        ally_bot_flank = _side_pt((0.50, 0.60), ally_team)   # 己方下半区防绕后

        # Priority 1: Objective-specific vision (Drake / Soul / Elder / Voidgrubs / Herald / Baron)
        if wave_clock.upcoming_objective in ("小龙", "龙魂团", "远古龙") and is_obj_contest:
            candidates.append(WardSpot(bot_pixel_bush[0], bot_pixel_bush[1], "下河道像素草", "CONTROL", 1, f"{wave_clock.upcoming_objective}即将开打，控下河道视野"))
            candidates.append(WardSpot(0.69, 0.66, "龙坑入口眼", "STEALTH", 2, "提前侦测敌方进龙坑动向"))
        elif wave_clock.upcoming_objective in ("巢虫", "峡谷先锋", "大龙") and is_obj_contest:
            candidates.append(WardSpot(top_pixel_bush[0], top_pixel_bush[1], "上河道像素草", "CONTROL", 1, f"{wave_clock.upcoming_objective}快刷，控上河道"))
            candidates.append(WardSpot(0.31, 0.34, "大龙/巢虫口眼", "STEALTH", 2, "防敌方偷龙或河道埋伏"))
        # Priority 2: Mid/Late Game (>= 14 min or >=3 towers down) -> Deep Jungle, Split-Push Flank & Baron/Drake Pit Vision!
        elif game_state.is_mid_late_game():
            if move.action_type in ("ROAM_BOT", "SPLIT_BOT") or (battlefield and battlefield.carry_lane == "BOTTOM"):
                candidates.append(WardSpot(0.69, 0.66, "小龙河道口深眼", "STEALTH", 1, "中后期下路边带/控龙前封锁敌方下半区视野"))
                candidates.append(WardSpot(enemy_red_cross[0], enemy_red_cross[1], "敌方下半野区深眼", "STEALTH", 2, "防下路边带被多人包夹"))
            else:
                candidates.append(WardSpot(0.31, 0.34, "大龙河道口深眼", "STEALTH", 1, "中后期上路边带/防大龙区埋伏与抓单"))
                candidates.append(WardSpot(enemy_blue_ent[0], enemy_blue_ent[1], "敌方上半野区深眼", "STEALTH", 2, "掌握敌方转线与大龙动向"))
        # Priority 3: High/Critical gank threat during laning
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
                candidates.append(WardSpot(top_side_bush[0], top_side_bush[1], "上河道草丛", "STEALTH", 1, "敌方上半区威胁大，补上河道防抓眼"))
                candidates.append(WardSpot(ally_top_flank[0], ally_top_flank[1], "己方上侧翼真眼", "CONTROL", 2, "防打野绕后强抓"))
            else:
                candidates.append(WardSpot(bot_side_bush[0], bot_side_bush[1], "下河道草丛", "STEALTH", 1, "敌方下半区/辅助威胁大，补下河道眼"))
                candidates.append(WardSpot(ally_bot_flank[0], ally_bot_flank[1], "己方下侧翼真眼", "CONTROL", 2, "防敌方下路野辅联动游中"))
        # Priority 4: Early game (1:15 - 3:45) -> Classic Mid Raptor Ward!
        elif t < 225.0:
            candidates.append(WardSpot(enemy_raptors[0], enemy_raptors[1], "敌方F6入口眼", "STEALTH", 1, "中单前期神眼：看穿敌方打野半区动向"))
            danger_diff = gank.danger_radius_top - gank.danger_radius_bot
            early_side = (
                "TOP" if danger_diff >= 0.14
                else ("BOT" if danger_diff <= -0.14 else (preferred_ward_side if preferred_ward_side in ("TOP", "BOT") else "TOP"))
            )
            pix = top_pixel_bush if early_side == "TOP" else bot_pixel_bush
            pix_name = "上河道像素草" if early_side == "TOP" else "下河道像素草"
            candidates.append(WardSpot(pix[0], pix[1], pix_name, "STEALTH", 2, "覆盖河蟹与打野过河路线"))
        # Priority 5: Mid wave pushed safely -> Deep Jungle Ward
        elif minimap.waves.mid >= 0.58 and gank.level == "LOW":
            candidates.append(WardSpot(enemy_raptors[0], enemy_raptors[1], "敌方F6深眼", "STEALTH", 1, "趁推完线安全做深眼，提前15s看穿打野"))
            candidates.append(WardSpot(enemy_blue_ent[0], enemy_blue_ent[1], "敌方野区路口深眼", "STEALTH", 2, "监控敌方打野刷野与支援路径"))
        else:
            bal_side = (
                gank.lean_side
                if gank.lean_side in ("TOP", "BOT")
                else (preferred_ward_side if preferred_ward_side in ("TOP", "BOT") else "TOP")
            )
            if bal_side == "TOP":
                candidates.append(WardSpot(top_pixel_bush[0], top_pixel_bush[1], "上河道像素草", "CONTROL", 1, "控上半区视野保站位"))
            else:
                candidates.append(WardSpot(bot_pixel_bush[0], bot_pixel_bush[1], "下河道像素草", "CONTROL", 1, "控下半区视野保站位"))
            candidates.append(WardSpot(enemy_raptors[0], enemy_raptors[1], "敌方F6入口眼", "STEALTH", 2, "监控敌方打野进出中路"))

    # Filter out:
    # 1) Control Wards when player has 6 full item slots (can't even buy/place a Control Ward!)
    # 2) Spots recently warded or display-snoozed (suppressed_ward_names)
    # 3) Spots where a live ally green/pink ward icon is ALREADY visible on the minimap!
    wards: List[WardSpot] = []
    for wd in candidates:
        if wd.ward_type == "CONTROL" and full_bag_no_cward:
            # Convert primary objective spot to Stealth instead of recommending an impossible Control Ward
            if wd.priority == 1 and is_obj_contest:
                wd = WardSpot(wd.x, wd.y, wd.name, "STEALTH", wd.priority, wd.reason)
            else:
                continue
        if wd.name in suppressed:
            continue
        if _spot_already_has_ally_ward(minimap_frame, wd.x, wd.y):
            continue
        wards.append(wd)

    # Reduce minimap clutter: show max 1 primary ward normally (2 only during objective contest)
    max_wards = 2 if is_obj_contest else 1
    wards = wards[:max_wards]

    banner_line1, banner_line2 = _build_unified_banners(
        game_state=game_state,
        mid_prof_zh=mid_prof.zh_name,
        gank=gank,
        wave=wave,
        move=move,
        wards=wards,
        best_roam=best_roam,
        ai_advice=ai_advice,
        battlefield=battlefield,
    )

    return TacticalGuide(
        move=move,
        wards=wards,
        banner_line1=banner_line1,
        banner_line2=banner_line2,
    )


def _ward_signature(wards: List[WardSpot]) -> Tuple[Tuple[str, str], ...]:
    return tuple((w.name, w.ward_type) for w in wards)


def _infer_ward_side(wards: List[WardSpot], fallback: str) -> str:
    for w in wards:
        if "上" in w.name or "大龙" in w.name or "巢虫" in w.name:
            return "TOP"
        if "下" in w.name or "龙" in w.name:
            return "BOT"
    return fallback


class TacticalGuideStabilizer:
    """Temporal smoothing + hysteresis + Smart Non-Repetitive Ward Tracker.

    - Eliminates arrow jitter & river-ward Top/Bot ping-pong.
    - Tracks player wardScore deltas & live minimap ally ward icons to immediately suppress
      spots for 95 seconds once warded (stops repeating the exact same ward spot!).
    - Applies anti-nag display fatigue (snoozes an unwarded spot for 55s after 35s continuous display).
    """

    WARD_PLACED_COOLDOWN_SEC = 95.0
    WARD_DISPLAY_FATIGUE_SEC = 35.0
    WARD_FATIGUE_SNOOZE_SEC = 55.0

    def __init__(
        self,
        move_hold_sec: float = 2.5,
        ward_hold_sec: float = 8.0,
        origin_alpha: float = 0.78,
        origin_deadzone: float = 0.011,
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

        # Smart Ward Suppression State
        self._last_ward_score: Optional[float] = None
        self._ward_suppress_until: Dict[str, float] = {}
        self._ward_shown_since: Dict[str, float] = {}

    def _stabilize_origin(self, game_state: GameState, minimap: MinimapSnapshot) -> Tuple[float, float]:
        t = float(game_state.game_time)
        default_pt = _side_pt((0.48, 0.52), game_state.ally_team)
        ally_mid = game_state.active_player()
        raw_pt: Optional[Tuple[float, float]] = None
        if ally_mid:
            tr = minimap.champions.get(ally_mid.champ_id)
            if tr and tr.visible and tr.x is not None and tr.y is not None:
                raw_pt = (float(tr.x), float(tr.y))

        if ally_mid and ally_mid.is_dead:
            fountain_pt = _side_pt((0.06, 0.94), game_state.ally_team)
            self._origin = fountain_pt
            return self._origin

        if raw_pt is None:
            # Hold last smooth origin for up to 2.5s if CV briefly loses sight;
            # beyond 2.5s, fall back to last_seen_x/y or Mid default so origin never freezes at an ancient spot!
            if self._origin is not None and (t - self._origin_last_seen_t) <= 2.5:
                return self._origin
            if ally_mid:
                tr = minimap.champions.get(ally_mid.champ_id)
                if tr and tr.last_seen_x is not None and tr.last_seen_y is not None and (t - (tr.last_seen_time or 0.0)) <= 6.0:
                    self._origin = (round(float(tr.last_seen_x), 3), round(float(tr.last_seen_y), 3))
                    return self._origin
            self._origin = default_pt
            return self._origin

        self._origin_last_seen_t = t
        if self._origin is None:
            self._origin = (round(raw_pt[0], 3), round(raw_pt[1], 3))
            return self._origin

        dist = math.hypot(raw_pt[0] - self._origin[0], raw_pt[1] - self._origin[1])

        # Reject 1-frame impossible CV false-match teleports (> 30% of map in one tick) unless confirmed 2 ticks in a row
        if dist > 0.30:
            if (
                self._pending_jump_pt is not None
                and math.hypot(raw_pt[0] - self._pending_jump_pt[0], raw_pt[1] - self._pending_jump_pt[1]) < 0.12
            ):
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

        # Tiny deadzone (< ~3px on 340px minimap) avoids standing micro-jitter while keeping walking instant!
        if dist < self.origin_deadzone:
            return self._origin

        # Fast-track medium/large real movement (> 0.045) immediately so arrow origin never lags behind you!
        a = 0.92 if dist >= 0.045 else self.origin_alpha
        nx = self._origin[0] + a * (raw_pt[0] - self._origin[0])
        ny = self._origin[1] + a * (raw_pt[1] - self._origin[1])
        self._origin = (round(nx, 3), round(ny, 3))
        return self._origin

    def _update_ward_suppression(
        self,
        t: float,
        game_state: GameState,
        origin: Tuple[float, float],
        wave_clock: WaveClockState,
    ) -> Set[str]:
        # Clean expired suppressions
        expired = [k for k, until_t in self._ward_suppress_until.items() if t >= until_t]
        for k in expired:
            del self._ward_suppress_until[k]

        ally_mid = game_state.active_player()
        cur_ws = float(ally_mid.ward_score) if ally_mid is not None else 0.0
        # 1) If player's ward_score just jumped -> they placed a ward! Suppress the closest currently recommended spot for 95s!
        if self._last_ward_score is not None and (cur_ws - self._last_ward_score) >= 0.05:
            if self._cur_wards:
                nearest = min(self._cur_wards, key=lambda w: math.hypot(w.x - origin[0], w.y - origin[1]))
                self._ward_suppress_until[nearest.name] = t + self.WARD_PLACED_COOLDOWN_SEC
                self._ward_shown_since.pop(nearest.name, None)
        self._last_ward_score = cur_ws

        # 2) Anti-nag display fatigue: if the exact same spot has been displayed > 35s nonstop (outside objective contest), snooze it!
        is_obj_urgent = bool(
            wave_clock.upcoming_objective in ("小龙", "巢虫", "峡谷先锋", "大龙")
            and wave_clock.seconds_to_objective is not None
            and wave_clock.seconds_to_objective <= 45.0
        )
        if not is_obj_urgent and self._cur_wards:
            for w in self._cur_wards:
                since = self._ward_shown_since.get(w.name)
                if since is not None and (t - since) >= self.WARD_DISPLAY_FATIGUE_SEC:
                    self._ward_suppress_until[w.name] = t + self.WARD_FATIGUE_SNOOZE_SEC
                    self._ward_shown_since.pop(w.name, None)

        return set(self._ward_suppress_until.keys())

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
        minimap_frame: Optional[np.ndarray] = None,
        battlefield: Optional[BattlefieldState] = None,
    ) -> TacticalGuide:
        t = float(game_state.game_time)
        if self._cur_move_since_t > t + 5.0 or self._cur_wards_since_t > t + 5.0:
            self.reset()

        origin = self._stabilize_origin(game_state, minimap)
        suppressed = self._update_ward_suppression(t, game_state, origin, wave_clock)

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
            suppressed_ward_names=suppressed,
            minimap_frame=minimap_frame,
            battlefield=battlefield,
        )

        # ------------------------------------------------------------------
        # 1) Stabilize MoveGuidance (prevent arrow whipping, NEVER hold a contradicting roam arrow!)
        # ------------------------------------------------------------------
        raw_move_key = f"{raw.move.action_type}:{raw.move.color}"
        contradicting_hold = bool(
            self._cur_move is not None
            and self._cur_move.action_type in ("ROAM_TOP", "ROAM_BOT")
            and gank.level in ("HIGH", "CRITICAL")
            and wave.action in ("FREEZE_HOLD", "PLAY_SAFE")
        )
        urgent_move = (
            contradicting_hold
            or gank.level == "CRITICAL"
            or raw.move.action_type in ("ROAM_TOP", "ROAM_BOT", "LEAVE_BASE", "DEFEND_BASE", "SIEGE_PUSH", "OBJECTIVE_TOP", "OBJECTIVE_BOT", "RETREAT")
        )
        if self._cur_move is None or contradicting_hold:
            self._cur_move = raw.move
            self._cur_move_since_t = t
            self._cand_move_key = None
            self._cand_move_hits = 0
        else:
            cur_key = f"{self._cur_move.action_type}:{self._cur_move.color}"
            if raw_move_key == cur_key:
                self._cand_move_key = None
                self._cand_move_hits = 0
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
                    if len(self._cur_move.waypoints) >= 2:
                        self._cur_move = MoveGuidance(
                            action_type=self._cur_move.action_type,
                            label=self._cur_move.label,
                            color=self._cur_move.color,
                            waypoints=[origin, *self._cur_move.waypoints[1:]],
                            ult_launch_point=self._cur_move.ult_launch_point,
                        )

        # ------------------------------------------------------------------
        # 2) Stabilize WardSpots (stop flipping AND immediately respect placed/snoozed wards!)
        # ------------------------------------------------------------------
        raw_wsig = _ward_signature(raw.wards)
        cur_has_suppressed = bool(self._cur_wards and any(w.name in suppressed for w in self._cur_wards))
        cur_has_live_ward = bool(
            self._cur_wards
            and minimap_frame is not None
            and any(_spot_already_has_ally_ward(minimap_frame, w.x, w.y) for w in self._cur_wards)
        )
        urgent_ward = (
            cur_has_suppressed
            or cur_has_live_ward
            or (not raw.wards)
            or gank.level == "CRITICAL"
            or (
                wave_clock.upcoming_objective in ("小龙", "巢虫", "峡谷先锋", "大龙")
                and wave_clock.seconds_to_objective is not None
                and wave_clock.seconds_to_objective <= 45.0
            )
        )
        if self._cur_wards is None or cur_has_suppressed or cur_has_live_ward or not raw.wards:
            self._cur_wards = list(raw.wards)
            self._cur_wards_since_t = t
            self._sticky_ward_side = _infer_ward_side(raw.wards, self._sticky_ward_side)
            self._cand_wards_sig = None
            self._cand_wards_hits = 0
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

        # Track how long each currently displayed ward spot has been shown (for fatigue snooze)
        active_names = {w.name for w in (self._cur_wards or [])}
        for nm in list(self._ward_shown_since.keys()):
            if nm not in active_names:
                del self._ward_shown_since[nm]
        for nm in active_names:
            self._ward_shown_since.setdefault(nm, t)

        ally_mid = game_state.active_player()
        mid_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Pantheon", "MIDDLE")
        stable_move = self._cur_move or raw.move
        stable_wards = self._cur_wards if self._cur_wards is not None else raw.wards

        banner_line1, banner_line2 = _build_unified_banners(
            game_state=game_state,
            mid_prof_zh=mid_prof.zh_name,
            gank=gank,
            wave=wave,
            move=stable_move,
            wards=stable_wards,
            best_roam=best_roam,
            ai_advice=ai_advice,
            battlefield=battlefield,
        )

        return TacticalGuide(
            move=stable_move,
            wards=stable_wards,
            banner_line1=banner_line1,
            banner_line2=banner_line2,
        )
