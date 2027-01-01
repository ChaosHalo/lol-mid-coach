from __future__ import annotations

import math
from typing import List, Optional, Tuple

from lol_coach.data.champions import get_champion_profile
from lol_coach.data.matchups import get_matchup_guide
from lol_coach.engine.evolution import get_adaptive_params
from lol_coach.engine.pro_ml_model import get_pro_ml_models
from lol_coach.models import (
    GankAssessment,
    GameState,
    HUDSnapshot,
    MinimapSnapshot,
    PlayerInfo,
    TrackedChampion,
    WaveClockState,
)

MID_CENTER = (0.5, 0.5)
# Approximate champion traversal speed in normalized minimap units per second (~35s full map width).
MAP_SPEED_PER_SEC = 0.028


def _mid_push_depth(
    ally_mid_track: Optional[TrackedChampion],
    minimap: MinimapSnapshot,
    ally_team: str,
) -> float:
    """Estimate how far forward our Mid laner is positioned: 0.0=our base, 0.5=mid center, 1.0=enemy base."""
    if ally_mid_track and ally_mid_track.visible and ally_mid_track.x is not None and ally_mid_track.y is not None:
        # Project onto ORDER->CHAOS mid diagonal
        order_prog = ((ally_mid_track.x - 0.14) + (0.86 - ally_mid_track.y)) / (2.0 * 0.72)
        order_prog = max(0.0, min(1.0, order_prog))
        return order_prog if ally_team == "ORDER" else (1.0 - order_prog)
    return minimap.waves.mid


def _side_of_mid(x: float, y: float) -> str:
    """Return 'TOP' if point is in upper-left half (top river/jg), 'BOT' if lower-right half."""
    # Mid lane line is x + y = 1.0; top-left has x + y < 1.0, bottom-right has x + y > 1.0.
    val = x + y
    if val < 0.96:
        return "TOP"
    if val > 1.04:
        return "BOT"
    return "CENTER"


def _evaluate_single_ganker(
    player: Optional[PlayerInfo],
    track: Optional[TrackedChampion],
    game_time: float,
    is_support: bool = False,
) -> Tuple[float, str, Optional[str]]:
    """Return (threat_0_to_1, side_of_threat, human_reason)."""
    if player is None or player.is_dead:
        return 0.0, "CENTER", None

    prof = get_champion_profile(player.champ_id, role_hint=player.role)
    role_zh = "辅助" if is_support else "打野"
    name = f"{role_zh}{player.zh_name}"

    # Base champion danger (scaled by Lv6 spike if applicable)
    champ_factor = prof.gank_threat
    if player.level >= 6 and prof.level6_spike >= 0.75:
        champ_factor = min(1.0, champ_factor + 0.16 * prof.level6_spike)

    if is_support:
        # Supports mostly roam mid after Lv3 / 3:15 and strongly depend on roam_affinity
        if game_time < 190.0:
            return 0.0, "CENTER", None
        champ_factor *= (0.45 + 0.55 * prof.roam_affinity)

    if track is None:
        # Never spotted yet
        if not is_support and game_time >= prof.early_gank_time - 10.0:
            return 0.42 * champ_factor, "CENTER", f"{name}全程未露头，已进入首轮Gank窗口"
        return 0.0, "CENTER", None

    # Case 1: Currently visible on minimap
    if track.visible and track.x is not None and track.y is not None:
        dist = math.hypot(track.x - MID_CENTER[0], track.y - MID_CENTER[1])
        side = _side_of_mid(track.x, track.y)

        # Check if moving toward Mid
        to_mid_x = MID_CENTER[0] - track.x
        to_mid_y = MID_CENTER[1] - track.y
        heading_mid = (track.vx * to_mid_x + track.vy * to_mid_y) > 0.0008

        if dist < 0.21:
            return min(1.0, 0.92 * champ_factor + 0.15), side, f"{name}已在中路附近露头（{'上半区' if side == 'TOP' else '下半区'}）"
        if dist < 0.31:
            base = 0.62 if heading_mid else 0.42
            return min(1.0, base * champ_factor + (0.10 if heading_mid else 0.0)), side, f"{name}靠近河道（{'上河道' if side == 'TOP' else '下河道'}）"
        if dist > 0.42:
            # Spotted far away (e.g. top lane / bot lane / far camp)
            return 0.05, side, None
        return 0.20 * champ_factor, side, None

    # Case 2: In Fog of War (not visible, alive)
    missing = track.missing_seconds(game_time)
    if is_support and missing < 7.5:
        return 0.0, "BOT", None
    if not is_support and game_time < prof.early_gank_time - 15.0:
        return 0.08 * champ_factor, "CENTER", None

    if track.last_seen_x is not None and track.last_seen_y is not None:
        dist_last = math.hypot(track.last_seen_x - MID_CENTER[0], track.last_seen_y - MID_CENTER[1])
        side = _side_of_mid(track.last_seen_x, track.last_seen_y)
        reach = missing * MAP_SPEED_PER_SEC
        # Can they physically have arrived at Mid by now?
        if reach + 0.09 < dist_last:
            # Still en route, threat ramps as they approach
            approach = max(0.0, (reach + 0.09) / max(dist_last, 0.15))
            threat = 0.35 * approach * champ_factor
            return threat, side, None

        # Within reachable Gank window!
        # Slightly decays after 40s missing (might have recalled/full cleared)
        freshness = 1.0 if missing <= 26.0 else max(0.55, 1.0 - (missing - 26.0) * 0.015)
        side_zh = "上半区" if side == "TOP" else ("下半区" if side == "BOT" else "河道")
        threat = min(1.0, (0.72 * champ_factor + 0.12) * freshness)
        reason = f"{name}在{side_zh}消失{int(missing)}秒，已具备抓中条件"
        return threat, side, reason

    # Alive, no last_seen recorded yet, past early gank window
    if not is_support:
        threat = 0.56 * champ_factor
        return threat, "CENTER", f"{name}长时间未露头，注意防Gank"
    return 0.0, "CENTER", None


def _is_in_ally_fountain(
    ally_mid_track: Optional[TrackedChampion],
    ally_team: str,
) -> bool:
    if not (ally_mid_track and ally_mid_track.visible and ally_mid_track.x is not None and ally_mid_track.y is not None):
        return False
    fx, fy = (0.06, 0.94) if ally_team == "ORDER" else (0.94, 0.06)
    return math.hypot(ally_mid_track.x - fx, ally_mid_track.y - fy) <= 0.14


_ZONE_ZH = {
    "TOP_LANE": "上路",
    "BOT_LANE": "下路",
    "MID_LANE": "中路",
    "TOP_RIVER": "上河道",
    "BOT_RIVER": "下河道",
    "TOP_JG": "上半野区",
    "BOT_JG": "下半野区",
    "ALLY_BASE": "我方高地",
    "ENEMY_BASE": "敌方高地",
}


def _zone_to_zh(zone: str, side: str = "CENTER") -> str:
    if zone in _ZONE_ZH:
        return _ZONE_ZH[zone]
    return "上半区" if side == "TOP" else ("下半区" if side == "BOT" else "河道")


def build_gank_callout(
    level: str,
    lean_label: str,
    primary_threat: Optional[str],
    enemy_jg_name: Optional[str] = None,
    enemy_sup_name: Optional[str] = None,
    jg_threat: float = 0.0,
    sup_threat: float = 0.0,
    threat_visible: bool = False,
    threat_zone_zh: str = "",
    spotted_far_text: str = "",
) -> str:
    if level == "CRITICAL":
        if threat_visible and primary_threat:
            loc = f"在{threat_zone_zh}" if threat_zone_zh else "在中路附近"
            return f"高危立刻后撤！{primary_threat}已{loc}露头，{lean_label}"
        if jg_threat >= 0.45 and sup_threat >= 0.35 and enemy_jg_name and enemy_sup_name:
            return f"高危立刻后撤！{enemy_jg_name}和{enemy_sup_name}均消失，{lean_label}"
        if primary_threat:
            return f"高危立刻后撤！{primary_threat}威胁极高，别过中线，{lean_label}"
        return f"高危立刻后撤！敌方多人消失，{lean_label}"
    if level == "HIGH":
        who = primary_threat or "敌方野辅"
        if threat_visible:
            loc = f"在{threat_zone_zh}" if threat_zone_zh else "在中路附近"
            return f"注意防抓！{who}已{loc}露头，立刻控线并{lean_label}"
        return f"注意防抓，{who}在迷雾中动向不明，先控线并{lean_label}"
    if level == "MEDIUM":
        if spotted_far_text:
            return f"{spotted_far_text}，留意边路/辅助动向并{lean_label}"
        return f"中等被抓风险，保持警惕并{lean_label}"
    if spotted_far_text:
        return f"{spotted_far_text}，当前中路安全，可放心推线压制"
    return "当前相对安全，可按节奏处理兵线或游走"


def _evaluate_mid_late_collapse_risk(
    game_state: GameState,
    minimap: MinimapSnapshot,
    hud: Optional[HUDSnapshot] = None,
) -> GankAssessment:
    """Mid/Late-game (>=14:00 or >=3 towers down) collapse & pick-off risk around player's ACTUAL map position."""
    t = game_state.game_time
    ally_team = game_state.ally_team
    ally_mid = game_state.active_player()
    ally_mid_track = minimap.champions.get(ally_mid.champ_id) if ally_mid else None

    # Player's actual map position (works in Top, Mid, Bot, River, or Jungle — never hardcoded to Mid center!)
    if ally_mid_track and ally_mid_track.visible and ally_mid_track.x is not None and ally_mid_track.y is not None:
        mx, my = ally_mid_track.x, ally_mid_track.y
    elif ally_mid_track and ally_mid_track.last_seen_x is not None and ally_mid_track.last_seen_y is not None:
        mx, my = ally_mid_track.last_seen_x, ally_mid_track.last_seen_y
    else:
        mx, my = (0.50, 0.50)

    # How deep into enemy territory are we? (0.0 = own fountain, 0.5 = river diagonal, 1.0 = enemy base)
    order_depth = max(0.0, min(1.0, ((mx - 0.08) + (0.92 - my)) / 1.68))
    depth = order_depth if ally_team == "ORDER" else (1.0 - order_depth)

    # Count nearby teammates vs isolated solo split-pushing
    nearby_allies = 0
    ally_xs, ally_ys = [], []
    for ap in game_state.allies():
        if ap.is_dead or (ally_mid and ap.champ_id == ally_mid.champ_id):
            continue
        tr = minimap.champions.get(ap.champ_id)
        if tr and tr.visible and tr.x is not None and tr.y is not None:
            ally_xs.append(tr.x)
            ally_ys.append(tr.y)
            if math.hypot(tr.x - mx, tr.y - my) <= 0.28:
                nearby_allies += 1

    alive_enemies = [e for e in game_state.enemies() if not e.is_dead]
    visible_far = 0
    visible_close: List[PlayerInfo] = []
    missing_enemies: List[PlayerInfo] = []
    threat_top = 0.0
    threat_bot = 0.0

    for ep in alive_enemies:
        tr = minimap.champions.get(ep.champ_id)
        if tr and tr.visible and tr.x is not None and tr.y is not None:
            d = math.hypot(tr.x - mx, tr.y - my)
            if d < 0.26:
                visible_close.append(ep)
                if (tr.x + tr.y) < 1.0:
                    threat_top += 0.45
                else:
                    threat_bot += 0.45
            elif d >= 0.36:
                visible_far += 1
        else:
            miss_s = tr.missing_seconds(t) if tr else 18.0
            # Brief <4s flicker when last seen very far away is treated as visible_far (no false panic)
            if tr and tr.last_seen_x is not None and tr.last_seen_y is not None and miss_s <= 4.5:
                if math.hypot(tr.last_seen_x - mx, tr.last_seen_y - my) >= 0.38:
                    visible_far += 1
                    continue
            missing_enemies.append(ep)
            if tr and tr.last_seen_x is not None and tr.last_seen_y is not None:
                if (tr.last_seen_x + tr.last_seen_y) < 1.0:
                    threat_top += 0.25
                else:
                    threat_bot += 0.25

    n_alive_e = len(alive_enemies)
    n_miss = len(missing_enemies)
    n_close = len(visible_close)
    factors: List[str] = []

    if n_alive_e == 0:
        return GankAssessment(
            probability=2.0,
            level="LOW",
            lean_side="CENTER",
            lean_label="敌方团灭 · 放心推进",
            primary_threat=None,
            factors=["敌方全员阵亡，零抓单风险，立刻推塔/拿大龙"],
            callout="敌方团灭，立刻抱团推塔或拿大龙！",
        )

    # Core mid/late collapse probability model (isolated overextension + missing count vs visible far)
    if n_close >= 2 and nearby_allies == 0:
        prob = 88.0 + min(8.0, (n_close - 2) * 4.0)
        names = "、".join(e.zh_name for e in visible_close[:2])
        factors.append(f"敌方{n_close}人({names})已贴近包夹，身边无队友支援")
    elif n_close >= 3 and nearby_allies <= 1:
        prob = 82.0
        factors.append(f"敌方{n_close}人集结靠近，我方局部少打多")
    elif visible_far >= max(3, n_alive_e - 1) and n_close == 0:
        prob = 12.0 if depth < 0.72 else 18.0
        factors.append(f"敌方{visible_far}/{n_alive_e}人已在远端露头，当前单带/推塔极度安全")
    else:
        base = 12.0
        if depth >= 0.65:
            base += 24.0
            factors.append("当前深入敌方半区/二塔线，单带防多人包夹")
        elif depth >= 0.50:
            base += 12.0
        else:
            base -= 4.0

        # Missing enemies in fog are the #1 mid/late pick-off danger when solo
        if n_miss >= 3 and depth >= 0.48:
            base += 34.0
            factors.append(f"敌方{n_miss}人消失在战争迷雾中，随时可能多包一抓单")
        elif n_miss == 2 and depth >= 0.52:
            base += 22.0
            factors.append("敌方2人动向不明，单带推过河道后别贪塔")
        elif n_miss == 1 and depth >= 0.65:
            base += 10.0

        if n_close == 1 and nearby_allies == 0 and n_miss >= 1:
            base += 16.0
            factors.append(f"敌方{visible_close[0].zh_name}已贴身留人，且另有{n_miss}人在迷雾中")

        # Team grouping protection: grouped with >=2 allies means teamfight, NOT solo pick-off
        if nearby_allies >= 2:
            base *= 0.45
            factors.append(f"身边有{nearby_allies}名队友抱团保护，不易被单抓")
        elif nearby_allies == 1:
            base *= 0.78

        # Own Flash / HP modifiers
        flash_ok = hud.own_flash_ready if hud is not None else (ally_mid.has_flash if ally_mid else True)
        if not flash_ok and depth >= 0.52 and n_miss >= 2:
            base += 10.0
            factors.append("闪现冷却中，深入单带容错极低")
        if game_state.active_vitals.hp_ratio < 0.45 and (n_miss >= 2 or n_close >= 1):
            base += 10.0
            factors.append(f"当前血量仅{int(game_state.active_vitals.hp_ratio*100)}%，防被绕后收割")
        prob = base

    ap_cfg = get_adaptive_params()
    prob_pct = round(max(2.0, min(96.0, prob)), 1)
    if prob_pct >= float(ap_cfg.gank_critical_threshold):
        level = "CRITICAL"
    elif prob_pct >= float(ap_cfg.gank_high_threshold):
        level = "HIGH"
    elif prob_pct >= 34.0:
        level = "MEDIUM"
    else:
        level = "LOW"

    # Safe retreat direction: lean toward teammates cluster or own base!
    if ally_xs:
        ax_m = sum(ally_xs) / len(ally_xs)
        ay_m = sum(ally_ys) / len(ally_ys)
        lean_side = "TOP" if (ax_m + ay_m) < 0.96 else ("BOT" if (ax_m + ay_m) > 1.04 else "CENTER")
        lean_label = "靠向队友/上半区撤退" if lean_side == "TOP" else ("靠向队友/下半区撤退" if lean_side == "BOT" else "撤回己方视野区/靠团")
    else:
        lean_side = "CENTER"
        lean_label = "撤回己方安全视野区"

    primary_threat: Optional[str] = None
    if n_close >= 1:
        primary_threat = f"敌方{n_close}人逼近({visible_close[0].zh_name})"
    elif n_miss >= 2 and prob_pct >= 42.0:
        primary_threat = f"敌方{n_miss}人迷雾包夹风险"

    if level == "CRITICAL":
        callout = f"防抓单立刻后撤！{primary_threat or '敌方多人消失'}，别贪线立刻{lean_label}"
    elif level == "HIGH":
        callout = f"单带防抓单警戒！敌方{n_miss}人动向不明，收完安全线立刻{lean_label}"
    elif level == "MEDIUM":
        callout = "中后期保持视野深度，带线过河后留意敌方消失人数"
    else:
        callout = (
            f"敌方{visible_far}人在远端露头，当前单带/推塔非常安全！"
            if visible_far >= 3
            else "当前周围安全，可按中后期节奏推进或靠团"
        )

    return GankAssessment(
        probability=prob_pct,
        level=level,
        lean_side=lean_side,
        lean_label=lean_label,
        primary_threat=primary_threat,
        danger_radius_top=round(min(1.0, threat_top), 2),
        danger_radius_bot=round(min(1.0, threat_bot), 2),
        factors=factors[:5],
        callout=callout,
    )


def evaluate_gank_risk(
    game_state: GameState,
    minimap: MinimapSnapshot,
    hud: Optional[HUDSnapshot] = None,
    wave_clock: Optional[WaveClockState] = None,
    hp_drop_5s: float = 0.0,
) -> GankAssessment:
    """Compute real-time Mid-lane gank risk (laning) OR side-lane collapse/pick-off risk (mid/late game)."""
    t = game_state.game_time
    ally_team = game_state.ally_team
    enemy_team = "CHAOS" if ally_team == "ORDER" else "ORDER"

    ally_mid = game_state.active_player()
    ally_jg = game_state.get_by_role(ally_team, "JUNGLE")
    enemy_jg = game_state.get_by_role(enemy_team, "JUNGLE")
    enemy_mid = game_state.get_by_role(enemy_team, "MIDDLE")
    enemy_sup = game_state.get_by_role(enemy_team, "UTILITY")

    ally_mid_track = minimap.champions.get(ally_mid.champ_id) if ally_mid else None
    if (ally_mid and ally_mid.is_dead) or _is_in_ally_fountain(ally_mid_track, ally_team):
        st_txt = "当前阵亡读秒中" if (ally_mid and ally_mid.is_dead) else "当前在己方泉水补给"
        return GankAssessment(
            probability=2.0,
            level="LOW",
            lean_side="CENTER",
            lean_label="泉水安全区",
            primary_threat=None,
            danger_radius_top=0.0,
            danger_radius_bot=0.0,
            factors=[f"{st_txt}，无被抓风险"],
            callout=f"{st_txt}，买完装备直接按节奏出门",
        )

    # Mid/Late game (>=14:00 or >=3 towers down): switch from 1v1 laning gank model to multi-enemy collapse model!
    if game_state.is_mid_late_game():
        return _evaluate_mid_late_collapse_risk(game_state, minimap, hud=hud)
    ally_jg_track = minimap.champions.get(ally_jg.champ_id) if ally_jg else None
    enemy_jg_track = minimap.champions.get(enemy_jg.champ_id) if enemy_jg else None
    enemy_sup_track = minimap.champions.get(enemy_sup.champ_id) if enemy_sup else None

    factors: List[str] = []

    # 1) Evaluate primary gankers (Enemy JG + Enemy Support roam)
    jg_threat, jg_side, jg_reason = _evaluate_single_ganker(enemy_jg, enemy_jg_track, t, is_support=False)
    sup_threat, sup_side, sup_reason = _evaluate_single_ganker(enemy_sup, enemy_sup_track, t, is_support=True)

    # Hard physical check: is Enemy JG CURRENTLY SPOTTED FAR AWAY (or just spotted far <= 5s ago, preventing CV flicker)?
    ejg_confirmed_far = False
    spotted_far_text = ""
    if enemy_jg is not None and not enemy_jg.is_dead and enemy_jg_track is not None:
        if enemy_jg_track.visible and enemy_jg_track.x is not None and enemy_jg_track.y is not None:
            d_now = math.hypot(enemy_jg_track.x - MID_CENTER[0], enemy_jg_track.y - MID_CENTER[1])
            closing = (
                enemy_jg_track.vx * (MID_CENTER[0] - enemy_jg_track.x)
                + enemy_jg_track.vy * (MID_CENTER[1] - enemy_jg_track.y)
            ) / max(d_now, 0.02)
            if d_now >= 0.36 and closing < 0.015:
                ejg_confirmed_far = True
                z_zh = _zone_to_zh(enemy_jg_track.zone, _side_of_mid(enemy_jg_track.x, enemy_jg_track.y))
                spotted_far_text = f"敌方打野{enemy_jg.zh_name}已在{z_zh}露头"
                jg_threat = min(jg_threat, 0.05)
                jg_reason = None
        elif (
            enemy_jg_track.last_seen_x is not None
            and enemy_jg_track.last_seen_y is not None
            and enemy_jg_track.missing_seconds(t) <= 5.0
        ):
            d_last = math.hypot(enemy_jg_track.last_seen_x - MID_CENTER[0], enemy_jg_track.last_seen_y - MID_CENTER[1])
            if d_last >= 0.38:
                ejg_confirmed_far = True
                z_zh = _zone_to_zh(enemy_jg_track.zone, _side_of_mid(enemy_jg_track.last_seen_x, enemy_jg_track.last_seen_y))
                spotted_far_text = f"敌方打野{enemy_jg.zh_name}刚在{z_zh}露头"
                jg_threat = min(jg_threat, 0.07)
                jg_reason = None

    if spotted_far_text:
        factors.append(f"{spotted_far_text}（距中路远），短时间无打野抓中风险")
    elif jg_reason:
        factors.append(jg_reason)
    if sup_reason:
        factors.append(sup_reason)

    # Combine independent threats: P(jg or sup) = 1 - (1 - p1)(1 - p2)
    combined_ganker = 1.0 - (1.0 - jg_threat) * (1.0 - 0.80 * sup_threat)

    # 2) Composition synergy (Enemy Mid CC setup vs Ally Mid mobility & Flash)
    ally_mid_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Ahri", "MIDDLE")
    enemy_mid_prof = get_champion_profile(enemy_mid.champ_id, "MIDDLE") if enemy_mid else get_champion_profile("Orianna", "MIDDLE")

    comp_modifier = 1.0
    if enemy_mid and not enemy_mid.is_dead:
        if enemy_mid_prof.cc_setup >= 0.75:
            comp_modifier += 0.12
            factors.append(f"敌方中单{enemy_mid.zh_name}配合留人能力强")
    elif enemy_mid and enemy_mid.is_dead:
        comp_modifier -= 0.25
        factors.append("敌方中单已阵亡，被抓威胁显著降低")

    if ally_mid_prof.mobility <= 0.35:
        comp_modifier += 0.12
        factors.append(f"己方{ally_mid_prof.zh_name}缺少位移，过中线风险偏高")
    elif ally_mid_prof.mobility >= 0.80:
        comp_modifier -= 0.08

    if ally_mid_prof.anti_gank_turn >= 0.78 and game_state.active_vitals.hp_ratio >= 0.55:
        comp_modifier -= 0.07
        if ally_mid_prof.champ_id == "Pantheon":
            factors.append("潘森有E防爆发且反打能力强，但被控到仍易阵亡")
        elif ally_mid_prof.champ_id == "Kled":
            factors.append("克烈前期2v2反打强，留意上马怒气与打野位置")
        elif ally_mid_prof.champ_id == "Galio":
            factors.append("加里奥W减伤+E撤退较稳，但被绕后仍需谨慎")

    flash_available = (
        hud.own_flash_ready
        if hud is not None
        else (ally_mid.has_flash if ally_mid else True)
    )
    if not flash_available:
        comp_modifier += 0.14
        factors.append("闪现冷却中或未带闪现，防Gank优先级大幅拉高")

    # 3) Mid lane overextension factor
    mid_depth = _mid_push_depth(ally_mid_track, minimap, ally_team)
    if mid_depth >= 0.62:
        pos_mult = 1.24
        factors.append("当前站位/兵线压过中线较深")
    elif mid_depth >= 0.52:
        pos_mult = 1.08
    elif mid_depth <= 0.38:
        pos_mult = 0.62
    else:
        pos_mult = 0.92

    # 4) Early clear timing spike (2:45 - 3:45), Lv6 spike & Tab item/KDA snowballs
    timing_bonus = 0.0
    if enemy_jg and not enemy_jg.is_dead:
        jg_prof = get_champion_profile(enemy_jg.champ_id, "JUNGLE")
        if jg_prof.early_gank_time - 5.0 <= t <= 225.0 and combined_ganker > 0.25:
            timing_bonus += 0.08
            factors.append("处于打野首轮刷野结束高发抓中窗口")
        if enemy_jg.level >= 6 and jg_prof.level6_spike >= 0.85 and combined_ganker > 0.30:
            timing_bonus += 0.08
            factors.append(f"敌方打野{enemy_jg.zh_name}已到6级，大招强抓威胁大")
        if combined_ganker > 0.25 and (
            (enemy_jg.kills - enemy_jg.deaths) >= 3
            or (ally_mid is not None and enemy_jg.completed_items > ally_mid.completed_items)
        ):
            timing_bonus += 0.08
            factors.append(
                f"Tab面板显示敌方打野{enemy_jg.zh_name}发育偏肥({enemy_jg.kills}/{enemy_jg.deaths}, {enemy_jg.completed_items}件成装)，被抓容错低"
            )
    if enemy_mid and not enemy_mid.is_dead and ally_mid is not None and combined_ganker > 0.22:
        if enemy_mid.completed_items > ally_mid.completed_items or (enemy_mid.level - ally_mid.level) >= 2:
            timing_bonus += 0.06
            factors.append(
                f"敌方中单{enemy_mid.zh_name}等级/成装领先(Lv.{enemy_mid.level}, {enemy_mid.completed_items}件成装)，慎防被留人击杀"
            )

    # 5) Ally Jungler countergank cover
    ally_jg_side = "CENTER"
    cover_reduction = 0.0
    if ally_jg and not ally_jg.is_dead and ally_jg_track and ally_jg_track.visible:
        if ally_jg_track.x is not None and ally_jg_track.y is not None:
            ally_dist = math.hypot(ally_jg_track.x - MID_CENTER[0], ally_jg_track.y - MID_CENTER[1])
            ally_jg_side = _side_of_mid(ally_jg_track.x, ally_jg_track.y)
            if ally_dist < 0.28:
                ally_jg_hud = hud.get_teammate_by_role("JUNGLE") if hud is not None else None
                side_zh = "上半区" if ally_jg_side == "TOP" else "下半区"
                if ally_jg_hud is not None and ally_jg_hud.confidence > 0 and ally_jg_hud.hp_ratio < 0.42:
                    cover_reduction = 0.03
                    factors.append(f"我方打野{ally_jg.zh_name}虽在{side_zh}但血量偏低({int(ally_jg_hud.hp_ratio*100)}%)，反蹲能力有限")
                else:
                    cover_reduction = 0.16
                    factors.append(f"我方打野{ally_jg.zh_name}在{side_zh}附近可反蹲")

    # Final probability in [0, 99]
    raw_prob = (combined_ganker * comp_modifier * pos_mult) + timing_bonus - cover_reduction
    # Pre-minions guard
    if t < 110.0:
        raw_prob *= 0.25
    rule_prob_pct = max(2.0, min(98.0, raw_prob * 100.0))

    # Calibrate with Pro-Esports v3 XGBoost-GPU + LightGBM Spatio-Temporal Ensemble
    # Hard physical guardrails:
    # - Never run ML gank inflation pre-1:55, when enemy JG is dead, or when enemy JG is CONFIRMED FAR AWAY (e.g. showing Top/Bot/Base)
    #   and enemy Support is not actively threatening Mid!
    pro_ml = get_pro_ml_models()
    ap_cfg = get_adaptive_params()
    ejg_alive = bool(enemy_jg is not None and not enemy_jg.is_dead)
    if pro_ml.loaded and t >= 115.0 and ejg_alive and not (ejg_confirmed_far and sup_threat < 0.35):
        ml_gank = pro_ml.predict_gank_probability(
            game_state,
            minimap,
            mid_depth,
            hud=hud,
            wave_clock=wave_clock,
            hp_drop_5s=hp_drop_5s,
        )
        if ml_gank is not None:
            w_ml = float(ap_cfg.gank_ml_weight)
            cap = float(ap_cfg.gank_ml_delta_cap)
            blended = (1.0 - w_ml) * rule_prob_pct + w_ml * ml_gank
            # Asymmetric safety cap: preserve extreme textbook gank traps (rule >= 82%) while letting
            # the 34-feature XGB+LGB ensemble freely filter noise on moderate/ambiguous frames!
            down_cap = min(cap, 24.0) if rule_prob_pct >= 82.0 else cap
            delta = max(-down_cap, min(cap, blended - rule_prob_pct))
            rule_prob_pct += delta
            if abs(delta) >= 5.0:
                factors.append(f"职业赛双模型集成校准被抓风险({int(ml_gank)}%)")

    # Physical floor: if enemy JG is CURRENTLY VISIBLE right next to Mid (<0.23), NEVER suppress below HIGH!
    if (
        enemy_jg is not None
        and not enemy_jg.is_dead
        and enemy_jg_track is not None
        and enemy_jg_track.visible
        and enemy_jg_track.x is not None
        and enemy_jg_track.y is not None
        and t >= 115.0
        and math.hypot(enemy_jg_track.x - MID_CENTER[0], enemy_jg_track.y - MID_CENTER[1]) < 0.23
    ):
        rule_prob_pct = max(rule_prob_pct, max(58.0, float(ap_cfg.gank_high_threshold) + 3.0))

    # Enemy Fog-of-War Jungle Path & Arrival ETA Estimator
    # Skip scary ETA if enemy JG is confirmed far away or last seen inside Enemy Base (recalling/respawning)!
    if enemy_jg is not None and not enemy_jg.is_dead and not ejg_confirmed_far and t >= 130.0:
        jg_tr_eta = minimap.champions.get(enemy_jg.champ_id)
        if (
            jg_tr_eta is not None
            and not jg_tr_eta.visible
            and jg_tr_eta.zone != "ENEMY_BASE"
            and jg_tr_eta.last_seen_x is not None
            and jg_tr_eta.last_seen_y is not None
        ):
            miss_s = jg_tr_eta.missing_seconds(t)
            dist_from_last = math.hypot(jg_tr_eta.last_seen_x - MID_CENTER[0], jg_tr_eta.last_seen_y - MID_CENTER[1])
            eta_sec = max(0.0, (dist_from_last - 0.11) / MAP_SPEED_PER_SEC - miss_s)
            eta_side = _zone_to_zh(jg_tr_eta.zone, _side_of_mid(jg_tr_eta.last_seen_x, jg_tr_eta.last_seen_y))
            if 0.0 < eta_sec <= 14.0:
                factors.append(f"野区路径推演：{enemy_jg.zh_name}预计约{int(math.ceil(eta_sec))}s可从{eta_side}抵达中路")
            elif eta_sec <= 0.0 and miss_s <= 32.0:
                phase_tag = "首轮刷野/河蟹窗" if 165.0 <= t <= 225.0 else ("二轮野区刷新窗" if 255.0 <= t <= 310.0 else "迷雾绕后窗")
                factors.append(f"野区路径推演：{enemy_jg.zh_name}已进入{eta_side}{phase_tag}（可随时现身）")

    # Apply subtle matchup gank nuance when enemy Mid is alive and gankers aren't confirmed far
    if ally_mid and enemy_mid and not enemy_mid.is_dead and combined_ganker > 0.22 and not ejg_confirmed_far:
        mg = get_matchup_guide(ally_mid.champ_id, enemy_mid.champ_id)
        if mg is not None and abs(mg.gank_risk_bias) >= 2.0:
            rule_prob_pct += mg.gank_risk_bias * 0.5

    # Hard ceiling when enemy JG is confirmed far away and Support isn't threatening Mid: NEVER show MEDIUM/HIGH false alarm!
    if ejg_confirmed_far and sup_threat < 0.35:
        rule_prob_pct = min(rule_prob_pct, 22.0)

    prob_pct = round(max(2.0, min(98.0, rule_prob_pct)), 1)

    if prob_pct >= float(ap_cfg.gank_critical_threshold):
        level = "CRITICAL"
    elif prob_pct >= float(ap_cfg.gank_high_threshold):
        level = "HIGH"
    elif prob_pct >= 32.0:
        level = "MEDIUM"
    else:
        level = "LOW"

    # Compute side-specific danger for Lean-Side coaching!
    danger_top = 0.0
    danger_bot = 0.0
    if jg_side == "TOP":
        danger_top += jg_threat
    elif jg_side == "BOT":
        danger_bot += jg_threat
    else:
        danger_top += 0.5 * jg_threat
        danger_bot += 0.5 * jg_threat

    if sup_side == "TOP":
        danger_top += 0.8 * sup_threat
    elif sup_side == "BOT":
        danger_bot += 0.8 * sup_threat

    # Bias leaning toward ally jungler if nearby
    top_lean_score = danger_bot - danger_top + (0.20 if ally_jg_side == "TOP" else 0.0) - (0.20 if ally_jg_side == "BOT" else 0.0)
    if top_lean_score >= 0.14:
        lean_side = "TOP"
        lean_label = "靠上半区站位"
    elif top_lean_score <= -0.14:
        lean_side = "BOT"
        lean_label = "靠下半区站位"
    else:
        lean_side = "CENTER"
        lean_label = "站中线偏有视野一侧"

    primary_threat: Optional[str] = None
    threat_visible = False
    threat_zone_zh = ""
    if (not ejg_confirmed_far) and jg_threat >= sup_threat and jg_threat >= 0.25 and enemy_jg:
        primary_threat = f"敌方打野 {enemy_jg.zh_name}"
        if enemy_jg_track and enemy_jg_track.visible:
            threat_visible = True
            threat_zone_zh = _zone_to_zh(enemy_jg_track.zone, jg_side)
    elif sup_threat >= 0.25 and enemy_sup:
        primary_threat = f"敌方辅助 {enemy_sup.zh_name}"
        if enemy_sup_track and enemy_sup_track.visible:
            threat_visible = True
            threat_zone_zh = _zone_to_zh(enemy_sup_track.zone, sup_side)

    # Short voice-friendly callout (always synchronized with final level and actual visible/fog state)
    callout = build_gank_callout(
        level=level,
        lean_label=lean_label,
        primary_threat=primary_threat,
        enemy_jg_name=enemy_jg.zh_name if enemy_jg else None,
        enemy_sup_name=enemy_sup.zh_name if enemy_sup else None,
        jg_threat=jg_threat,
        sup_threat=sup_threat,
        threat_visible=threat_visible,
        threat_zone_zh=threat_zone_zh,
        spotted_far_text=spotted_far_text,
    )

    return GankAssessment(
        probability=prob_pct,
        level=level,
        lean_side=lean_side,
        lean_label=lean_label,
        primary_threat=primary_threat,
        danger_radius_top=round(min(1.0, danger_top), 2),
        danger_radius_bot=round(min(1.0, danger_bot), 2),
        factors=factors[:5],
        callout=callout,
    )
