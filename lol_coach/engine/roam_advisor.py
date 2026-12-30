from __future__ import annotations

import math
from typing import List, Tuple

from lol_coach.data.champions import get_champion_profile
from lol_coach.models import (
    GameState,
    MinimapSnapshot,
    PlayerInfo,
    RoamOpportunity,
    WaveClockState,
)


def _lane_enemy_overextension(
    enemies: List[PlayerInfo],
    minimap: MinimapSnapshot,
    lane: str,
    ally_team: str,
) -> Tuple[bool, float, str]:
    """Check if enemy Top or Bot laners are pushed past river into our half of the map.

    Returns (is_overextended, severity_0_to_1, detail_reason).
    """
    wave_pos = minimap.waves.top if lane == "TOP" else minimap.waves.bot
    # wave_pos < 0.44 means enemy pushed past center toward our tower!
    wave_over = max(0.0, (0.48 - wave_pos) / 0.35)

    champ_over = 0.0
    spotted_deep = False
    for e in enemies:
        if e.is_dead:
            continue
        tr = minimap.champions.get(e.champ_id)
        if not tr or not tr.visible or tr.x is None or tr.y is None:
            continue
        # Convert champion coordinates along TOP or BOT lane to ally-relative [0..1]
        if lane == "TOP":
            order_prog = 0.5 * (0.84 - tr.y) / 0.75 if tr.x < tr.y else 0.5 + 0.5 * (tr.x - 0.09) / 0.75
        else:
            order_prog = 0.5 * (tr.x - 0.16) / 0.75 if tr.y > tr.x else 0.5 + 0.5 * (0.91 - tr.y) / 0.75
        ally_prog = order_prog if ally_team == "ORDER" else (1.0 - order_prog)
        if ally_prog < 0.46:
            spotted_deep = True
            champ_over = max(champ_over, min(1.0, (0.50 - ally_prog) / 0.30))

    severity = max(champ_over, wave_over * 0.85)
    is_over = spotted_deep or wave_pos <= 0.40
    lane_zh = "上路" if lane == "TOP" else "下路"
    if spotted_deep:
        return True, min(1.0, severity), f"敌方{lane_zh}英雄已压过河道站位偏深"
    if wave_pos <= 0.40:
        return True, min(1.0, severity), f"{lane_zh}兵线压在我方半区，敌方容易露破绽"
    return False, min(1.0, severity), ""


def _evaluate_lane(
    lane: str,
    game_state: GameState,
    minimap: MinimapSnapshot,
    wave_clock: WaveClockState,
) -> RoamOpportunity:
    lane_zh = "上路" if lane == "TOP" else "下路"
    ally_team = game_state.ally_team
    enemy_team = "CHAOS" if ally_team == "ORDER" else "ORDER"

    ally_mid = game_state.active_player()
    ally_jg = game_state.get_by_role(ally_team, "JUNGLE")
    enemy_jg = game_state.get_by_role(enemy_team, "JUNGLE")
    enemy_mid = game_state.get_by_role(enemy_team, "MIDDLE")

    target_roles = ("TOP",) if lane == "TOP" else ("BOTTOM", "UTILITY")
    ally_laners = [p for p in game_state.allies() if p.role in target_roles and not p.is_dead]
    enemy_laners = [p for p in game_state.enemies() if p.role in target_roles and not p.is_dead]

    reasons: List[str] = []

    if not enemy_laners or not ally_laners:
        return RoamOpportunity(
            lane=lane,
            lane_zh=lane_zh,
            score=10.0,
            recommended=False,
            enemy_overextended=False,
            ally_jg_nearby=False,
            reasons=[f"{lane_zh}对线人数不齐，暂不建议强抓"],
        )

    score = 18.0

    # 1) Enemy side-lane overextension (up to +34 pts)
    overextended, over_sev, over_reason = _lane_enemy_overextension(
        enemy_laners, minimap, lane, ally_team
    )
    score += over_sev * 34.0
    if over_reason:
        reasons.append(over_reason)

    # 2) Ally jungler same-side synergy (+20 pts)
    ally_jg_nearby = False
    if ally_jg and not ally_jg.is_dead:
        jg_tr = minimap.champions.get(ally_jg.champ_id)
        if jg_tr and jg_tr.visible and jg_tr.x is not None and jg_tr.y is not None:
            same_half = (jg_tr.x + jg_tr.y < 1.0) if lane == "TOP" else (jg_tr.x + jg_tr.y > 1.0)
            if same_half:
                ally_jg_nearby = True
                score += 20.0
                reasons.append(f"我方打野{ally_jg.zh_name}在{lane_zh}半区，可联动多打少")

    # 3) Enemy jungler confirmed on opposite side or dead (+12 pts)
    if enemy_jg:
        if enemy_jg.is_dead:
            score += 12.0
            reasons.append("敌方打野已阵亡，抓边无反蹲风险")
        else:
            ejg_tr = minimap.champions.get(enemy_jg.champ_id)
            if ejg_tr and ejg_tr.visible and ejg_tr.x is not None and ejg_tr.y is not None:
                opp_half = (ejg_tr.x + ejg_tr.y > 1.02) if lane == "TOP" else (ejg_tr.x + ejg_tr.y < 0.98)
                if opp_half:
                    score += 12.0
                    reasons.append(f"敌方打野{enemy_jg.zh_name}在另一半区露头，抓{lane_zh}安全")

    # 4) Mid lane tempo / wave state (+16 pts or -18 penalty)
    if enemy_mid and enemy_mid.is_dead:
        score += 14.0
        reasons.append("敌方中单阵亡，拥有完整游走时间窗")
    if minimap.waves.mid >= 0.62:
        score += 10.0
        reasons.append("中路兵线已推进，游走亏兵少")
    elif wave_clock.is_cannon_wave:
        score += 6.0
    elif minimap.waves.mid <= 0.35:
        score -= 18.0
        reasons.append("中路兵线被压在己方塔下，先清线再动")

    # 5) Comp setup: ally CC + ally Mid roam affinity vs enemy escape mobility
    mid_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Ahri", "MIDDLE")
    ally_cc = max(get_champion_profile(p.champ_id, p.role).cc_setup for p in ally_laners)
    enemy_mob = sum(get_champion_profile(p.champ_id, p.role).mobility for p in enemy_laners) / len(enemy_laners)
    comp_pts = (mid_prof.roam_affinity * 8.0) + (ally_cc * 8.0) - (enemy_mob * 6.0)
    score += comp_pts
    if ally_cc >= 0.80:
        reasons.append(f"己方{lane_zh}控制稳定，配合击杀率高")

    # 5b) Semi-global Lv6 Ult spike (Pantheon / Kled / Galio / TwistedFate / Taliyah)
    has_semi_global_lv6 = bool(
        ally_mid and ally_mid.level >= 6 and mid_prof.semi_global_ult
    )
    if has_semi_global_lv6:
        score += 14.0
        verb = mid_prof.ult_verb or "半图大招支援"
        reasons.append(f"{mid_prof.zh_name}已到6级，进河道即可{verb}{lane_zh}，无需走完全程")
        # Galio excels especially at counter-engaging/protecting ally JG or lane skirmishes
        if mid_prof.champ_id == "Galio" and ally_jg_nearby:
            score += 6.0
            reasons.append("加里奥大招可远距保护我方打野打联动反手")
        # Kled & Pantheon excel at diving/forcing when ally JG is on the same side
        if mid_prof.champ_id in ("Kled", "Pantheon") and ally_jg_nearby and overextended:
            score += 5.0
            reasons.append(f"{mid_prof.zh_name}配合打野极易强开/越塔击杀")

    # 6) Own health / early game guardrails
    hp_threshold = 0.42 if mid_prof.champ_id == "Kled" else 0.50
    if game_state.active_vitals.hp_ratio < hp_threshold:
        score -= 24.0
        reasons.append("自身血量偏低，不建议强行游走")
    if game_state.game_time < 195.0:
        score -= 20.0

    # Extra reward if objective is spawning on that exact side soon
    if wave_clock.upcoming_objective == "小龙" and lane == "BOT":
        score += 8.0
    elif wave_clock.upcoming_objective in ("巢虫", "峡谷先锋") and lane == "TOP":
        score += 8.0

    final_score = round(max(0.0, min(100.0, score)), 1)
    # Semi-global Lv6 champs can also act cleanly when mid wave is pushed & enemy is slightly forward
    recommended = final_score >= 66.0 and (
        overextended or ally_jg_nearby or (has_semi_global_lv6 and minimap.waves.mid >= 0.62)
    )

    callout = ""
    if recommended:
        wave_prefix = "推完这波炮车线" if wave_clock.is_cannon_wave else "快推完这波中线"
        if has_semi_global_lv6 and mid_prof.ult_verb:
            if ally_jg_nearby:
                callout = f"{mid_prof.zh_name}6级有大！{wave_prefix}去河道直接{mid_prof.ult_verb}{lane_zh}，配合打野多打少"
            else:
                callout = f"{mid_prof.zh_name}6级有大！{wave_prefix}进河道直接{mid_prof.ult_verb}{lane_zh}"
        elif ally_jg_nearby and overextended:
            callout = f"{wave_prefix}直接去抓{lane_zh}！敌方压深且我方打野也在同半区"
        elif ally_jg_nearby:
            callout = f"{wave_prefix}靠向{lane_zh}，配合我方打野打多打少"
        else:
            callout = f"{wave_prefix}去抓{lane_zh}，敌方站位过深"

    return RoamOpportunity(
        lane=lane,
        lane_zh=lane_zh,
        score=final_score,
        recommended=recommended,
        enemy_overextended=overextended,
        ally_jg_nearby=ally_jg_nearby,
        reasons=reasons[:4],
        callout=callout,
    )


def evaluate_roam_opportunities(
    game_state: GameState,
    minimap: MinimapSnapshot,
    wave_clock: WaveClockState,
) -> Tuple[RoamOpportunity, RoamOpportunity]:
    top_opp = _evaluate_lane("TOP", game_state, minimap, wave_clock)
    bot_opp = _evaluate_lane("BOT", game_state, minimap, wave_clock)
    return top_opp, bot_opp
