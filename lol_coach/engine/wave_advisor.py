from __future__ import annotations

import math
from typing import List, Optional

from lol_coach.data.champions import get_champion_profile
from lol_coach.data.matchups import get_matchup_guide
from lol_coach.models import (
    BattlefieldState,
    GankAssessment,
    GameState,
    HUDSnapshot,
    MinimapSnapshot,
    RoamOpportunity,
    WaveClockState,
    WaveDecision,
)


def evaluate_wave_decision(
    game_state: GameState,
    minimap: MinimapSnapshot,
    wave_clock: WaveClockState,
    gank: GankAssessment,
    best_roam: Optional[RoamOpportunity],
    hud: Optional[HUDSnapshot] = None,
    battlefield: Optional[BattlefieldState] = None,
) -> WaveDecision:
    """Decide per-wave Mid-lane wave management: HARD_PUSH / SLOW_PUSH / FREEZE_HOLD / CRASH_RECALL / CRASH_ROAM / PLAY_SAFE."""
    t = game_state.game_time
    vitals = game_state.active_vitals
    ally_mid = game_state.active_player()
    enemy_mid = game_state.get_by_role("CHAOS" if game_state.ally_team == "ORDER" else "ORDER", "MIDDLE")

    ally_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Ahri", "MIDDLE")
    enemy_prof = get_champion_profile(enemy_mid.champ_id, "MIDDLE") if enemy_mid else get_champion_profile("Orianna", "MIDDLE")

    w_num = wave_clock.wave_number
    is_cannon = wave_clock.is_cannon_wave
    reasons: List[str] = []

    # 0) Pre-minions
    if wave_clock.phase == "PRE_MINIONS":
        return WaveDecision(
            action="PLAY_SAFE",
            label="站河道视野位防入侵",
            urgency="LOW",
            wave_number=0,
            is_cannon_wave=False,
            reasons=["兵线尚未交汇，帮打野看河道入口或F6眼位"],
            callout="兵线未到，先站河道防入侵",
        )

    # 0b) Dead or currently inside own Fountain -> give crisp leave-base macro goal, never "控线防Gank"!
    mid_tr = minimap.champions.get(ally_mid.champ_id) if ally_mid else None
    in_fountain = False
    if mid_tr and mid_tr.visible and mid_tr.x is not None and mid_tr.y is not None:
        fx, fy = (0.06, 0.94) if game_state.ally_team == "ORDER" else (0.94, 0.06)
        in_fountain = math.hypot(mid_tr.x - fx, mid_tr.y - fy) <= 0.14
    if (ally_mid and ally_mid.is_dead) or in_fountain:
        if wave_clock.upcoming_objective and (wave_clock.seconds_to_objective or 999.0) <= 55.0:
            obj = wave_clock.upcoming_objective
            return WaveDecision(
                action="HARD_PUSH",
                label=f"出门直奔{obj}抢线",
                urgency="MEDIUM",
                wave_number=w_num,
                is_cannon_wave=is_cannon,
                reasons=[f"补给完毕立刻出门，{obj}即将刷新需要提前落位"],
                callout=f"出门直接往{obj}半区靠拢抢线",
            )
        if best_roam is not None and best_roam.recommended:
            return WaveDecision(
                action="CRASH_ROAM",
                label=f"出门联动抓{best_roam.lane_zh}",
                urgency="MEDIUM",
                wave_number=w_num,
                is_cannon_wave=is_cannon,
                reasons=[f"刚补给满状态，出门优先向{best_roam.lane_zh}半区靠拢"],
                callout=f"满状态出门，优先靠向{best_roam.lane_zh}打联动",
            )
        return WaveDecision(
            action="HARD_PUSH",
            label="泉水补给 · 出门接中线",
            urgency="LOW",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=["当前在泉水或复活中，买完装备直接出门接中路线权"],
            callout="买好装备直接出门接中路兵线",
        )

    # 1) Critical Gank Danger -> Do not overextend to push!
    if gank.level == "CRITICAL":
        reasons.append(f"被Gank概率高达{int(gank.probability)}%，强推极易阵亡")
        reasons.append(f"建议{gank.lean_label}，用技能安全补刀/修兵线")
        return WaveDecision(
            action="PLAY_SAFE",
            label="防抓控线 / 塔前修兵",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=f"第{w_num}波别强推，防抓为主，{gank.lean_label}",
        )

    # 2) Crash & Recall window (low HP/Mana or high unspent gold, especially on Cannon wave!)
    uses_mana = vitals.resource_type.upper() == "MANA"
    low_hp = vitals.hp_ratio < 0.45
    low_mana = uses_mana and vitals.resource_ratio < 0.27
    high_gold = vitals.current_gold >= (1200.0 if t < 600.0 else 1550.0)
    if (low_hp or low_mana or (high_gold and (is_cannon or wave_clock.next_wave_is_cannon))) and t >= 180.0:
        if low_hp:
            reasons.append(f"当前血量偏低（{int(vitals.hp_ratio * 100)}%），状态不佳")
        if low_mana:
            reasons.append(f"当前蓝量不足（{int(vitals.resource_ratio * 100)}%），继续对线易被压")
        if high_gold:
            reasons.append(f"身上已有{int(vitals.current_gold)}金币未转化战力")
        if is_cannon:
            reasons.append("当前是炮车波，推线进塔回城亏兵最少")
            callout = f"炮车波快推完直接回城补装，身上有{int(vitals.current_gold)}块"
        else:
            reasons.append("找机会把这波线推进塔后回城补状态")
            callout = "推完这波线准备回城补状态和装备"
        return WaveDecision(
            action="CRASH_RECALL",
            label="推线回城补装",
            urgency="HIGH" if (low_hp or is_cannon) else "MEDIUM",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=callout,
        )

    # 3) Upcoming Objective (Scuttle / Drake / Voidgrubs / Herald within 42s) -> Push for Mid Prio!
    if (
        wave_clock.upcoming_objective is not None
        and wave_clock.seconds_to_objective is not None
        and -8.0 <= wave_clock.seconds_to_objective <= 42.0
        and gank.probability < 68.0
    ):
        obj = wave_clock.upcoming_objective
        sec = max(0, int(wave_clock.seconds_to_objective))
        reasons.append(f"{obj}将在约{sec}秒后刷新/开打，中路线权最关键")
        if is_cannon:
            reasons.append("本波为炮车波，推进去能争取更长河道支援时间")
        return WaveDecision(
            action="HARD_PUSH",
            label=f"强推抢{obj}线权",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=f"{obj}快刷了，这波立刻快推抢中路线权",
        )

    # 4) High-value Side-Lane Roam window -> Crash & Roam!
    if best_roam is not None and best_roam.recommended and gank.probability < 65.0:
        reasons.append(f"抓{best_roam.lane_zh}评分高达{int(best_roam.score)}分")
        reasons.extend(best_roam.reasons[:2])
        return WaveDecision(
            action="CRASH_ROAM",
            label=f"快推游走抓{best_roam.lane_zh}",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=best_roam.callout or f"快推完这波线去抓{best_roam.lane_zh}",
        )

    # 5) Enemy Mid is dead -> Hard Push for plate / reset / deep vision
    if enemy_mid and enemy_mid.is_dead:
        reasons.append(f"敌方中单{enemy_mid.zh_name}阵亡，立刻推线进塔让对手亏兵")
        reasons.append("推进后视血量蓝量选择吃镀层、做深眼或回城")
        return WaveDecision(
            action="HARD_PUSH",
            label="强推进塔吃镀层/回城",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout="对面中单阵亡，快推线进塔让对手亏兵",
        )

    # 6) Elevated Gank Risk -> Freeze / Hold near our side of river!
    #    Under DEFEND_COMEBACK battlefield regime, trigger defensive discipline earlier (>= 42%)!
    if gank.level == "HIGH" or (
        battlefield is not None
        and battlefield.wave_bias == "SAFE_CONTROL"
        and gank.probability >= 42.0
    ):
        reasons.append(f"被Gank概率{int(gank.probability)}%，把兵线控在河道己方一侧")
        if battlefield is not None and battlefield.wave_bias == "SAFE_CONTROL":
            reasons.append(f"当前处于「{battlefield.regime_zh}」态势，优先稳健控线止损防扩大劣势")
        else:
            reasons.append(f"保持{gank.lean_label}，不要交关键位移技能推线")
        return WaveDecision(
            action="FREEZE_HOLD",
            label="逆风稳健控线防抓" if (battlefield and battlefield.wave_bias == "SAFE_CONTROL") else "控线防 Gank",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=f"第{w_num}波建议控线防抓，{gank.lean_label}",
        )

    # 6b) Tab Scoreboard matchup deficit guard: if enemy mid is far ahead in items/levels, avoid over-pushing!
    if (
        ally_mid is not None
        and enemy_mid is not None
        and not enemy_mid.is_dead
        and (
            enemy_mid.completed_items > ally_mid.completed_items
            or (enemy_mid.level - ally_mid.level) >= 2
        )
        and gank.level != "LOW"
    ):
        reasons.append(
            f"敌方中单{enemy_mid.zh_name}装备/等级领先(Lv.{enemy_mid.level}, {enemy_mid.completed_items}件成装)"
        )
        reasons.append("先控线稳健发育或等打野/补出关键成装后再强行换血")
        return WaveDecision(
            action="FREEZE_HOLD",
            label="对位劣势 · 控线稳发育",
            urgency="MEDIUM",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=f"对面中单领先装备或等级，第{w_num}波稳健控线防单杀",
        )

    # 7) Early wave 1-2 Lv2 push vs Wave 3 cannon bounce (informed by Champion Matchup KB!)
    if w_num in (1, 2):
        mg = get_matchup_guide(ally_mid.champ_id, enemy_mid.champ_id) if (ally_mid and enemy_mid) else None
        has_early_prio = (
            (mg.lane_prio_bias >= 0.05)
            if (mg is not None and mg.source == "explicit")
            else (ally_prof.waveclear >= enemy_prof.waveclear - 0.05)
        )
        if has_early_prio:
            reasons.append("前两波对位线权占优，优先抢二级压制换血")
            if mg is not None:
                reasons.append(f"对位要点：{mg.lv1_3_plan}")
            return WaveDecision(
                action="HARD_PUSH",
                label="抢线权争二级",
                urgency="MEDIUM",
                wave_number=w_num,
                is_cannon_wave=is_cannon,
                reasons=reasons,
                callout=f"第{w_num}波主动推线抢二级线权",
            )
        reasons.append("对手前期对位压制/清线更强，先稳健修兵吃经验防被消耗")
        if mg is not None:
            reasons.append(f"对位要点：{mg.lv1_3_plan}")
        return WaveDecision(
            action="FREEZE_HOLD",
            label="稳健修线等三级",
            urgency="LOW",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout="前期对手手长或推线快，先稳健控线吃经验",
        )

    # 7b) High skirmish-power Mid (Kled / Pantheon / Galio): push for river 2v2 when ally JG is nearby & healthy!
    ally_jg = game_state.get_by_role(game_state.ally_team, "JUNGLE")
    ally_jg_hud = hud.get_teammate_by_role("JUNGLE") if hud is not None else None
    ally_jg_healthy = not (ally_jg_hud is not None and ally_jg_hud.confidence > 0 and ally_jg_hud.hp_ratio < 0.42)
    if ally_prof.skirmish_power >= 0.82 and ally_jg and not ally_jg.is_dead and ally_jg_healthy and gank.probability < 62.0:
        jg_tr = minimap.champions.get(ally_jg.champ_id)
        if jg_tr and jg_tr.visible and jg_tr.x is not None and jg_tr.y is not None:
            dist_jg = math.hypot(jg_tr.x - 0.5, jg_tr.y - 0.5)
            if dist_jg < 0.30 and jg_tr.zone in ("TOP_RIVER", "BOT_RIVER", "TOP_JG", "BOT_JG"):
                side_zh = "上河道" if (jg_tr.x + jg_tr.y) < 1.0 else "下河道"
                reasons.append(f"{ally_prof.zh_name}前期中野2v2极强，我方打野{ally_jg.zh_name}已在{side_zh}")
                reasons.append("立刻抢推中线拿先手，随时支援野区小规模团战")
                return WaveDecision(
                    action="HARD_PUSH",
                    label=f"抢推线联动{side_zh}2v2",
                    urgency="HIGH",
                    wave_number=w_num,
                    is_cannon_wave=is_cannon,
                    reasons=reasons,
                    callout=f"{ally_prof.zh_name}立刻抢推中线，靠向{side_zh}配合{ally_jg.zh_name}打架",
                )

    # 7c) Semi-global Lv6 Mid (Pantheon / Kled / Galio): push & hover river ONLY when R is learned & ready!
    r_state = hud.abilities.get("R") if hud is not None else None
    r_blocked = bool(r_state is not None and r_state.status in ("UNLEARNED", "ON_COOLDOWN"))
    if ally_mid and game_state.is_ult_learned() and ally_prof.semi_global_ult and not r_blocked and gank.level in ("LOW", "MEDIUM"):
        verb = ally_prof.ult_verb or "半图大招支援"
        reasons.append(f"{ally_prof.zh_name}已到6级，核心节奏是推完线消失进河道找{verb}机会")
        reasons.append("不要在中路纯发育对刷，利用线权把压力辐射到边路")
        return WaveDecision(
            action="HARD_PUSH",
            label=f"推线进河道找{verb}节奏",
            urgency="MEDIUM",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=f"{ally_prof.zh_name}快推完第{w_num}波线进河道，随时准备{verb}边路",
        )

    # 8) Safe state: adapt dynamically to Battlefield Regime (SNOWBALL push vs SAFE control)
    if battlefield is not None and battlefield.wave_bias == "PUSH_TEMPO" and gank.level == "LOW":
        reasons.append(f"当前处于「{battlefield.regime_zh}」态势，主动快推拿线权入侵/做深眼辐射边路")
        if battlefield.carry_lane_zh:
            reasons.append(f"推进后优先向{battlefield.carry_lane_zh}一侧靠拢联动")
        return WaveDecision(
            action="HARD_PUSH",
            label="顺风快推压视野/联动",
            urgency="MEDIUM",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=f"顺风局第{w_num}波快推拿线权，进野区做深眼或辐射边路",
        )

    if is_cannon:
        reasons.append("当前为炮车波且风险可控，可快推线进塔做河道眼或找游走窗口")
        return WaveDecision(
            action="HARD_PUSH",
            label="炮车波推线做视野/游走",
            urgency="MEDIUM",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=f"第{w_num}波炮车线，可以推完去做河道眼或游走",
        )

    if minimap.waves.mid <= 0.45 and gank.level == "LOW":
        reasons.append("当前中路安全且兵线靠己方，慢推囤两波线再推进塔")
        reasons.append("推进后可获得完整河道视野或游走节奏")
        return WaveDecision(
            action="SLOW_PUSH",
            label="慢推囤线建立节奏",
            urgency="LOW",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=f"第{w_num}波安全，慢推囤线准备下波进塔",
        )

    reasons.append("局势平稳，根据对手换血意图保持河道中线附近控线")
    return WaveDecision(
        action="FREEZE_HOLD",
        label="中线稳健控线换血",
        urgency="LOW",
        wave_number=w_num,
        is_cannon_wave=is_cannon,
        reasons=reasons,
        callout=f"第{w_num}波稳健控线补刀，留意小地图打野动向",
    )
