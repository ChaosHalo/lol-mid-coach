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


def _evaluate_mid_late_macro(
    game_state: GameState,
    minimap: MinimapSnapshot,
    wave_clock: WaveClockState,
    gank: GankAssessment,
    best_roam: Optional[RoamOpportunity],
    hud: Optional[HUDSnapshot] = None,
    battlefield: Optional[BattlefieldState] = None,
) -> WaveDecision:
    """Dedicated Mid/Late-Game (>=14:00 or >=3 towers down) macro decision engine.

    Replaces laning-phase '控线/吃镀层' with true macro calls:
    Numbers-advantage Baron/Push, Man-down Base Defense, Baron Buff Siege,
    Major Objective Staging (Baron/Elder/Soul/Drake), and 1-3-1 Side-Lane Split Assignment.
    """
    t = game_state.game_time
    vitals = game_state.active_vitals
    ally_mid = game_state.active_player()
    ally_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Pantheon", "MIDDLE")
    w_num = wave_clock.wave_number
    is_cannon = wave_clock.is_cannon_wave
    reasons: List[str] = []

    ally_alive = sum(1 for p in game_state.allies() if not p.is_dead)
    enemy_alive = sum(1 for p in game_state.enemies() if not p.is_dead)
    enemy_dead = max(0, len(game_state.enemies()) - enemy_alive)
    ally_dead = max(0, len(game_state.allies()) - ally_alive)
    alive_diff = ally_alive - enemy_alive

    # 1) Critical collapse danger -> escape immediately!
    if gank.level == "CRITICAL":
        reasons.extend((gank.factors or [])[:2] or ["敌方多人消失防抓单，立刻撤回己方视野区"])
        return WaveDecision(
            action="PLAY_SAFE",
            label="防多包一 · 立刻后撤脱战",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=gank.callout or "敌方多人消失防抓单，立刻后撤靠队友！",
        )

    # 2) Numbers Advantage Power Play (enemy down >= 2 and we outnumber by >= 2)!
    if enemy_dead >= 2 and alive_diff >= 2 and ally_alive >= 3:
        baron_up = bool(t >= 1195.0 and (game_state.next_baron_time is None or game_state.next_baron_time <= t + 12.0))
        drake_up = bool(game_state.next_drake_time is not None and game_state.next_drake_time <= t + 15.0)
        if enemy_dead >= 3 and t >= 1080.0 and (minimap.waves.mid >= 0.55 or game_state.enemy_towers >= 5 or game_state.ally_towers >= 5):
            return WaveDecision(
                action="SIEGE_PUSH",
                label="敌方重创 · 抱团直推高地/一波",
                urgency="HIGH",
                wave_number=w_num,
                is_cannon_wave=is_cannon,
                reasons=[f"敌方阵亡{enemy_dead}人（我方{ally_alive}v{enemy_alive}），趁复活读秒直接推高地或水晶"],
                callout=f"敌方阵亡{enemy_dead}人！全员抱团推兵线直捣高地！",
            )
        if baron_up:
            return WaveDecision(
                action="OBJECTIVE_BARON",
                label="敌方减员 · 直接逼/打大龙",
                urgency="HIGH",
                wave_number=w_num,
                is_cannon_wave=is_cannon,
                reasons=[f"我方{ally_alive}v{enemy_alive}人数大优且大龙在坑，立刻转大龙或逼敌方残员送头"],
                callout=f"敌方阵亡{enemy_dead}人，立刻集结大龙坑直接打大龙！",
            )
        if drake_up:
            max_d = max(game_state.ally_dragons, game_state.enemy_dragons)
            d_lbl = "远古龙" if max_d >= 4 else ("龙魂" if max_d == 3 else "小龙")
            return WaveDecision(
                action="OBJECTIVE_DRAKE",
                label=f"敌方减员 · 顺势拿{d_lbl}/推塔",
                urgency="HIGH",
                wave_number=w_num,
                is_cannon_wave=is_cannon,
                reasons=[f"我方{ally_alive}v{enemy_alive}人数大优，顺势拿下{d_lbl}并推进中塔"],
                callout=f"敌方减员，顺势拿下{d_lbl}扩大胜势！",
            )
        return WaveDecision(
            action="SIEGE_PUSH",
            label="多打少优势 · 趁机推塔/掠夺野区",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=[f"敌方阵亡{enemy_dead}人（{ally_alive}v{enemy_alive}），立刻带线破外塔/二塔并做深眼"],
            callout=f"多打少优势({ally_alive}v{enemy_alive})，立刻抱团推塔并掠夺敌方野区资源！",
        )

    # 3) Numbers Disadvantage Survival (ally down >= 2 and outnumbered by >= 2)
    if ally_dead >= 2 and alive_diff <= -2:
        return WaveDecision(
            action="DEFEND_BASE",
            label="我方减员 · 守塔清线绝不接团",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=[f"我方阵亡{ally_dead}人（{ally_alive}v{enemy_alive}），严禁脸探野区或接人数劣势团", "回防塔下远程清线拖队友复活"],
            callout=f"我方减员({ally_alive}v{enemy_alive})，立刻守塔安全清线拖复活，绝不接团！",
        )

    # 4) Baron Buff Power Play (Ally vs Enemy)
    if game_state.enemy_has_baron_buff():
        return WaveDecision(
            action="DEFEND_BASE",
            label="敌方大龙推进 · 守塔优先清炮车",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=["敌方持有大龙 Buff，守高地优先集火清掉强化炮车，防被强开越塔"],
            callout="敌方大龙推进中，守塔优先清炮车，别在野区被抓单！",
        )
    if game_state.ally_has_baron_buff():
        return WaveDecision(
            action="SIEGE_PUSH",
            label="大龙 Buff 推进 · 带兵破二塔/高地",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=["我方持有大龙 Buff，跟着强化兵线同步推进分路或抱团拆塔，不要盲目刷野浪费 Buff"],
            callout="我方大龙 Buff 在身，立刻带强化兵线推进拆塔破高地！",
        )

    # 5) Major Objective Contest Window (Baron / Elder / Soul / Drake / Herald within 55s)
    obj = wave_clock.upcoming_objective
    obj_sec = wave_clock.seconds_to_objective
    if obj in ("大龙", "远古龙", "龙魂团", "小龙", "峡谷先锋") and obj_sec is not None and -15.0 <= obj_sec <= 55.0:
        sec_i = max(0, int(obj_sec))
        act = "OBJECTIVE_BARON" if obj in ("大龙", "峡谷先锋") else "OBJECTIVE_DRAKE"
        return WaveDecision(
            action=act,
            label=f"抢中线抱团 · 提前落位{obj}",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=[
                f"{obj}还有约{sec_i}秒刷新/可开打，先清中路兵线抢先手进河道布控视野",
                "全员提前 30 秒落位龙坑草丛，别在远端单带脱节",
            ],
            callout=f"{obj}还有{sec_i}秒，立刻清完中线向龙坑抱团抢先手！",
        )

    # 6) Pre-Objective Reset / High Unspent Gold (turn 1650+ gold into items BEFORE next fight!)
    low_hp = vitals.hp_ratio < 0.45
    high_gold = vitals.current_gold >= 1650.0
    if low_hp or high_gold:
        if low_hp:
            reasons.append(f"当前血量偏低（{int(vitals.hp_ratio*100)}%），残血滞留极易送节奏")
        if high_gold:
            reasons.append(f"身上积攒{int(vitals.current_gold)}金币未转化成装，打团前必须回城补装备和真眼")
        return WaveDecision(
            action="CRASH_RECALL",
            label="推完安全线回城补大件/真眼",
            urgency="HIGH" if low_hp else "MEDIUM",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=reasons,
            callout=f"身上有{int(vitals.current_gold)}块，清完这波安全线立刻回城补装和真眼",
        )

    # 7) High-value Mid/Late Pick-Off or Teamfight Reinforcement Window
    if best_roam is not None and best_roam.recommended and gank.probability < 65.0:
        return WaveDecision(
            action="CRASH_ROAM",
            label=f"靠向{best_roam.lane_zh}抓单/支援团战",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=list(best_roam.reasons[:3]),
            callout=best_roam.callout or f"立刻靠向{best_roam.lane_zh}支援打多打少！",
        )

    # 8) Elevated Collapse Risk while Split-Pushing -> Back off safely & group!
    if gank.level == "HIGH":
        return WaveDecision(
            action="PLAY_SAFE",
            label="边带防抓单 · 收完安全线立刻靠团",
            urgency="HIGH",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=(gank.factors or [])[:2] + ["中后期别在无视野深线强推，收完线立刻回撤靠队友"],
            callout=gank.callout or "敌方多人消失防抓单，收完线立刻后撤靠队友！",
        )

    # 9) Pro 1-3-1 Side-Lane Split-Push Assignment vs Mid Group-Up!
    #    Decide optimal side lane based on next major objective + TP / semi-global R mobility.
    r_state = hud.abilities.get("R") if hud is not None else None
    has_global_join = bool(
        (ally_mid and ally_mid.has_teleport)
        or (
            ally_mid
            and game_state.is_ult_learned()
            and ally_prof.semi_global_ult
            and not (r_state is not None and r_state.status in ("UNLEARNED", "ON_COOLDOWN"))
        )
    )
    baron_soon = bool(
        t >= 1080.0
        and (game_state.next_baron_time is not None)
        and (game_state.next_drake_time is None or game_state.next_baron_time <= game_state.next_drake_time + 45.0)
    )
    # Cross-map split if we have TP / semi-global R (Pantheon/Kled/Galio); same-side lane if walking only!
    if baron_soon:
        split_lane = "BOT" if has_global_join else "TOP"
        split_reason = (
            "大龙节奏下带下路线牵制，随时靠大招/TP 支援大龙团"
            if has_global_join
            else "大龙节奏下带上线保持同半区距离，随时步行进大龙坑"
        )
    else:
        split_lane = "TOP" if has_global_join else "BOT"
        split_reason = (
            "小龙节奏下带上路线牵制，随时靠大招/TP 支援小龙团"
            if has_global_join
            else "小龙节奏下带下线保持同半区距离，随时进小龙河道"
        )

    # Override to urgent side-lane wave catch if a side wave is crashing into our tier-2 (< 0.36)!
    if minimap.waves.top <= 0.36 and minimap.waves.top <= minimap.waves.bot - 0.08:
        split_lane = "TOP"
        split_reason = "上路兵线已回推至我方半区，去收线补发育并把线带过河"
    elif minimap.waves.bot <= 0.36 and minimap.waves.bot < minimap.waves.top - 0.08:
        split_lane = "BOT"
        split_reason = "下路兵线已回推至我方半区，去收线补发育并把线带过河"

    split_zh = "上路" if split_lane == "TOP" else "下路"
    split_act = "SPLIT_TOP" if split_lane == "TOP" else "SPLIT_BOT"
    verb = ally_prof.ult_verb or "支援"
    if battlefield is not None and battlefield.regime == "DEFEND_COMEBACK":
        return WaveDecision(
            action=split_act,
            label=f"逆风收{split_zh}安全线 · 补发育防抓单",
            urgency="MEDIUM",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=[split_reason, "逆风局中后期不要无脑中路互耗，收完安全边线补关键成装"],
            callout=f"逆风去{split_zh}把安全兵线收完带过河，别过深防抓单",
        )

    return WaveDecision(
        action=split_act,
        label=f"{split_zh}边带牵制 → 随时{verb}靠团",
        urgency="MEDIUM",
        wave_number=w_num,
        is_cannon_wave=is_cannon,
        reasons=[
            split_reason,
            f"把{split_zh}兵线带过河道后立刻进野区做深眼或靠向中路找多打少",
        ],
        callout=f"中后期别全挤中路，去{split_zh}把线带过河再靠团找{verb}机会",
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
    """Decide per-wave Mid-lane wave management (laning) OR full Mid/Late-game macro action."""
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
        if wave_clock.upcoming_objective and (wave_clock.seconds_to_objective or 999.0) <= 60.0:
            obj = wave_clock.upcoming_objective
            return WaveDecision(
                action="OBJECTIVE_BARON" if obj in ("大龙", "峡谷先锋", "巢虫") else "OBJECTIVE_DRAKE",
                label=f"出门直奔{obj}抢先手",
                urgency="MEDIUM",
                wave_number=w_num,
                is_cannon_wave=is_cannon,
                reasons=[f"补给完毕立刻出门，{obj}即将刷新需要提前落位"],
                callout=f"出门直接往{obj}半区靠拢落位",
            )
        if best_roam is not None and best_roam.recommended:
            return WaveDecision(
                action="CRASH_ROAM",
                label=f"出门联动{best_roam.lane_zh}",
                urgency="MEDIUM",
                wave_number=w_num,
                is_cannon_wave=is_cannon,
                reasons=[f"刚补给满状态，出门优先向{best_roam.lane_zh}靠拢"],
                callout=f"满状态出门，优先靠向{best_roam.lane_zh}打联动",
            )
        return WaveDecision(
            action="HARD_PUSH",
            label="泉水补给 · 出门控线权/转边" if game_state.is_mid_late_game() else "泉水补给 · 出门接中线",
            urgency="LOW",
            wave_number=w_num,
            is_cannon_wave=is_cannon,
            reasons=["当前在泉水或复活中，买完装备（顺带补真眼）直接出门抢节奏"],
            callout="买好装备直接出门接兵线节奏",
        )

    # 0c) Mid/Late Game (>=14:00 or >=3 towers down): switch cleanly to full Mid/Late Macro Engine!
    if game_state.is_mid_late_game():
        return _evaluate_mid_late_macro(
            game_state=game_state,
            minimap=minimap,
            wave_clock=wave_clock,
            gank=gank,
            best_roam=best_roam,
            hud=hud,
            battlefield=battlefield,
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
