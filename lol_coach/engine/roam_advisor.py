from __future__ import annotations

import math
from typing import List, Optional, Tuple

from lol_coach.data.champions import get_champion_profile
from lol_coach.engine.evolution import get_adaptive_params
from lol_coach.engine.pro_ml_model import get_pro_ml_models
from lol_coach.models import (
    EnemyFlashTimer,
    GameState,
    HUDSnapshot,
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
    hud: Optional[HUDSnapshot] = None,
    enemy_flashes: Optional[List[EnemyFlashTimer]] = None,
    roam_threshold: float = 66.0,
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
    r_state = hud.abilities.get("R") if hud is not None else None
    ult_learned = game_state.is_ult_learned() and not (r_state is not None and r_state.status == "UNLEARNED")
    r_known_down = bool(r_state is not None and r_state.status == "ON_COOLDOWN")
    has_semi_global_lv6 = bool(
        ally_mid and ult_learned and mid_prof.semi_global_ult and not r_known_down
    )
    if has_semi_global_lv6:
        score += 14.0
        verb = mid_prof.ult_verb or "半图大招支援"
        reasons.append(f"{mid_prof.zh_name}大招就绪，进河道即可{verb}{lane_zh}，无需走完全程")
        # Galio excels especially at counter-engaging/protecting ally JG or lane skirmishes
        if mid_prof.champ_id == "Galio" and ally_jg_nearby:
            score += 6.0
            reasons.append("加里奥大招可远距保护我方打野打联动反手")
        # Kled & Pantheon excel at diving/forcing when ally JG is on the same side
        if mid_prof.champ_id in ("Kled", "Pantheon") and ally_jg_nearby and overextended:
            score += 5.0
            reasons.append(f"{mid_prof.zh_name}配合打野极易强开/越塔击杀")
    elif ally_mid and ult_learned and mid_prof.semi_global_ult and r_known_down:
        rem = int(r_state.estimated_remaining) if r_state else 0
        reasons.append(f"{mid_prof.zh_name}大招冷却中（预计剩余约{rem}s），仅按常规走路游走评估")

    # 5c) Teammates' real HP / Ult / Base status from HUD scanner
    if hud is not None:
        lane_ally_huds = [t for t in hud.get_teammates_by_roles(target_roles) if not t.is_dead]
        if lane_ally_huds:
            if all(t.status == "IN_BASE" for t in lane_ally_huds):
                score -= 22.0
                reasons.append(f"己方{lane_zh}正在泉水补给，缺少队友配合")
            else:
                confident_huds = [t for t in lane_ally_huds if t.confidence > 0]
                if confident_huds:
                    avg_hp = sum(t.hp_ratio for t in confident_huds) / len(confident_huds)
                    any_ult = any(t.ult_ready is True for t in confident_huds)
                    if avg_hp < 0.32:
                        if mid_prof.champ_id == "Galio" and has_semi_global_lv6:
                            score += 5.0
                            reasons.append(f"己方{lane_zh}残血({int(avg_hp*100)}%)，加里奥可大招保人但防连带送头")
                        else:
                            score -= 18.0
                            reasons.append(f"己方{lane_zh}残血({int(avg_hp*100)}%)，强行抓边易被反杀")
                    elif mid_prof.champ_id == "Galio" and has_semi_global_lv6 and avg_hp <= 0.62 and overextended:
                        score += 12.0
                        reasons.append(f"己方{lane_zh}半血受压({int(avg_hp*100)}%)，加里奥英雄登场反打收益极高")
                    elif avg_hp >= 0.65 and any_ult:
                        score += 10.0
                        reasons.append(f"己方{lane_zh}血量健康({int(avg_hp*100)}%)且大招就绪，配合击杀率极高")

        if ally_jg_nearby:
            jg_hud = hud.get_teammate_by_role("JUNGLE")
            if jg_hud is not None and not jg_hud.is_dead and jg_hud.confidence > 0:
                if jg_hud.hp_ratio < 0.36:
                    score -= 12.0
                    reasons.append(f"我方打野{jg_hud.zh_name}血量偏低({int(jg_hud.hp_ratio*100)}%)，慎打联动越塔")
                elif jg_hud.hp_ratio >= 0.65 and jg_hud.ult_ready is True:
                    score += 6.0
                    reasons.append(f"我方打野{jg_hud.zh_name}状态健康且大招就绪")

    # 5d) Enemy side-laner Flash DOWN bonus!
    if enemy_flashes:
        no_flash_targets = [
            ef for ef in enemy_flashes
            if ef.role in target_roles and (ef.status in ("ON_COOLDOWN", "SOON_READY") and ef.remaining_sec >= 12.0 or ef.status == "NO_FLASH")
        ]
        if no_flash_targets:
            t_ef = no_flash_targets[0]
            score += 12.0
            if t_ef.status == "NO_FLASH":
                reasons.append(f"敌方{t_ef.zh_name}未带闪现，抓边击杀率大幅提升")
            else:
                reasons.append(f"敌方{t_ef.zh_name}闪现冷却中（剩{int(t_ef.remaining_sec)}s），抓{lane_zh}极易击杀")

    # 5e) Tab Scoreboard item spikes, defensive actives & fed-laner danger check
    if ally_mid is not None and enemy_laners:
        max_enemy_items = max(e.completed_items for e in enemy_laners)
        fed_enemy = next(
            (
                e for e in enemy_laners
                if (e.kills - e.deaths) >= 3
                and (e.completed_items > ally_mid.completed_items or e.level >= ally_mid.level + 1)
            ),
            None,
        )
        if fed_enemy is not None and not ally_jg_nearby:
            score -= 14.0
            reasons.append(
                f"敌方{lane_zh}{fed_enemy.zh_name}过肥({fed_enemy.kills}/{fed_enemy.deaths}, {fed_enemy.completed_items}件成装)，单人抓边防被反杀"
            )
        elif ally_mid.completed_items > max_enemy_items and ally_mid.completed_items >= 1:
            score += 8.0
            reasons.append(f"我方中单成装领先({ally_mid.completed_items}件)，抓{lane_zh}伤害爆发充足")

        defensive_enemy = next((e for e in enemy_laners if e.has_defensive_active), None)
        if defensive_enemy is not None:
            score -= 7.0
            reasons.append(f"敌方{defensive_enemy.zh_name}已有金身/保命装，越塔慎防被拖时间")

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

    # Calibrate with Pro-Esports v3 XGBoost-GPU + LightGBM Spatial+Kit Roam Ensemble
    # (Adaptive fusion weight & delta cap optimized by self-evolution engine, keeping all hard guardrails!)
    pro_ml = get_pro_ml_models()
    ap_cfg = get_adaptive_params()
    if pro_ml.loaded and game_state.game_time >= 180.0:
        ml_roam = pro_ml.predict_roam_success(
            lane=lane,
            game_state=game_state,
            minimap=minimap,
            wave_clock=wave_clock,
            enemy_overextended=overextended,
            ally_jg_nearby=ally_jg_nearby,
            hud=hud,
            enemy_flashes=enemy_flashes,
        )
        if ml_roam is not None:
            w_ml = float(ap_cfg.roam_ml_weight)
            cap = float(ap_cfg.roam_ml_delta_cap)
            blended = (1.0 - w_ml) * score + w_ml * ml_roam
            # Asymmetric safety cap: preserve extreme textbook roams (rule >= 88) while letting ML lead ranking
            down_cap = min(cap, 24.0) if score >= 88.0 else cap
            delta = max(-down_cap, min(cap, blended - score))
            score += delta

    # Physical guardrail: textbook 3v2/4v2 roam (enemy overextended + ally JG same side + dead enemy Mid + pushed mid)
    if (
        overextended
        and ally_jg_nearby
        and enemy_mid is not None
        and enemy_mid.is_dead
        and minimap.waves.mid >= 0.55
        and game_state.active_vitals.hp_ratio >= 0.55
        and game_state.game_time >= 195.0
    ):
        score = max(score, 72.0)

    final_score = round(max(0.0, min(100.0, score)), 1)
    # Semi-global Lv6 champs can also act cleanly when mid wave is pushed & enemy is slightly forward
    recommended = final_score >= roam_threshold and (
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
        reasons=reasons[:6],
        callout=callout,
    )


def _evaluate_mid_late_half_map(
    lane: str,
    game_state: GameState,
    minimap: MinimapSnapshot,
    wave_clock: WaveClockState,
    hud: Optional[HUDSnapshot] = None,
    enemy_flashes: Optional[List[EnemyFlashTimer]] = None,
    roam_threshold: float = 66.0,
) -> RoamOpportunity:
    """Mid/Late-game (>=14:00 or >=3 towers) half-map pick-off & teamfight reinforcement evaluator."""
    lane_zh = "上半区(大龙侧)" if lane == "TOP" else "下半区(小龙侧)"
    ally_mid = game_state.active_player()
    mid_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Pantheon", "MIDDLE")
    reasons: List[str] = []

    def _in_half(x: float, y: float) -> bool:
        return (x + y < 0.98) if lane == "TOP" else (x + y > 1.02)

    allies_in_half: List[PlayerInfo] = []
    for ap in game_state.allies():
        if ap.is_dead or (ally_mid and ap.champ_id == ally_mid.champ_id):
            continue
        tr = minimap.champions.get(ap.champ_id)
        if tr and tr.visible and tr.x is not None and tr.y is not None and _in_half(tr.x, tr.y):
            allies_in_half.append(ap)

    enemies_in_half: List[PlayerInfo] = []
    isolated_targets: List[PlayerInfo] = []
    for ep in game_state.enemies():
        if ep.is_dead:
            continue
        tr = minimap.champions.get(ep.champ_id)
        if tr and tr.visible and tr.x is not None and tr.y is not None and _in_half(tr.x, tr.y):
            enemies_in_half.append(ep)
            # Check if this visible enemy is away from enemy teammates (pick-off target!)
            close_et = sum(
                1 for e2 in game_state.enemies()
                if not e2.is_dead and e2.champ_id != ep.champ_id
                and (minimap.champions.get(e2.champ_id) is not None)
                and minimap.champions[e2.champ_id].visible
                and minimap.champions[e2.champ_id].x is not None
                and minimap.champions[e2.champ_id].y is not None
                and math.hypot(minimap.champions[e2.champ_id].x - tr.x, minimap.champions[e2.champ_id].y - tr.y) < 0.25
            )
            if close_et == 0:
                isolated_targets.append(ep)

    score = 24.0
    is_pick = False
    ally_cluster = len(allies_in_half) >= 2

    # 1) Isolated pick-off enemy in this half-map!
    if isolated_targets:
        tgt = isolated_targets[0]
        is_pick = True
        score += 26.0
        reasons.append(f"敌方{tgt.zh_name}在{lane_zh}落单露头，具备抓单秒杀机会")
        if enemy_flashes and any(
            ef.champ_id == tgt.champ_id and ef.status in ("ON_COOLDOWN", "SOON_READY", "NO_FLASH")
            for ef in enemy_flashes
        ):
            score += 14.0
            reasons.append(f"落单目标{tgt.zh_name}无闪现，集火必杀！")
    elif len(enemies_in_half) >= 2 and len(allies_in_half) >= 2:
        score += 22.0
        reasons.append(f"{lane_zh}双方多人集结({len(allies_in_half)}v{len(enemies_in_half)})，需立刻靠拢支援团战")

    # 2) Numbers advantage in this half-map
    if len(allies_in_half) > len(enemies_in_half) and len(enemies_in_half) >= 1:
        score += 16.0
        reasons.append(f"{lane_zh}我方人数占优，靠拢即可打多打少")
    elif len(enemies_in_half) >= 3 and len(allies_in_half) == 0:
        score -= 22.0
        reasons.append(f"敌方多人在{lane_zh}抱团，切勿单人硬上")

    # 3) Major Objective priority in this half-map (Baron/Herald = TOP, Drake/Soul/Elder = BOT)
    obj = wave_clock.upcoming_objective
    obj_sec = wave_clock.seconds_to_objective
    if obj_sec is not None and obj_sec <= 65.0:
        if lane == "TOP" and obj in ("大龙", "峡谷先锋", "巢虫"):
            score += 18.0
            reasons.append(f"{obj}即将刷新({max(0, int(obj_sec))}s)，{lane_zh}是核心争夺半区")
        elif lane == "BOT" and obj in ("小龙", "龙魂团", "远古龙"):
            score += 18.0
            reasons.append(f"{obj}即将刷新({max(0, int(obj_sec))}s)，{lane_zh}是核心争夺半区")

    # 4) Semi-global R readiness (Pantheon / Kled / Galio)
    r_state = hud.abilities.get("R") if hud is not None else None
    ult_ready = bool(
        ally_mid
        and game_state.is_ult_learned()
        and mid_prof.semi_global_ult
        and not (r_state is not None and r_state.status in ("UNLEARNED", "ON_COOLDOWN"))
    )
    if ult_ready and (is_pick or ally_cluster):
        score += 14.0
        verb = mid_prof.ult_verb or "半图大招支援"
        reasons.append(f"{mid_prof.zh_name}大招就绪，可直接{verb}{lane_zh}打多打少")

    # 5) Own low HP or team severely down in alive count -> hold back
    ally_alive = sum(1 for p in game_state.allies() if not p.is_dead)
    enemy_alive = sum(1 for p in game_state.enemies() if not p.is_dead)
    if game_state.active_vitals.hp_ratio < 0.45:
        score -= 24.0
        reasons.append("自身血量偏低，先回城补状态再参团")
    if ally_alive <= enemy_alive - 2:
        score -= 26.0
        reasons.append("我方减员人数劣势，暂不主动开团")

    final_score = round(max(0.0, min(100.0, score)), 1)
    recommended = final_score >= roam_threshold and (is_pick or ally_cluster or (obj_sec is not None and obj_sec <= 55.0))
    callout = ""
    if recommended:
        if ult_ready and mid_prof.ult_verb and is_pick:
            callout = f"{mid_prof.zh_name}有大！{lane_zh}敌方落单，靠拢直接{mid_prof.ult_verb}抓单开团！"
        elif is_pick:
            callout = f"{lane_zh}抓单窗口出现！立刻靠拢联动队友秒杀落单目标"
        elif obj and obj_sec is not None and obj_sec <= 65.0:
            callout = f"立刻向{lane_zh}集结，抢占{obj}视野与先手开团！"
        else:
            callout = f"{lane_zh}即将爆发团战，立刻靠拢支援队友"

    return RoamOpportunity(
        lane=lane,
        lane_zh=lane_zh,
        score=final_score,
        recommended=recommended,
        enemy_overextended=is_pick,
        ally_jg_nearby=ally_cluster,
        reasons=reasons[:5],
        callout=callout,
    )


def evaluate_roam_opportunities(
    game_state: GameState,
    minimap: MinimapSnapshot,
    wave_clock: WaveClockState,
    hud: Optional[HUDSnapshot] = None,
    enemy_flashes: Optional[List[EnemyFlashTimer]] = None,
    roam_threshold: float = 66.0,
) -> Tuple[RoamOpportunity, RoamOpportunity]:
    if game_state.is_mid_late_game():
        top_opp = _evaluate_mid_late_half_map(
            "TOP", game_state, minimap, wave_clock, hud=hud, enemy_flashes=enemy_flashes, roam_threshold=roam_threshold
        )
        bot_opp = _evaluate_mid_late_half_map(
            "BOT", game_state, minimap, wave_clock, hud=hud, enemy_flashes=enemy_flashes, roam_threshold=roam_threshold
        )
        return top_opp, bot_opp
    top_opp = _evaluate_lane(
        "TOP", game_state, minimap, wave_clock, hud=hud, enemy_flashes=enemy_flashes, roam_threshold=roam_threshold
    )
    bot_opp = _evaluate_lane(
        "BOT", game_state, minimap, wave_clock, hud=hud, enemy_flashes=enemy_flashes, roam_threshold=roam_threshold
    )
    return top_opp, bot_opp
