from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from lol_coach.engine.evolution import get_adaptive_params
from lol_coach.models import (
    AccuracyAuditSnapshot,
    BattlefieldState,
    GameState,
    TabScoreboardSnapshot,
    WaveClockState,
)

_REGIME_META: Dict[str, Tuple[str, str]] = {
    "SNOWBALL_PRESS": ("顺风滚雪球", "green"),
    "DEFEND_COMEBACK": ("逆风稳健止损", "red"),
    "OBJECTIVE_CONTEST": ("资源团抢线", "gold"),
    "CHAOS_SKIRMISH": ("高频血腥混战", "gold"),
    "SPLIT_LATE": ("中后期边带抓单", "purple"),
    "EVEN_LANING": ("均势对线发育", "cyan"),
}

_LANE_ZH: Dict[str, str] = {
    "TOP": "上路",
    "JUNGLE": "打野",
    "MIDDLE": "中路",
    "BOTTOM": "下路",
}


class BattlefieldAdapter:
    """Real-time battlefield regime classifier + closed-loop self-calibrator.

    Tracks short-term match momentum (HP drop, 90s kill pace, 60s win-prob swing),
    lane strength asymmetry (carry lane vs fed enemy threat), and live accuracy audit
    feedback to dynamically tune Fast-Brain thresholds and trigger event-driven AI updates.
    """

    REGIME_HOLD_SEC = 12.0
    URGENT_AI_COOLDOWN_SEC = 18.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._last_t: float = 0.0
        self._hp_hist: Deque[Tuple[float, float]] = deque(maxlen=40)
        self._kill_hist: Deque[Tuple[float, int, int]] = deque(maxlen=240)
        self._win_hist: Deque[Tuple[float, float]] = deque(maxlen=180)
        self._active_regime: str = "EVEN_LANING"
        self._regime_entered_t: float = -999.0
        self._last_urgent_ai_t: float = -999.0
        self._last_obj_urgent_key: str = ""

    def record_vitals_and_get_hp_drop_5s(self, game_state: GameState) -> float:
        """Record active Mid HP sample and return HP fraction lost over the last ~5 seconds."""
        t = float(game_state.game_time)
        if t + 10.0 < self._last_t:
            self.reset()
        hp = float(game_state.active_vitals.hp_ratio)
        self._hp_hist.append((t, hp))
        while self._hp_hist and (t - self._hp_hist[0][0]) > 7.0:
            self._hp_hist.popleft()
        # Compare against oldest sample in [3s, 7s] window (or earliest available)
        ref_hp = self._hp_hist[0][1] if self._hp_hist else hp
        for ts, hv in self._hp_hist:
            if (t - ts) >= 3.5:
                ref_hp = hv
            else:
                break
        return max(-0.4, min(0.8, ref_hp - hp))

    def evaluate(
        self,
        game_state: GameState,
        wave_clock: WaveClockState,
        win_probability: Optional[float],
        scoreboard: Optional[TabScoreboardSnapshot],
        audit: Optional[AccuracyAuditSnapshot] = None,
    ) -> BattlefieldState:
        t = float(game_state.game_time)
        if t + 10.0 < self._last_t:
            self.reset()
        self._last_t = t

        allies = game_state.allies()
        enemies = game_state.enemies()
        ally_kills = sum(p.kills for p in allies)
        enemy_kills = sum(p.kills for p in enemies)
        self._kill_hist.append((t, ally_kills, enemy_kills))
        while self._kill_hist and (t - self._kill_hist[0][0]) > 95.0:
            self._kill_hist.popleft()

        win_p = float(win_probability) if win_probability is not None else 50.0
        self._win_hist.append((t, win_p))
        while self._win_hist and (t - self._win_hist[0][0]) > 65.0:
            self._win_hist.popleft()

        # 1) Short-term battlefield tempo & momentum
        base_ak, base_ek = self._kill_hist[0][1], self._kill_hist[0][2]
        da_90 = max(0, ally_kills - base_ak)
        de_90 = max(0, enemy_kills - base_ek)
        kills_last_90s = da_90 + de_90
        net_kills_90s = da_90 - de_90

        # 45s burst kill delta for sharp fight shocks
        ak_45, ek_45 = ally_kills, enemy_kills
        for ts, ak, ek in self._kill_hist:
            if (t - ts) <= 45.0:
                ak_45, ek_45 = ak, ek
                break
        net_kills_45s = (ally_kills - ak_45) - (enemy_kills - ek_45)

        win_prob_delta_60s = round(win_p - self._win_hist[0][1], 1) if self._win_hist else 0.0
        momentum_score = max(
            -100.0,
            min(100.0, (win_p - 50.0) * 1.4 + net_kills_90s * 14.0 + win_prob_delta_60s * 2.2),
        )

        # 2) Lane strength asymmetry: Carry lane vs Fed enemy threat
        lane_diffs = dict(scoreboard.lane_diffs) if scoreboard else {}
        team_power_diff = float(scoreboard.team_power_diff) if scoreboard else 0.0
        mid_power_diff = float(lane_diffs.get("MIDDLE", 0.0))

        carry_lane: Optional[str] = None
        carry_lane_zh = ""
        best_side_diff = 2.5
        for ln in ("TOP", "BOTTOM", "JUNGLE"):
            val = float(lane_diffs.get(ln, 0.0))
            if val >= best_side_diff:
                best_side_diff = val
                carry_lane = ln
                carry_lane_zh = f"我方{_LANE_ZH[ln]}优势核 (+{val:.1f})"

        fed_enemy = None
        fed_enemy_score = 0.0
        for e in enemies:
            kda_net = e.kills - e.deaths
            # Never flag a negative-KDA player (e.g. 6/7 at 26 min) as a "fed threat"!
            if kda_net >= 3 or (e.kills >= 5 and kda_net >= 2 and e.kills >= max(1, e.deaths) * 1.6 and e.completed_items >= 2):
                sc = kda_net * 2.0 + e.completed_items * 3.0 + e.level * 0.4
                if sc > fed_enemy_score:
                    fed_enemy_score = sc
                    fed_enemy = e
        fed_enemy_label = ""
        if fed_enemy is not None:
            role_label = {"TOP": "上单", "JUNGLE": "打野", "MIDDLE": "中单", "BOTTOM": "下路", "UTILITY": "辅助"}.get(
                fed_enemy.role, fed_enemy.role
            )
            fed_enemy_label = f"敌方{role_label}{fed_enemy.zh_name}({fed_enemy.kills}/{fed_enemy.deaths}, {fed_enemy.completed_items}件)"

        # 3) Classify real-time Battlefield Regime with hysteresis
        obj_active = bool(
            wave_clock.upcoming_objective in ("小龙", "龙魂团", "远古龙", "巢虫", "峡谷先锋", "大龙")
            and wave_clock.seconds_to_objective is not None
            and wave_clock.seconds_to_objective <= 55.0
            and t >= 250.0
        )
        total_towers = int(game_state.ally_towers + game_state.enemy_towers)

        raw_regime = "EVEN_LANING"
        reason = "双方局势胶着，按标准对线与视野节奏处理"
        if obj_active:
            raw_regime = "OBJECTIVE_CONTEST"
            sec_left = int(round(wave_clock.seconds_to_objective or 0))
            reason = f"{wave_clock.upcoming_objective}将于{sec_left}s刷新，切入抢线权与河道先手布控模式"
        elif t >= 960.0 or total_towers >= 4:
            raw_regime = "SPLIT_LATE"
            reason = f"进入中后期节奏（推塔{game_state.ally_towers}:{game_state.enemy_towers}），切换边带防抓单与抓无闪C位模式"
        elif kills_last_90s >= 4 or (kills_last_90s >= 3 and t < 720.0):
            raw_regime = "CHAOS_SKIRMISH"
            reason = f"近90秒全图爆发{kills_last_90s}次击杀，切换高频团战联动与警觉模式"
        elif win_p >= 58.0 or (team_power_diff >= 8.0 and mid_power_diff >= 2.0) or net_kills_90s >= 3:
            raw_regime = "SNOWBALL_PRESS"
            reason = f"我方胜率{int(round(win_p))}%且战力占优，降低抓边门槛主动推线滚雪球"
        elif win_p <= 42.0 or team_power_diff <= -8.0 or net_kills_90s <= -3:
            raw_regime = "DEFEND_COMEBACK"
            reason = f"我方胜率{int(round(win_p))}%处于劣势，提高防抓警觉并收紧强抓门槛止损发育"

        prev_regime = self._active_regime
        can_switch = (
            raw_regime == prev_regime
            or raw_regime == "OBJECTIVE_CONTEST"
            or (t - self._regime_entered_t) >= self.REGIME_HOLD_SEC
            or self._regime_entered_t < 0.0
        )
        if can_switch and raw_regime != prev_regime:
            self._active_regime = raw_regime
            self._regime_entered_t = t
        regime = self._active_regime
        regime_zh, regime_color = _REGIME_META.get(regime, ("均势对线发育", "cyan"))
        if regime != raw_regime:
            reason = f"维持{regime_zh}策略防抖中"

        # 4) Dynamic Fast-Brain Parameter Offsets (anchored to evolved AdaptiveParams baseline)
        gank_offset = 0.0
        roam_top_offset = 0.0
        roam_bot_offset = 0.0
        roam_threshold = float(get_adaptive_params().roam_base_threshold)
        wave_bias = "NEUTRAL"
        adjustments: List[str] = []

        if regime == "OBJECTIVE_CONTEST":
            wave_bias = "OBJ_PRIO"
            gank_offset += 3.0
            if wave_clock.upcoming_objective == "小龙":
                roam_bot_offset += 7.0
                adjustments.append("小龙临近：优先推中抢线并向下半区倾斜 (+7分)")
            else:
                roam_top_offset += 7.0
                adjustments.append(f"{wave_clock.upcoming_objective}临近：优先推中抢线并向上半区倾斜 (+7分)")
        elif regime == "SNOWBALL_PRESS":
            wave_bias = "PUSH_TEMPO"
            roam_threshold -= 4.5
            gank_offset -= 2.0
            adjustments.append(f"顺风滚雪球：抓边推荐门槛放宽至{roam_threshold:.1f}分，优先推线辐射边路")
        elif regime == "DEFEND_COMEBACK":
            wave_bias = "SAFE_CONTROL"
            gank_offset += 8.0
            roam_threshold += 6.0
            adjustments.append(f"逆风止损：防抓灵敏度 +8%，抓边门槛收紧至{roam_threshold:.0f}分拒绝冒险送头")
        elif regime == "CHAOS_SKIRMISH":
            gank_offset += 5.0
            roam_threshold -= 2.0
            adjustments.append("血腥混战局：防抓灵敏度 +5%，加快支援同半区小规模团战")
        elif regime == "SPLIT_LATE":
            wave_bias = "PUSH_TEMPO" if win_p >= 52.0 else "SAFE_CONTROL"
            gank_offset += 4.0
            adjustments.append("中后期抓单警戒：单带防抓灵敏度 +4%")

        # Play around winning side lane
        if carry_lane == "TOP":
            roam_top_offset += 4.5
            adjustments.append("保优滚雪球：优先联动上路优势核 (+4.5分)")
        elif carry_lane == "BOTTOM":
            roam_bot_offset += 4.5
            adjustments.append("保优滚雪球：优先联动下路优势核 (+4.5分)")

        # React to enemy hyper-fed threat
        if fed_enemy is not None:
            if fed_enemy.role in ("JUNGLE", "MIDDLE", "UTILITY"):
                gank_offset += 5.0
                adjustments.append(f"针对{fed_enemy_label}：防抓预警额外 +5%")
            elif fed_enemy.role == "TOP":
                roam_top_offset -= 5.0
                adjustments.append(f"警惕{fed_enemy_label}：抓上风险修正 -5分")
            elif fed_enemy.role in ("BOTTOM",):
                roam_bot_offset -= 5.0
                adjustments.append(f"警惕{fed_enemy_label}：抓下风险修正 -5分")

        # 5) Closed-Loop Online Self-Calibration from LiveAccuracyAuditor!
        self_calib_note = "本局样本采集中（默认权重）"
        if audit is not None:
            calib_parts: List[str] = []
            if audit.gank_missed >= 1:
                boost = min(10.0, 5.0 * audit.gank_missed)
                gank_offset += boost
                calib_parts.append(f"检测到{audit.gank_missed}次防抓漏报→本局预警+{int(boost)}%")
            elif audit.gank_total >= 3 and audit.gank_precision_pct is not None:
                if audit.gank_precision_pct >= 55.0:
                    gank_offset += 3.5
                    calib_parts.append(f"敌方针对中路(命中{int(audit.gank_precision_pct)}%)→预警+3.5%")
                elif audit.gank_precision_pct <= 15.0:
                    gank_offset -= 5.0
                    calib_parts.append(f"敌野偏刷野(命中{int(audit.gank_precision_pct)}%)→降噪-5%")

            if audit.roam_total >= 3 and audit.roam_hit_rate_pct is not None:
                if audit.roam_hit_rate_pct <= 15.0:
                    roam_threshold += 3.0
                    calib_parts.append("抓边兑现偏低→抓边门槛+3分")
                elif audit.roam_hit_rate_pct >= 60.0:
                    roam_threshold -= 2.0
                    calib_parts.append("边路配合极佳→抓边门槛-2分")

            if calib_parts:
                self_calib_note = "；".join(calib_parts)
                adjustments.append(f"局内自校准：{self_calib_note}")

        gank_offset = round(max(-8.0, min(16.0, gank_offset)), 1)
        roam_top_offset = round(max(-12.0, min(14.0, roam_top_offset)), 1)
        roam_bot_offset = round(max(-12.0, min(14.0, roam_bot_offset)), 1)
        roam_threshold = round(max(60.0, min(74.0, roam_threshold)), 1)

        # 6) Event-Driven Urgent Slow-Brain AI Trigger Detector
        urgent_ai_trigger: Optional[str] = None
        if (t - self._last_urgent_ai_t) >= self.URGENT_AI_COOLDOWN_SEC and t >= 120.0:
            obj_key = (
                f"{wave_clock.upcoming_objective}_{int(t // 180)}"
                if (obj_active and (wave_clock.seconds_to_objective or 999.0) <= 35.0)
                else ""
            )
            if obj_key and obj_key != self._last_obj_urgent_key:
                self._last_obj_urgent_key = obj_key
                urgent_ai_trigger = f"{wave_clock.upcoming_objective}35秒内刷新，触发资源团战术重算"
            elif regime != prev_regime and prev_regime != "EVEN_LANING":
                urgent_ai_trigger = f"战场态势切换为「{regime_zh}」，立刻重算策略"
            elif regime in ("SNOWBALL_PRESS", "DEFEND_COMEBACK") and prev_regime == "EVEN_LANING":
                urgent_ai_trigger = f"局势明朗切换为「{regime_zh}」，调整攻防节奏"
            elif abs(win_prob_delta_60s) >= 8.5:
                sign = "+" if win_prob_delta_60s > 0 else ""
                urgent_ai_trigger = f"1分钟胜率剧烈波动({sign}{win_prob_delta_60s:.1f}%)，重新评估局势"
            elif abs(net_kills_45s) >= 2:
                urgent_ai_trigger = f"近45秒突发人头波动({net_kills_45s:+d})，即时更新战术决策"

            if urgent_ai_trigger is not None:
                self._last_urgent_ai_t = t

        return BattlefieldState(
            regime=regime,
            regime_zh=regime_zh,
            regime_color=regime_color,
            regime_reason=reason,
            momentum_score=round(momentum_score, 1),
            kills_last_90s=kills_last_90s,
            win_prob_delta_60s=win_prob_delta_60s,
            carry_lane=carry_lane,
            carry_lane_zh=carry_lane_zh,
            fed_enemy_label=fed_enemy_label,
            gank_sensitivity_offset=gank_offset,
            roam_top_offset=roam_top_offset,
            roam_bot_offset=roam_bot_offset,
            roam_threshold=roam_threshold,
            wave_bias=wave_bias,
            self_calib_note=self_calib_note,
            adjustments=adjustments[:5],
            urgent_ai_trigger=urgent_ai_trigger,
        )
