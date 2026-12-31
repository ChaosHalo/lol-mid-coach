from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

from lol_coach.models import (
    AITacticalAdvice,
    AccuracyAuditSnapshot,
    GankAssessment,
    GameState,
    HUDSnapshot,
    MinimapSnapshot,
    RoamOpportunity,
)

_ULT_WORDS = ("开大", "跳大", "大荒星陨", "英雄登场", "冲啊")
_NEGATION_WORDS = ("未学", "没大", "别开大", "不能开大", "勿开大", "无大")


@dataclass
class _PendingGankTicket:
    created_t: float
    level: str
    prob: float
    threat: str
    start_deaths: int
    start_hp: float
    start_flash_ready: bool


@dataclass
class _PendingRoamTicket:
    created_t: float
    lane: str
    lane_zh: str
    score: float
    start_enemy_lane_deaths: int
    start_mid_ka: int


class LiveAccuracyAuditor:
    """Automatic post-alert ground-truth verifier for Gank alerts, Roam calls, and AI factual compliance.

    Zero player effort required: watches Riot Live Client API + Minimap 25s/35s after each callout
    to measure real-match precision, hit rate, missed ganks, and AI hallucination-free compliance.
    """

    GANK_WINDOW_SEC = 25.0
    ROAM_WINDOW_SEC = 35.0
    GANK_COOLDOWN_SEC = 20.0
    ROAM_COOLDOWN_SEC = 30.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._last_t: float = 0.0
        self._last_mid_deaths: Optional[int] = None
        self._recent_gank_probs: Deque[tuple] = deque(maxlen=80)

        self._last_gank_ticket_t: float = -999.0
        self._pending_ganks: List[_PendingGankTicket] = []
        self.gank_total: int = 0
        self.gank_hits: int = 0
        self.gank_missed: int = 0

        self._last_roam_ticket_t: Dict[str, float] = {"TOP": -999.0, "BOT": -999.0}
        self._pending_roams: List[_PendingRoamTicket] = []
        self.roam_total: int = 0
        self.roam_hits: int = 0

        self._seen_ai_keys: set = set()
        self.ai_total: int = 0
        self.ai_factual_ok: int = 0
        self._ai_conf_sum: float = 0.0
        self._ai_ms_sum: float = 0.0

        self._recent_events: Deque[Dict[str, Any]] = deque(maxlen=12)

    def _record_event(self, game_time: float, category: str, label: str, outcome: str, detail: str) -> None:
        self._recent_events.appendleft(
            {
                "game_time": round(float(game_time), 1),
                "category": category,
                "label": label,
                "outcome": outcome,
                "detail": detail,
            }
        )

    @staticmethod
    def _enemy_ganker_near_mid(game_state: GameState, minimap: MinimapSnapshot, max_dist: float) -> Optional[str]:
        ally_mid = game_state.active_player()
        mid_tr = minimap.champions.get(ally_mid.champ_id) if ally_mid else None
        mx = mid_tr.x if (mid_tr and mid_tr.visible and mid_tr.x is not None) else 0.5
        my = mid_tr.y if (mid_tr and mid_tr.visible and mid_tr.y is not None) else 0.5
        enemy_team = "CHAOS" if game_state.ally_team == "ORDER" else "ORDER"
        for role in ("JUNGLE", "UTILITY"):
            p = game_state.get_by_role(enemy_team, role)
            if p is None or p.is_dead:
                continue
            tr = minimap.champions.get(p.champ_id)
            if tr and tr.visible and tr.x is not None and tr.y is not None:
                if math.hypot(tr.x - mx, tr.y - my) <= max_dist:
                    return p.zh_name
        return None

    @staticmethod
    def _lane_enemy_deaths(game_state: GameState, lane: str) -> int:
        roles = ("TOP",) if lane == "TOP" else ("BOTTOM", "UTILITY")
        return sum(p.deaths for p in game_state.enemies() if p.role in roles)

    def update(
        self,
        game_state: GameState,
        minimap: MinimapSnapshot,
        gank: GankAssessment,
        best_roam: Optional[RoamOpportunity],
        hud: Optional[HUDSnapshot] = None,
        ai_advice: Optional[AITacticalAdvice] = None,
    ) -> AccuracyAuditSnapshot:
        t = float(game_state.game_time)
        if t + 10.0 < self._last_t:
            self.reset()
        self._last_t = t

        ally_mid = game_state.active_player()
        cur_deaths = ally_mid.deaths if ally_mid else 0
        cur_ka = (ally_mid.kills + ally_mid.assists) if ally_mid else 0
        cur_hp = float(game_state.active_vitals.hp_ratio)
        cur_flash = bool(hud.own_flash_ready) if hud is not None else (ally_mid.has_flash if ally_mid else True)

        # Keep recent 15s of gank risk for missed-gank recall checks
        self._recent_gank_probs.append((t, gank.level, float(gank.probability)))
        while self._recent_gank_probs and (t - self._recent_gank_probs[0][0]) > 15.0:
            self._recent_gank_probs.popleft()

        # ------------------------------------------------------------------
        # 1) Verify Pending Gank Tickets (25s window)
        # ------------------------------------------------------------------
        near_ganker_close = self._enemy_ganker_near_mid(game_state, minimap, max_dist=0.22)
        near_ganker_med = self._enemy_ganker_near_mid(game_state, minimap, max_dist=0.30)
        still_pending_ganks: List[_PendingGankTicket] = []
        had_active_gank_ticket = bool(self._pending_ganks)

        for tk in self._pending_ganks:
            dt = t - tk.created_t
            hit_reason = ""
            if cur_deaths > tk.start_deaths:
                hit_reason = f"{int(dt)}秒后中路阵亡，高危预警准确"
            elif tk.start_flash_ready and hud is not None and not cur_flash:
                hit_reason = f"{int(dt)}秒后逼出我方闪现，预警准确"
            elif near_ganker_close is not None and dt >= 1.0:
                hit_reason = f"{int(dt)}秒后敌方{near_ganker_close}现身中路，预警准确"
            elif (tk.start_hp - cur_hp) >= 0.28 and near_ganker_med is not None:
                hit_reason = f"{int(dt)}秒后遭{near_ganker_med}抓中掉血，预警准确"

            if hit_reason:
                self.gank_total += 1
                self.gank_hits += 1
                self._record_event(tk.created_t, "gank", f"防抓预警({int(tk.prob)}%)", "HIT", hit_reason)
            elif dt >= self.GANK_WINDOW_SEC:
                self.gank_total += 1
                self._record_event(tk.created_t, "gank", f"防抓预警({int(tk.prob)}%)", "MISS", "25秒内安全无事（预防性/偏高预警）")
            else:
                still_pending_ganks.append(tk)
        self._pending_ganks = still_pending_ganks

        # Detect Missed Gank (Mid died when last 15s risk stayed LOW < 35% and no warning was active)
        if self._last_mid_deaths is not None and cur_deaths > self._last_mid_deaths and not had_active_gank_ticket:
            max_recent_prob = max((p for _, _, p in self._recent_gank_probs), default=0.0)
            enemy_team = "CHAOS" if game_state.ally_team == "ORDER" else "ORDER"
            ejg = game_state.get_by_role(enemy_team, "JUNGLE")
            if max_recent_prob < 35.0 and ejg is not None and not ejg.is_dead:
                self.gank_missed += 1
                self._record_event(t, "missed_gank", "防抓漏报检测", "MISS", f"中路阵亡前15秒最高风险仅{int(max_recent_prob)}%")
        self._last_mid_deaths = cur_deaths

        # Open new Gank Ticket on HIGH/CRITICAL escalation
        if gank.level in ("HIGH", "CRITICAL") and (t - self._last_gank_ticket_t) >= self.GANK_COOLDOWN_SEC:
            self._last_gank_ticket_t = t
            self._pending_ganks.append(
                _PendingGankTicket(
                    created_t=t,
                    level=gank.level,
                    prob=float(gank.probability),
                    threat=gank.primary_threat or "敌方野辅",
                    start_deaths=cur_deaths,
                    start_hp=cur_hp,
                    start_flash_ready=cur_flash,
                )
            )

        # ------------------------------------------------------------------
        # 2) Verify Pending Roam Recommendations (35s window)
        # ------------------------------------------------------------------
        still_pending_roams: List[_PendingRoamTicket] = []
        for rtk in self._pending_roams:
            dt = t - rtk.created_t
            cur_lane_deaths = self._lane_enemy_deaths(game_state, rtk.lane)
            if cur_lane_deaths > rtk.start_enemy_lane_deaths or cur_ka > rtk.start_mid_ka:
                self.roam_total += 1
                self.roam_hits += 1
                self._record_event(
                    rtk.created_t,
                    "roam",
                    f"抓{rtk.lane_zh}推荐({int(rtk.score)}分)",
                    "HIT",
                    f"{int(dt)}秒内边路/参团产生击杀助攻",
                )
            elif dt >= self.ROAM_WINDOW_SEC:
                self.roam_total += 1
                self._record_event(
                    rtk.created_t,
                    "roam",
                    f"抓{rtk.lane_zh}推荐({int(rtk.score)}分)",
                    "MISS",
                    f"35秒内{rtk.lane_zh}未产生击杀",
                )
            else:
                still_pending_roams.append(rtk)
        self._pending_roams = still_pending_roams

        if best_roam is not None and best_roam.recommended:
            lane_key = best_roam.lane
            if (t - self._last_roam_ticket_t.get(lane_key, -999.0)) >= self.ROAM_COOLDOWN_SEC:
                self._last_roam_ticket_t[lane_key] = t
                self._pending_roams.append(
                    _PendingRoamTicket(
                        created_t=t,
                        lane=lane_key,
                        lane_zh=best_roam.lane_zh,
                        score=float(best_roam.score),
                        start_enemy_lane_deaths=self._lane_enemy_deaths(game_state, lane_key),
                        start_mid_ka=cur_ka,
                    )
                )

        # ------------------------------------------------------------------
        # 3) Verify AI Slow-Brain Factual Compliance (No Unlearned-Ult Hallucinations)
        # ------------------------------------------------------------------
        if ai_advice is not None and not ai_advice.error and ai_advice.priority_call:
            ai_key = (round(ai_advice.game_time, 1), ai_advice.priority_call)
            if ai_key not in self._seen_ai_keys:
                self._seen_ai_keys.add(ai_key)
                self.ai_total += 1
                self._ai_conf_sum += float(ai_advice.confidence or 0)
                self._ai_ms_sum += float(ai_advice.latency_ms or 0)
                call_txt = ai_advice.priority_call
                ult_hallucination = (
                    (not game_state.is_ult_learned())
                    and any(w in call_txt for w in _ULT_WORDS)
                    and not any(nw in call_txt for nw in _NEGATION_WORDS)
                )
                if ult_hallucination:
                    self._record_event(t, "ai", "AI 事实核查", "MISS", f"未学大招但建议「{call_txt[:18]}」")
                else:
                    self.ai_factual_ok += 1

        gank_prec = round((self.gank_hits / float(self.gank_total)) * 100.0, 1) if self.gank_total > 0 else None
        roam_rate = round((self.roam_hits / float(self.roam_total)) * 100.0, 1) if self.roam_total > 0 else None
        ai_ok_pct = round((self.ai_factual_ok / float(self.ai_total)) * 100.0, 1) if self.ai_total > 0 else None
        ai_avg_conf = round(self._ai_conf_sum / float(self.ai_total), 1) if self.ai_total > 0 else 0.0
        ai_avg_ms = int(round(self._ai_ms_sum / float(self.ai_total))) if self.ai_total > 0 else 0

        return AccuracyAuditSnapshot(
            gank_total=self.gank_total,
            gank_hits=self.gank_hits,
            gank_pending=len(self._pending_ganks),
            gank_missed=self.gank_missed,
            gank_precision_pct=gank_prec,
            roam_total=self.roam_total,
            roam_hits=self.roam_hits,
            roam_pending=len(self._pending_roams),
            roam_hit_rate_pct=roam_rate,
            ai_total=self.ai_total,
            ai_factual_ok=self.ai_factual_ok,
            ai_factual_pct=ai_ok_pct,
            ai_avg_conf=ai_avg_conf,
            ai_avg_ms=ai_avg_ms,
            recent_events=list(self._recent_events),
        )
