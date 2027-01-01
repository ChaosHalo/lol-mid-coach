from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from lol_coach.models import (
    AccuracyAuditSnapshot,
    GankAssessment,
    GameState,
    HUDSnapshot,
    MinimapSnapshot,
    RoamOpportunity,
    TacticalGuide,
    WaveDecision,
)

DEFAULT_ADAPTIVE_PARAMS_PATH = Path(__file__).resolve().parent.parent / "data" / "adaptive_params.json"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

# Strict safety bounds so autonomous parameter evolution can NEVER drift into unsafe regimes
PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "gank_ml_weight": (0.50, 0.94),
    "gank_ml_delta_cap": (20.0, 48.0),
    "gank_high_threshold": (48.0, 62.0),
    "gank_critical_threshold": (70.0, 82.0),
    "roam_ml_weight": (0.50, 0.94),
    "roam_ml_delta_cap": (20.0, 48.0),
    "roam_base_threshold": (61.0, 72.0),
}


@dataclass
class AdaptiveParams:
    generation: int = 1
    gank_ml_weight: float = 0.75
    gank_ml_delta_cap: float = 32.0
    gank_high_threshold: float = 55.0
    gank_critical_threshold: float = 75.0
    roam_ml_weight: float = 0.72
    roam_ml_delta_cap: float = 32.0
    roam_base_threshold: float = 66.0
    fitness_score: float = 0.0
    metrics: Dict[str, Any] = field(default_factory=dict)
    updated_at: str = ""

    def clamp_inplace(self) -> "AdaptiveParams":
        for k, (lo, hi) in PARAM_BOUNDS.items():
            val = float(getattr(self, k))
            setattr(self, k, round(max(lo, min(hi, val)), 4))
        if self.gank_critical_threshold < self.gank_high_threshold + 12.0:
            self.gank_critical_threshold = round(min(84.0, self.gank_high_threshold + 14.0), 2)
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AdaptiveParams":
        p = path or DEFAULT_ADAPTIVE_PARAMS_PATH
        inst = cls()
        try:
            if p.exists():
                raw = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for f_name in cls.__dataclass_fields__:
                        if f_name in raw and raw[f_name] is not None:
                            setattr(inst, f_name, raw[f_name])
        except Exception:
            pass
        return inst.clamp_inplace()

    def save(self, path: Optional[Path] = None) -> None:
        self.clamp_inplace()
        p = path or DEFAULT_ADAPTIVE_PARAMS_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


_PARAMS_SINGLETON: Optional[AdaptiveParams] = None


def get_adaptive_params() -> AdaptiveParams:
    global _PARAMS_SINGLETON
    if _PARAMS_SINGLETON is None:
        _PARAMS_SINGLETON = AdaptiveParams.load()
    return _PARAMS_SINGLETON


def reload_adaptive_params(path: Optional[Path] = None) -> AdaptiveParams:
    global _PARAMS_SINGLETON
    _PARAMS_SINGLETON = AdaptiveParams.load(path)
    return _PARAMS_SINGLETON


def compute_evolution_fitness(
    gank_auc: float,
    gank_top15_lift: float,
    roam_auc: float,
    roam_top15_lift: float,
    win_auc: float,
    win_brier: float,
    self_tracking_pct: float = 96.0,
    safety_violation_rate: float = 0.0,
    personal_gank_auc: Optional[float] = None,
    personal_roam_auc: Optional[float] = None,
    ai_factual_pct: float = 100.0,
) -> Dict[str, Any]:
    """Compute the transparent 100-point North-Star Evolution Fitness Scorecard across 5 hard KPIs."""
    # 1) Gank Accuracy (25 pts): target AUC >= 0.78 & Top15% lift >= 3.05x
    g_auc_s = max(0.0, min(1.0, (gank_auc - 0.62) / (0.78 - 0.62)))
    g_lift_s = max(0.0, min(1.0, (gank_top15_lift - 2.0) / (3.10 - 2.0)))
    kpi_gank = round(25.0 * (0.70 * g_auc_s + 0.30 * g_lift_s), 2)

    # 2) Roam Precision (25 pts): target AUC >= 0.78 & Top15% lift >= 3.10x
    r_auc_s = max(0.0, min(1.0, (roam_auc - 0.60) / (0.78 - 0.60)))
    r_lift_s = max(0.0, min(1.0, (roam_top15_lift - 1.6) / (3.15 - 1.6)))
    kpi_roam = round(25.0 * (0.70 * r_auc_s + 0.30 * r_lift_s), 2)

    # 3) WinProb Calibration (20 pts): target AUC >= 0.85 & Brier <= 0.158
    w_auc_s = max(0.0, min(1.0, (win_auc - 0.78) / (0.86 - 0.78)))
    w_brier_s = max(0.0, min(1.0, (0.185 - win_brier) / (0.185 - 0.155)))
    kpi_win = round(20.0 * (0.60 * w_auc_s + 0.40 * w_brier_s), 2)

    # 4) Tracking Continuity & Zero-Contradiction Guardrails (15 pts)
    trk_s = max(0.0, min(1.0, (self_tracking_pct - 75.0) / (96.0 - 75.0)))
    safe_s = max(0.0, min(1.0, 1.0 - safety_violation_rate * 10.0))
    kpi_safety = round(15.0 * (0.50 * trk_s + 0.50 * safe_s), 2)

    # 5) Personal Real-Match Adaptation & AI Compliance (15 pts)
    if personal_gank_auc is not None or personal_roam_auc is not None:
        pg = max(0.0, min(1.0, ((personal_gank_auc or gank_auc) - 0.60) / 0.20))
        pr = max(0.0, min(1.0, ((personal_roam_auc or roam_auc) - 0.60) / 0.20))
        pers_core = 0.5 * pg + 0.5 * pr
    else:
        # Before personal matches accumulate, mirror pro gank/roam generalization smoothly
        pers_core = 0.5 * g_auc_s + 0.5 * r_auc_s
    ai_s = max(0.0, min(1.0, ai_factual_pct / 100.0))
    kpi_personal = round(15.0 * (0.70 * pers_core + 0.30 * ai_s), 2)

    total = round(kpi_gank + kpi_roam + kpi_win + kpi_safety + kpi_personal, 2)
    return {
        "total_score": total,
        "kpi_gank": kpi_gank,
        "kpi_roam": kpi_roam,
        "kpi_win": kpi_win,
        "kpi_safety": kpi_safety,
        "kpi_personal": kpi_personal,
        "gank_auc": round(gank_auc, 4),
        "gank_top15_lift": round(gank_top15_lift, 2),
        "roam_auc": round(roam_auc, 4),
        "roam_top15_lift": round(roam_top15_lift, 2),
        "win_auc": round(win_auc, 4),
        "win_brier": round(win_brier, 4),
        "self_tracking_pct": round(self_tracking_pct, 1),
        "safety_violation_rate": round(safety_violation_rate, 4),
    }


@dataclass
class _PendingGankExp:
    game_time: float
    match_id: str
    champ_id: str
    features: List[float]
    rule_score: float
    ml_score: float
    final_prob: float
    level: str
    start_deaths: int
    start_hp: float
    start_flash_ready: bool
    had_close_ganker: bool = False
    min_hp_seen: float = 1.0


@dataclass
class _PendingRoamExp:
    game_time: float
    match_id: str
    champ_id: str
    lane: str
    features: List[float]
    rule_score: float
    ml_score: float
    final_score: float
    recommended: bool
    start_enemy_lane_deaths: int
    start_mid_ka: int


class MatchExperienceRecorder:
    """Silently collects delayed ground-truth labeled SoloQ experiences & failure cases from LIVE games.

    - Zero FPS overhead (~30 KB per match appended to data/experience_log.jsonl).
    - Strictly disabled in Demo mode unless explicit data_dir is supplied (so unit tests stay isolated).
    - Automatically tracks all 5 North-Star live health telemetry metrics & Top failure cases.
    """

    GANK_SAMPLE_EVERY_SEC = 4.0
    ROAM_SAMPLE_EVERY_SEC = 6.0
    WIN_SAMPLE_EVERY_SEC = 20.0
    GANK_HORIZON_SEC = 25.0
    ROAM_HORIZON_SEC = 35.0
    MAX_FAILURE_CASES = 60

    def __init__(self, data_dir: Optional[Path] = None, auto_record_live: bool = True) -> None:
        self.data_dir: Path = data_dir or DEFAULT_DATA_DIR
        self._explicit_dir: bool = data_dir is not None
        self._auto_record_live: bool = auto_record_live
        self.exp_path: Path = self.data_dir / "experience_log.jsonl"
        self.failures_path: Path = self.data_dir / "failure_cases.json"
        self.history_path: Path = self.data_dir / "evolution_history.json"
        self.reset_match()

    def reset_match(self) -> None:
        self._match_id: str = f"m_{int(time.time())}"
        self._last_t: float = 0.0
        self._last_gank_sample_t: float = -999.0
        self._last_roam_sample_t: float = -999.0
        self._last_win_sample_t: float = -999.0
        self._pending_ganks: List[_PendingGankExp] = []
        self._pending_roams: List[_PendingRoamExp] = []
        self._win_buffer: List[Dict[str, Any]] = []
        self._samples_written_this_match: int = 0

        # Real-time health & anomaly telemetry
        self._alive_ticks: int = 0
        self._self_tracked_ticks: int = 0
        self._consecutive_untracked: int = 0
        self._safety_ticks: int = 0
        self._safety_violations: int = 0
        self._last_fail_log_t: Dict[str, float] = {}
        self._last_mid_deaths: Optional[int] = None
        self._recent_probs: Deque[Tuple[float, float]] = deque(maxlen=80)

    def _should_record(self, game_state: GameState) -> bool:
        return self._explicit_dir or (self._auto_record_live and game_state.source == "live")

    def _append_experience(self, record: Dict[str, Any]) -> None:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            with self.exp_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            self._samples_written_this_match += 1
        except Exception:
            pass

    def record_failure_case(
        self,
        game_time: float,
        champ_id: str,
        category: str,
        severity: str,
        summary: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        # Cooldown per category so one situation doesn't flood the failure book
        if (game_time - self._last_fail_log_t.get(category, -999.0)) < 25.0:
            return
        self._last_fail_log_t[category] = game_time
        items: List[Dict[str, Any]] = []
        try:
            if self.failures_path.exists():
                raw = json.loads(self.failures_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    items = raw
        except Exception:
            items = []
        items.insert(
            0,
            {
                "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "match_id": self._match_id,
                "game_time": round(float(game_time), 1),
                "champ_id": champ_id,
                "category": category,
                "severity": severity,
                "summary": summary,
                "details": details or {},
            },
        )
        items = items[: self.MAX_FAILURE_CASES]
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.failures_path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _is_enemy_ganker_close(game_state: GameState, minimap: MinimapSnapshot, max_dist: float = 0.22) -> bool:
        ap = game_state.active_player()
        mtr = minimap.champions.get(ap.champ_id) if ap else None
        mx = mtr.x if (mtr and mtr.visible and mtr.x is not None) else 0.5
        my = mtr.y if (mtr and mtr.visible and mtr.y is not None) else 0.5
        enemy_team = "CHAOS" if game_state.ally_team == "ORDER" else "ORDER"
        for role in ("JUNGLE", "UTILITY"):
            p = game_state.get_by_role(enemy_team, role)
            if p is None or p.is_dead:
                continue
            tr = minimap.champions.get(p.champ_id)
            if tr and tr.visible and tr.x is not None and tr.y is not None:
                if math.hypot(tr.x - mx, tr.y - my) <= max_dist:
                    return True
        return False

    @staticmethod
    def _lane_enemy_deaths(game_state: GameState, lane: str) -> int:
        roles = ("TOP",) if lane == "TOP" else ("BOTTOM", "UTILITY")
        return sum(p.deaths for p in game_state.enemies() if p.role in roles)

    def observe_tick(
        self,
        game_state: GameState,
        minimap: MinimapSnapshot,
        gank: GankAssessment,
        wave: WaveDecision,
        roam_top: RoamOpportunity,
        roam_bot: RoamOpportunity,
        guide: Optional[TacticalGuide] = None,
        hud: Optional[HUDSnapshot] = None,
        gank_features: Optional[List[float]] = None,
        gank_ml_score: Optional[float] = None,
        roam_top_features: Optional[List[float]] = None,
        roam_top_ml: Optional[float] = None,
        roam_bot_features: Optional[List[float]] = None,
        roam_bot_ml: Optional[float] = None,
        win_features: Optional[List[float]] = None,
    ) -> None:
        if not self._should_record(game_state):
            return
        t = float(game_state.game_time)
        if t + 15.0 < self._last_t:
            self.reset_match()
        self._last_t = t

        ap = game_state.active_player()
        champ_id = ap.champ_id if ap else "Unknown"
        cur_deaths = ap.deaths if ap else 0
        cur_ka = (ap.kills + ap.assists) if ap else 0
        cur_hp = float(game_state.active_vitals.hp_ratio)
        cur_flash = bool(hud.own_flash_ready) if hud is not None else (ap.has_flash if ap else True)
        mid_tr = minimap.champions.get(champ_id) if ap else None

        # 1) Live Tracking Continuity & Safety Guardrail Audit
        self._safety_ticks += 1
        if ap and not ap.is_dead and t >= 60.0:
            self._alive_ticks += 1
            if mid_tr and mid_tr.visible:
                self._self_tracked_ticks += 1
                self._consecutive_untracked = 0
            else:
                self._consecutive_untracked += 1
                if self._consecutive_untracked == 32:  # ~4s at 8 FPS
                    self.record_failure_case(
                        t, champ_id, "self_tracking_drop", "MEDIUM",
                        f"{ap.zh_name}存活状态下连续约4秒未在小地图定位到自己",
                        {"zone": mid_tr.zone if mid_tr else "UNKNOWN"},
                    )

        # Check zero-contradiction invariant
        if guide is not None and gank.level == "HIGH" and wave.action in ("FREEZE_HOLD", "PLAY_SAFE") and guide.move.action_type in ("ROAM_TOP", "ROAM_BOT"):
            self._safety_violations += 1
            self.record_failure_case(
                t, champ_id, "contradiction", "HIGH",
                f"指令矛盾：兵线要求{wave.label}但箭头指向{guide.move.label}",
            )

        # Check missed gank death
        self._recent_probs.append((t, float(gank.probability)))
        while self._recent_probs and (t - self._recent_probs[0][0]) > 15.0:
            self._recent_probs.popleft()
        if self._last_mid_deaths is not None and cur_deaths > self._last_mid_deaths:
            max_p = max((p for _, p in self._recent_probs), default=0.0)
            if max_p < 35.0:
                self.record_failure_case(
                    t, champ_id, "missed_gank", "HIGH",
                    f"中路阵亡前15秒防抓最高仅报{int(max_p)}%，疑似漏报",
                    {"max_recent_prob": round(max_p, 1)},
                )
        self._last_mid_deaths = cur_deaths

        # 2) Resolve Pending Gank Experiences (25s horizon)
        ganker_close = self._is_enemy_ganker_close(game_state, minimap, max_dist=0.22)
        still_g: List[_PendingGankExp] = []
        for ex in self._pending_ganks:
            if ganker_close:
                ex.had_close_ganker = True
            if cur_hp < ex.min_hp_seen:
                ex.min_hp_seen = cur_hp
            dt = t - ex.game_time
            died = cur_deaths > ex.start_deaths
            burned_fl = ex.start_flash_ready and (hud is not None) and (not cur_flash)
            heavy_trade_with_ganker = ex.had_close_ganker and ((ex.start_hp - ex.min_hp_seen) >= 0.22 or burned_fl)
            if died or heavy_trade_with_ganker or dt >= self.GANK_HORIZON_SEC:
                # Match pro-dataset ground truth 1:1: only count genuine gank danger (died, burned flash, or >=22% HP chunk with ganker close),
                # never label harmless mid-game chases where our Mid takes 0 damage as "got ganked"!
                y = 1 if (died or heavy_trade_with_ganker) else 0
                self._append_experience(
                    {
                        "task": "gank",
                        "match_id": ex.match_id,
                        "champ_id": ex.champ_id,
                        "game_time": round(ex.game_time, 1),
                        "x": [round(float(v), 5) for v in ex.features],
                        "y": y,
                        "rule_score": round(ex.rule_score, 1),
                        "ml_score": round(ex.ml_score, 1),
                        "final_prob": round(ex.final_prob, 1),
                    }
                )
                if y == 0 and ex.level == "CRITICAL":
                    self.record_failure_case(
                        ex.game_time, ex.champ_id, "false_critical_gank", "MEDIUM",
                        f"发出CRITICAL高危({int(ex.final_prob)}%)但25秒内安全无事",
                        {"final_prob": ex.final_prob, "ml_score": ex.ml_score},
                    )
            else:
                still_g.append(ex)
        self._pending_ganks = still_g

        # Enqueue new Gank experience every 4s while alive & on map
        in_fountain = bool(
            mid_tr and mid_tr.visible and mid_tr.x is not None and mid_tr.y is not None
            and math.hypot(mid_tr.x - (0.06 if game_state.ally_team == "ORDER" else 0.94), mid_tr.y - (0.94 if game_state.ally_team == "ORDER" else 0.06)) <= 0.14
        )
        near_mid_lane = True
        if mid_tr and mid_tr.visible and mid_tr.x is not None and mid_tr.y is not None:
            near_mid_lane = (abs((mid_tr.x + mid_tr.y) - 1.0) / math.sqrt(2.0)) <= 0.22
        if (
            gank_features is not None
            and t >= 115.0
            and ap is not None
            and not ap.is_dead
            and not in_fountain
            and near_mid_lane
            and (t - self._last_gank_sample_t) >= self.GANK_SAMPLE_EVERY_SEC
        ):
            self._last_gank_sample_t = t
            self._pending_ganks.append(
                _PendingGankExp(
                    game_time=t,
                    match_id=self._match_id,
                    champ_id=champ_id,
                    features=list(gank_features),
                    rule_score=float(gank.probability),
                    ml_score=float(gank_ml_score if gank_ml_score is not None else gank.probability),
                    final_prob=float(gank.probability),
                    level=gank.level,
                    start_deaths=cur_deaths,
                    start_hp=cur_hp,
                    start_flash_ready=cur_flash,
                    min_hp_seen=cur_hp,
                )
            )

        # 3) Resolve Pending Roam Experiences (35s horizon)
        still_r: List[_PendingRoamExp] = []
        for rx in self._pending_roams:
            dt = t - rx.game_time
            cur_ld = self._lane_enemy_deaths(game_state, rx.lane)
            hit = (cur_ld > rx.start_enemy_lane_deaths) or (cur_ka > rx.start_mid_ka)
            if hit or dt >= self.ROAM_HORIZON_SEC:
                y = 1 if hit else 0
                self._append_experience(
                    {
                        "task": "roam",
                        "match_id": rx.match_id,
                        "champ_id": rx.champ_id,
                        "lane": rx.lane,
                        "game_time": round(rx.game_time, 1),
                        "x": [round(float(v), 5) for v in rx.features],
                        "y": y,
                        "rule_score": round(rx.rule_score, 1),
                        "ml_score": round(rx.ml_score, 1),
                        "final_score": round(rx.final_score, 1),
                    }
                )
                if y == 0 and rx.recommended and rx.final_score >= 76.0:
                    self.record_failure_case(
                        rx.game_time, rx.champ_id, "roam_no_kill", "LOW",
                        f"高分推荐抓{'上路' if rx.lane == 'TOP' else '下路'}({int(rx.final_score)}分)但35秒内无击杀",
                        {"lane": rx.lane, "final_score": rx.final_score},
                    )
            else:
                still_r.append(rx)
        self._pending_roams = still_r

        if (
            t >= 180.0
            and ap is not None
            and not ap.is_dead
            and (t - self._last_roam_sample_t) >= self.ROAM_SAMPLE_EVERY_SEC
        ):
            self._last_roam_sample_t = t
            for lane, ropp, rfeat, rml in (
                ("TOP", roam_top, roam_top_features, roam_top_ml),
                ("BOT", roam_bot, roam_bot_features, roam_bot_ml),
            ):
                if rfeat is not None:
                    self._pending_roams.append(
                        _PendingRoamExp(
                            game_time=t,
                            match_id=self._match_id,
                            champ_id=champ_id,
                            lane=lane,
                            features=list(rfeat),
                            rule_score=float(ropp.score),
                            ml_score=float(rml if rml is not None else ropp.score),
                            final_score=float(ropp.score),
                            recommended=bool(ropp.recommended),
                            start_enemy_lane_deaths=self._lane_enemy_deaths(game_state, lane),
                            start_mid_ka=cur_ka,
                        )
                    )

        # 4) Buffer WinProb experiences (labeled on match end!)
        if win_features is not None and t >= 180.0 and (t - self._last_win_sample_t) >= self.WIN_SAMPLE_EVERY_SEC:
            self._last_win_sample_t = t
            self._win_buffer.append(
                {
                    "task": "win",
                    "match_id": self._match_id,
                    "champ_id": champ_id,
                    "game_time": round(t, 1),
                    "x": [round(float(v), 5) for v in win_features],
                }
            )

    def finalize_match(self, last_game_state: Optional[GameState]) -> int:
        """Flush buffered WinProb samples on match end if match outcome (GameEnd event) is known."""
        written = 0
        if last_game_state is None or not self._should_record(last_game_state):
            self.reset_match()
            return 0

        # Look for official Riot GameEnd event ("Win" / "Lose") in recent_events
        outcome_win: Optional[int] = None
        for ev in reversed(last_game_state.recent_events or []):
            if str(ev.get("EventName", "")) == "GameEnd":
                res_str = str(ev.get("Result", "")).strip().lower()
                if res_str == "win":
                    outcome_win = 1
                elif res_str == "lose":
                    outcome_win = 0
                break

        if outcome_win is not None and self._win_buffer:
            for item in self._win_buffer:
                item["y"] = outcome_win
                self._append_experience(item)
                written += 1

        self.reset_match()
        return written

    def get_summary(self) -> Dict[str, Any]:
        """Return live telemetry + stored personal sample counts + evolution history for the Dashboard."""
        params = get_adaptive_params()
        personal_counts = {"gank": 0, "roam": 0, "win": 0, "matches": 0}
        match_ids = set()
        try:
            if self.exp_path.exists():
                with self.exp_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        tk = obj.get("task")
                        if tk in personal_counts:
                            personal_counts[tk] += 1
                        mid = obj.get("match_id")
                        if mid:
                            match_ids.add(mid)
                personal_counts["matches"] = len(match_ids)
        except Exception:
            pass

        failures: List[Dict[str, Any]] = []
        try:
            if self.failures_path.exists():
                raw = json.loads(self.failures_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    failures = raw[:6]
        except Exception:
            pass

        history: List[Dict[str, Any]] = []
        try:
            if self.history_path.exists():
                raw = json.loads(self.history_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    history = raw[:8]
        except Exception:
            pass

        track_pct = (
            round((self._self_tracked_ticks / float(self._alive_ticks)) * 100.0, 1)
            if self._alive_ticks > 0
            else None
        )
        return {
            "generation": params.generation,
            "fitness_score": params.fitness_score,
            "metrics": params.metrics,
            "params": params.to_dict(),
            "personal_samples": personal_counts,
            "samples_this_match": self._samples_written_this_match,
            "live_self_tracking_pct": track_pct,
            "live_safety_violations": self._safety_violations,
            "recent_failures": failures,
            "history": history,
        }
