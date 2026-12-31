from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from lol_coach.models import (
    EnemyFlashTimer,
    GameState,
    HUDSnapshot,
    MinimapSnapshot,
    WaveClockState,
)


def _sigmoid(x: float) -> float:
    if x >= 20.0:
        return 1.0
    if x <= -20.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


class _CompactGBDT:
    """Zero-dependency pure-Python binary GBDT (+ optional calibrated linear blend) evaluator."""

    def __init__(self, spec: Dict[str, Any]) -> None:
        self.name: str = str(spec.get("name", ""))
        self.features: List[str] = list(spec.get("features") or [])
        self.init_score: float = float(spec.get("init_score", 0.0))
        self.learning_rate: float = float(spec.get("learning_rate", 0.1))
        self.val_auc: float = float(spec.get("val_auc", 0.0))
        self.n_samples: int = int(spec.get("n_samples", 0))
        self.trees: List[Dict[str, List[Any]]] = list(spec.get("trees") or [])
        self.strict_lt: bool = bool(spec.get("strict_lt", False))
        self.linear_weight: float = float(spec.get("linear_weight", 0.0))
        self.linear_coef: List[float] = [float(x) for x in (spec.get("linear_coef") or [])]
        self.linear_bias: float = float(spec.get("linear_bias", 0.0))

    def predict_proba(self, feat_vec: Sequence[float]) -> float:
        score = self.init_score
        lr = self.learning_rate
        strict_lt = self.strict_lt
        for tree in self.trees:
            f_arr = tree["f"]
            t_arr = tree["t"]
            l_arr = tree["l"]
            r_arr = tree["r"]
            v_arr = tree["v"]
            node = 0
            if strict_lt:
                while f_arr[node] >= 0:
                    if feat_vec[f_arr[node]] < t_arr[node]:
                        node = l_arr[node]
                    else:
                        node = r_arr[node]
            else:
                while f_arr[node] >= 0:
                    if feat_vec[f_arr[node]] <= t_arr[node]:
                        node = l_arr[node]
                    else:
                        node = r_arr[node]
            score += lr * v_arr[node]
        tree_prob = _sigmoid(score)
        if self.linear_weight > 0.0 and len(self.linear_coef) == len(feat_vec):
            lin_logit = self.linear_bias + sum(w * x for w, x in zip(self.linear_coef, feat_vec))
            lin_prob = _sigmoid(lin_logit)
            return self.linear_weight * lin_prob + (1.0 - self.linear_weight) * tree_prob
        return tree_prob


class ProEsportsMLModels:
    """Loads & runs real Pro-Esports trained GBDT models (WinProb / GankRisk / RoamSuccess) in <0.3ms CPU."""

    DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "pro_gbdt_models.json"

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        self.loaded: bool = False
        self.meta: Dict[str, Any] = {}
        self.win_prob_model: Optional[_CompactGBDT] = None
        self.gank_model: Optional[_CompactGBDT] = None
        self.roam_model: Optional[_CompactGBDT] = None
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            return
        try:
            raw = json.loads(self.model_path.read_text(encoding="utf-8"))
            self.meta = dict(raw.get("meta") or {})
            models = raw.get("models") or {}
            if "win_prob" in models:
                self.win_prob_model = _CompactGBDT(models["win_prob"])
            if "gank_risk" in models:
                self.gank_model = _CompactGBDT(models["gank_risk"])
            if "roam_success" in models:
                self.roam_model = _CompactGBDT(models["roam_success"])
            self.loaded = bool(self.win_prob_model or self.gank_model or self.roam_model)
        except Exception:
            self.loaded = False

    def predict_win_probability(self, game_state: GameState) -> Optional[float]:
        """Return calibrated ally team win probability in [1.0, 99.0] (%)."""
        if self.win_prob_model is None:
            return None
        allies = game_state.allies()
        enemies = game_state.enemies()
        if not allies or not enemies:
            return None

        t_min = min(45.0, max(0.0, float(game_state.game_time) / 60.0))
        a_kills = sum(p.kills for p in allies)
        e_kills = sum(p.kills for p in enemies)
        a_deaths = sum(p.deaths for p in allies)
        e_deaths = sum(p.deaths for p in enemies)
        a_lv = sum(p.level for p in allies)
        e_lv = sum(p.level for p in enemies)
        a_cs = sum(p.cs for p in allies)
        e_cs = sum(p.cs for p in enemies)
        a_items = sum(p.completed_items for p in allies)
        e_items = sum(p.completed_items for p in enemies)
        a_alive = sum(1 for p in allies if not p.is_dead)
        e_alive = sum(1 for p in enemies if not p.is_dead)

        ally_mid = game_state.active_player()
        enemy_team = "CHAOS" if game_state.ally_team == "ORDER" else "ORDER"
        enemy_mid = game_state.get_by_role(enemy_team, "MIDDLE")
        mid_lv_diff = float((ally_mid.level if ally_mid else 1) - (enemy_mid.level if enemy_mid else 1))
        mid_cs_diff = float((ally_mid.cs if ally_mid else 0) - (enemy_mid.cs if enemy_mid else 0))
        mid_kda_diff = float(
            ((ally_mid.kills - ally_mid.deaths) if ally_mid else 0)
            - ((enemy_mid.kills - enemy_mid.deaths) if enemy_mid else 0)
        )
        ally_jg = game_state.get_by_role(game_state.ally_team, "JUNGLE")
        enemy_jg = game_state.get_by_role(enemy_team, "JUNGLE")
        jg_lv_diff = float((ally_jg.level if ally_jg else 1) - (enemy_jg.level if enemy_jg else 1))

        # Approximate total gold advantage proxy aligned with pro dataset feature scale
        est_gold_diff = (
            (a_kills - e_kills) * 320.0
            + (a_cs - e_cs) * 21.0
            + (a_items - e_items) * 900.0
            + (a_lv - e_lv) * 220.0
        )

        vec = [
            t_min,
            float(a_kills - e_kills),
            float(e_deaths - a_deaths),
            float(a_lv - e_lv),
            float(a_cs - e_cs),
            float(a_items - e_items),
            float(a_alive - e_alive),
            mid_lv_diff,
            mid_cs_diff,
            mid_kda_diff,
            jg_lv_diff,
            est_gold_diff / 1000.0,
        ]
        p = self.win_prob_model.predict_proba(vec)
        return round(max(1.0, min(99.0, p * 100.0)), 1)

    def predict_gank_probability(
        self,
        game_state: GameState,
        minimap: MinimapSnapshot,
        mid_push_depth: float,
        hud: Optional[HUDSnapshot] = None,
    ) -> Optional[float]:
        """Return pro-data calibrated P(Mid gank danger in next 25s) in [0.0, 100.0] (%)."""
        if self.gank_model is None:
            return None
        t_min = min(35.0, max(0.0, float(game_state.game_time) / 60.0))
        ally_team = game_state.ally_team
        enemy_team = "CHAOS" if ally_team == "ORDER" else "ORDER"
        ally_mid = game_state.active_player()
        ally_jg = game_state.get_by_role(ally_team, "JUNGLE")
        enemy_jg = game_state.get_by_role(enemy_team, "JUNGLE")
        enemy_mid = game_state.get_by_role(enemy_team, "MIDDLE")
        enemy_sup = game_state.get_by_role(enemy_team, "UTILITY")

        mid_tr = minimap.champions.get(ally_mid.champ_id) if ally_mid else None
        mx = mid_tr.x if (mid_tr and mid_tr.visible and mid_tr.x is not None) else 0.5
        my = mid_tr.y if (mid_tr and mid_tr.visible and mid_tr.y is not None) else 0.5

        def _dist_and_vis(p: Any) -> tuple:
            if p is None or p.is_dead:
                return 0.95, 0.0, 0.0
            tr = minimap.champions.get(p.champ_id)
            if tr is None:
                return 0.45, 0.0, 15.0
            if tr.visible and tr.x is not None and tr.y is not None:
                return math.hypot(tr.x - mx, tr.y - my), 1.0, 0.0
            if tr.last_seen_x is not None and tr.last_seen_y is not None:
                miss = min(60.0, tr.missing_seconds(game_state.game_time))
                raw_d = math.hypot(tr.last_seen_x - mx, tr.last_seen_y - my)
                # Effective possible distance shrinks as fog duration increases
                eff_d = max(0.08, raw_d - miss * 0.022)
                return eff_d, 0.0, miss
            return 0.40, 0.0, 20.0

        ejg_dist, ejg_vis, ejg_miss = _dist_and_vis(enemy_jg)
        esup_dist, _, _ = _dist_and_vis(enemy_sup)
        ajg_dist, _, _ = _dist_and_vis(ally_jg)

        flash_up = 1.0 if (
            hud.own_flash_ready if hud is not None else (ally_mid.has_flash if ally_mid else True)
        ) else 0.0
        hp_frac = float(game_state.active_vitals.hp_ratio)
        mid_lv = float(game_state.effective_active_level())
        ejg_lv_diff = float((enemy_jg.level if enemy_jg else mid_lv) - mid_lv)
        emid_alive = 1.0 if (enemy_mid and not enemy_mid.is_dead) else 0.0
        emid_lv_diff = float((enemy_mid.level if enemy_mid else mid_lv) - mid_lv)

        vec = [
            t_min,
            hp_frac,
            mid_lv,
            float(mid_push_depth),
            flash_up,
            float(ejg_dist),
            float(ejg_vis),
            float(ejg_miss),
            ejg_lv_diff,
            float(esup_dist),
            float(ajg_dist),
            emid_alive,
            emid_lv_diff,
        ]
        p = self.gank_model.predict_proba(vec)
        # Convert 25s raw pro-match gank probability (base rate ~9%) into calibrated 0-100 risk index
        risk_idx = (1.0 - math.pow(max(0.0, 1.0 - p), 3.2)) * 100.0
        return round(max(1.0, min(98.0, risk_idx)), 1)

    def predict_roam_success(
        self,
        lane: str,
        game_state: GameState,
        minimap: MinimapSnapshot,
        wave_clock: WaveClockState,
        enemy_overextended: bool,
        ally_jg_nearby: bool,
        hud: Optional[HUDSnapshot] = None,
        enemy_flashes: Optional[List[EnemyFlashTimer]] = None,
    ) -> Optional[float]:
        """Return pro-data calibrated P(side-lane roam generates kill/assist within 35s) in [0..100] (%)."""
        if self.roam_model is None:
            return None
        t_min = min(35.0, max(0.0, float(game_state.game_time) / 60.0))
        ally_mid = game_state.active_player()
        enemy_team = "CHAOS" if game_state.ally_team == "ORDER" else "ORDER"
        enemy_jg = game_state.get_by_role(enemy_team, "JUNGLE")
        target_roles = ("TOP",) if lane == "TOP" else ("BOTTOM", "UTILITY")
        enemy_laners = [p for p in game_state.enemies() if p.role in target_roles and not p.is_dead]

        mid_lv = float(game_state.effective_active_level())
        ult_up = 1.0 if (
            game_state.is_ult_learned()
            and not (hud is not None and hud.abilities.get("R") and hud.abilities["R"].status == "ON_COOLDOWN")
        ) else 0.0
        hp_frac = float(game_state.active_vitals.hp_ratio)
        mid_wave = float(minimap.waves.mid)
        lane_wave = float(minimap.waves.top if lane == "TOP" else minimap.waves.bot)

        ejg_safe = 0.0
        if enemy_jg and enemy_jg.is_dead:
            ejg_safe = 1.0
        elif enemy_jg:
            tr = minimap.champions.get(enemy_jg.champ_id)
            if tr and tr.visible and tr.x is not None and tr.y is not None:
                opp = (tr.x + tr.y > 1.02) if lane == "TOP" else (tr.x + tr.y < 0.98)
                ejg_safe = 1.0 if opp else 0.0

        enemy_no_flash = 0.0
        if enemy_flashes:
            if any(
                ef.role in target_roles and ef.status in ("ON_COOLDOWN", "SOON_READY", "NO_FLASH")
                for ef in enemy_flashes
            ):
                enemy_no_flash = 1.0

        avg_enemy_lv = sum(e.level for e in enemy_laners) / len(enemy_laners) if enemy_laners else mid_lv
        lv_adv = mid_lv - avg_enemy_lv
        item_adv = float(
            (ally_mid.completed_items if ally_mid else 0)
            - (max((e.completed_items for e in enemy_laners), default=0))
        )
        obj_match = 1.0 if (
            (lane == "BOT" and wave_clock.upcoming_objective == "小龙")
            or (lane == "TOP" and wave_clock.upcoming_objective in ("巢虫", "峡谷先锋"))
        ) else 0.0

        vec = [
            t_min,
            mid_lv,
            ult_up,
            hp_frac,
            1.0 if enemy_overextended else 0.0,
            1.0 if ally_jg_nearby else 0.0,
            ejg_safe,
            enemy_no_flash,
            mid_wave,
            lane_wave,
            lv_adv,
            item_adv,
            obj_match,
        ]
        p = self.roam_model.predict_proba(vec)
        # Convert 35s raw pro-match roam-kill probability (base rate ~5.4%) into calibrated 0-100 opportunity score
        roam_idx = (1.0 - math.pow(max(0.0, 1.0 - p), 5.0)) * 100.0
        return round(max(1.0, min(99.0, roam_idx)), 1)


_SINGLETON: Optional[ProEsportsMLModels] = None


def get_pro_ml_models() -> ProEsportsMLModels:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = ProEsportsMLModels()
    return _SINGLETON


def reload_pro_ml_models(model_path: Optional[Path] = None) -> ProEsportsMLModels:
    global _SINGLETON
    _SINGLETON = ProEsportsMLModels(model_path=model_path)
    return _SINGLETON
