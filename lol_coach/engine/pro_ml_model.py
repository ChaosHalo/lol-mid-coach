from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from lol_coach.data.champions import get_champion_profile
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
    """Zero-dependency pure-Python binary GBDT ensemble (XGBoost + optional LightGBM + optional Linear)."""

    def __init__(self, spec: Dict[str, Any]) -> None:
        self.name: str = str(spec.get("name", ""))
        self.features: List[str] = list(spec.get("features") or [])
        self.init_score: float = float(spec.get("init_score", 0.0))
        self.learning_rate: float = float(spec.get("learning_rate", 0.1))
        self.val_auc: float = float(spec.get("val_auc", 0.0))
        self.n_samples: int = int(spec.get("n_samples", 0))
        self.trees: List[Dict[str, List[Any]]] = list(spec.get("trees") or [])
        self.strict_lt: bool = bool(spec.get("strict_lt", False))
        # Optional LightGBM sibling ensemble (uses <= splits)
        self.lgb_trees: List[Dict[str, List[Any]]] = list(spec.get("lgb_trees") or [])
        self.lgb_init_score: float = float(spec.get("lgb_init_score", 0.0))
        self.lgb_weight: float = float(spec.get("lgb_weight", 0.0))
        # Optional folded monotonic linear blend
        self.linear_weight: float = float(spec.get("linear_weight", 0.0))
        self.linear_coef: List[float] = [float(x) for x in (spec.get("linear_coef") or [])]
        self.linear_bias: float = float(spec.get("linear_bias", 0.0))
        # Optional Platt temperature calibration on ensemble logit (default identity: a=1.0, b=0.0)
        self.cal_a: float = float(spec.get("cal_a", 1.0))
        self.cal_b: float = float(spec.get("cal_b", 0.0))

    @staticmethod
    def _eval_forest(
        trees: List[Dict[str, List[Any]]],
        init_score: float,
        lr: float,
        strict_lt: bool,
        feat_vec: Sequence[float],
    ) -> float:
        score = init_score
        for tree in trees:
            f_arr = tree["f"]
            t_arr = tree["t"]
            l_arr = tree["l"]
            r_arr = tree["r"]
            v_arr = tree["v"]
            node = 0
            if strict_lt:
                while f_arr[node] >= 0:
                    node = l_arr[node] if feat_vec[f_arr[node]] < t_arr[node] else r_arr[node]
            else:
                while f_arr[node] >= 0:
                    node = l_arr[node] if feat_vec[f_arr[node]] <= t_arr[node] else r_arr[node]
            score += lr * v_arr[node]
        return _sigmoid(score)

    def predict_proba(self, feat_vec: Sequence[float]) -> float:
        if self.lgb_weight >= 1.0 and self.lgb_trees:
            tree_prob = self._eval_forest(self.lgb_trees, self.lgb_init_score, 1.0, False, feat_vec)
        else:
            tree_prob = self._eval_forest(self.trees, self.init_score, self.learning_rate, self.strict_lt, feat_vec)
            if self.lgb_weight > 0.0 and self.lgb_trees:
                lgb_prob = self._eval_forest(self.lgb_trees, self.lgb_init_score, 1.0, False, feat_vec)
                tree_prob = (1.0 - self.lgb_weight) * tree_prob + self.lgb_weight * lgb_prob
        if self.linear_weight > 0.0 and len(self.linear_coef) == len(feat_vec):
            lin_logit = self.linear_bias + sum(w * x for w, x in zip(self.linear_coef, feat_vec))
            lin_prob = _sigmoid(lin_logit)
            prob = self.linear_weight * lin_prob + (1.0 - self.linear_weight) * tree_prob
        else:
            prob = tree_prob
        if self.cal_a != 1.0 or self.cal_b != 0.0:
            p_clip = max(1e-6, min(1.0 - 1e-6, prob))
            logit = math.log(p_clip / (1.0 - p_clip))
            return _sigmoid(self.cal_a * logit + self.cal_b)
        return prob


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
        # Last evaluated feature vectors & raw scores (zero-overhead hook for live experience recording)
        self.last_win_vec: Optional[List[float]] = None
        self.last_gank_vec: Optional[List[float]] = None
        self.last_gank_score: Optional[float] = None
        self.last_roam_vecs: Dict[str, List[float]] = {}
        self.last_roam_scores: Dict[str, float] = {}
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
        a_assists = sum(p.assists for p in allies)
        e_assists = sum(p.assists for p in enemies)
        a_lv = sum(p.level for p in allies)
        e_lv = sum(p.level for p in enemies)
        a_cs = sum(p.cs for p in allies)
        e_cs = sum(p.cs for p in enemies)
        a_items = sum(p.completed_items for p in allies)
        e_items = sum(p.completed_items for p in enemies)
        a_alive = sum(1 for p in allies if not p.is_dead)
        e_alive = sum(1 for p in enemies if not p.is_dead)
        a_powers = [float(p.power_score) for p in allies]
        e_powers = [float(p.power_score) for p in enemies]
        team_power_diff = sum(a_powers) - sum(e_powers)
        max_carry_diff = (max(a_powers) if a_powers else 0.0) - (max(e_powers) if e_powers else 0.0)
        side_roles = ("TOP", "BOTTOM", "UTILITY")
        bot_top_power_diff = (
            sum(float(p.power_score) for p in allies if p.role in side_roles)
            - sum(float(p.power_score) for p in enemies if p.role in side_roles)
        )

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
        est_gold_k = est_gold_diff / 1000.0
        tower_diff = float(game_state.ally_towers - game_state.enemy_towers)
        inhib_diff = float(game_state.ally_inhibs - game_state.enemy_inhibs)
        dragon_diff = float(game_state.ally_dragons - game_state.enemy_dragons)
        baron_diff = float(game_state.ally_barons - game_state.enemy_barons)
        grub_herald_diff = float(
            (game_state.ally_grubs + 2 * game_state.ally_heralds)
            - (game_state.enemy_grubs + 2 * game_state.enemy_heralds)
        )
        gold_per_sqrt_t = est_gold_k / math.sqrt(max(t_min, 4.0))
        alive_diff_late = float(a_alive - e_alive) * min(1.8, max(0.25, (t_min - 6.0) / 14.0))
        dragon_soul_adv = (
            (1.0 if game_state.ally_dragons >= 3 else 0.0)
            + (1.0 if game_state.ally_dragons >= 4 else 0.0)
            - (1.0 if game_state.enemy_dragons >= 3 else 0.0)
            - (1.0 if game_state.enemy_dragons >= 4 else 0.0)
        )
        tower_inhib_late = (tower_diff + 3.0 * inhib_diff) * min(1.6, max(0.3, t_min / 20.0))
        gold_x_late = est_gold_k * min(1.5, max(0.3, t_min / 22.0))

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
            est_gold_k,
            tower_diff,
            inhib_diff,
            dragon_diff,
            baron_diff,
            grub_herald_diff,
            gold_per_sqrt_t,
            float(a_assists - e_assists),
            team_power_diff,
            max_carry_diff,
            alive_diff_late,
            dragon_soul_adv,
            tower_inhib_late,
            gold_x_late,
            bot_top_power_diff,
        ]
        n_expected = len(self.win_prob_model.features) or len(vec)
        self.last_win_vec = list(vec)
        p = self.win_prob_model.predict_proba(vec[:n_expected])
        return round(max(1.0, min(99.0, p * 100.0)), 1)

    def predict_gank_probability(
        self,
        game_state: GameState,
        minimap: MinimapSnapshot,
        mid_push_depth: float,
        hud: Optional[HUDSnapshot] = None,
        wave_clock: Optional[WaveClockState] = None,
        hp_drop_5s: float = 0.0,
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

        def _dist_vis_closing(p: Any) -> tuple:
            if p is None or p.is_dead:
                return 0.95, 0.0, 0.0, 0.0
            tr = minimap.champions.get(p.champ_id)
            if tr is None:
                return 0.45, 0.0, 15.0, 0.0
            if tr.visible and tr.x is not None and tr.y is not None:
                dx = mx - tr.x
                dy = my - tr.y
                dist = math.hypot(dx, dy)
                closing = (tr.vx * dx + tr.vy * dy) / max(dist, 0.02)
                closing = max(-0.06, min(0.06, closing))
                return dist, 1.0, 0.0, closing
            if tr.last_seen_x is not None and tr.last_seen_y is not None:
                miss = min(60.0, tr.missing_seconds(game_state.game_time))
                raw_d = math.hypot(tr.last_seen_x - mx, tr.last_seen_y - my)
                # Never collapse fog distance to 0.08 melee range (causes 70%+ false-alarm skew vs pro training)!
                # For 0..20s fog: approach conservatively with a realistic 0.24 fog floor;
                # After 20s unspotted: uncertainty increases back toward map-average jungle distance (0.42).
                fog_floor = 0.34 if (tr.zone == "ENEMY_BASE" or (raw_d >= 0.48 and miss <= 10.0)) else 0.24
                if miss <= 20.0:
                    eff_d = max(fog_floor, raw_d - miss * 0.014)
                else:
                    d20 = max(fog_floor, raw_d - 20.0 * 0.014)
                    decay_alpha = min(1.0, (miss - 20.0) / 25.0)
                    eff_d = d20 + decay_alpha * (0.42 - d20)
                return eff_d, 0.0, miss, 0.0
            return 0.42, 0.0, 20.0, 0.0

        ejg_dist, ejg_vis, ejg_miss, ejg_closing = _dist_vis_closing(enemy_jg)
        esup_dist, _, _, esup_closing = _dist_vis_closing(enemy_sup)
        ajg_dist, _, _, ajg_closing = _dist_vis_closing(ally_jg)
        emid_dist, _, _, emid_closing = _dist_vis_closing(enemy_mid)

        # Count local enemies & allies within 0.26 radius of Mid + closest non-Mid enemy (catches Top roams!)
        enemy_near_mid = 0
        min_any_nonmid_dist = 0.95
        for ep in game_state.enemies():
            d_e, vis_e, _, _ = _dist_vis_closing(ep)
            if not ep.is_dead:
                if d_e < 0.26 and (vis_e > 0.5 or ep.role == "MIDDLE"):
                    enemy_near_mid += 1
                if ep.role != "MIDDLE" and d_e < min_any_nonmid_dist:
                    min_any_nonmid_dist = d_e
        ally_near_mid = 0
        for ap in game_state.allies():
            if ap.is_dead:
                continue
            if ally_mid and ap.champ_id == ally_mid.champ_id:
                ally_near_mid += 1
                continue
            d_a, vis_a, _, _ = _dist_vis_closing(ap)
            if d_a < 0.26 and vis_a > 0.5:
                ally_near_mid += 1
        mid_local_num_diff = float(enemy_near_mid - ally_near_mid)
        ejg_power_diff = float((enemy_jg.power_score if enemy_jg else 0.0) - (ally_jg.power_score if ally_jg else 0.0))

        flash_up = 1.0 if (
            hud.own_flash_ready if hud is not None else (ally_mid.has_flash if ally_mid else True)
        ) else 0.0
        hp_frac = float(game_state.active_vitals.hp_ratio)
        mid_lv = float(game_state.effective_active_level())
        ejg_lv_diff = float((enemy_jg.level if enemy_jg else mid_lv) - mid_lv)
        emid_alive = 1.0 if (enemy_mid and not enemy_mid.is_dead) else 0.0
        emid_lv_diff = float((enemy_mid.level if enemy_mid else mid_lv) - mid_lv)

        min_ganker_dist = min(ejg_dist, esup_dist)
        ejg_ult_window = 1.0 if (enemy_jg and not enemy_jg.is_dead and enemy_jg.level >= 6) else 0.0
        obj_soon = 0.0
        if wave_clock is not None and wave_clock.seconds_to_objective is not None and wave_clock.seconds_to_objective <= 55.0:
            obj_soon = 1.0
        else:
            t_now = float(game_state.game_time)
            if (game_state.next_drake_time is not None and 0.0 <= game_state.next_drake_time - t_now <= 55.0) or (
                game_state.next_grubs_time is not None and 0.0 <= game_state.next_grubs_time - t_now <= 55.0
            ):
                obj_soon = 1.0

        mid_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Ahri", "MIDDLE")
        ejg_prof = get_champion_profile(enemy_jg.champ_id, "JUNGLE") if enemy_jg else get_champion_profile("LeeSin", "JUNGLE")
        esup_prof = get_champion_profile(enemy_sup.champ_id, "UTILITY") if enemy_sup else get_champion_profile("Thresh", "UTILITY")
        emid_prof = get_champion_profile(enemy_mid.champ_id, "MIDDLE") if enemy_mid else get_champion_profile("Orianna", "MIDDLE")

        hp_loss_x_depth = (1.0 - hp_frac) * float(mid_push_depth)
        depth_x_no_flash = float(mid_push_depth) * (1.0 - flash_up)
        ejg_closing_near = float(ejg_closing) / max(0.12, float(ejg_dist))
        esup_closing_near = float(esup_closing) / max(0.12, float(esup_dist))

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
            float(ejg_closing),
            float(esup_closing),
            float(min_ganker_dist),
            float(emid_dist),
            float(max(-0.4, min(0.8, hp_drop_5s))),
            ejg_ult_window,
            obj_soon,
            float(mid_prof.mobility),
            float(ejg_prof.gank_threat),
            float(esup_prof.roam_affinity),
            float(emid_prof.cc_setup),
            hp_loss_x_depth,
            depth_x_no_flash,
            ejg_closing_near,
            esup_closing_near,
            float(emid_closing),
            float(ajg_closing),
            float(enemy_near_mid),
            mid_local_num_diff,
            float(min_any_nonmid_dist),
            ejg_power_diff,
        ]
        n_expected = len(self.gank_model.features) or len(vec)
        self.last_gank_vec = list(vec)
        p = self.gank_model.predict_proba(vec[:n_expected])
        # Convert 25s raw pro-match gank probability (base rate ~9%) into calibrated 0-100 risk index
        risk_idx = (1.0 - math.pow(max(0.0, 1.0 - p), 3.2)) * 100.0
        out_val = round(max(1.0, min(98.0, risk_idx)), 1)
        self.last_gank_score = out_val
        return out_val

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
        ally_team = game_state.ally_team
        enemy_team = "CHAOS" if ally_team == "ORDER" else "ORDER"
        ally_mid = game_state.active_player()
        ally_jg = game_state.get_by_role(ally_team, "JUNGLE")
        enemy_jg = game_state.get_by_role(enemy_team, "JUNGLE")
        enemy_mid = game_state.get_by_role(enemy_team, "MIDDLE")
        target_roles = ("TOP",) if lane == "TOP" else ("BOTTOM", "UTILITY")
        ally_laners = [p for p in game_state.allies() if p.role in target_roles]
        enemy_laners = [p for p in game_state.enemies() if p.role in target_roles and not p.is_dead]

        mid_lv = float(game_state.effective_active_level())
        ult_up = 1.0 if (
            game_state.is_ult_learned()
            and not (hud is not None and hud.abilities.get("R") and hud.abilities["R"].status == "ON_COOLDOWN")
        ) else 0.0
        hp_frac = float(game_state.active_vitals.hp_ratio)
        mid_wave = float(minimap.waves.mid)
        lane_wave = float(minimap.waves.top if lane == "TOP" else minimap.waves.bot)

        # Target lane focal coordinate in minimap (x, y)
        default_anchor = (0.18, 0.18) if lane == "TOP" else (0.82, 0.82)
        e_pts = []
        for ep in enemy_laners:
            tr = minimap.champions.get(ep.champ_id)
            if tr and tr.visible and tr.x is not None and tr.y is not None:
                e_pts.append((tr.x, tr.y))
        if e_pts:
            tx = sum(pt[0] for pt in e_pts) / len(e_pts)
            ty = sum(pt[1] for pt in e_pts) / len(e_pts)
        else:
            tx, ty = default_anchor

        def _champ_pos(p: Any, fallback: Optional[tuple] = None) -> Optional[tuple]:
            if p is None or p.is_dead:
                return None
            tr = minimap.champions.get(p.champ_id)
            if tr and tr.visible and tr.x is not None and tr.y is not None:
                return (tr.x, tr.y)
            if tr and tr.last_seen_x is not None and tr.last_seen_y is not None and tr.missing_seconds(game_state.game_time) <= 20.0:
                return (tr.last_seen_x, tr.last_seen_y)
            return fallback

        mid_pos = _champ_pos(ally_mid, fallback=(0.50, 0.50)) or (0.50, 0.50)
        dist_mid_to_lane = math.hypot(mid_pos[0] - tx, mid_pos[1] - ty)

        ajg_pos = _champ_pos(ally_jg)
        ajg_dist_to_lane = math.hypot(ajg_pos[0] - tx, ajg_pos[1] - ty) if ajg_pos else (0.35 if ally_jg_nearby else 0.65)

        ejg_safe = 0.0
        ejg_pos = _champ_pos(enemy_jg)
        if enemy_jg and enemy_jg.is_dead:
            ejg_safe = 1.0
            ejg_dist_to_lane = 0.95
        elif ejg_pos is not None:
            opp = (ejg_pos[0] + ejg_pos[1] > 1.02) if lane == "TOP" else (ejg_pos[0] + ejg_pos[1] < 0.98)
            ejg_safe = 1.0 if opp else 0.0
            ejg_dist_to_lane = math.hypot(ejg_pos[0] - tx, ejg_pos[1] - ty)
        else:
            ejg_dist_to_lane = 0.55

        emid_pos = _champ_pos(enemy_mid, fallback=(0.50, 0.50) if (enemy_mid and not enemy_mid.is_dead) else None)
        emid_dist_to_lane = math.hypot(emid_pos[0] - tx, emid_pos[1] - ty) if emid_pos else 0.95

        # Ally side-laner HP from HUD scanner (falls back to 0.78 when HUD not confident; never 0.0 if alive!)
        ally_lane_hp = 0.78
        if hud is not None:
            ahuds = [t for t in hud.get_teammates_by_roles(target_roles) if not t.is_dead]
            if ahuds:
                confident = [t for t in ahuds if t.confidence > 0.0]
                if confident:
                    ally_lane_hp = max(0.12, sum(t.hp_ratio for t in confident) / len(confident))
            elif ally_laners and all(p.is_dead for p in ally_laners):
                ally_lane_hp = 0.0
        elif ally_laners and all(p.is_dead for p in ally_laners):
            ally_lane_hp = 0.0

        # Local numbers advantage near target lane (both 0.30 quadrant & tight 0.18 combat radius)
        ally_near = 0
        ally_near_tight = 0
        for ap in game_state.allies():
            pos = _champ_pos(ap, fallback=default_anchor if (ap.role in target_roles and not ap.is_dead) else None)
            if pos is not None:
                d_a = math.hypot(pos[0] - tx, pos[1] - ty)
                if d_a < 0.30:
                    ally_near += 1
                if d_a < 0.18:
                    ally_near_tight += 1
        enemy_near = 0
        enemy_near_tight = 0
        for ep in game_state.enemies():
            pos = _champ_pos(ep, fallback=default_anchor if (ep.role in target_roles and not ep.is_dead) else None)
            if pos is not None:
                d_e = math.hypot(pos[0] - tx, pos[1] - ty)
                if d_e < 0.30:
                    enemy_near += 1
                if d_e < 0.18:
                    enemy_near_tight += 1
        numbers_adv = float(ally_near - enemy_near)

        def _closing_to_target(p: Any) -> float:
            if p is None or p.is_dead:
                return 0.0
            tr = minimap.champions.get(p.champ_id)
            if tr and tr.visible and tr.x is not None and tr.y is not None:
                dx, dy = tx - tr.x, ty - tr.y
                d = max(0.02, math.hypot(dx, dy))
                return max(-0.06, min(0.06, (tr.vx * dx + tr.vy * dy) / d))
            return 0.0

        mid_closing_to_lane = _closing_to_target(ally_mid)
        ajg_closing_to_lane = _closing_to_target(ally_jg)
        ejg_closing_to_lane = _closing_to_target(enemy_jg)
        emid_closing_to_lane = _closing_to_target(enemy_mid)

        alive_ally_laners = [p for p in ally_laners if not p.is_dead]
        a_lane_dists = []
        for ap in alive_ally_laners:
            pos = _champ_pos(ap, fallback=default_anchor)
            if pos is not None:
                a_lane_dists.append(math.hypot(pos[0] - tx, pos[1] - ty))
        ally_lane_dist_to_enemy = (sum(a_lane_dists) / len(a_lane_dists)) if a_lane_dists else 0.95
        is_bot_lane = 1.0 if lane == "BOT" else 0.0
        emid_dead = 1.0 if (enemy_mid is not None and enemy_mid.is_dead) else 0.0
        overext_x_ajg_prox = (1.0 - lane_wave) * max(0.0, 1.0 - ajg_dist_to_lane)

        lane_power_diff = sum(p.power_score for p in ally_laners) - sum(p.power_score for p in enemy_laners)
        team_kill_diff = float(
            sum(p.kills for p in game_state.allies()) - sum(p.kills for p in game_state.enemies())
        )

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
            (lane == "BOT" and wave_clock.upcoming_objective == "小龙" and (wave_clock.seconds_to_objective or 999.0) <= 55.0)
            or (lane == "TOP" and wave_clock.upcoming_objective in ("巢虫", "峡谷先锋") and (wave_clock.seconds_to_objective or 999.0) <= 55.0)
        ) else 0.0

        mid_prof = get_champion_profile(ally_mid.champ_id, "MIDDLE") if ally_mid else get_champion_profile("Ahri", "MIDDLE")
        ally_lane_cc = (
            max(get_champion_profile(p.champ_id, p.role).cc_setup for p in ally_laners)
            if ally_laners
            else 0.60
        )
        enemy_lane_mob = (
            sum(get_champion_profile(p.champ_id, p.role).mobility for p in enemy_laners) / len(enemy_laners)
            if enemy_laners
            else 0.50
        )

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
            float(dist_mid_to_lane),
            float(ajg_dist_to_lane),
            float(ejg_dist_to_lane),
            float(emid_dist_to_lane),
            float(ally_lane_hp),
            numbers_adv,
            float(lane_power_diff),
            team_kill_diff,
            float(mid_prof.roam_affinity),
            1.0 if mid_prof.semi_global_ult else 0.0,
            float(ally_lane_cc),
            float(enemy_lane_mob),
            is_bot_lane,
            emid_dead,
            mid_closing_to_lane,
            ajg_closing_to_lane,
            ejg_closing_to_lane,
            emid_closing_to_lane,
            float(ally_lane_dist_to_enemy),
            float(ally_near_tight),
            float(enemy_near_tight),
            float(overext_x_ajg_prox),
        ]
        n_expected = len(self.roam_model.features) or len(vec)
        self.last_roam_vecs[lane] = list(vec)
        p = self.roam_model.predict_proba(vec[:n_expected])
        # Convert 35s raw pro-match roam-kill probability (base rate ~5.4%) into calibrated 0-100 opportunity score
        roam_idx = (1.0 - math.pow(max(0.0, 1.0 - p), 5.0)) * 100.0
        out_val = round(max(1.0, min(99.0, roam_idx)), 1)
        self.last_roam_scores[lane] = out_val
        return out_val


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
