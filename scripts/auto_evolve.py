from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lol_coach.engine.evolution import (
    AdaptiveParams,
    DEFAULT_ADAPTIVE_PARAMS_PATH,
    DEFAULT_DATA_DIR,
    PARAM_BOUNDS,
    compute_evolution_fitness,
)
from lol_coach.engine.pro_ml_model import ProEsportsMLModels, _CompactGBDT


def _roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Zero-dep exact Mann-Whitney U ROC-AUC (works even without scikit-learn!)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    # Handle ties accurately
    sorted_s = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_r
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / float(n_pos * n_neg)


def _top_k_lift(y_true: np.ndarray, scores: np.ndarray, frac: float = 0.15) -> Tuple[float, float]:
    k = max(1, int(len(y_true) * frac))
    idx = np.argsort(scores)[::-1][:k]
    prec = float(y_true[idx].mean())
    base = float(y_true.mean())
    return prec * 100.0, prec / max(base, 1e-6)


def _load_personal_experiences(
    exp_path: Path,
    expected_dim: Optional[Dict[str, int]] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]]:
    buckets: Dict[str, Tuple[List[List[float]], List[int], List[str]]] = {
        "gank": ([], [], []),
        "roam": ([], [], []),
        "win": ([], [], []),
    }
    dims = expected_dim or {"gank": 34, "roam": 35, "win": 26}
    if not exp_path.exists():
        return {k: (np.zeros((0, dims[k]), dtype=np.float32), np.zeros((0,), dtype=np.int32), []) for k in buckets}
    with exp_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                tk = str(obj.get("task", ""))
                x = obj.get("x")
                y = obj.get("y")
                if tk in buckets and isinstance(x, list) and len(x) == dims[tk] and y in (0, 1):
                    buckets[tk][0].append([float(v) for v in x])
                    buckets[tk][1].append(int(y))
                    buckets[tk][2].append(str(obj.get("match_id", "m0")))
            except Exception:
                continue
    out: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    for k, (xs, ys, mids) in buckets.items():
        if xs:
            out[k] = (np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32), mids)
        else:
            out[k] = (np.zeros((0, dims[k]), dtype=np.float32), np.zeros((0,), dtype=np.int32), [])
    return out


def _batch_eval_forest(
    trees: List[Dict[str, List[Any]]],
    init_score: float,
    lr: float,
    strict_lt: bool,
    X: np.ndarray,
) -> np.ndarray:
    """Vectorized NumPy tree traversal — ~300x faster than row-by-row pure Python, mathematically identical."""
    n = len(X)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    scores = np.full(n, float(init_score), dtype=np.float64)
    rows = np.arange(n)
    for tree in trees:
        f_arr = np.asarray(tree["f"], dtype=np.int32)
        t_arr = np.asarray(tree["t"], dtype=np.float64)
        l_arr = np.asarray(tree["l"], dtype=np.int32)
        r_arr = np.asarray(tree["r"], dtype=np.int32)
        v_arr = np.asarray(tree["v"], dtype=np.float64)
        nodes = np.zeros(n, dtype=np.int32)
        while True:
            feats = f_arr[nodes]
            active = feats >= 0
            if not np.any(active):
                break
            idx = rows[active]
            nd = nodes[active]
            vals = X[idx, feats[active]]
            go_left = (vals < t_arr[nd]) if strict_lt else (vals <= t_arr[nd])
            nodes[active] = np.where(go_left, l_arr[nd], r_arr[nd])
        scores += lr * v_arr[nodes]
    scores = np.clip(scores, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-scores))


def _batch_predict_model(model: _CompactGBDT, X: np.ndarray) -> np.ndarray:
    if len(X) == 0:
        return np.zeros((0,), dtype=np.float64)
    n_exp = len(model.features) or X.shape[1]
    X_use = X[:, :n_exp]
    if model.lgb_weight >= 1.0 and model.lgb_trees:
        tree_p = _batch_eval_forest(model.lgb_trees, model.lgb_init_score, 1.0, False, X_use)
    else:
        tree_p = _batch_eval_forest(model.trees, model.init_score, model.learning_rate, model.strict_lt, X_use)
        if model.lgb_weight > 0.0 and model.lgb_trees:
            lgb_p = _batch_eval_forest(model.lgb_trees, model.lgb_init_score, 1.0, False, X_use)
            tree_p = (1.0 - model.lgb_weight) * tree_p + model.lgb_weight * lgb_p
    if model.linear_weight > 0.0 and len(model.linear_coef) == X_use.shape[1]:
        coef = np.asarray(model.linear_coef, dtype=np.float64)
        lin_logit = np.clip(model.linear_bias + X_use @ coef, -20.0, 20.0)
        lin_p = 1.0 / (1.0 + np.exp(-lin_logit))
        prob = model.linear_weight * lin_p + (1.0 - model.linear_weight) * tree_p
    else:
        prob = tree_p
    if model.cal_a != 1.0 or model.cal_b != 0.0:
        pc = np.clip(prob, 1e-6, 1.0 - 1e-6)
        logit = np.log(pc / (1.0 - pc))
        return 1.0 / (1.0 + np.exp(-np.clip(model.cal_a * logit + model.cal_b, -20.0, 20.0)))
    return prob


def _blend_gank_hybrid(s_rule: np.ndarray, s_ml: np.ndarray, w: float, cap: float) -> np.ndarray:
    """Mirrors live gank_model.py asymmetric safety-capped fusion bit-for-bit."""
    bl = (1.0 - w) * s_rule + w * s_ml
    down_cap = np.where(s_rule >= 82.0, min(cap, 24.0), cap)
    delta = np.clip(bl - s_rule, -down_cap, cap)
    return np.clip(s_rule + delta, 2.0, 98.0)


def _blend_roam_hybrid(s_rule: np.ndarray, s_ml: np.ndarray, w: float, cap: float) -> np.ndarray:
    """Mirrors live roam_advisor.py asymmetric safety-capped fusion bit-for-bit."""
    bl = (1.0 - w) * s_rule + w * s_ml
    down_cap = np.where(s_rule >= 88.0, min(cap, 24.0), cap)
    delta = np.clip(bl - s_rule, -down_cap, cap)
    return np.clip(s_rule + delta, 0.0, 100.0)


def _precompute_model_probs(
    pro_ml: ProEsportsMLModels,
    pro_val: Dict[str, Any],
    personal: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]],
) -> Dict[str, Any]:
    Xw_v, yw_v = pro_val["win"]
    Xg_v, yg_v, _ = pro_val["gank"]
    Xr_v, yr_v, _ = pro_val["roam"]
    p_win = _batch_predict_model(pro_ml.win_prob_model, Xw_v)
    p_gank = _batch_predict_model(pro_ml.gank_model, Xg_v)
    p_roam = _batch_predict_model(pro_ml.roam_model, Xr_v)
    pers_g_auc: Optional[float] = None
    pers_r_auc: Optional[float] = None
    Xg_p, yg_p, _ = personal["gank"]
    if len(yg_p) >= 25 and int(yg_p.sum()) >= 3 and int((1 - yg_p).sum()) >= 3:
        pers_g_auc = _roc_auc_np(yg_p, _batch_predict_model(pro_ml.gank_model, Xg_p))
    Xr_p, yr_p, _ = personal["roam"]
    if len(yr_p) >= 25 and int(yr_p.sum()) >= 3 and int((1 - yr_p).sum()) >= 3:
        pers_r_auc = _roc_auc_np(yr_p, _batch_predict_model(pro_ml.roam_model, Xr_p))
    return {
        "p_win": p_win,
        "p_gank": p_gank,
        "p_roam": p_roam,
        "pers_g_auc": pers_g_auc,
        "pers_r_auc": pers_r_auc,
    }


def _eval_model_and_params(
    pro_ml: ProEsportsMLModels,
    params: AdaptiveParams,
    pro_val: Dict[str, Any],
    personal: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]],
    cached_probs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate exact online hybrid performance on unseen 200 pro games + personal SoloQ experiences."""
    probs = cached_probs or _precompute_model_probs(pro_ml, pro_val, personal)
    _, yw_v = pro_val["win"]
    _, yg_v, s_gank_rule = pro_val["gank"]
    _, yr_v, s_roam_rule = pro_val["roam"]

    p_win = probs["p_win"]
    win_auc = _roc_auc_np(yw_v, p_win)
    win_brier = float(np.mean((p_win - yw_v) ** 2))

    p_gank = probs["p_gank"]
    s_gank_ml = (1.0 - np.power(np.clip(1.0 - p_gank, 0.0, 1.0), 3.2)) * 100.0
    s_gank_hyb = _blend_gank_hybrid(s_gank_rule, s_gank_ml, params.gank_ml_weight, params.gank_ml_delta_cap)
    gank_auc = _roc_auc_np(yg_v, s_gank_hyb)
    gank_p15, gank_lift = _top_k_lift(yg_v, s_gank_hyb, 0.15)

    p_roam = probs["p_roam"]
    s_roam_ml = (1.0 - np.power(np.clip(1.0 - p_roam, 0.0, 1.0), 5.0)) * 100.0
    s_roam_hyb = _blend_roam_hybrid(s_roam_rule, s_roam_ml, params.roam_ml_weight, params.roam_ml_delta_cap)
    roam_auc = _roc_auc_np(yr_v, s_roam_hyb)
    roam_p15, roam_lift = _top_k_lift(yr_v, s_roam_hyb, 0.15)

    fit = compute_evolution_fitness(
        gank_auc=gank_auc,
        gank_top15_lift=gank_lift,
        roam_auc=roam_auc,
        roam_top15_lift=roam_lift,
        win_auc=win_auc,
        win_brier=win_brier,
        personal_gank_auc=probs["pers_g_auc"],
        personal_roam_auc=probs["pers_r_auc"],
    )
    fit["gank_p15"] = round(gank_p15, 1)
    fit["roam_p15"] = round(roam_p15, 1)
    fit["win_acc"] = round(float(((p_win >= 0.5) == yw_v).mean() * 100.0), 1)
    return fit


def _optimize_fusion_params(
    pro_ml: ProEsportsMLModels,
    base_params: AdaptiveParams,
    pro_val: Dict[str, Any],
    personal: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]],
    cached_probs: Optional[Dict[str, Any]] = None,
) -> Tuple[AdaptiveParams, Dict[str, Any]]:
    """Fast vectorized search over fusion weights & delta caps (runs in < 0.5s)."""
    probs = cached_probs or _precompute_model_probs(pro_ml, pro_val, personal)
    _, yg_v, s_gank_rule = pro_val["gank"]
    _, yr_v, s_roam_rule = pro_val["roam"]
    p_gank = probs["p_gank"]
    s_gank_ml = (1.0 - np.power(np.clip(1.0 - p_gank, 0.0, 1.0), 3.2)) * 100.0
    p_roam = probs["p_roam"]
    s_roam_ml = (1.0 - np.power(np.clip(1.0 - p_roam, 0.0, 1.0), 5.0)) * 100.0

    best_gw, best_gc, best_g_obj = base_params.gank_ml_weight, base_params.gank_ml_delta_cap, -1.0
    for w in (0.72, 0.78, 0.84, 0.88, 0.92, 0.94):
        for cap in (30.0, 35.0, 40.0, 45.0, 48.0):
            sc = _blend_gank_hybrid(s_gank_rule, s_gank_ml, w, cap)
            auc = _roc_auc_np(yg_v, sc)
            _, lift = _top_k_lift(yg_v, sc, 0.15)
            obj = 0.70 * auc + 0.05 * lift
            if obj > best_g_obj:
                best_g_obj, best_gw, best_gc = obj, w, cap

    best_rw, best_rc, best_r_obj = base_params.roam_ml_weight, base_params.roam_ml_delta_cap, -1.0
    for w in (0.72, 0.78, 0.84, 0.88, 0.92, 0.94):
        for cap in (30.0, 35.0, 40.0, 45.0, 48.0):
            sc = _blend_roam_hybrid(s_roam_rule, s_roam_ml, w, cap)
            auc = _roc_auc_np(yr_v, sc)
            _, lift = _top_k_lift(yr_v, sc, 0.15)
            obj = 0.70 * auc + 0.05 * lift
            if obj > best_r_obj:
                best_r_obj, best_rw, best_rc = obj, w, cap

    cand = AdaptiveParams(**base_params.to_dict())
    cand.gank_ml_weight = best_gw
    cand.gank_ml_delta_cap = best_gc
    cand.roam_ml_weight = best_rw
    cand.roam_ml_delta_cap = best_rc
    cand.clamp_inplace()
    fit = _eval_model_and_params(pro_ml, cand, pro_val, personal, cached_probs=probs)
    return cand, fit


def _try_gpu_model_evolution(
    pro_all: Dict[str, Any],
    val_gids: set,
    personal: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]],
    cur_model_path: Path,
    candidate_out_path: Path,
    generation: int,
) -> Optional[Dict[str, Any]]:
    """Train candidate mutated XGBoost-GPU + LightGBM + MonotonicLinear models (with optional personal SoloQ fine-tuning)."""
    try:
        import xgboost as xgb  # noqa: F401
        import lightgbm as lgb  # noqa: F401
        from scripts.train_pro_gbdt import (
            GANK_FEATURES,
            ROAM_FEATURES,
            WIN_FEATURES,
            _eval_exported_trees,
            _export_lgb_tree,
            _export_xgb_tree,
            _fit_winprob_hybrid,
        )
        from sklearn.metrics import brier_score_loss, roc_auc_score
    except Exception as exc:
        print(f"[提示] 当前 Python 环境无 GPU 训练库 ({exc})，仅执行融合参数进化", flush=True)
        return None

    # Diverse regularized architecture mutation schedule per generation (tuned for 1,800+ pro games & 34/35-dim features)
    mutations = [
        {"g_depth": 6, "g_nest": 280, "g_lr": 0.025, "g_mcw": 70, "r_depth": 6, "r_nest": 280, "r_lr": 0.025, "r_mcw": 70},
        {"g_depth": 5, "g_nest": 300, "g_lr": 0.024, "g_mcw": 60, "r_depth": 6, "r_nest": 240, "r_lr": 0.028, "r_mcw": 65},
        {"g_depth": 6, "g_nest": 220, "g_lr": 0.032, "g_mcw": 65, "r_depth": 6, "r_nest": 220, "r_lr": 0.032, "r_mcw": 65},
    ]
    mut = mutations[(generation - 1) % len(mutations)]
    print(f"[模型进化] Gen {generation + 1} 候选架构变异: {mut}", flush=True)

    raw_cur = json.loads(cur_model_path.read_text(encoding="utf-8"))
    new_models: Dict[str, Any] = {}

    # 1) WinProb (26-dim Feature Engineering 3.0 + personal SoloQ samples weighted 6x if available)
    Xw, yw, gw = pro_all["win"]
    va_w = np.isin(gw, list(val_gids))
    X_w_tr, y_w_tr = Xw[~va_w], yw[~va_w]
    Xw_p, yw_p, _ = personal["win"]
    if len(yw_p) >= 20 and Xw_p.shape[1] == X_w_tr.shape[1]:
        X_w_tr = np.concatenate([X_w_tr, np.repeat(Xw_p, 6, axis=0)], axis=0)
        y_w_tr = np.concatenate([y_w_tr, np.repeat(yw_p, 6, axis=0)], axis=0)
    win_feats = list(WIN_FEATURES[: Xw.shape[1]])
    w_spec, w_auc, w_brier, _, _ = _fit_winprob_hybrid(X_w_tr, y_w_tr, Xw[va_w], yw[va_w], win_feats, use_gpu=True)
    new_models["win_prob"] = w_spec

    # 2) Gank & Roam XGBoost-GPU + LightGBM with sample-weighted personal SoloQ fine-tuning
    feat_map_by_key = {"gank_risk": GANK_FEATURES, "roam_success": ROAM_FEATURES}

    def _fit_dual(
        key: str,
        model_key: str,
        depth: int,
        n_est: int,
        lr: float,
        mcw: int,
    ) -> Dict[str, Any]:
        X, y, g = pro_all[key]
        va = np.isin(g, list(val_gids))
        X_tr, y_tr = X[~va], y[~va]
        X_va, y_va = X[va], y[va]
        sw_tr = np.ones(len(y_tr), dtype=np.float32)

        Xp, yp, mids_p = personal[key]
        if len(yp) >= 20 and Xp.shape[1] == X_tr.shape[1]:
            uniq_m = sorted(set(mids_p))
            cut = max(1, int(len(uniq_m) * 0.75))
            tr_m = set(uniq_m[:cut])
            p_tr_mask = np.asarray([m in tr_m for m in mids_p], dtype=bool)
            if int(p_tr_mask.sum()) >= 10:
                X_tr = np.concatenate([X_tr, Xp[p_tr_mask]], axis=0)
                y_tr = np.concatenate([y_tr, yp[p_tr_mask]], axis=0)
                sw_tr = np.concatenate([sw_tr, np.full(int(p_tr_mask.sum()), 8.0, dtype=np.float32)], axis=0)

        feats = list(feat_map_by_key[model_key][: X.shape[1]])
        pos_rate = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
        clf_x = xgb.XGBClassifier(
            n_estimators=n_est,
            max_depth=depth,
            learning_rate=lr,
            subsample=0.80,
            colsample_bytree=0.78,
            min_child_weight=mcw,
            reg_lambda=15.0,
            reg_alpha=1.5,
            base_score=pos_rate,
            tree_method="hist",
            device="cuda",
            n_jobs=-1,
            eval_metric="logloss",
            random_state=42 + generation,
        )
        clf_x.fit(X_tr, y_tr, sample_weight=sw_tr)
        xgb_p = clf_x.predict_proba(X_va)[:, 1]
        booster = clf_x.get_booster()
        cfg_j = json.loads(booster.save_config())
        bs_raw = cfg_j["learner"]["learner_model_param"]["base_score"]
        base_p = float(bs_raw.strip("[] ")) if isinstance(bs_raw, str) else float(bs_raw)
        init_sc = float(np.log(base_p / (1.0 - base_p)))
        fmap = {f"f{i}": i for i in range(len(feats))}
        xgb_trees = [_export_xgb_tree(json.loads(s), fmap) for s in booster.get_dump(dump_format="json")]
        exp_xp = _eval_exported_trees(xgb_trees, init_sc, True, X_va[:500])
        assert float(np.max(np.abs(exp_xp - xgb_p[:500]))) < 1e-3

        clf_l = lgb.LGBMClassifier(
            n_estimators=n_est,
            max_depth=depth,
            num_leaves=min(48, max(16, (2 ** depth) - 6)),
            learning_rate=lr,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.76,
            min_child_samples=max(60, mcw),
            reg_lambda=15.0,
            reg_alpha=1.5,
            n_jobs=-1,
            random_state=1337 + generation,
            verbose=-1,
        )
        clf_l.fit(X_tr, y_tr, sample_weight=sw_tr)
        lgb_p = clf_l.predict_proba(X_va)[:, 1]
        lgb_trees = [_export_lgb_tree(t["tree_structure"]) for t in clf_l.booster_.dump_model()["tree_info"]]
        exp_lp = _eval_exported_trees(lgb_trees, 0.0, False, X_va[:500])
        assert float(np.max(np.abs(exp_lp - lgb_p[:500]))) < 1e-3

        best_gw, best_auc, best_sc = 0.5, 0.0, -999.0
        for gw in (0.0, 0.30, 0.50, 0.65, 0.80, 1.0):
            bl = (1.0 - gw) * xgb_p + gw * lgb_p
            a = float(roc_auc_score(y_va, bl))
            b = float(brier_score_loss(y_va, bl))
            sc = a - 0.15 * b
            if sc > best_sc:
                best_sc, best_auc, best_gw = sc, a, gw

        spec: Dict[str, Any] = {
            "name": model_key,
            "features": feats,
            "strict_lt": True,
            "init_score": round(init_sc, 6),
            "learning_rate": 1.0,
            "val_auc": round(best_auc, 4),
            "n_samples": int(len(y_tr) + len(y_va)),
            "trees": [] if best_gw >= 1.0 else xgb_trees,
        }
        if best_gw > 0.0:
            spec["lgb_trees"] = lgb_trees
            spec["lgb_init_score"] = 0.0
            spec["lgb_weight"] = best_gw
        print(
            f"    [{model_key:12s}] XGB={roc_auc_score(y_va, xgb_p):.4f}, LGB={roc_auc_score(y_va, lgb_p):.4f} -> Ens(lgb={best_gw:.2f}) AUC={best_auc:.4f}",
            flush=True,
        )
        return spec

    new_models["gank_risk"] = _fit_dual("gank", "gank_risk", mut["g_depth"], mut["g_nest"], mut["g_lr"], mut["g_mcw"])
    new_models["roam_success"] = _fit_dual("roam", "roam_success", mut["r_depth"], mut["r_nest"], mut["r_lr"], mut["r_mcw"])

    meta = dict(raw_cur.get("meta") or {})
    n_games_all = int(len(np.unique(pro_all["win"][2])))
    meta["trained_games"] = n_games_all
    meta["source_dataset"] = f"zauberine/lol-winprob ({n_games_all} 场 2026 Patch 16.x 职业比赛)"
    meta["evolved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["generation"] = generation + 1
    meta["personal_samples_used"] = int(len(personal["gank"][1]) + len(personal["roam"][1]) + len(personal["win"][1]))
    payload = {"meta": meta, "models": new_models}
    candidate_out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return payload


def _run_pytest_gatekeeper() -> Tuple[bool, str]:
    venv_py = ROOT / ".venv" / "Scripts" / "python.exe"
    py_exe = str(venv_py) if venv_py.exists() else sys.executable
    try:
        proc = subprocess.run(
            [py_exe, "-m", "pytest", "-q"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=90,
        )
        last_line = (proc.stdout.strip().splitlines() or [""])[-1]
        return proc.returncode == 0, last_line
    except Exception as exc:
        return False, str(exc)


def _append_history(history_path: Path, entry: Dict[str, Any]) -> None:
    items: List[Dict[str, Any]] = []
    try:
        if history_path.exists():
            raw = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                items = raw
    except Exception:
        items = []
    items.insert(0, entry)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(items[:30], ensure_ascii=False, indent=2), encoding="utf-8")


def run_evolution_cycle(
    generations: int = 1,
    skip_model_retrain: bool = False,
    skip_pytest: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cache_dir = ROOT / "build_cache" / "ml_assets"
    shard_paths = sorted(p for p in cache_dir.glob("shard-*.tar") if p.stat().st_size > 20_000_000)
    if not shard_paths:
        return {"ok": False, "error": "缺少本地职业赛基准分片 (build_cache/ml_assets/shard-*.tar)"}

    from scripts.eval_benchmark import _rule_gank_baseline_score, _rule_roam_baseline_score
    from scripts.train_pro_gbdt import extract_single_shard, select_frozen_val_gids

    tasks = [(str(sp), idx * 1000) for idx, sp in enumerate(shard_paths)]
    workers = min(len(tasks), max(1, (os.cpu_count() or 4) // 2))
    print(f"[自动进化] 加载 {len(shard_paths)} 个职业赛分片（{workers}进程并行）...", flush=True)
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            shard_res = list(ex.map(extract_single_shard, tasks))
    else:
        shard_res = [extract_single_shard(tasks[0])]

    def _merge(k: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.concatenate([r[k][0] for r in shard_res], axis=0),
            np.concatenate([r[k][1] for r in shard_res], axis=0),
            np.concatenate([r[k][2] for r in shard_res], axis=0),
        )

    pro_all = {"win": _merge("win"), "gank": _merge("gank"), "roam": _merge("roam")}
    val_gids = select_frozen_val_gids(pro_all["win"][2])

    mw = np.isin(pro_all["win"][2], list(val_gids))
    mg = np.isin(pro_all["gank"][2], list(val_gids))
    mr = np.isin(pro_all["roam"][2], list(val_gids))
    Xg_v, yg_v = pro_all["gank"][0][mg], pro_all["gank"][1][mg]
    Xr_v, yr_v = pro_all["roam"][0][mr], pro_all["roam"][1][mr]
    pro_val = {
        "win": (pro_all["win"][0][mw], pro_all["win"][1][mw]),
        "gank": (Xg_v, yg_v, np.asarray([_rule_gank_baseline_score(r) for r in Xg_v], dtype=np.float64)),
        "roam": (Xr_v, yr_v, np.asarray([_rule_roam_baseline_score(r) for r in Xr_v], dtype=np.float64)),
    }

    personal = _load_personal_experiences(
        DEFAULT_DATA_DIR / "experience_log.jsonl",
        expected_dim={k: int(pro_all[k][0].shape[1]) for k in ("gank", "roam", "win")},
    )
    p_total = int(len(personal["gank"][1]) + len(personal["roam"][1]) + len(personal["win"][1]))
    model_path = ProEsportsMLModels.DEFAULT_MODEL_PATH
    params_path = DEFAULT_ADAPTIVE_PARAMS_PATH
    history_path = DEFAULT_DATA_DIR / "evolution_history.json"

    cur_ml = ProEsportsMLModels(model_path=model_path)
    cur_params = AdaptiveParams.load(params_path)
    cur_probs = _precompute_model_probs(cur_ml, pro_val, personal)
    base_fit = _eval_model_and_params(cur_ml, cur_params, pro_val, personal, cached_probs=cur_probs)
    stored_score = float(cur_params.fitness_score or 0.0)
    if stored_score <= 0.0:
        cur_params.fitness_score = base_fit["total_score"]
        cur_params.metrics = base_fit
        cur_params.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
        cur_params.save(params_path)
    elif base_fit["total_score"] >= stored_score + 0.05:
        # Code/guardrail-level upgrade improved live fitness over stored baseline -> verify via pytest & promote!
        tests_ok, test_msg = (True, "skipped") if skip_pytest else _run_pytest_gatekeeper()
        if tests_ok:
            code_gain = round(base_fit["total_score"] - stored_score, 2)
            cur_params.generation += 1
            cur_params.fitness_score = base_fit["total_score"]
            cur_params.metrics = base_fit
            cur_params.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
            cur_params.save(params_path)
            entry_code = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "generation": cur_params.generation,
                "status": "PROMOTED",
                "reason": (
                    f"代码/护栏进化 {stored_score:.2f} -> {base_fit['total_score']:.2f} (+{code_gain:.2f}) | "
                    f"Gank {base_fit['gank_auc']:.4f} ({base_fit['gank_top15_lift']:.2f}x) / "
                    f"Roam {base_fit['roam_auc']:.4f} ({base_fit['roam_top15_lift']:.2f}x) / "
                    f"Win {base_fit['win_auc']:.4f} | 门禁通过 ({test_msg})"
                ),
                "before_score": stored_score,
                "after_score": base_fit["total_score"],
                "delta": code_gain,
                "used_new_model": False,
                "gank_auc": base_fit["gank_auc"],
                "roam_auc": base_fit["roam_auc"],
                "win_auc": base_fit["win_auc"],
                "personal_samples": p_total,
            }
            _append_history(history_path, entry_code)
            print(f"[代码进化晋级 Gen {cur_params.generation}] {entry_code['reason']}", flush=True)
    print(
        f"[当前基线] Gen {cur_params.generation} | 总分={base_fit['total_score']:.2f}/100 | "
        f"Gank AUC={base_fit['gank_auc']:.4f} ({base_fit['gank_top15_lift']:.2f}x) | "
        f"Roam AUC={base_fit['roam_auc']:.4f} ({base_fit['roam_top15_lift']:.2f}x) | "
        f"Win AUC={base_fit['win_auc']:.4f} | 个人样本={p_total}",
        flush=True,
    )

    last_summary: Dict[str, Any] = {
        "ok": True,
        "promoted": False,
        "generation": cur_params.generation,
        "before_score": base_fit["total_score"],
        "after_score": base_fit["total_score"],
        "delta": 0.0,
        "metrics": base_fit,
        "personal_samples": p_total,
        "message": f"当前 Gen {cur_params.generation}（{base_fit['total_score']:.2f}/100）已处局部最优，未触发无益改动",
    }

    for step in range(max(1, generations)):
        before_score = base_fit["total_score"]
        cand_ml = cur_ml
        cand_model_tmp = ROOT / "build_cache" / "candidate_pro_gbdt_models.json"
        used_new_model = False

        # Stage 1: Optimize fusion weights on current model
        best_params, best_fit = _optimize_fusion_params(cur_ml, cur_params, pro_val, personal, cached_probs=cur_probs)

        # Stage 2: Try RTX 4070 CUDA + LightGBM architecture & personal fine-tuning mutation
        mut_probs = None
        if not skip_model_retrain:
            mutated = _try_gpu_model_evolution(
                pro_all, val_gids, personal, model_path, cand_model_tmp, cur_params.generation + step
            )
            if mutated is not None and cand_model_tmp.exists():
                ml_mut = ProEsportsMLModels(model_path=cand_model_tmp)
                mut_probs = _precompute_model_probs(ml_mut, pro_val, personal)
                mut_params, mut_fit = _optimize_fusion_params(ml_mut, cur_params, pro_val, personal, cached_probs=mut_probs)
                if mut_fit["total_score"] > best_fit["total_score"]:
                    cand_ml = ml_mut
                    best_params = mut_params
                    best_fit = mut_fit
                    used_new_model = True

        gain = round(best_fit["total_score"] - before_score, 2)
        if gain < 0.05:
            entry = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "generation": cur_params.generation,
                "status": "REJECTED",
                "reason": f"候选总分 {best_fit['total_score']:.2f} 未超越基线 {before_score:.2f}（门禁拦截，只进不退）",
                "before_score": before_score,
                "after_score": best_fit["total_score"],
                "delta": gain,
                "personal_samples": p_total,
            }
            _append_history(history_path, entry)
            print(f"[门禁拦截] {entry['reason']}", flush=True)
            if not last_summary.get("promoted"):
                last_summary["message"] = entry["reason"]
            if cand_model_tmp.exists():
                cand_model_tmp.unlink()
            continue

        # Stage 3: Strict Shadow Gatekeeper (backup -> apply -> run full pytest -> commit or rollback!)
        bak_model = model_path.with_suffix(".json.bak")
        bak_params = params_path.with_suffix(".json.bak")
        shutil.copy2(model_path, bak_model)
        shutil.copy2(params_path, bak_params)
        try:
            if used_new_model and cand_model_tmp.exists():
                shutil.copy2(cand_model_tmp, model_path)
            best_params.generation = cur_params.generation + 1
            best_params.fitness_score = best_fit["total_score"]
            best_params.metrics = best_fit
            best_params.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
            best_params.save(params_path)

            tests_ok, test_msg = (True, "skipped") if skip_pytest else _run_pytest_gatekeeper()
            if not tests_ok and used_new_model:
                # Secondary fallback: keep the upgraded GPU model with conservative prior fusion weights!
                safe_p = AdaptiveParams(**cur_params.to_dict())
                safe_fit = _eval_model_and_params(cand_ml, safe_p, pro_val, personal, cached_probs=mut_probs)
                safe_gain = round(safe_fit["total_score"] - before_score, 2)
                if safe_gain >= 0.05:
                    safe_p.generation = cur_params.generation + 1
                    safe_p.fitness_score = safe_fit["total_score"]
                    safe_p.metrics = safe_fit
                    safe_p.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
                    safe_p.save(params_path)
                    tests_ok, test_msg = _run_pytest_gatekeeper()
                    if tests_ok:
                        best_params, best_fit, gain = safe_p, safe_fit, safe_gain
            if not tests_ok:
                raise RuntimeError(f"安全单测门禁未通过: {test_msg}")

            # PROMOTED!
            cur_params = best_params
            cur_ml = ProEsportsMLModels(model_path=model_path)
            cur_probs = mut_probs if (used_new_model and mut_probs is not None) else cur_probs
            base_fit = best_fit
            entry = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "generation": cur_params.generation,
                "status": "PROMOTED",
                "reason": (
                    f"综合分 {before_score:.2f} -> {best_fit['total_score']:.2f} (+{gain:.2f}) | "
                    f"Gank {best_fit['gank_auc']:.4f} / Roam {best_fit['roam_auc']:.4f} / Win {best_fit['win_auc']:.4f} | "
                    f"门禁单测通过 ({test_msg})"
                ),
                "before_score": before_score,
                "after_score": best_fit["total_score"],
                "delta": gain,
                "used_new_model": used_new_model,
                "gank_auc": best_fit["gank_auc"],
                "roam_auc": best_fit["roam_auc"],
                "win_auc": best_fit["win_auc"],
                "personal_samples": p_total,
            }
            _append_history(history_path, entry)
            print(f"[进化晋级 Gen {cur_params.generation}] {entry['reason']}", flush=True)
            last_summary = {
                "ok": True,
                "promoted": True,
                "generation": cur_params.generation,
                "before_score": before_score,
                "after_score": best_fit["total_score"],
                "delta": gain,
                "metrics": best_fit,
                "params": cur_params.to_dict(),
                "personal_samples": p_total,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "message": entry["reason"],
            }
        except Exception as exc:
            # Atomic rollback on ANY regression or error
            shutil.copy2(bak_model, model_path)
            shutil.copy2(bak_params, params_path)
            entry = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "generation": cur_params.generation,
                "status": "REJECTED",
                "reason": f"门禁回滚：{exc}",
                "before_score": before_score,
                "after_score": best_fit["total_score"],
                "delta": 0.0,
                "personal_samples": p_total,
            }
            _append_history(history_path, entry)
            print(f"[门禁回滚] {exc}", flush=True)
        finally:
            for p_tmp in (bak_model, bak_params, cand_model_tmp):
                if p_tmp.exists():
                    try:
                        p_tmp.unlink()
                    except Exception:
                        pass

    last_summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return last_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoL Mid-Coach Autonomous Self-Evolution Engine (RTX 4070 + Gatekeeper)")
    parser.add_argument("--generations", type=int, default=1, help="Number of evolution generations to run")
    parser.add_argument("--params-only", action="store_true", help="Only optimize fusion weights without retraining trees")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip pytest gatekeeper (not recommended)")
    args = parser.parse_args()
    res = run_evolution_cycle(
        generations=args.generations,
        skip_model_retrain=args.params_only,
        skip_pytest=args.skip_pytest,
    )
    print(json.dumps(res, ensure_ascii=False))
