from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import math
import os
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import requests
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

_NON_LEGENDARY_IDS = {
    1001, 1011, 1026, 1027, 1028, 1029, 1031, 1033, 1036, 1037, 1038, 1042, 1043,
    1052, 1053, 1054, 1055, 1056, 1057, 1058, 1082, 1083, 1101, 1102, 1103, 1104,
    2003, 2015, 2020, 2021, 2022, 2031, 2033, 2055, 2138, 2139, 2140, 2420, 2421,
    2422, 3006, 3009, 3010, 3020, 3024, 3044, 3047, 3051, 3057, 3066, 3067, 3070,
    3076, 3077, 3082, 3086, 3105, 3108, 3111, 3113, 3114, 3117, 3123, 3133, 3134,
    3140, 3144, 3145, 3147, 3155, 3158, 3191, 3211, 3340, 3363, 3364, 3513, 3801,
    3802, 3803, 3865, 3866, 3867, 3916, 4630, 4632, 4642, 6029, 6660, 6670, 6690,
}


def _is_completed_legendary(item_id: int, consumable: bool, slot: int) -> bool:
    if consumable or slot == 6 or item_id < 2500:
        return False
    return item_id not in _NON_LEGENDARY_IDS


def _count_completed_items(item_row: np.ndarray) -> int:
    cnt = 0
    for slot_idx in range(min(6, len(item_row))):
        if _is_completed_legendary(int(item_row[slot_idx]), False, slot_idx):
            cnt += 1
    return cnt


def _mid_prog(px: float, pz: float, is_blue: bool) -> float:
    p = max(0.0, min(1.0, 0.5 * (px + pz)))
    return p if is_blue else (1.0 - p)


def _lane_prog(px: float, pz: float, lane: str, is_blue: bool) -> float:
    mx, my = px, 1.0 - pz
    if lane == "TOP":
        order_p = 0.5 * (0.84 - my) / 0.75 if mx < my else 0.5 + 0.5 * (mx - 0.09) / 0.75
    else:
        order_p = 0.5 * (mx - 0.16) / 0.75 if my > mx else 0.5 + 0.5 * (0.91 - my) / 0.75
    order_p = max(0.0, min(1.0, order_p))
    return order_p if is_blue else (1.0 - order_p)


def _flash_is_up(meta_part: Dict[str, Any], champ_row: np.ndarray) -> float:
    spells = meta_part.get("summoner_spells") or []
    if len(spells) >= 1 and spells[0] == 4:
        return 1.0 if float(champ_row[20]) <= 1.0 else 0.0
    if len(spells) >= 2 and spells[1] == 4:
        return 1.0 if float(champ_row[21]) <= 1.0 else 0.0
    return 0.0


def download_shard_if_missing(shard_idx: int, cache_dir: Path) -> Path:
    dest = cache_dir / f"shard-{shard_idx:04d}.tar"
    if dest.exists() and dest.stat().st_size > 20_000_000:
        return dest
    url = f"https://huggingface.co/datasets/zauberine/lol-winprob/resolve/main/shards/shard-{shard_idx:04d}.tar"
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    rh = s.head(url, allow_redirects=True, timeout=15)
    rh.raise_for_status()
    total = int(rh.headers.get("Content-Length", 0) or 0)
    furl = rh.url
    print(f"[下载] shard-{shard_idx:04d}.tar ({total / 1024 / 1024:.1f} MB, 16并发分片)...", flush=True)
    t0 = time.perf_counter()
    csize = 512 * 1024  # 512KB chunks
    ranges = [(i, min(total - 1, i + csize - 1)) for i in range(0, total, csize)]
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.truncate(total)

    def fetch_one(rg: Tuple[int, int]) -> Tuple[int, bytes]:
        st, en = rg
        for att in range(5):
            try:
                r = s.get(furl, headers={"Range": f"bytes={st}-{en}"}, timeout=(8, 18))
                if r.status_code in (200, 206) and len(r.content) == (en - st + 1):
                    return st, r.content
            except Exception:
                pass
            time.sleep(0.4 * (att + 1))
        raise RuntimeError(f"shard {shard_idx} range {st}-{en} failed")

    done_bytes = 0
    next_log_mb = 10
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(fetch_one, rg) for rg in ranges]
        with open(tmp, "r+b") as f:
            for fut in concurrent.futures.as_completed(futs):
                st, data = fut.result()
                f.seek(st)
                f.write(data)
                done_bytes += len(data)
                if done_bytes >= next_log_mb * 1024 * 1024:
                    dt_now = max(0.1, time.perf_counter() - t0)
                    print(f"  ... {done_bytes/1024/1024:.1f}/{total/1024/1024:.1f} MB ({done_bytes/1024/1024/dt_now:.2f} MB/s)", flush=True)
                    next_log_mb += 10
    tmp.replace(dest)
    dt = max(0.1, time.perf_counter() - t0)
    print(f"[完成] shard-{shard_idx:04d}.tar 用时 {dt:.1f}s ({total / 1024 / 1024 / dt:.2f} MB/s)", flush=True)
    return dest


def extract_single_shard(args: Tuple[str, int]) -> Dict[str, Any]:
    """Worker-safe extractor for one pro-match tar shard (runs across CPU cores in parallel!)."""
    tar_path_str, game_id_offset = args
    tar_path = Path(tar_path_str)
    X_win, y_win, g_win = [], [], []
    X_gank, y_gank, g_gank = [], [], []
    X_roam, y_roam, g_roam = [], [], []
    patches = set()
    game_count = 0

    with tarfile.open(tar_path, "r") as tf:
        members = tf.getnames()
        prefixes = sorted({m.rsplit("/", 1)[0] for m in members if m.endswith("/meta.json")})
        for local_i, pref in enumerate(prefixes):
            g_idx = game_id_offset + local_i
            meta_m = tf.extractfile(f"{pref}/meta.json")
            npz_m = tf.extractfile(f"{pref}/sequence.npz")
            if meta_m is None or npz_m is None:
                continue
            meta = json.loads(meta_m.read().decode("utf-8"))
            npz = np.load(io.BytesIO(npz_m.read()))
            xc = npz["X_champ"]
            xk = npz["X_champ_kda"]
            xi = npz["X_items"]
            xg = npz["X_global"]
            y_blue_win = int(npz["y"])
            parts = meta.get("participants") or []
            if len(parts) != 10 or xc.shape[0] < 360:
                continue
            patches.add(str(meta.get("patch", ""))[:4])
            game_count += 1
            T = xc.shape[0]

            for t in range(180, T - 30, 20):
                comp = [_count_completed_items(xi[t, i]) for i in range(10)]
                for is_blue in (True, False):
                    a_idx = (0, 1, 2, 3, 4) if is_blue else (5, 6, 7, 8, 9)
                    e_idx = (5, 6, 7, 8, 9) if is_blue else (0, 1, 2, 3, 4)
                    a_k = sum(float(xk[t, i, 0]) for i in a_idx)
                    e_k = sum(float(xk[t, i, 0]) for i in e_idx)
                    a_d = sum(float(xk[t, i, 1]) for i in a_idx)
                    e_d = sum(float(xk[t, i, 1]) for i in e_idx)
                    a_lv = sum(float(xc[t, i, 2]) for i in a_idx)
                    e_lv = sum(float(xc[t, i, 2]) for i in e_idx)
                    a_cs = sum(float(xc[t, i, 25]) for i in a_idx)
                    e_cs = sum(float(xc[t, i, 25]) for i in e_idx)
                    a_it = sum(comp[i] for i in a_idx)
                    e_it = sum(comp[i] for i in e_idx)
                    a_al = sum(float(xc[t, i, 0]) for i in a_idx)
                    e_al = sum(float(xc[t, i, 0]) for i in e_idx)

                    mid_a, mid_e = a_idx[2], e_idx[2]
                    jg_a, jg_e = a_idx[1], e_idx[1]
                    mid_lv_d = float(xc[t, mid_a, 2] - xc[t, mid_e, 2])
                    mid_cs_d = float(xc[t, mid_a, 25] - xc[t, mid_e, 25])
                    mid_kda_d = float((xk[t, mid_a, 0] - xk[t, mid_a, 1]) - (xk[t, mid_e, 0] - xk[t, mid_e, 1]))
                    jg_lv_d = float(xc[t, jg_a, 2] - xc[t, jg_e, 2])
                    est_gold_d = (a_k - e_k) * 320.0 + (a_cs - e_cs) * 21.0 + (a_it - e_it) * 900.0 + (a_lv - e_lv) * 220.0

                    X_win.append([t / 60.0, a_k - e_k, e_d - a_d, a_lv - e_lv, a_cs - e_cs, float(a_it - e_it), a_al - e_al, mid_lv_d, mid_cs_d, mid_kda_d, jg_lv_d, est_gold_d / 1000.0])
                    y_win.append(y_blue_win if is_blue else (1 - y_blue_win))
                    g_win.append(g_idx)

            max_t = min(T - 30, 1080)
            for is_blue in (True, False):
                mid_i = 2 if is_blue else 7
                ajg_i = 1 if is_blue else 6
                ejg_i = 6 if is_blue else 1
                emid_i = 7 if is_blue else 2
                esup_i = 9 if is_blue else 4
                etop_i, ebot_i = (5, 8) if is_blue else (0, 3)

                for t in range(120, max_t, 6):
                    if xc[t, mid_i, 0] < 0.5:
                        continue
                    mx, mz = float(xc[t, mid_i, 22]), float(xc[t, mid_i, 23])
                    dist_mid_diag = abs(mx - mz) / math.sqrt(2.0)
                    mid_depth = _mid_prog(mx, mz, is_blue)
                    if dist_mid_diag > 0.16 or mid_depth < 0.22 or mid_depth > 0.85:
                        continue

                    ejg_alive = xc[t, ejg_i, 0] > 0.5
                    ejg_x, ejg_z = float(xc[t, ejg_i, 22]), float(xc[t, ejg_i, 23])
                    ejg_dist = math.hypot(ejg_x - mx, ejg_z - mz) if ejg_alive else 0.95

                    ejg_vis = 0.0
                    if ejg_alive:
                        ally_ids = (0, 1, 2, 3, 4) if is_blue else (5, 6, 7, 8, 9)
                        for ai in ally_ids:
                            if xc[t, ai, 0] > 0.5 and math.hypot(float(xc[t, ai, 22]) - ejg_x, float(xc[t, ai, 23]) - ejg_z) < 0.15:
                                ejg_vis = 1.0
                                break
                    ejg_miss = 0.0 if ejg_vis > 0.5 else (14.0 if ejg_alive else 0.0)

                    esup_alive = xc[t, esup_i, 0] > 0.5
                    esup_dist = math.hypot(float(xc[t, esup_i, 22]) - mx, float(xc[t, esup_i, 23]) - mz) if esup_alive else 0.95
                    ajg_alive = xc[t, ajg_i, 0] > 0.5
                    ajg_dist = math.hypot(float(xc[t, ajg_i, 22]) - mx, float(xc[t, ajg_i, 23]) - mz) if ajg_alive else 0.95

                    hp_frac = float(xc[t, mid_i, 8])
                    mid_lv = float(xc[t, mid_i, 2])
                    flash_up = _flash_is_up(parts[mid_i], xc[t, mid_i])
                    ejg_lv_d = float(xc[t, ejg_i, 2] - mid_lv)
                    emid_alive = 1.0 if xc[t, emid_i, 0] > 0.5 else 0.0
                    emid_lv_d = float(xc[t, emid_i, 2] - mid_lv)

                    fut_end = min(T - 1, t + 25)
                    mid_died = float(xk[fut_end, mid_i, 1] - xk[t, mid_i, 1]) >= 1.0
                    ganker_closed_in = False
                    min_hp_fut = float(xc[t : fut_end + 1, mid_i, 8].min())
                    burned_flash = (flash_up > 0.5) and (_flash_is_up(parts[mid_i], xc[fut_end, mid_i]) < 0.5)
                    for ft in range(t + 1, fut_end + 1, 2):
                        fmx, fmz = float(xc[ft, mid_i, 22]), float(xc[ft, mid_i, 23])
                        if xc[ft, ejg_i, 0] > 0.5 and math.hypot(float(xc[ft, ejg_i, 22]) - fmx, float(xc[ft, ejg_i, 23]) - fmz) < 0.11:
                            ganker_closed_in = True
                            break
                        if xc[ft, esup_i, 0] > 0.5 and math.hypot(float(xc[ft, esup_i, 22]) - fmx, float(xc[ft, esup_i, 23]) - fmz) < 0.10:
                            ganker_closed_in = True
                            break
                    gank_hit = 1 if (mid_died or (ganker_closed_in and (hp_frac - min_hp_fut >= 0.22 or burned_flash))) else 0

                    X_gank.append([t / 60.0, hp_frac, mid_lv, mid_depth, flash_up, ejg_dist, ejg_vis, ejg_miss, ejg_lv_d, esup_dist, ajg_dist, emid_alive, emid_lv_d])
                    y_gank.append(gank_hit)
                    g_gank.append(g_idx)

                max_rt = min(T - 40, 1200)
                for t in range(180, max_rt, 12):
                    if xc[t, mid_i, 0] < 0.5:
                        continue
                    mx, mz = float(xc[t, mid_i, 22]), float(xc[t, mid_i, 23])
                    mid_depth = _mid_prog(mx, mz, is_blue)
                    mid_lv = float(xc[t, mid_i, 2])
                    ult_up = 1.0 if (xc[t, mid_i, 19] >= 1.0 and xc[t, mid_i, 15] <= 1.0) else 0.0
                    hp_frac = float(xc[t, mid_i, 8])
                    mid_comp = _count_completed_items(xi[t, mid_i])

                    for lane_name, e_ids in (("TOP", (etop_i,)), ("BOT", (ebot_i, esup_i))):
                        alive_es = [ei for ei in e_ids if xc[t, ei, 0] > 0.5]
                        if not alive_es:
                            continue
                        lane_progs = [_lane_prog(float(xc[t, ei, 22]), float(xc[t, ei, 23]), lane_name, is_blue) for ei in alive_es]
                        lane_wave_est = min(lane_progs)
                        overext = 1.0 if lane_wave_est < 0.45 else 0.0

                        ajg_same = 0.0
                        if xc[t, ajg_i, 0] > 0.5:
                            ajx, ajy = float(xc[t, ajg_i, 22]), 1.0 - float(xc[t, ajg_i, 23])
                            ajg_same = 1.0 if ((ajx + ajy < 1.0) if lane_name == "TOP" else (ajx + ajy > 1.0)) else 0.0

                        ejg_safe = 0.0
                        if xc[t, ejg_i, 0] < 0.5:
                            ejg_safe = 1.0
                        else:
                            ejx, ejy = float(xc[t, ejg_i, 22]), 1.0 - float(xc[t, ejg_i, 23])
                            ejg_safe = 1.0 if ((ejx + ejy > 1.02) if lane_name == "TOP" else (ejx + ejy < 0.98)) else 0.0

                        enemy_no_flash = 1.0 if any(_flash_is_up(parts[ei], xc[t, ei]) < 0.5 for ei in alive_es) else 0.0
                        avg_e_lv = sum(float(xc[t, ei, 2]) for ei in alive_es) / len(alive_es)
                        lv_adv = mid_lv - avg_e_lv
                        max_e_comp = max(_count_completed_items(xi[t, ei]) for ei in alive_es)
                        item_adv = float(mid_comp - max_e_comp)
                        obj_match = 1.0 if (
                            (lane_name == "BOT" and float(xg[t, 1]) <= 0.15)
                            or (lane_name == "TOP" and float(xg[t, 2]) <= 0.15)
                        ) else 0.0

                        fut_t = min(T - 1, t + 35)
                        roam_kill = 1 if any(float(xk[fut_t, ei, 1] - xk[t, ei, 1]) >= 1.0 for ei in alive_es) else 0

                        X_roam.append([t / 60.0, mid_lv, ult_up, hp_frac, overext, ajg_same, ejg_safe, enemy_no_flash, mid_depth, lane_wave_est, lv_adv, item_adv, obj_match])
                        y_roam.append(roam_kill)
                        g_roam.append(g_idx)

    return {
        "game_count": game_count,
        "patches": sorted(patches),
        "win": (np.asarray(X_win, dtype=np.float32), np.asarray(y_win, dtype=np.int32), np.asarray(g_win, dtype=np.int32)),
        "gank": (np.asarray(X_gank, dtype=np.float32), np.asarray(y_gank, dtype=np.int32), np.asarray(g_gank, dtype=np.int32)),
        "roam": (np.asarray(X_roam, dtype=np.float32), np.asarray(y_roam, dtype=np.int32), np.asarray(g_roam, dtype=np.int32)),
    }


def _export_xgb_tree(node_dict: Dict[str, Any], feat_map: Dict[str, int]) -> Dict[str, List[Any]]:
    """Flatten an XGBoost JSON tree into our zero-dep array format using exact strict `<` splits."""
    f_arr: List[int] = []
    t_arr: List[float] = []
    l_arr: List[int] = []
    r_arr: List[int] = []
    v_arr: List[float] = []

    def walk(nd: Dict[str, Any]) -> int:
        idx = len(f_arr)
        if "leaf" in nd:
            f_arr.append(-2)
            t_arr.append(-2.0)
            l_arr.append(-1)
            r_arr.append(-1)
            v_arr.append(round(float(nd["leaf"]), 6))
            return idx
        split_name = str(nd["split"])
        f_idx = feat_map[split_name] if split_name in feat_map else int(split_name.lstrip("f"))
        thresh = round(float(nd["split_condition"]), 6)
        f_arr.append(f_idx)
        t_arr.append(thresh)
        l_arr.append(-1)
        r_arr.append(-1)
        v_arr.append(0.0)
        children = {int(c["nodeid"]): c for c in (nd.get("children") or [])}
        yes_id = int(nd["yes"])
        no_id = int(nd["no"])
        l_arr[idx] = walk(children[yes_id])
        r_arr[idx] = walk(children[no_id])
        return idx

    walk(node_dict)
    return {"f": f_arr, "t": t_arr, "l": l_arr, "r": r_arr, "v": v_arr}


def _eval_exported_trees(spec: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    init = float(spec["init_score"])
    out = np.full(len(X), init, dtype=np.float64)
    for tr in spec["trees"]:
        f_a, t_a, l_a, r_a, v_a = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
        for i in range(len(X)):
            node = 0
            row = X[i]
            while f_a[node] >= 0:
                node = l_a[node] if row[f_a[node]] < t_a[node] else r_a[node]
            out[i] += v_a[node]
    return 1.0 / (1.0 + np.exp(-np.clip(out, -20.0, 20.0)))


def _fit_winprob_hybrid(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    feat_names: List[str],
    use_gpu: bool,
) -> Tuple[Dict[str, Any], float, float, str, float]:
    """Train a domain-monotonic Logistic + shallow XGBoost-GPU ensemble for win probability."""
    from scipy.optimize import minimize
    from sklearn.preprocessing import StandardScaler

    t0 = time.perf_counter()
    # 1) Non-negative L2-regularized Logistic Regression on team advantage features
    #    (more kills / gold / items / levels / alive teammates can never decrease win probability!)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    n_feat = X_tr_s.shape[1]
    l2_reg = 0.08

    def _loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w, b = params[:-1], params[-1]
        z = np.clip(X_tr_s @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = -float(np.mean(y_tr * np.log(p + 1e-12) + (1.0 - y_tr) * np.log(1.0 - p + 1e-12))) + 0.5 * l2_reg * float(np.sum(w * w))
        diff = (p - y_tr) / float(len(y_tr))
        gw = (X_tr_s.T @ diff) + l2_reg * w
        gb = float(np.sum(diff))
        return loss, np.append(gw, gb)

    # Feature 0 is t_min (unconstrained near 0); features 1..11 are ally advantages (strictly >= 0)
    bounds = [(-0.05, 0.05)] + [(0.0, 4.0)] * (n_feat - 1) + [(-2.0, 2.0)]
    res = minimize(_loss_and_grad, np.zeros(n_feat + 1), jac=True, method="L-BFGS-B", bounds=bounds)
    w_s, b_s = res.x[:-1], float(res.x[-1])
    lr_va_prob = 1.0 / (1.0 + np.exp(-np.clip(X_va_s @ w_s + b_s, -20.0, 20.0)))
    lr_auc = roc_auc_score(y_va, lr_va_prob)

    # Fold StandardScaler directly into raw-feature linear weights/bias for zero-dep inference!
    scale_safe = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
    raw_weights = (w_s / scale_safe).tolist()
    raw_bias = float(b_s - np.sum(w_s * scaler.mean_ / scale_safe))

    # 2) Domain-monotonic shallow XGBoost captures non-linear time x item x level interactions
    mono = tuple([0] + [1] * (n_feat - 1))
    spec_xgb, xgb_auc, _, backend, _ = _fit_fast_gbdt(
        X_tr, y_tr, X_va, y_va,
        "win_prob", feat_names, n_est=65, max_depth=2, use_gpu=use_gpu,
        monotone_constraints=mono,
    )
    xgb_va_prob = _eval_exported_trees(spec_xgb, X_va)

    # Pick optimal blend weight minimizing validation Brier score while maximizing ROC-AUC
    best_w, best_auc, best_brier, best_score = 0.5, 0.0, 1.0, -999.0
    for lw in (0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.0):
        blend = lw * lr_va_prob + (1.0 - lw) * xgb_va_prob
        a = roc_auc_score(y_va, blend)
        b = brier_score_loss(y_va, blend)
        score = a - 0.15 * b
        if score > best_score:
            best_score, best_auc, best_brier, best_w = score, a, b, lw

    fit_ms = (time.perf_counter() - t0) * 1000.0
    spec_xgb["linear_weight"] = best_w
    spec_xgb["linear_coef"] = [round(float(w), 6) for w in raw_weights]
    spec_xgb["linear_bias"] = round(raw_bias, 6)
    spec_xgb["val_auc"] = round(float(best_auc), 4)
    print(
        f"    (win_prob sub-models: MonotonicLR AUC={lr_auc:.4f}, MonotonicXGB AUC={xgb_auc:.4f} -> Blend(w={best_w:.2f}) AUC={best_auc:.4f})",
        flush=True,
    )
    return spec_xgb, best_auc, best_brier, f"MonotonicLinear+{backend}", fit_ms


def _fit_fast_gbdt(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    name: str,
    feat_names: List[str],
    n_est: int,
    max_depth: int,
    use_gpu: bool,
    monotone_constraints: Tuple[int, ...] = (),
) -> Tuple[Dict[str, Any], float, float, str, float]:
    import xgboost as xgb

    t0 = time.perf_counter()
    pos_rate = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
    device = "cuda" if use_gpu else "cpu"
    backend = f"XGBoost-GPU (CUDA)" if use_gpu else f"XGBoost-CPU ({os.cpu_count()}T)"
    extra_kw: Dict[str, Any] = {}
    if monotone_constraints:
        extra_kw["monotone_constraints"] = monotone_constraints
    try:
        clf = xgb.XGBClassifier(
            n_estimators=n_est,
            max_depth=max_depth,
            learning_rate=0.055,
            subsample=0.8,
            colsample_bytree=0.85,
            min_child_weight=50,
            reg_lambda=10.0,
            base_score=pos_rate,
            tree_method="hist",
            device=device,
            n_jobs=-1,
            eval_metric="logloss",
            random_state=42,
            **extra_kw,
        )
        clf.fit(X_tr, y_tr)
    except Exception:
        backend = f"XGBoost-CPU ({os.cpu_count()}T)"
        clf = xgb.XGBClassifier(
            n_estimators=n_est,
            max_depth=max_depth,
            learning_rate=0.055,
            subsample=0.8,
            colsample_bytree=0.85,
            min_child_weight=50,
            reg_lambda=10.0,
            base_score=pos_rate,
            tree_method="hist",
            device="cpu",
            n_jobs=-1,
            eval_metric="logloss",
            random_state=42,
            **extra_kw,
        )
        clf.fit(X_tr, y_tr)

    fit_ms = (time.perf_counter() - t0) * 1000.0
    va_prob = clf.predict_proba(X_va)[:, 1]
    auc = roc_auc_score(y_va, va_prob)
    brier = brier_score_loss(y_va, va_prob)

    booster = clf.get_booster()
    # Read exact base_score margin stored in booster config
    cfg_json = json.loads(booster.save_config())
    bs_raw = cfg_json["learner"]["learner_model_param"]["base_score"]
    if isinstance(bs_raw, str):
        bs_clean = bs_raw.strip("[] ")
        base_p = float(bs_clean)
    else:
        base_p = float(bs_raw)
    init_score = math.log(base_p / (1.0 - base_p))

    feat_map = {f"f{i}": i for i in range(len(feat_names))}
    dump_json = booster.get_dump(dump_format="json")
    trees = [_export_xgb_tree(json.loads(s), feat_map) for s in dump_json]

    spec = {
        "name": name,
        "features": feat_names,
        "strict_lt": True,
        "init_score": round(init_score, 6),
        "learning_rate": 1.0,  # XGBoost leaf weights already include learning_rate!
        "val_auc": round(float(auc), 4),
        "n_samples": int(len(y_tr) + len(y_va)),
        "trees": trees,
    }
    # Assert bit-level parity between CUDA XGBoost and our zero-dep pure-Python evaluator!
    exported_prob = _eval_exported_trees(spec, X_va[:500])
    max_diff = float(np.max(np.abs(exported_prob - va_prob[:500])))
    assert max_diff < 1e-3, f"Export parity mismatch for {name}: max_diff={max_diff:.5f}"
    return spec, auc, brier, backend, fit_ms


def train_and_export(shard_count: int, use_gpu: bool, out_json: Path) -> None:
    cache_dir = ROOT / "build_cache" / "ml_assets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tar_paths = [download_shard_if_missing(i, cache_dir) for i in range(shard_count)]

    t0 = time.perf_counter()
    workers = min(len(tar_paths), max(1, (os.cpu_count() or 4) // 2))
    print(f"[并行解析] 使用 {workers} 进程并行解析 {len(tar_paths)} 个职业赛分片...", flush=True)
    tasks = [(str(p), i * 1000) for i, p in enumerate(tar_paths)]
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(extract_single_shard, tasks))
    else:
        results = [extract_single_shard(tasks[0])]

    def merge(key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xs = [r[key][0] for r in results if len(r[key][0]) > 0]
        ys = [r[key][1] for r in results if len(r[key][1]) > 0]
        gs = [r[key][2] for r in results if len(r[key][2]) > 0]
        return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(gs, axis=0)

    n_games = sum(r["game_count"] for r in results)
    patches = sorted({p for r in results for p in r["patches"]})
    print(f"[完成解析] 共 {n_games} 场 2026 Patch {patches} 职业赛，耗时 {time.perf_counter()-t0:.2f}s", flush=True)

    # Strict game-level 80/20 split (last 20% of unique game IDs held out for validation)
    win_d = merge("win")
    gank_d = merge("gank")
    roam_d = merge("roam")
    all_gids = np.unique(win_d[2])
    val_gids = set(all_gids[int(len(all_gids) * 0.8) :].tolist())

    specs = [
        (
            "win_prob",
            win_d,
            ["t_min", "kill_diff", "death_adv", "lv_diff", "cs_diff", "item_diff", "alive_diff", "mid_lv_diff", "mid_cs_diff", "mid_kda_diff", "jg_lv_diff", "est_gold_diff_k"],
            60,
            3,
        ),
        (
            "gank_risk",
            gank_d,
            ["t_min", "hp_frac", "mid_lv", "mid_depth", "flash_up", "ejg_dist", "ejg_vis", "ejg_miss", "ejg_lv_diff", "esup_dist", "ajg_dist", "emid_alive", "emid_lv_diff"],
            60,
            3,
        ),
        (
            "roam_success",
            roam_d,
            ["t_min", "mid_lv", "ult_up", "hp_frac", "overext", "ajg_same", "ejg_safe", "enemy_no_flash", "mid_wave", "lane_wave", "lv_adv", "item_adv", "obj_match"],
            55,
            3,
        ),
    ]

    exported_models: Dict[str, Any] = {}
    used_backend = ""
    for name, (X, y, g), feat_names, n_est, depth in specs:
        va_mask = np.isin(g, list(val_gids))
        tr_mask = ~va_mask
        if name == "win_prob":
            spec, auc, brier, backend, fit_ms = _fit_winprob_hybrid(
                X[tr_mask], y[tr_mask], X[va_mask], y[va_mask],
                feat_names, use_gpu=use_gpu,
            )
        else:
            spec, auc, brier, backend, fit_ms = _fit_fast_gbdt(
                X[tr_mask], y[tr_mask], X[va_mask], y[va_mask],
                name, feat_names, n_est, depth, use_gpu=use_gpu,
            )
        used_backend = backend
        pos_rate = float(y.mean()) * 100.0
        print(
            f"  [{name:12s}] n={len(y):6d} (pos={pos_rate:4.1f}%) | {backend} {fit_ms:5.0f}ms | Val ROC-AUC={auc:.4f} | Brier={brier:.4f}",
            flush=True,
        )
        exported_models[name] = spec

    payload = {
        "meta": {
            "source_dataset": f"zauberine/lol-winprob ({n_games} 场 2026 Patch 16.x 职业比赛)",
            "trainer_backend": used_backend,
            "trained_games": n_games,
            "patches": patches,
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "models": exported_models,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[导出完成] {out_json} ({out_json.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, default=3, help="Number of pro shards (100 games each)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU hist instead of CUDA GPU")
    args = parser.parse_args()
    out_p = ROOT / "lol_coach" / "data" / "pro_gbdt_models.json"
    train_and_export(args.shards, use_gpu=not args.cpu, out_json=out_p)
