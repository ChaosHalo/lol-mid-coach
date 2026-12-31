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
    rh = s.head(url, allow_redirects=True, timeout=15)
    rh.raise_for_status()
    total = int(rh.headers.get("Content-Length", 0) or 0)
    furl = rh.url
    print(f"[下载] shard-{shard_idx:04d}.tar ({total / 1024 / 1024:.1f} MB, 20并发分片)...", flush=True)
    t0 = time.perf_counter()
    csize = 2 * 1024 * 1024
    ranges = [(i, min(total - 1, i + csize - 1)) for i in range(0, total, csize)]
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.truncate(total)

    def fetch_one(rg: Tuple[int, int]) -> Tuple[int, bytes]:
        st, en = rg
        for att in range(3):
            try:
                r = requests.get(furl, headers={"Range": f"bytes={st}-{en}"}, timeout=(10, 30))
                if r.status_code in (200, 206):
                    return st, r.content
            except Exception:
                if att == 2:
                    raise
                time.sleep(0.5)
        raise RuntimeError(f"range {st}-{en} failed")

    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(fetch_one, rg) for rg in ranges]
        with open(tmp, "r+b") as f:
            for fut in concurrent.futures.as_completed(futs):
                st, data = fut.result()
                f.seek(st)
                f.write(data)
    tmp.replace(dest)
    dt = max(0.1, time.perf_counter() - t0)
    print(f"[完成] shard-{shard_idx:04d}.tar 用时 {dt:.1f}s ({total / 1024 / 1024 / dt:.1f} MB/s)", flush=True)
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
    """Flatten an XGBoost JSON tree into our zero-dep array format (note: XGBoost uses `<` while we use `<=`, so subtract 1e-6)."""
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
            v_arr.append(round(float(nd["leaf"]), 5))
            return idx
        split_name = str(nd["split"])
        f_idx = feat_map[split_name] if split_name in feat_map else int(split_name.lstrip("f"))
        thresh = round(float(nd["split_condition"]) - 1e-6, 5)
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
) -> Tuple[Dict[str, Any], float, float, str, float]:
    import xgboost as xgb

    t0 = time.perf_counter()
    pos_rate = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
    device = "cuda" if use_gpu else "cpu"
    backend = f"XGBoost-GPU (CUDA)" if use_gpu else f"XGBoost-CPU ({os.cpu_count()}T)"
    try:
        clf = xgb.XGBClassifier(
            n_estimators=n_est,
            max_depth=max_depth,
            learning_rate=0.07,
            subsample=0.8,
            colsample_bytree=0.85,
            min_child_weight=25,
            reg_lambda=4.0,
            base_score=pos_rate,
            tree_method="hist",
            device=device,
            n_jobs=-1,
            eval_metric="logloss",
            random_state=42,
        )
        clf.fit(X_tr, y_tr)
    except Exception:
        backend = f"XGBoost-CPU ({os.cpu_count()}T)"
        clf = xgb.XGBClassifier(
            n_estimators=n_est,
            max_depth=max_depth,
            learning_rate=0.07,
            subsample=0.8,
            colsample_bytree=0.85,
            min_child_weight=25,
            reg_lambda=4.0,
            base_score=pos_rate,
            tree_method="hist",
            device="cpu",
            n_jobs=-1,
            eval_metric="logloss",
            random_state=42,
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
        "init_score": round(init_score, 6),
        "learning_rate": 1.0,  # XGBoost leaf weights already include learning_rate!
        "val_auc": round(float(auc), 4),
        "n_samples": int(len(y_tr) + len(y_va)),
        "trees": trees,
    }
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
