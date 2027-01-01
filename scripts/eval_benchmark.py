from __future__ import annotations

import concurrent.futures
import io
import json
import math
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lol_coach.config import VisionConfig
from lol_coach.engine.pro_ml_model import get_pro_ml_models
from lol_coach.vision.minimap_tracker import MinimapTracker
from lol_coach.vision.yolo_minimap import YOLOMinimapDetector
from scripts.train_pro_gbdt import extract_single_shard


def _rule_gank_baseline_score(row: np.ndarray) -> float:
    """Approximates our v0.7.0 pure rule-based gank risk score on the first 13 base features."""
    # [t_min, hp_frac, mid_lv, mid_depth, flash_up, ejg_dist, ejg_vis, ejg_miss, ejg_lv_diff, esup_dist, ajg_dist, emid_alive, emid_lv_diff, ...]
    t_min, hp, _lv, depth, flash_up, ejg_d, ejg_vis, ejg_miss, _ejg_lvd, esup_d, ajg_d, emid_alive, _emid_lvd = row[:13].tolist()
    if ejg_vis > 0.5:
        jg_t = 0.85 if ejg_d < 0.21 else (0.50 if ejg_d < 0.31 else (0.05 if ejg_d > 0.42 else 0.22))
    else:
        jg_t = 0.62 if (ejg_d < 0.32 and ejg_miss >= 8.0) else (0.35 if ejg_d < 0.48 else 0.10)
    sup_t = 0.55 if esup_d < 0.22 else (0.20 if esup_d < 0.35 else 0.0)
    comb = 1.0 - (1.0 - jg_t) * (1.0 - 0.75 * sup_t)
    comp = 1.0 + (0.14 if flash_up < 0.5 else 0.0) - (0.25 if emid_alive < 0.5 else 0.0)
    pos = 1.24 if depth >= 0.62 else (1.08 if depth >= 0.52 else (0.62 if depth <= 0.38 else 0.92))
    cover = 0.16 if ajg_d < 0.28 else 0.0
    raw = comb * comp * pos - cover
    if t_min < 1.85:
        raw *= 0.25
    return max(2.0, min(98.0, raw * 100.0))


def _rule_roam_baseline_score(row: np.ndarray) -> float:
    """Approximates our v0.7.0 pure rule-based roam score on the first 13 base features."""
    # [t_min, mid_lv, ult_up, hp_frac, overext, ajg_same, ejg_safe, enemy_no_flash, mid_wave, lane_wave, lv_adv, item_adv, obj_match, ...]
    t_min, _lv, ult_up, hp, overext, ajg_same, ejg_safe, no_fl, mid_w, lane_w, _lvd, it_adv, obj_m = row[:13].tolist()
    s = 18.0
    s += max(0.0, (0.48 - lane_w) / 0.35) * 34.0
    if ajg_same > 0.5:
        s += 20.0
    if ejg_safe > 0.5:
        s += 12.0
    if mid_w >= 0.62:
        s += 10.0
    elif mid_w <= 0.35:
        s -= 18.0
    if ult_up > 0.5:
        s += 10.0
    if no_fl > 0.5:
        s += 12.0
    if it_adv >= 1.0:
        s += 8.0
    if hp < 0.50:
        s -= 24.0
    if t_min < 3.25:
        s -= 20.0
    if obj_m > 0.5:
        s += 8.0
    return max(0.0, min(100.0, s))


def _rule_winprob_baseline(row: np.ndarray) -> float:
    """Simple linear gold/kill heuristic baseline (what a naive scoreboard diff gives)."""
    # [t_min, kill_diff, death_adv, lv_diff, cs_diff, item_diff, alive_diff, ..., est_gold_diff_k]
    est_gold_k = float(row[11])
    return 1.0 / (1.0 + math.exp(-0.28 * est_gold_k))


def _top_k_precision(y_true: np.ndarray, scores: np.ndarray, top_frac: float = 0.15) -> Tuple[float, float]:
    k = max(1, int(len(y_true) * top_frac))
    idx = np.argsort(scores)[::-1][:k]
    prec = float(y_true[idx].mean())
    base = float(y_true.mean())
    lift = prec / max(base, 1e-6)
    return prec * 100.0, lift


def run_benchmark() -> None:
    cache_dir = ROOT / "build_cache" / "ml_assets"
    shard_paths = sorted(p for p in cache_dir.glob("shard-*.tar") if p.stat().st_size > 20_000_000)
    assert shard_paths, f"Missing shard-*.tar in {cache_dir}"
    pro_ml = get_pro_ml_models()
    assert pro_ml.loaded, "pro_gbdt_models.json not loaded"

    win_parts, gank_parts, roam_parts = [], [], []
    tasks = [(str(sp), idx * 1000) for idx, sp in enumerate(shard_paths)]
    workers = min(len(tasks), max(1, (os.cpu_count() or 4) // 2))
    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            shard_res = list(ex.map(extract_single_shard, tasks))
    else:
        shard_res = [extract_single_shard(tasks[0])]
    for d in shard_res:
        win_parts.append(d["win"])
        gank_parts.append(d["gank"])
        roam_parts.append(d["roam"])
    Xw = np.concatenate([p[0] for p in win_parts], axis=0)
    yw = np.concatenate([p[1] for p in win_parts], axis=0)
    gw = np.concatenate([p[2] for p in win_parts], axis=0)
    Xg = np.concatenate([p[0] for p in gank_parts], axis=0)
    yg = np.concatenate([p[1] for p in gank_parts], axis=0)
    gg = np.concatenate([p[2] for p in gank_parts], axis=0)
    Xr = np.concatenate([p[0] for p in roam_parts], axis=0)
    yr = np.concatenate([p[1] for p in roam_parts], axis=0)
    gr = np.concatenate([p[2] for p in roam_parts], axis=0)

    # Strictly evaluate ONLY on the held-out unseen 20% validation pro games (same split as trainer!)
    all_gids = np.unique(gw)
    val_gids = set(all_gids[int(len(all_gids) * 0.8) :].tolist())
    print(f"=== 离线 A/B 基准测试（严格未见过的 {len(val_gids)} 场 / 总计 {len(all_gids)} 场 2026 Patch 16 职业赛）===\n")

    # 1) Win Probability
    m_w = np.isin(gw, list(val_gids))
    Xw_v, yw_v = Xw[m_w], yw[m_w]
    p_win_base = np.asarray([_rule_winprob_baseline(r) for r in Xw_v])
    p_win_gbdt = np.asarray([pro_ml.win_prob_model.predict_proba(r) for r in Xw_v])
    print(f"[1. 实时胜率预测 | 未见样本 n={len(yw_v)}]")
    print(f"  简单经济线性估算 (Baseline)              : ROC-AUC={roc_auc_score(yw_v, p_win_base):.4f} | Brier={brier_score_loss(yw_v, p_win_base):.4f} | Acc={( (p_win_base>=0.5)==yw_v ).mean()*100:.1f}%")
    print(f"  v1.1.0 1000场 塔龙+三模型单调集成(18维)  : ROC-AUC={roc_auc_score(yw_v, p_win_gbdt):.4f} | Brier={brier_score_loss(yw_v, p_win_gbdt):.4f} | Acc={( (p_win_gbdt>=0.5)==yw_v ).mean()*100:.1f}%")

    # 2) Mid Gank Risk (next 25s)
    m_g = np.isin(gg, list(val_gids))
    Xg_v, yg_v = Xg[m_g], yg[m_g]
    s_gank_rule = np.asarray([_rule_gank_baseline_score(r) for r in Xg_v])
    p_gank_raw = np.asarray([pro_ml.gank_model.predict_proba(r) for r in Xg_v])
    s_gank_gbdt = (1.0 - np.power(np.clip(1.0 - p_gank_raw, 0.0, 1.0), 3.2)) * 100.0
    s_gank_v08 = np.clip(s_gank_rule + np.clip((s_gank_gbdt - s_gank_rule) * 0.28, -10.0, 10.0), 2.0, 98.0)
    s_gank_v10 = np.clip(s_gank_rule + np.clip((s_gank_gbdt - s_gank_rule) * 0.62, -25.0, 25.0), 2.0, 98.0)
    s_gank_v11 = np.clip(s_gank_rule + np.clip(0.25 * s_gank_rule + 0.75 * s_gank_gbdt - s_gank_rule, -32.0, 32.0), 2.0, 98.0)

    print(f"\n[2. 25秒被 Gank 预警 | 未见样本 n={len(yg_v)}, 真实被抓基线率={yg_v.mean()*100:.1f}%]")
    for label, sc in [
        ("v0.7.0 纯规则引擎 (Baseline)            ", s_gank_rule),
        ("v0.8.0 规则+GBDT轻度校准(28%±10)        ", s_gank_v08),
        ("v1.0.0 规则+时空GBDT融合(62%±25)        ", s_gank_v10),
        ("v1.1.0 规则+双模型集成融合(75%±32)      ", s_gank_v11),
        ("v1.1.0 纯XGB+LGB时空英雄集成(24维)      ", s_gank_gbdt),
    ]:
        auc = roc_auc_score(yg_v, sc)
        p15, lift = _top_k_precision(yg_v, sc, 0.15)
        print(f"  {label}: ROC-AUC={auc:.4f} | Top15%高危预警命中率={p15:4.1f}% ({lift:.2f}x 提升)")

    # 3) Side-Lane Roam Kill Opportunity (next 35s)
    m_r = np.isin(gr, list(val_gids))
    Xr_v, yr_v = Xr[m_r], yr[m_r]
    s_roam_rule = np.asarray([_rule_roam_baseline_score(r) for r in Xr_v])
    p_roam_raw = np.asarray([pro_ml.roam_model.predict_proba(r) for r in Xr_v])
    s_roam_gbdt = (1.0 - np.power(np.clip(1.0 - p_roam_raw, 0.0, 1.0), 5.0)) * 100.0
    s_roam_v08 = np.clip(s_roam_rule + np.clip((s_roam_gbdt - s_roam_rule) * 0.22, -8.0, 8.0), 0.0, 100.0)
    s_roam_v10 = np.clip(s_roam_rule + np.clip((s_roam_gbdt - s_roam_rule) * 0.58, -24.0, 24.0), 0.0, 100.0)
    s_roam_v11 = np.clip(s_roam_rule + np.clip(0.28 * s_roam_rule + 0.72 * s_roam_gbdt - s_roam_rule, -32.0, 32.0), 0.0, 100.0)

    print(f"\n[3. 35秒抓边窗口预测 | 未见样本 n={len(yr_v)}, 边路真实击杀基线率={yr_v.mean()*100:.1f}%]")
    for label, sc in [
        ("v0.7.0 纯规则引擎 (Baseline)            ", s_roam_rule),
        ("v0.8.0 规则+GBDT轻度校准(22%±8)         ", s_roam_v08),
        ("v1.0.0 规则+空间HUD融合(58%±24)         ", s_roam_v10),
        ("v1.1.0 规则+双模型集成融合(72%±32)      ", s_roam_v11),
        ("v1.1.0 纯XGB+LGB空间英雄集成(25维)      ", s_roam_gbdt),
    ]:
        auc = roc_auc_score(yr_v, sc)
        p15, lift = _top_k_precision(yr_v, sc, 0.15)
        print(f"  {label}: ROC-AUC={auc:.4f} | Top15%抓边推荐命中率={p15:4.1f}% ({lift:.2f}x 提升)")

    # 4) Vision A/B on real user minimap screenshot
    shot = Path(r"C:\Users\ChaosHalo\.gemini\antigravity\brain\b380c973-0225-4ef2-a5d3-201cf40fff60\.user_uploaded\media_1798647378319_3872cf34.jpg")
    if shot.exists():
        img = cv2.imdecode(np.fromfile(str(shot), dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        crop = img[int(h * 0.215) : int(h * 0.515), int(w * 0.328) : int(w * 0.655)]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        tr_cv = MinimapTracker(VisionConfig(use_ddragon_icons=False, use_yolo_minimap=False))
        t0 = time.perf_counter()
        cv_e = tr_cv._detect_ring_candidates(crop, hsv, "RED")
        cv_a = tr_cv._detect_ring_candidates(crop, hsv, "BLUE")
        cv_ms = (time.perf_counter() - t0) * 1000.0

        det = YOLOMinimapDetector()
        t1 = time.perf_counter()
        y_hits = det.detect_champions(
            crop,
            active_champ_ids=["Zoe", "Twitch", "XinZhao", "Nautilus", "Maokai", "Khazix", "Syndra", "Vayne", "Thresh", "Darius"],
        )
        y_ms = (time.perf_counter() - t1) * 1000.0
        print(f"\n[4. 真实游戏小地图视觉 A/B 对比]")
        print(f"  纯 OpenCV 环检测 (旧版): 候选圈 敌{len(cv_e)}/友{len(cv_a)} (需二次模板匹配), 耗时 {cv_ms:.1f} ms")
        print(f"  YOLOv11-ONNX 10人约束  : 直接识别 {len(y_hits)} 名英雄 {[(x[4], round(x[3],2)) for x in y_hits]}, 耗时 {y_ms:.1f} ms")


if __name__ == "__main__":
    run_benchmark()
