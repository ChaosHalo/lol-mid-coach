from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from lol_coach.data.champions import normalize_champ_id

logger = logging.getLogger(__name__)

_YOLO_MIRROR_URLS = (
    "https://raw.githubusercontent.com/ChaosHalo/lol-mid-coach/main/releases/models/yolo11n-minimap.onnx",
    "https://gh-proxy.com/https://raw.githubusercontent.com/ChaosHalo/lol-mid-coach/main/releases/models/yolo11n-minimap.onnx",
    "https://cdn.jsdelivr.net/gh/ChaosHalo/lol-mid-coach@main/releases/models/yolo11n-minimap.onnx",
)
_YOLO_META_MIRROR_URLS = (
    "https://raw.githubusercontent.com/ChaosHalo/lol-mid-coach/main/releases/models/yolo11n-minimap.json",
    "https://gh-proxy.com/https://raw.githubusercontent.com/ChaosHalo/lol-mid-coach/main/releases/models/yolo11n-minimap.json",
    "https://cdn.jsdelivr.net/gh/ChaosHalo/lol-mid-coach@main/releases/models/yolo11n-minimap.json",
)


class YOLOMinimapDetector:
    """Zero-PyTorch YOLOv11-ONNX minimap icon detector powered directly by OpenCV 5 DNN.

    Auto-loads `assets/models/yolo11n-minimap.onnx` when present (and can auto-fetch in background for
    portable friend bundles so hot-update zips remain ~150 KB!). Returns clean (cx, cy, r, conf, cls_id)
    detections in the minimap frame coordinate space, plus team ring classification (ORDER vs CHAOS).
    """

    DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "assets" / "models" / "yolo11n-minimap.onnx"

    def __init__(
        self,
        model_path: Optional[Path] = None,
        input_size: int = 320,
        conf_threshold: float = 0.42,
        nms_iou: float = 0.45,
        auto_download: bool = False,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else self.DEFAULT_MODEL_PATH
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.nms_iou = float(nms_iou)
        self._net: Optional[cv2.dnn.Net] = None
        self.class_names: Dict[int, str] = {}
        self.champ_to_cls: Dict[str, int] = {}
        self.ready: bool = False
        self._load()
        if not self.ready and auto_download:
            threading.Thread(target=self._background_fetch_and_load, name="yolo-onnx-fetch", daemon=True).start()

    def _background_fetch_and_load(self) -> None:
        dest = self.model_path
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            sess = requests.Session()
            for url in _YOLO_MIRROR_URLS:
                try:
                    with sess.get(url, stream=True, timeout=(8, 25)) as resp:
                        if resp.status_code != 200:
                            continue
                        with tmp.open("wb") as f:
                            for chunk in resp.iter_content(chunk_size=131072):
                                if chunk:
                                    f.write(chunk)
                    if tmp.exists() and tmp.stat().st_size > 500_000:
                        tmp.replace(dest)
                        # Also fetch sibling .json class map
                        meta_dest = dest.with_suffix(".json")
                        for murl in _YOLO_META_MIRROR_URLS:
                            try:
                                mr = sess.get(murl, timeout=10)
                                if mr.status_code == 200 and "names" in mr.text:
                                    meta_dest.write_text(mr.text, encoding="utf-8")
                                    break
                            except Exception:
                                continue
                        self._load()
                        return
                except Exception:
                    continue
        except Exception:
            pass

    def _load(self) -> None:
        # Also support portable root assets/models/yolo11n-minimap.onnx
        candidates = [self.model_path]
        if not self.model_path.exists():
            alt = self.model_path.parents[2] / "assets" / "models" / self.model_path.name if len(self.model_path.parents) >= 3 else None
            if alt is not None:
                candidates.append(alt)

        chosen = next((p for p in candidates if p.exists() and p.stat().st_size > 100_000), None)
        if chosen is None:
            return
        try:
            # Load via numpy uint8 buffer so Chinese Windows paths never fail in C++ cv2.dnn
            raw_buf = np.frombuffer(chosen.read_bytes(), dtype=np.uint8)
            net = cv2.dnn.readNetFromONNX(raw_buf)
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._net = net
            self.model_path = chosen
            # Optional sibling class metadata json
            meta_p = chosen.with_suffix(".json")
            if meta_p.exists():
                import json
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                self.input_size = int(meta.get("input_size", self.input_size))
                raw_names = meta.get("names") or {}
                if isinstance(raw_names, dict):
                    self.class_names = {int(k): str(v) for k, v in raw_names.items()}
                elif isinstance(raw_names, list):
                    self.class_names = {i: str(v) for i, v in enumerate(raw_names)}
                self.champ_to_cls = {
                    normalize_champ_id(name): cid for cid, name in self.class_names.items()
                }
            self.ready = True
            logger.info("YOLOv11-ONNX 小地图检测模型已加载: %s (input=%d, classes=%d)", chosen.name, self.input_size, len(self.class_names))
        except Exception as exc:
            logger.warning("YOLOv11-ONNX 模型加载失败，回退至纯 OpenCV 环检测: %s", exc)
            self._net = None
            self.ready = False

    def detect_champions(
        self,
        frame_bgr: np.ndarray,
        active_champ_ids: Optional[List[str]] = None,
        priority_champ_id: Optional[str] = None,
    ) -> List[Tuple[int, int, int, float, str]]:
        """Detect champion icon circles on a minimap crop.

        When `active_champ_ids` (the <=10 alive champions from Live Client API) is provided,
        masks YOLO's 170 champion logits down to ONLY those in-game champions for massive precision gain!
        Returns list of (cx, cy, radius, confidence, normalized_champ_id).
        """
        if not self.ready or self._net is None or frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        sz = self.input_size
        # Letterbox resize to preserve aspect ratio
        scale = min(sz / float(w), sz / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_x = (sz - nw) // 2
        pad_y = (sz - nh) // 2
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        blob = cv2.dnn.blobFromImage(canvas, scalefactor=1.0 / 255.0, size=(sz, sz), swapRB=True, crop=False)
        self._net.setInput(blob)
        out = self._net.forward()
        if out is None or out.size == 0:
            return []

        # Standard YOLOv8/YOLOv11 ONNX output shape: (1, 4 + nc, num_anchors) -> transpose to (num_anchors, 4 + nc)
        preds = out[0]
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T
        if preds.ndim != 2 or preds.shape[1] < 5:
            return []

        cls_scores = preds[:, 4:]
        nc = cls_scores.shape[1]

        # Constrain 170 champion classes -> ONLY the <=10 champions actually in this match!
        allowed_cols: List[int] = []
        if active_champ_ids and self.champ_to_cls:
            for cid in active_champ_ids:
                col = self.champ_to_cls.get(normalize_champ_id(cid))
                if col is not None and 0 <= col < nc:
                    allowed_cols.append(col)
            allowed_cols = sorted(set(allowed_cols))

        if allowed_cols:
            sub_scores = cls_scores[:, allowed_cols]
            sub_idx = np.argmax(sub_scores, axis=1)
            confs = sub_scores[np.arange(len(sub_idx)), sub_idx]
            cls_ids = np.asarray([allowed_cols[i] for i in sub_idx], dtype=np.int32)
        else:
            cls_ids = np.argmax(cls_scores, axis=1)
            confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

        keep = confs >= self.conf_threshold
        preds_kept = preds[keep]
        cls_kept = cls_ids[keep]
        confs_kept = confs[keep]

        # Priority active-player rescue: our own alive champion is NEVER in fog of war,
        # yet white camera box / teammate portrait stacking can dip YOLO logit to 0.12..0.24.
        if priority_champ_id and self.champ_to_cls:
            p_norm = normalize_champ_id(priority_champ_id)
            p_col = self.champ_to_cls.get(p_norm)
            if p_col is not None and 0 <= p_col < nc and not np.any(cls_kept == p_col):
                p_scores = cls_scores[:, p_col]
                best_i = int(np.argmax(p_scores))
                best_cf = float(p_scores[best_i])
                if best_cf >= 0.12:
                    preds_kept = np.vstack([preds_kept, preds[best_i : best_i + 1]]) if len(preds_kept) else preds[best_i : best_i + 1]
                    cls_kept = np.append(cls_kept, p_col)
                    confs_kept = np.append(confs_kept, best_cf)

        if len(preds_kept) == 0:
            return []

        # Convert cx, cy, bw, bh from letterbox space back to original minimap pixel coordinates
        boxes_xywh: List[List[int]] = []
        raw_meta: List[Tuple[int, int, int, float, str]] = []
        for row, cid, cf in zip(preds_kept, cls_kept, confs_kept):
            cx_l, cy_l, bw_l, bh_l = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            cx = int(round((cx_l - pad_x) / scale))
            cy = int(round((cy_l - pad_y) / scale))
            bw = bw_l / scale
            bh = bh_l / scale
            r = int(round(max(bw, bh) * 0.5))
            if cx < 0 or cy < 0 or cx >= w or cy >= h or r < 4 or r > int(min(w, h) * 0.14):
                continue
            raw_lbl = self.class_names.get(int(cid), "")
            norm_lbl = normalize_champ_id(raw_lbl) if raw_lbl else ""
            boxes_xywh.append([int(cx - bw * 0.5), int(cy - bh * 0.5), max(4, int(bw)), max(4, int(bh))])
            raw_meta.append((cx, cy, r, float(cf), norm_lbl))

        if not boxes_xywh:
            return []

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh,
            [m[3] for m in raw_meta],
            0.10,
            self.nms_iou,
        )
        if indices is None or len(indices) == 0:
            return []
        flat_idx = np.asarray(indices).reshape(-1).tolist()
        return [raw_meta[i] for i in flat_idx]

    @staticmethod
    def classify_ring_team(frame_bgr: np.ndarray, cx: int, cy: int, r: int) -> Optional[str]:
        """Classify a YOLO-detected champion circle as 'ORDER' (blue/cyan border) or 'CHAOS' (red border)."""
        h, w = frame_bgr.shape[:2]
        pad = max(2, int(r * 0.35))
        x1, y1 = max(0, cx - r - pad), max(0, cy - r - pad)
        x2, y2 = min(w, cx + r + pad + 1), min(h, cy + r + pad + 1)
        patch = frame_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        ph, pw = hsv.shape[:2]
        yy, xx = np.ogrid[:ph, :pw]
        lcx, lcy = cx - x1, cy - y1
        dist2 = (xx - lcx) ** 2 + (yy - lcy) ** 2
        ring_mask = (dist2 >= max(4, int((r * 0.72) ** 2))) & (dist2 <= int((r * 1.25) ** 2))
        if not np.any(ring_mask):
            return None
        ring_hsv = hsv[ring_mask]
        h_ch, s_ch, v_ch = ring_hsv[:, 0], ring_hsv[:, 1], ring_hsv[:, 2]
        red_cnt = int(np.count_nonzero(((h_ch <= 12) | (h_ch >= 165)) & (s_ch >= 95) & (v_ch >= 85)))
        blue_cnt = int(np.count_nonzero((h_ch >= 85) & (h_ch <= 135) & (s_ch >= 85) & (v_ch >= 85)))
        if red_cnt < 4 and blue_cnt < 4:
            return None
        return "CHAOS" if red_cnt >= blue_cnt else "ORDER"
