from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
PT_PATH = ROOT / "build_cache" / "ml_assets" / "yolo11n-minimap.pt"
OUT_DIR = ROOT / "assets" / "models"
OUT_ONNX = OUT_DIR / "yolo11n-minimap.onnx"
OUT_META = OUT_DIR / "yolo11n-minimap.json"


def main() -> None:
    assert PT_PATH.exists(), f"Missing {PT_PATH}"
    model = YOLO(str(PT_PATH))
    names = getattr(model, "names", {})
    print("MODEL_NAMES:", len(names), list(names.items())[:12] if isinstance(names, dict) else names[:12], flush=True)

    # Export at 320x320 opset=17 (or 12) for fast pure-CPU OpenCV 5.1.0 cv2.dnn inference!
    exported = model.export(format="onnx", imgsz=320, opset=17, simplify=True, dynamic=False)
    exp_path = Path(str(exported))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exp_path, OUT_ONNX)

    meta = {
        "source": "boboyes/leagueoflegends-minimap-detection (yolo11n-minimap.pt)",
        "input_size": 320,
        "opset": 17,
        "names": names,
    }
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"EXPORTED: {OUT_ONNX} ({OUT_ONNX.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)

    # Immediately smoke-test & benchmark with OpenCV DNN!
    net = cv2.dnn.readNetFromONNX(OUT_ONNX.read_bytes())
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    blob = cv2.dnn.blobFromImage(dummy, 1.0 / 255.0, (320, 320), swapRB=True, crop=False)
    # Warmup
    net.setInput(blob)
    out = net.forward()
    t0 = time.perf_counter()
    for _ in range(5):
        net.setInput(blob)
        out = net.forward()
    ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    print(f"OPENCV_DNN_BENCH: out_shape={out.shape}, avg_latency={ms:.1f} ms/frame", flush=True)


if __name__ == "__main__":
    main()
