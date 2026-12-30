from __future__ import annotations

import time
from pathlib import Path

from lol_coach.config import AppConfig, MinimapROI
from lol_coach.output.server import CoachRuntime, create_app


def test_runtime_demo_loop_and_roi_update(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig()
    cfg.voice.enabled = False
    cfg.voice.backend = "console"
    cfg.vision.use_ddragon_icons = False

    runtime = CoachRuntime(cfg, cfg_path, mode="demo")
    app = create_app(runtime)
    assert app is not None

    runtime.start()
    try:
        # Wait briefly for at least one tick to populate snapshot
        deadline = time.time() + 3.0
        payload = runtime.get_latest_payload()
        while payload["snapshot"] is None and time.time() < deadline:
            time.sleep(0.1)
            payload = runtime.get_latest_payload()

        assert payload["mode"] == "demo"
        assert payload["snapshot"] is not None
        snap = payload["snapshot"]
        assert "gank" in snap and "wave" in snap and "roam_top" in snap and "roam_bot" in snap
        assert snap["minimap_jpeg_b64"] is not None

        # Test dynamic ROI calibration persists to config.json
        runtime.update_roi(MinimapROI(left=2180, top=1060, width=380, height=380))
        saved = AppConfig.load(cfg_path)
        assert saved.capture.minimap_roi.left == 2180
        assert saved.capture.minimap_roi.width == 380
    finally:
        runtime.stop()
