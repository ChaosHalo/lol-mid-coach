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


def test_auto_switch_from_demo_to_live_when_match_detected(tmp_path: Path) -> None:
    from lol_coach.capture.live_api import LiveClientAPIClient

    cfg = AppConfig()
    cfg.voice.enabled = False
    cfg.voice.backend = "console"
    cfg.vision.use_ddragon_icons = False

    fake_live = LiveClientAPIClient.parse_allgamedata(
        {
            "gameData": {"gameTime": 200.0},
            "activePlayer": {"riotId": "Tester#1", "level": 5, "abilities": {"Q": {"abilityLevel": 3}, "R": {"abilityLevel": 0}}},
            "allPlayers": [
                {"riotId": "Tester#1", "rawChampionName": "game_character_displayname_Kled", "team": "ORDER", "position": "MIDDLE", "level": 5}
            ],
            "events": {"Events": []},
        }
    )

    runtime = CoachRuntime(cfg, tmp_path / "config.json", mode="demo", auto_switch_live=True)
    runtime.live_api.poll = lambda: fake_live  # type: ignore[method-assign]
    runtime.start()
    try:
        deadline = time.time() + 4.5
        while runtime.mode != "live" and time.time() < deadline:
            time.sleep(0.1)
        assert runtime.mode == "live"
    finally:
        runtime.stop()


def test_system_refresh_reset_and_restart_hooks(tmp_path: Path) -> None:
    from lol_coach.capture.live_api import LiveClientAPIClient

    cfg = AppConfig()
    cfg.voice.enabled = False
    cfg.vision.use_ddragon_icons = False

    restarted = {"called": False}

    def on_restart() -> None:
        restarted["called"] = True

    fake_live = LiveClientAPIClient.parse_allgamedata(
        {
            "gameData": {"gameTime": 180.0},
            "activePlayer": {"riotId": "Tester#1", "level": 4, "abilities": {"Q": {"abilityLevel": 2}, "R": {"abilityLevel": 0}}},
            "allPlayers": [
                {"riotId": "Tester#1", "rawChampionName": "game_character_displayname_Galio", "team": "ORDER", "position": "MIDDLE", "level": 4}
            ],
            "events": {"Events": []},
        }
    )

    runtime = CoachRuntime(cfg, tmp_path / "config.json", mode="live", on_request_restart=on_restart)
    runtime.live_api.poll = lambda: fake_live  # type: ignore[method-assign]

    ref = runtime.force_refresh_now()
    assert ref["ok"] is True
    assert ref["connected"] is True
    assert ref["champ"] == "加里奥"
    assert runtime.get_latest_payload()["boot_id"]

    rst = runtime.reset_match_now()
    assert rst["ok"] is True
    assert rst["connected"] is True

    rep = runtime.request_restart_now()
    assert rep["ok"] is True
    assert rep["restarting"] is True
    time.sleep(0.5)
    assert restarted["called"] is True
