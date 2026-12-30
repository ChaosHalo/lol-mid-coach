from __future__ import annotations

import time
from pathlib import Path

from lol_coach.capture.screen import DemoScenarioProvider
from lol_coach.config import AppConfig, VoiceConfig
from lol_coach.engine.coordinator import CoachCoordinator
from lol_coach.models import VoiceAlert
from lol_coach.output.voice import VoiceAlertEngine
from lol_coach.vision.minimap_tracker import MinimapTracker


def test_end_to_end_demo_scenarios_cover_gank_wave_roam() -> None:
    cfg = AppConfig()
    cfg.vision.use_ddragon_icons = False
    demo = DemoScenarioProvider(size=280)
    tracker = MinimapTracker(cfg.vision)
    tracker.register_custom_templates(demo.get_synthetic_templates())
    coord = CoachCoordinator(cfg, tracker)

    saw_high_gank = False
    saw_bot_roam = False
    saw_recall = False
    saw_hard_push = False
    total_alerts = 0
    max_frame_ms = 0.0

    # Walk across the full 5-minute Mid-lane demo script in 5s steps
    for offset in range(0, 295, 5):
        gs, frame = demo.build_at_time(DemoScenarioProvider.START_TIME + offset)
        snap, alerts = coord.process_tick(gs, frame, include_preview=True)
        total_alerts += len(alerts)
        max_frame_ms = max(max_frame_ms, snap.minimap.frame_ms)

        if snap.gank.level in ("HIGH", "CRITICAL"):
            saw_high_gank = True
        if snap.roam_bot.recommended:
            saw_bot_roam = True
        if snap.wave.action == "CRASH_RECALL":
            saw_recall = True
        if snap.wave.action == "HARD_PUSH":
            saw_hard_push = True

    assert saw_high_gank, "Demo should trigger HIGH/CRITICAL gank risk when LeeSin enters fog"
    assert saw_bot_roam, "Demo should trigger BOT roam opportunity when enemy bot overextends"
    assert saw_recall, "Demo should trigger CRASH_RECALL on low-mana/high-gold cannon wave"
    assert saw_hard_push, "Demo should trigger HARD_PUSH before objectives"
    assert total_alerts >= 4
    assert max_frame_ms < 150.0


def test_voice_engine_cooldown_and_console_delivery() -> None:
    vcfg = VoiceConfig(
        enabled=True,
        backend="console",
        global_cooldown_sec=4.0,
        category_cooldowns={"gank": 8.0, "wave": 10.0},
    )
    engine = VoiceAlertEngine(vcfg)
    engine.start()
    try:
        ok1 = engine.enqueue(VoiceAlert("wave", 50, "第3波炮车线快推", 150.0))
        ok2 = engine.enqueue(VoiceAlert("wave", 50, "重复提示应被冷却拦截", 151.0))
        assert ok1 is True
        assert ok2 is False
        time.sleep(0.15)
        assert "第3波炮车线快推" in engine.spoken_history
    finally:
        engine.stop()


def test_voice_engine_ps_script_renders_cleanly() -> None:
    vcfg = VoiceConfig(enabled=True, backend="windows_sapi", rate=2, volume=90)
    engine = VoiceAlertEngine(vcfg)
    script = engine._build_ps_script()
    assert "$synth.Rate = 2" in script
    assert "$synth.Volume = 90" in script
    assert "__RATE__" not in script
    assert "FromBase64String" in script


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.capture.minimap_roi.left = 2180
    cfg.capture.minimap_roi.width = 380
    out = tmp_path / "config.json"
    cfg.save(out)
    loaded = AppConfig.load(out)
    assert loaded.capture.minimap_roi.left == 2180
    assert loaded.capture.minimap_roi.width == 380
