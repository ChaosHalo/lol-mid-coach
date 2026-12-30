from __future__ import annotations

from lol_coach.capture.screen import DemoScenarioProvider
from lol_coach.engine.flash_tracker import EnemyFlashTracker
from lol_coach.engine.roam_advisor import evaluate_roam_opportunities
from lol_coach.engine.wave_clock import compute_wave_clock
from lol_coach.models import LaneWavePositions, MinimapSnapshot, TrackedChampion


def test_flash_tracker_countdown_soon_alert_and_ready_alert() -> None:
    demo = DemoScenarioProvider(size=280, demo_champion="Pantheon")
    tracker = EnemyFlashTracker(soon_threshold_sec=30.0)

    # Initial tick at 3:00 (180s)
    gs0, _ = demo.build_at_time(180.0)
    timers0, alerts0 = tracker.update(gs0)
    assert len(timers0) == 5
    assert alerts0 == []
    mid0 = next(x for x in timers0 if x.role == "MIDDLE")
    assert mid0.status == "READY"
    assert mid0.hotkey == "Alt+3"

    # Mark Enemy Mid (Syndra) Flash used at 180s -> ready at 480s (08:00)
    marked = tracker.mark_used("MIDDLE", game_time=180.0, cooldown_sec=300.0)
    assert marked is not None
    assert marked.status == "ON_COOLDOWN"
    assert marked.ready_at == 480.0

    # At 300s (180s left): still ON_COOLDOWN, no alert yet
    gs1, _ = demo.build_at_time(300.0)
    timers1, alerts1 = tracker.update(gs1)
    mid1 = next(x for x in timers1 if x.role == "MIDDLE")
    assert mid1.status == "ON_COOLDOWN"
    assert mid1.remaining_sec == 180.0
    assert alerts1 == []

    # At 455s (25s left <= 30s): SOON_READY + triggers "还有25秒转好" voice alert ONCE!
    gs2, _ = demo.build_at_time(455.0)
    timers2, alerts2 = tracker.update(gs2)
    mid2 = next(x for x in timers2 if x.role == "MIDDLE")
    assert mid2.status == "SOON_READY"
    assert len(alerts2) == 1
    assert "辛德拉" in alerts2[0].text and "转好" in alerts2[0].text

    # Second tick at 460s must NOT spam duplicate soon-ready alert
    gs2b, _ = demo.build_at_time(460.0)
    _, alerts2b = tracker.update(gs2b)
    assert alerts2b == []

    # At 481s (0s left): triggers "已经转好" alert and returns to READY
    gs3, _ = demo.build_at_time(481.0)
    timers3, alerts3 = tracker.update(gs3)
    mid3 = next(x for x in timers3 if x.role == "MIDDLE")
    assert mid3.status == "READY"
    assert len(alerts3) == 1
    assert "已经转好" in alerts3[0].text


def test_flash_adjust_clear_and_roam_score_bonus() -> None:
    demo = DemoScenarioProvider(size=280, demo_champion="Kled")
    tracker = EnemyFlashTracker()
    t = DemoScenarioProvider.START_TIME + 120.0
    gs, _ = demo.build_at_time(t)
    timers_ready, _ = tracker.update(gs)

    mm = MinimapSnapshot(
        game_time=t,
        champions={
            "Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.55, y=0.45),
            "Kaisa": TrackedChampion("Kaisa", "卡莎", "CHAOS", "BOTTOM", visible=True, x=0.60, y=0.91),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.62, y=0.89),
        },
        waves=LaneWavePositions(top=0.5, mid=0.65, bot=0.35),
    )
    wc = compute_wave_clock(gs)
    _, bot_before = evaluate_roam_opportunities(gs, mm, wc, enemy_flashes=timers_ready)

    # Mark Enemy Bot (Kaisa) Flash down -> roam score must jump by +12!
    tracker.mark_used("BOTTOM", game_time=t, cooldown_sec=300.0)
    assert tracker.adjust_cooldown("BOTTOM", -40.0) is True
    timers_down, _ = tracker.update(gs)
    bot_f = next(x for x in timers_down if x.role == "BOTTOM")
    assert bot_f.remaining_sec == 260.0

    _, bot_after = evaluate_roam_opportunities(gs, mm, wc, enemy_flashes=timers_down)
    assert bot_after.score >= bot_before.score + 10.0

    assert tracker.clear_timer("BOTTOM") is True
    timers_cleared, _ = tracker.update(gs)
    assert next(x for x in timers_cleared if x.role == "BOTTOM").status == "READY"
