from __future__ import annotations

from lol_coach.engine.wave_clock import compute_wave_clock
from lol_coach.models import GameState


def test_pre_minions_clock() -> None:
    gs = GameState(game_time=45.0)
    wc = compute_wave_clock(gs)
    assert wc.phase == "PRE_MINIONS"
    assert wc.wave_number == 0
    assert wc.seconds_to_mid_clash == 45.0


def test_first_and_cannon_waves() -> None:
    # Wave 1 clashes at 90s
    wc1 = compute_wave_clock(GameState(game_time=92.0))
    assert wc1.wave_number == 1
    assert wc1.is_cannon_wave is False

    # Wave 3 (cannon) clashes at 150s
    wc3 = compute_wave_clock(GameState(game_time=152.0))
    assert wc3.wave_number == 3
    assert wc3.is_cannon_wave is True

    # Wave 6 (cannon) clashes at 240s
    wc6 = compute_wave_clock(GameState(game_time=242.0))
    assert wc6.wave_number == 6
    assert wc6.is_cannon_wave is True


def test_mid_game_two_wave_cannon_cadence() -> None:
    # After 15:00 (900s), every 2nd wave is cannon
    # Wave 30 spawns at 65 + 29*30 = 935s, clashes at 960s
    wc30 = compute_wave_clock(GameState(game_time=962.0))
    assert wc30.wave_number == 30
    assert wc30.is_cannon_wave is True

    wc31 = compute_wave_clock(GameState(game_time=992.0))
    assert wc31.wave_number == 31
    assert wc31.is_cannon_wave is False


def test_objective_countdown_detection() -> None:
    # 3:05 -> Scuttle at 3:30 (25s away)
    wc_crab = compute_wave_clock(GameState(game_time=185.0))
    assert wc_crab.upcoming_objective == "河蟹"
    assert wc_crab.seconds_to_objective == 25.0

    # 4:30 -> Drake at 5:00 (30s away)
    wc_drake = compute_wave_clock(GameState(game_time=270.0, next_drake_time=300.0))
    assert wc_drake.upcoming_objective == "小龙"
    assert wc_drake.seconds_to_objective == 30.0
