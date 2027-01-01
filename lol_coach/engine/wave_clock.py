from __future__ import annotations

import math
from typing import Optional, Tuple

from lol_coach.models import GameState, WaveClockState

FIRST_WAVE_SPAWN = 65.0   # 1:05
WAVE_INTERVAL = 30.0      # Every 30s
MID_TRAVEL_TIME = 25.0    # ~25s from Nexus to Mid center clash (1:30 first clash)


def _is_cannon_wave(wave_number: int, spawn_time: float) -> bool:
    if wave_number <= 0:
        return False
    if spawn_time < 900.0:      # Before 15:00: every 3rd wave
        return wave_number % 3 == 0
    if spawn_time < 1500.0:     # 15:00 - 25:00: every 2nd wave
        return wave_number % 2 == 0
    return True                 # After 25:00: every wave


def _game_phase(game_time: float) -> str:
    if game_time < 85.0:
        return "PRE_MINIONS"
    if game_time < 420.0:
        return "EARLY_LANING"
    if game_time < 840.0:
        return "MID_LANING"
    if game_time < 1500.0:
        return "MID_GAME"
    return "LATE_GAME"


def _nearest_objective(game_state: GameState) -> Tuple[Optional[str], Optional[float]]:
    t = game_state.game_time
    candidates = []

    # First Scuttle Crab spawns at 3:30 (210s)
    if 165.0 <= t <= 220.0:
        candidates.append(("河蟹", 210.0 - t))

    if game_state.next_drake_time is not None:
        dt = game_state.next_drake_time - t
        if -12.0 <= dt <= 65.0:
            max_drakes = max(int(game_state.ally_dragons), int(game_state.enemy_dragons))
            drake_label = "远古龙" if max_drakes >= 4 else ("龙魂团" if max_drakes == 3 else "小龙")
            candidates.append((drake_label, dt))

    # Grubs (6:00-14:00) & Rift Herald (14:00-19:45); replaced by Baron Nashor from 20:00 onward
    if game_state.next_grubs_time is not None and t < 1185.0:
        dt = game_state.next_grubs_time - t
        if -12.0 <= dt <= 55.0:
            label = "巢虫" if game_state.next_grubs_time < 840.0 else "峡谷先锋"
            candidates.append((label, dt))

    # Baron Nashor (20:00+ / 1200s onward, +6 min respawn)
    if game_state.next_baron_time is not None and t >= 1125.0:
        dt = game_state.next_baron_time - t
        if -15.0 <= dt <= 65.0:
            candidates.append(("大龙", dt))

    if not candidates:
        return None, None
    candidates.sort(key=lambda item: abs(item[1]))
    name, delta = candidates[0]
    return name, round(delta, 1)


def compute_wave_clock(game_state: GameState) -> WaveClockState:
    """Compute exact Mid-lane minion wave timing, cannon schedule, and objective prep window."""
    t = max(0.0, game_state.game_time)
    phase = _game_phase(t)
    obj_name, obj_sec = _nearest_objective(game_state)

    if t < FIRST_WAVE_SPAWN:
        return WaveClockState(
            game_time=t,
            wave_number=0,
            is_cannon_wave=False,
            next_wave_is_cannon=False,
            seconds_to_mid_clash=round((FIRST_WAVE_SPAWN + MID_TRAVEL_TIME) - t, 1),
            seconds_to_next_spawn=round(FIRST_WAVE_SPAWN - t, 1),
            phase=phase,
            upcoming_objective=obj_name,
            seconds_to_objective=obj_sec,
        )

    # Active/incoming wave reaching Mid lane
    # Wave k spawns at 65 + (k-1)*30 and clashes in Mid at 90 + (k-1)*30.
    first_clash = FIRST_WAVE_SPAWN + MID_TRAVEL_TIME
    if t <= first_clash:
        active_wave = 1
        sec_to_clash = first_clash - t
    else:
        # Next wave arriving at Mid
        waves_clashed = int(math.floor((t - first_clash) / WAVE_INTERVAL)) + 1
        time_since_last_clash = (t - first_clash) % WAVE_INTERVAL
        # Within 12s after clash we still treat the freshly clashing wave as the active wave;
        # afterwards we preview the upcoming wave so the player has time to plan!
        if time_since_last_clash <= 12.0:
            active_wave = waves_clashed
            sec_to_clash = 0.0
        else:
            active_wave = waves_clashed + 1
            sec_to_clash = WAVE_INTERVAL - time_since_last_clash

    active_spawn = FIRST_WAVE_SPAWN + (active_wave - 1) * WAVE_INTERVAL
    next_spawn_wave = int(math.floor((t - FIRST_WAVE_SPAWN) / WAVE_INTERVAL)) + 2
    sec_to_next_spawn = (FIRST_WAVE_SPAWN + (next_spawn_wave - 1) * WAVE_INTERVAL) - t

    is_cannon = _is_cannon_wave(active_wave, active_spawn)
    next_cannon = _is_cannon_wave(active_wave + 1, active_spawn + WAVE_INTERVAL)

    return WaveClockState(
        game_time=round(t, 1),
        wave_number=active_wave,
        is_cannon_wave=is_cannon,
        next_wave_is_cannon=next_cannon,
        seconds_to_mid_clash=round(max(0.0, sec_to_clash), 1),
        seconds_to_next_spawn=round(max(0.0, sec_to_next_spawn), 1),
        phase=phase,
        upcoming_objective=obj_name,
        seconds_to_objective=obj_sec,
    )
