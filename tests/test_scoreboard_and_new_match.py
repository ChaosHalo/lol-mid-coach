from __future__ import annotations

import time
from pathlib import Path

from lol_coach.capture.live_api import LiveClientAPIClient
from lol_coach.config import AppConfig
from lol_coach.engine.coordinator import CoachCoordinator
from lol_coach.engine.flash_tracker import EnemyFlashTracker
from lol_coach.engine.gank_model import evaluate_gank_risk
from lol_coach.engine.roam_advisor import evaluate_roam_opportunities
from lol_coach.engine.wave_clock import compute_wave_clock
from lol_coach.models import LaneWavePositions, MinimapSnapshot, TrackedChampion
from lol_coach.output.server import CoachRuntime
from lol_coach.vision.minimap_tracker import MinimapTracker


def _sample_live_payload(game_time: float = 540.0, active_riot_id: str = "Pig小总#79733") -> dict:
    return {
        "gameData": {"gameTime": game_time},
        "activePlayer": {
            "riotId": active_riot_id,
            "level": 8,
            "currentGold": 900.0,
            "championStats": {
                "currentHealth": 1400.0,
                "maxHealth": 1600.0,
                "resourceValue": 350.0,
                "resourceMax": 100.0,
                "resourceType": "GNARFURY",
            },
            "abilities": {
                "Q": {"abilityLevel": 4},
                "W": {"abilityLevel": 2},
                "E": {"abilityLevel": 1},
                "R": {"abilityLevel": 1},
            },
        },
        "allPlayers": [
            {
                "riotId": "Chogath#BOT",
                "isBot": True,
                "rawChampionName": "game_character_displayname_Chogath",
                "championName": "虚空恐惧",
                "team": "ORDER",
                "position": "TOP",
                "level": 6,
                "scores": {"kills": 0, "deaths": 3, "assists": 0, "creepScore": 35},
                "items": [],
            },
            {
                "riotId": "Sejuani#BOT",
                "isBot": True,
                "rawChampionName": "game_character_displayname_Sejuani",
                "championName": "北地之怒",
                "team": "ORDER",
                "position": "JUNGLE",
                "level": 7,
                "scores": {"kills": 1, "deaths": 1, "assists": 2, "creepScore": 50},
                "items": [],
            },
            {
                "riotId": "Pig小总#79733",
                "isBot": False,
                "rawChampionName": "game_character_displayname_Kled",
                "championName": "暴怒骑士",
                "team": "ORDER",
                "position": "MIDDLE",
                "level": 8,
                "scores": {"kills": 4, "deaths": 1, "assists": 2, "creepScore": 62},
                "summonerSpells": {
                    "summonerSpellOne": {"displayName": "引燃"},
                    "summonerSpellTwo": {"displayName": "闪现"},
                },
                "items": [
                    {"itemID": 1055, "displayName": "多兰之刃", "consumable": False, "slot": 0},
                    {"itemID": 6697, "displayName": "狂妄", "consumable": False, "slot": 1},
                    {"itemID": 2055, "displayName": "控制守卫", "consumable": True, "slot": 2},
                ],
                "runes": {
                    "keystone": {"displayName": "征服者", "id": 8010},
                    "primaryRuneTree": {"id": 8000},
                    "secondaryRuneTree": {"id": 8400},
                },
            },
            {
                "riotId": "Caitlyn#BOT",
                "isBot": True,
                "rawChampionName": "game_character_displayname_Caitlyn",
                "team": "ORDER",
                "position": "BOTTOM",
                "level": 6,
                "scores": {"kills": 1, "deaths": 1, "assists": 1, "creepScore": 45},
                "items": [],
            },
            {
                "riotId": "Blitz#BOT",
                "isBot": True,
                "rawChampionName": "game_character_displayname_Blitzcrank",
                "team": "ORDER",
                "position": "UTILITY",
                "level": 5,
                "scores": {"kills": 0, "deaths": 1, "assists": 2, "creepScore": 10},
                "items": [],
            },
            {
                "riotId": "Darius#BOT",
                "isBot": True,
                "rawChampionName": "game_character_displayname_Darius",
                "championName": "诺克萨斯之手",
                "team": "CHAOS",
                "position": "TOP",
                "level": 10,
                "scores": {"kills": 6, "deaths": 0, "assists": 1, "creepScore": 85},
                "summonerSpells": {
                    "summonerSpellOne": {"displayName": "闪现"},
                    "summonerSpellTwo": {"displayName": "幽灵疾步"},
                },
                "items": [
                    {"itemID": 6631, "displayName": "挺进破坏者", "consumable": False, "slot": 0},
                    {"itemID": 3053, "displayName": "斯特拉克的挑战护手", "consumable": False, "slot": 1},
                    {"itemID": 3157, "displayName": "中娅沙漏", "consumable": False, "slot": 2},
                ],
                "runes": {
                    "keystone": {"displayName": "征服者", "id": 8010},
                    "primaryRuneTree": {"id": 8000},
                    "secondaryRuneTree": {"id": 8300},
                },
            },
            {
                "riotId": "LeeSin#BOT",
                "isBot": True,
                "rawChampionName": "game_character_displayname_LeeSin",
                "team": "CHAOS",
                "position": "JUNGLE",
                "level": 9,
                "scores": {"kills": 5, "deaths": 0, "assists": 3, "creepScore": 70},
                "summonerSpells": {
                    "summonerSpellOne": {"displayName": "闪现"},
                    "summonerSpellTwo": {"displayName": "惩戒"},
                },
                "items": [
                    {"itemID": 6692, "displayName": "星蚀", "consumable": False, "slot": 0},
                    {"itemID": 3158, "displayName": "明朗之靴", "consumable": False, "slot": 1},
                ],
            },
            {
                "riotId": "Kennen#BOT",
                "isBot": True,
                "rawChampionName": "game_character_displayname_Kennen",
                "team": "CHAOS",
                "position": "MIDDLE",
                "level": 7,
                "scores": {"kills": 1, "deaths": 3, "assists": 0, "creepScore": 40},
                "summonerSpells": {
                    "summonerSpellOne": {"displayName": "闪现"},
                    "summonerSpellTwo": {"displayName": "引燃"},
                },
                "items": [],
            },
            {
                "riotId": "Lucian#BOT",
                "isBot": True,
                "rawChampionName": "game_character_displayname_Lucian",
                "team": "CHAOS",
                "position": "BOTTOM",
                "level": 6,
                "scores": {"kills": 1, "deaths": 1, "assists": 0, "creepScore": 42},
                "items": [],
            },
            {
                "riotId": "Annie#BOT",
                "isBot": True,
                "rawChampionName": "game_character_displayname_Annie",
                "team": "CHAOS",
                "position": "UTILITY",
                "level": 5,
                "scores": {"kills": 0, "deaths": 2, "assists": 1, "creepScore": 12},
                "items": [],
            },
        ],
        "events": {"Events": []},
    }


def test_tab_scoreboard_parsing_auto_active_fallback_and_lucidity_flash_cd() -> None:
    # Even if Riot returns empty activePlayer riotId in a solo bot match, tier-4 sole human auto-detects Kled!
    gs = LiveClientAPIClient.parse_allgamedata(_sample_live_payload(active_riot_id=""))
    me = gs.active_player()
    assert me is not None
    assert me.champ_id == "Kled"
    assert me.completed_items == 1  # Hubris (6697)
    assert me.has_control_ward is True
    assert me.keystone == "征服者"

    enemy_jg = gs.get_by_role("CHAOS", "JUNGLE")
    assert enemy_jg is not None
    assert enemy_jg.has_lucidity_boots is True

    # Marking enemy JG flash with default cooldown_sec=None auto-applies Lucidity Boots haste (~272.7s)
    ft = EnemyFlashTracker()
    ft.update(gs)
    t_item = ft.mark_used("JUNGLE")
    assert t_item is not None
    assert 270.0 <= t_item.cooldown_total <= 275.0
    assert "明朗鞋" in t_item.cd_hint


def test_tab_items_affect_gank_roam_and_build_5v5_scoreboard() -> None:
    gs = LiveClientAPIClient.parse_allgamedata(_sample_live_payload())
    mm = MinimapSnapshot(
        game_time=gs.game_time,
        champions={
            "Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.55, y=0.45),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=False, last_seen_x=0.38, last_seen_y=0.35, last_seen_time=gs.game_time - 12.0),
            "Darius": TrackedChampion("Darius", "诺手", "CHAOS", "TOP", visible=True, x=0.14, y=0.35),
        },
        waves=LaneWavePositions(top=0.32, mid=0.65, bot=0.50),
    )
    gank = evaluate_gank_risk(gs, mm)
    assert any("Tab面板显示敌方打野" in f for f in gank.factors)

    wc = compute_wave_clock(gs)
    top_r, _ = evaluate_roam_opportunities(gs, mm, wc)
    assert any("过肥" in r for r in top_r.reasons)
    assert any("金身/保命装" in r for r in top_r.reasons)

    cfg = AppConfig()
    cfg.vision.use_ddragon_icons = False
    coord = CoachCoordinator(cfg, MinimapTracker(cfg.vision))
    snap, _ = coord.process_tick(gs, None, include_preview=False)
    assert snap.scoreboard is not None
    assert len(snap.scoreboard.allies) == 5
    assert len(snap.scoreboard.enemies) == 5
    assert "MIDDLE" in snap.scoreboard.lane_diffs
    assert snap.scoreboard.lane_diffs["MIDDLE"] > 0


def test_live_mode_detects_new_match_and_resets_timers(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.voice.enabled = False
    cfg.vision.use_ddragon_icons = False
    cfg.live_api.poll_interval_sec = 0.05

    state_holder = {"gs": LiveClientAPIClient.parse_allgamedata(_sample_live_payload(game_time=540.0))}
    runtime = CoachRuntime(cfg, tmp_path / "config.json", mode="live")
    runtime.live_api.poll = lambda: state_holder["gs"]  # type: ignore[method-assign]
    runtime.start()
    try:
        deadline = time.time() + 3.0
        while runtime.get_latest_payload()["snapshot"] is None and time.time() < deadline:
            time.sleep(0.05)

        # Mark enemy Mid Flash in Match 1 and verify ON_COOLDOWN
        res_mark = runtime.mark_enemy_flash("MIDDLE")
        assert res_mark["timer"] is not None
        assert res_mark["timer"]["status"] == "ON_COOLDOWN"

        # Simulate a brand-new rematch starting at 25.0s with identical roster -> must auto-reset!
        state_holder["gs"] = LiveClientAPIClient.parse_allgamedata(_sample_live_payload(game_time=25.0))
        deadline = time.time() + 3.0
        while time.time() < deadline:
            snap2 = runtime.get_latest_payload()["snapshot"]
            if snap2 and not snap2.get("waiting_for_game") and snap2["game_state"]["game_time"] < 50.0:
                mid_f = next(f for f in snap2["enemy_flashes"] if f["role"] == "MIDDLE")
                if mid_f["status"] == "READY":
                    break
            time.sleep(0.05)

        snap2 = runtime.get_latest_payload()["snapshot"]
        assert snap2 is not None
        assert snap2["game_state"]["game_time"] == 25.0
        mid_f = next(f for f in snap2["enemy_flashes"] if f["role"] == "MIDDLE")
        assert mid_f["status"] == "READY"
    finally:
        runtime.stop()
