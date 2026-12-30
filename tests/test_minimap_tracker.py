from __future__ import annotations

from lol_coach.capture.live_api import LiveClientAPIClient
from lol_coach.capture.screen import DemoScenarioProvider
from lol_coach.config import VisionConfig
from lol_coach.vision.minimap_tracker import MinimapTracker


def test_minimap_tracker_detects_champions_and_fog_memory() -> None:
    demo = DemoScenarioProvider(size=280)
    tracker = MinimapTracker(VisionConfig(use_ddragon_icons=False))
    tracker.register_custom_templates(demo.get_synthetic_templates())

    # Frame 1 (elapsed=5s): LeeSin visible in top jungle
    gs1, frame1 = demo.build_at_time(DemoScenarioProvider.START_TIME + 5.0)
    snap1 = tracker.update(frame1, gs1)
    assert snap1.detected_enemies >= 3
    assert snap1.detected_allies >= 3
    assert snap1.frame_ms < 120.0
    lee1 = snap1.champions["LeeSin"]
    assert lee1.visible is True
    assert lee1.last_seen_x is not None

    # Frame 2 (elapsed=25s): LeeSin vanished into fog, tracker retains last_seen memory!
    gs2, frame2 = demo.build_at_time(DemoScenarioProvider.START_TIME + 25.0)
    snap2 = tracker.update(frame2, gs2)
    lee2 = snap2.champions["LeeSin"]
    assert lee2.visible is False
    assert lee2.last_seen_time == gs1.game_time
    assert lee2.missing_seconds(gs2.game_time) == 20.0

    # Wave front estimation check (bot wave is pushed into ally half during elapsed=205s roam window)
    gs3, frame3 = demo.build_at_time(DemoScenarioProvider.START_TIME + 205.0)
    snap3 = tracker.update(frame3, gs3)
    assert snap3.champions["Syndra"].is_dead is True
    assert snap3.champions["Syndra"].visible is False
    assert snap3.waves.bot < 0.45
    assert snap3.waves.mid > 0.55


def test_live_api_parser_infers_roles_and_dragon_timer() -> None:
    sample_payload = {
        "gameData": {"gameTime": 330.0},
        "activePlayer": {
            "riotId": "MidMain#CN1",
            "level": 6,
            "currentGold": 1150.0,
            "championStats": {
                "currentHealth": 780.0,
                "maxHealth": 920.0,
                "resourceValue": 300.0,
                "resourceMax": 520.0,
                "resourceType": "MANA",
            },
        },
        "allPlayers": [
            {
                "riotId": "MidMain#CN1",
                "championName": "Ahri",
                "team": "ORDER",
                "position": "MIDDLE",
                "level": 6,
                "isDead": False,
                "scores": {"creepScore": 45, "kills": 1, "deaths": 0, "assists": 0},
                "summonerSpells": {
                    "summonerSpellOne": {"displayName": "Flash"},
                    "summonerSpellTwo": {"displayName": "Ignite"},
                },
            },
            {
                "riotId": "Jungler#CN1",
                "championName": "Lee Sin",
                "team": "CHAOS",
                "position": "",  # Missing position -> must infer JUNGLE via Smite!
                "level": 5,
                "isDead": False,
                "scores": {"creepScore": 36, "kills": 0, "deaths": 0, "assists": 1},
                "summonerSpells": {
                    "summonerSpellOne": {"displayName": "Flash"},
                    "summonerSpellTwo": {"displayName": "Smite"},
                },
            },
        ],
        "events": {
            "Events": [
                {"EventName": "DragonKill", "EventTime": 315.0},
            ]
        },
    }
    gs = LiveClientAPIClient.parse_allgamedata(sample_payload)
    assert gs.ally_team == "ORDER"
    assert gs.active_player() is not None
    assert gs.active_player().champ_id == "Ahri"
    enemy_jg = gs.get_by_role("CHAOS", "JUNGLE")
    assert enemy_jg is not None
    assert enemy_jg.champ_id == "LeeSin"
    assert gs.next_drake_time == 615.0


def test_cn_client_raw_champion_name_and_ghost_pruning() -> None:
    import cv2
    import numpy as np

    cn_payload = {
        "gameData": {"gameTime": 170.0},
        "activePlayer": {"riotId": "ChaosHalo#38341", "level": 2, "currentGold": 500.0},
        "allPlayers": [
            {
                "riotId": "ChaosHalo#38341",
                "championName": "暮光星灵",
                "rawChampionName": "game_character_displayname_Zoe",
                "team": "ORDER",
                "position": "MIDDLE",
                "level": 2,
                "isDead": False,
                "scores": {"creepScore": 10},
                "summonerSpells": {},
            },
            {
                "riotId": "EnemyJG#1",
                "championName": "虚空掠夺者",
                "rawChampionName": "game_character_displayname_Khazix",
                "team": "CHAOS",
                "position": "JUNGLE",
                "level": 2,
                "isDead": False,
                "scores": {"creepScore": 12},
                "summonerSpells": {},
            },
        ],
        "events": {"Events": []},
    }
    gs_live = LiveClientAPIClient.parse_allgamedata(cn_payload)
    assert gs_live.active_player().champ_id == "Zoe"
    assert gs_live.active_player().zh_name == "佐伊"
    assert gs_live.get_by_role("CHAOS", "JUNGLE").champ_id == "Khazix"

    # Verify switching from Demo -> Live prunes ALL phantom Demo tracks and rejects solid turret blobs!
    demo = DemoScenarioProvider(size=280)
    tracker = MinimapTracker(VisionConfig(use_ddragon_icons=False))
    tracker.register_custom_templates(demo.get_synthetic_templates())
    gs_demo, frame_demo = demo.build_at_time(DemoScenarioProvider.START_TIME + 5.0)
    tracker.update(frame_demo, gs_demo)
    assert "LeeSin" in tracker._tracks

    # Frame containing ONLY solid red & blue turret blobs (should be rejected by hollow-ring check!)
    turret_frame = np.full((280, 280, 3), (25, 35, 25), dtype=np.uint8)
    cv2.circle(turret_frame, (100, 100), 10, (30, 30, 245), -1)  # Solid red turret
    cv2.circle(turret_frame, (160, 180), 10, (245, 190, 40), -1)  # Solid blue turret
    snap_live = tracker.update(turret_frame, gs_live)

    assert set(snap_live.champions.keys()) == {"Zoe", "Khazix"}  # Zero ghost Demo champions!
    assert snap_live.detected_enemies == 0  # Solid red turret rejected!
    assert snap_live.detected_allies == 0   # Solid blue turret rejected!

