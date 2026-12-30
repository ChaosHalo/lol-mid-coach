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
