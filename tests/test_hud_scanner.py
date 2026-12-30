from __future__ import annotations

from lol_coach.capture.live_api import LiveClientAPIClient
from lol_coach.capture.screen import DemoScenarioProvider
from lol_coach.config import AppConfig
from lol_coach.engine.coordinator import CoachCoordinator
from lol_coach.engine.gank_model import evaluate_gank_risk
from lol_coach.engine.roam_advisor import evaluate_roam_opportunities
from lol_coach.engine.wave_clock import compute_wave_clock
from lol_coach.models import (
    AbilityCDState,
    GameState,
    HUDSnapshot,
    LaneWavePositions,
    MinimapSnapshot,
    TeammateHUDState,
    TrackedChampion,
)
from lol_coach.vision.hud_scanner import HUDScanner
from lol_coach.vision.minimap_tracker import MinimapTracker


def test_live_api_parses_abilities_and_summoner_spells() -> None:
    payload = {
        "gameData": {"gameTime": 380.0},
        "activePlayer": {
            "riotId": "ChaosHalo#38341",
            "level": 6,
            "currentGold": 900.0,
            "championStats": {"currentHealth": 800.0, "maxHealth": 1000.0, "resourceValue": 300.0, "resourceMax": 500.0, "resourceType": "MANA"},
            "abilities": {
                "Q": {"abilityLevel": 3, "displayName": "贯星长枪"},
                "W": {"abilityLevel": 1, "displayName": "斗盾跃击"},
                "E": {"abilityLevel": 1, "displayName": "神佑冲锋"},
                "R": {"abilityLevel": 1, "displayName": "大荒星陨"},
            },
            "summonerSpells": {
                "summonerSpellOne": {"displayName": "闪现"},
                "summonerSpellTwo": {"displayName": "引燃"},
            },
        },
        "allPlayers": [],
        "events": {"Events": []},
    }
    gs = LiveClientAPIClient.parse_allgamedata(payload)
    assert gs.active_vitals.ability_levels == {"Q": 3, "W": 1, "E": 1, "R": 1}
    assert gs.active_vitals.summoner_d == "闪现"
    assert gs.active_vitals.summoner_f == "引燃"


def test_hud_scanner_reads_skill_cds_and_teammate_hp_ult() -> None:
    demo = DemoScenarioProvider(size=280, demo_champion="Pantheon")
    scanner = HUDScanner()
    tracker = MinimapTracker(AppConfig().vision)
    tracker.register_custom_templates(demo.get_synthetic_templates())

    # 1) Prime bot roam window (elapsed=205s -> Lv6+, R READY, Flash READY, Ally Vi ~88% HP + R ready)
    t1 = DemoScenarioProvider.START_TIME + 205.0
    gs1, mm_frame1 = demo.build_at_time(t1)
    ab1, tm1 = demo.build_hud_frames(t1, gs1)
    mm1 = tracker.update(mm_frame1, gs1)
    hud1 = scanner.update(ab1, tm1, gs1, mm1, include_preview=True)

    assert hud1.own_ult_ready is True
    assert hud1.own_flash_ready is True
    assert hud1.abilities["R"].status == "READY"
    assert hud1.abilities["D"].status == "READY"
    assert len(hud1.teammates) == 4
    vi_hud = hud1.get_teammate_by_role("JUNGLE")
    assert vi_hud is not None
    assert 0.72 <= vi_hud.hp_ratio <= 0.98
    assert hud1.ability_preview_b64 is not None
    assert hud1.teammates_preview_b64 is not None

    # 2) Post-roam window (elapsed=245s -> R ON_COOLDOWN, Flash ON_COOLDOWN, Top Renekton ~24% LOW_HP)
    t2 = DemoScenarioProvider.START_TIME + 245.0
    gs2, mm_frame2 = demo.build_at_time(t2)
    ab2, tm2 = demo.build_hud_frames(t2, gs2)
    mm2 = tracker.update(mm_frame2, gs2)
    hud2 = scanner.update(ab2, tm2, gs2, mm2, include_preview=False)

    assert hud2.own_ult_ready is False
    assert hud2.abilities["R"].status == "ON_COOLDOWN"
    assert hud2.own_flash_ready is False
    assert hud2.abilities["D"].status == "ON_COOLDOWN"

    # Run a second tick so EMA settles on Renekton low HP
    hud2b = scanner.update(ab2, tm2, gs2, mm2, include_preview=False)
    top_hud = hud2b.get_teammate_by_role("TOP")
    assert top_hud is not None
    assert top_hud.hp_ratio < 0.35
    assert top_hud.status == "LOW_HP"


def test_flash_cd_raises_gank_risk_and_ult_cd_blocks_pantheon_ult_roam() -> None:
    demo = DemoScenarioProvider(size=280, demo_champion="Pantheon")
    t = DemoScenarioProvider.START_TIME + 205.0  # Lv6+ Pantheon, Bot overextended
    gs, _ = demo.build_at_time(t)
    mm = MinimapSnapshot(
        game_time=t,
        champions={
            "Pantheon": TrackedChampion("Pantheon", "潘森", "ORDER", "MIDDLE", visible=True, x=0.58, y=0.42),
            "Vi": TrackedChampion("Vi", "蔚", "ORDER", "JUNGLE", visible=True, x=0.64, y=0.72),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=False, last_seen_x=0.42, last_seen_y=0.30, last_seen_time=t - 15.0),
            "Kaisa": TrackedChampion("Kaisa", "卡莎", "CHAOS", "BOTTOM", visible=True, x=0.58, y=0.91),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.60, y=0.89),
        },
        waves=LaneWavePositions(top=0.5, mid=0.70, bot=0.28),
    )
    wc = compute_wave_clock(gs)

    hud_ready = HUDSnapshot(
        game_time=t,
        abilities={
            "R": AbilityCDState("R", "R 大招", level=1, ready=True, status="READY"),
            "D": AbilityCDState("D", "D 闪现", level=1, ready=True, status="READY"),
        },
        teammates=[
            TeammateHUDState("Jinx", "金克丝", "BOTTOM", level=6, hp_ratio=0.85, ult_ready=True, status="HEALTHY", confidence=0.9),
            TeammateHUDState("Thresh", "锤石", "UTILITY", level=6, hp_ratio=0.82, ult_ready=True, status="HEALTHY", confidence=0.9),
            TeammateHUDState("Vi", "蔚", "JUNGLE", level=6, hp_ratio=0.88, ult_ready=True, status="HEALTHY", confidence=0.9),
        ],
        own_ult_ready=True,
        own_flash_ready=True,
    )
    hud_cd_low_allies = HUDSnapshot(
        game_time=t,
        abilities={
            "R": AbilityCDState("R", "R 大招", level=1, ready=False, status="ON_COOLDOWN", estimated_remaining=140.0),
            "D": AbilityCDState("D", "D 闪现", level=1, ready=False, status="ON_COOLDOWN", estimated_remaining=250.0),
        },
        teammates=[
            TeammateHUDState("Jinx", "金克丝", "BOTTOM", level=6, hp_ratio=0.20, ult_ready=False, status="LOW_HP", confidence=0.9),
            TeammateHUDState("Thresh", "锤石", "UTILITY", level=6, hp_ratio=0.22, ult_ready=False, status="LOW_HP", confidence=0.9),
            TeammateHUDState("Vi", "蔚", "JUNGLE", level=6, hp_ratio=0.25, ult_ready=False, status="LOW_HP", confidence=0.9),
        ],
        own_ult_ready=False,
        own_flash_ready=False,
    )

    gank_flash_up = evaluate_gank_risk(gs, mm, hud=hud_ready)
    gank_flash_down = evaluate_gank_risk(gs, mm, hud=hud_cd_low_allies)
    assert gank_flash_down.probability > gank_flash_up.probability

    _, bot_ready = evaluate_roam_opportunities(gs, mm, wc, hud=hud_ready)
    _, bot_cd_low = evaluate_roam_opportunities(gs, mm, wc, hud=hud_cd_low_allies)
    assert bot_ready.score > bot_cd_low.score + 20.0
    assert "潘森6级有大" in bot_ready.callout
    assert "潘森6级有大" not in bot_cd_low.callout


def test_unlearned_ult_lv5_and_lv6_never_recommends_casting_ult() -> None:
    from lol_coach.engine.tactical_guide import evaluate_tactical_guide
    from lol_coach.engine.wave_advisor import evaluate_wave_decision

    # Real Riot live API shape: Kled Lv5 (or Lv6 before skilling R), summonerSpells only in allPlayers, GNARFURY=350/100
    payload = {
        "gameData": {"gameTime": 285.0},
        "activePlayer": {
            "riotId": "Pig小总#79733",
            "level": 5,
            "currentGold": 800.0,
            "championStats": {
                "currentHealth": 1000.0,
                "maxHealth": 1100.0,
                "resourceValue": 350.0,
                "resourceMax": 100.0,
                "resourceType": "GNARFURY",
            },
            "abilities": {
                "Q": {"abilityLevel": 3, "displayName": "飞索捕熊器"},
                "W": {"abilityLevel": 1, "displayName": "暴烈秉性"},
                "E": {"abilityLevel": 1, "displayName": "比武"},
                "R": {"abilityLevel": 0, "displayName": "冲啊——！！"},
            },
        },
        "allPlayers": [
            {
                "riotId": "Pig小总#79733",
                "rawChampionName": "game_character_displayname_Kled",
                "championName": "暴怒骑士",
                "team": "ORDER",
                "position": "MIDDLE",
                "level": 5,
                "summonerSpells": {
                    "summonerSpellOne": {"displayName": "引燃"},
                    "summonerSpellTwo": {"displayName": "闪现"},
                },
            },
            {"riotId": "Vi#BOT", "rawChampionName": "game_character_displayname_Vi", "team": "ORDER", "position": "JUNGLE", "level": 5},
            {"riotId": "Caitlyn#BOT", "rawChampionName": "game_character_displayname_Caitlyn", "team": "ORDER", "position": "BOTTOM", "level": 5},
            {"riotId": "Lucian#BOT", "rawChampionName": "game_character_displayname_Lucian", "team": "CHAOS", "position": "BOTTOM", "level": 5},
        ],
        "events": {"Events": []},
    }
    gs5 = LiveClientAPIClient.parse_allgamedata(payload)
    assert gs5.active_vitals.resource_ratio == 1.0
    assert gs5.active_vitals.summoner_d == "引燃"
    assert gs5.active_vitals.summoner_f == "闪现"
    assert gs5.is_ult_learned() is False

    # Even if player hits Lv6 BEFORE putting a point in R (R abilityLevel == 0), still must NOT recommend casting R!
    payload["activePlayer"]["level"] = 6
    payload["allPlayers"][0]["level"] = 6
    gs6_no_r = LiveClientAPIClient.parse_allgamedata(payload)
    assert gs6_no_r.is_ult_learned() is False

    mm = MinimapSnapshot(
        game_time=285.0,
        champions={
            "Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.55, y=0.45),
            "Vi": TrackedChampion("Vi", "蔚", "ORDER", "JUNGLE", visible=True, x=0.64, y=0.72),
            "Lucian": TrackedChampion("Lucian", "卢锡安", "CHAOS", "BOTTOM", visible=True, x=0.58, y=0.91),
        },
        waves=LaneWavePositions(top=0.5, mid=0.70, bot=0.28),
    )
    wc = compute_wave_clock(gs6_no_r)
    gank = evaluate_gank_risk(gs6_no_r, mm)
    _, bot_r = evaluate_roam_opportunities(gs6_no_r, mm, wc)
    assert "6级有大" not in bot_r.callout
    assert "开大" not in bot_r.callout
    wave = evaluate_wave_decision(gs6_no_r, mm, wc, gank, bot_r if bot_r.recommended else None)
    guide = evaluate_tactical_guide(gs6_no_r, mm, wc, gank, wave, bot_r if bot_r.recommended else None)
    assert guide.move.ult_launch_point is None
    assert "开大" not in guide.move.label
    assert "[实时 04:45 克烈Lv.6]" in guide.banner_line1
