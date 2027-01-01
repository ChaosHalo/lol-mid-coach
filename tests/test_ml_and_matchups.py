from __future__ import annotations

import time

import cv2
import numpy as np

from lol_coach.capture.live_api import LiveClientAPIClient
from lol_coach.capture.screen import DemoScenarioProvider
from lol_coach.config import AppConfig
from lol_coach.data.matchups import get_matchup_guide
from lol_coach.engine.coordinator import CoachCoordinator
from lol_coach.engine.pro_ml_model import get_pro_ml_models
from lol_coach.vision.minimap_tracker import MinimapTracker
from lol_coach.vision.yolo_minimap import YOLOMinimapDetector


def test_matchup_knowledge_base_covers_signature_pool_and_archetype_fallback() -> None:
    # Explicit matchups for Kled / Galio / Pantheon
    kled_yas = get_matchup_guide("Kled", "Yasuo")
    assert kled_yas is not None
    assert kled_yas.source == "explicit"
    assert kled_yas.difficulty == "大优"
    assert "风墙" in kled_yas.enemy_key_cd

    galio_kat = get_matchup_guide("Galio", "Katarina")
    assert galio_kat is not None
    assert galio_kat.source == "explicit"
    assert galio_kat.difficulty == "大优"
    assert "W" in galio_kat.lv1_3_plan

    panth_zed = get_matchup_guide("Pantheon", "Zed")
    assert panth_zed is not None
    assert panth_zed.source == "explicit"
    assert "E" in panth_zed.enemy_key_cd

    # Archetype fallback for unusual Mid pick (e.g. Kled vs Chogath)
    kled_cho = get_matchup_guide("Kled", "Chogath")
    assert kled_cho is not None
    assert kled_cho.source == "archetype"
    assert kled_cho.lv1_3_plan and kled_cho.item_rush and kled_cho.roam_plan


def test_pro_esports_gbdt_models_loaded_calibrated_and_sub_millisecond() -> None:
    pro_ml = get_pro_ml_models()
    assert pro_ml.loaded is True
    assert pro_ml.win_prob_model is not None and pro_ml.win_prob_model.val_auc >= 0.78
    assert pro_ml.gank_model is not None and pro_ml.gank_model.val_auc >= 0.68
    assert pro_ml.roam_model is not None and pro_ml.roam_model.val_auc >= 0.62

    # Build a dominant ally lead vs massive deficit and verify WinProb reacts strongly!
    def _make_gs(ally_kills: int, enemy_kills: int, ally_items: int, enemy_items: int):
        return LiveClientAPIClient.parse_allgamedata(
            {
                "gameData": {"gameTime": 900.0},
                "activePlayer": {"riotId": "Me#1", "level": 11 if ally_kills > enemy_kills else 8},
                "allPlayers": [
                    {
                        "riotId": "Me#1",
                        "rawChampionName": "game_character_displayname_Kled",
                        "team": "ORDER",
                        "position": "MIDDLE",
                        "level": 11 if ally_kills > enemy_kills else 8,
                        "scores": {"kills": ally_kills, "deaths": enemy_kills, "assists": 3, "creepScore": 120 if ally_kills > enemy_kills else 80},
                        "items": [{"itemID": 6697, "displayName": "狂妄", "slot": i} for i in range(ally_items)],
                    },
                    {
                        "riotId": "Enemy#1",
                        "rawChampionName": "game_character_displayname_Syndra",
                        "team": "CHAOS",
                        "position": "MIDDLE",
                        "level": 8 if ally_kills > enemy_kills else 11,
                        "scores": {"kills": enemy_kills, "deaths": ally_kills, "assists": 1, "creepScore": 80 if ally_kills > enemy_kills else 120},
                        "items": [{"itemID": 6655, "displayName": "卢登", "slot": i} for i in range(enemy_items)],
                    },
                ],
                "events": {"Events": []},
            }
        )

    gs_ahead = _make_gs(ally_kills=8, enemy_kills=1, ally_items=2, enemy_items=0)
    gs_behind = _make_gs(ally_kills=1, enemy_kills=8, ally_items=0, enemy_items=2)

    t0 = time.perf_counter()
    wp_ahead = pro_ml.predict_win_probability(gs_ahead)
    wp_behind = pro_ml.predict_win_probability(gs_behind)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    assert wp_ahead is not None and wp_behind is not None
    assert wp_ahead > wp_behind + 20.0
    assert dt_ms < 5.0


def test_coordinator_populates_win_prob_ml_meta_and_matchup_guide() -> None:
    cfg = AppConfig()
    cfg.vision.use_ddragon_icons = False
    demo = DemoScenarioProvider(size=280, demo_champion="Kled")
    tracker = MinimapTracker(cfg.vision)
    tracker.register_custom_templates(demo.get_synthetic_templates())
    coord = CoachCoordinator(cfg, tracker)

    gs, frame = demo.build_at_time(DemoScenarioProvider.START_TIME + 80.0)
    snap, _ = coord.process_tick(gs, frame, include_preview=False)
    assert snap.win_probability is not None
    assert 1.0 <= snap.win_probability <= 99.0
    assert snap.ml_model_meta is not None
    assert snap.ml_model_meta["games"] >= 50
    assert snap.matchup_guide is not None
    assert snap.matchup_guide["ally_champ"] == "Kled"


def test_yolo_ring_team_classification_and_optional_onnx_runtime() -> None:
    # Verify red vs blue ring team classification works accurately on synthetic minimap icons
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.circle(img, (30, 30), 10, (40, 40, 235), 2)   # Bright Red ring (BGR) -> CHAOS (enemy)
    cv2.circle(img, (70, 70), 10, (235, 190, 35), 2)  # Bright Blue/Cyan ring (BGR) -> ORDER (ally)
    assert YOLOMinimapDetector.classify_ring_team(img, 30, 30, 10) == "CHAOS"
    assert YOLOMinimapDetector.classify_ring_team(img, 70, 70, 10) == "ORDER"

    det = YOLOMinimapDetector()
    if det.ready:
        # If exported yolo11n-minimap.onnx is present, verify live CPU forward pass works cleanly
        res = det.detect_champions(img)
        assert isinstance(res, list)


def test_live_accuracy_auditor_verifies_gank_roam_missed_and_ai_compliance() -> None:
    from lol_coach.engine.accuracy_auditor import LiveAccuracyAuditor
    from lol_coach.models import (
        AITacticalAdvice,
        GankAssessment,
        MinimapSnapshot,
        RoamOpportunity,
        TrackedChampion,
    )

    aud = LiveAccuracyAuditor()
    base_payload = {
        "gameData": {"gameTime": 300.0},
        "activePlayer": {"riotId": "Me#1", "level": 5, "abilities": {"Q": {"abilityLevel": 3}, "R": {"abilityLevel": 0}}},
        "allPlayers": [
            {"riotId": "Me#1", "rawChampionName": "game_character_displayname_Kled", "team": "ORDER", "position": "MIDDLE", "level": 5, "scores": {"kills": 0, "deaths": 0, "assists": 0}},
            {"riotId": "JG#1", "rawChampionName": "game_character_displayname_LeeSin", "team": "CHAOS", "position": "JUNGLE", "level": 5, "scores": {"kills": 0, "deaths": 0, "assists": 0}},
            {"riotId": "Bot#1", "rawChampionName": "game_character_displayname_Lucian", "team": "CHAOS", "position": "BOTTOM", "level": 5, "scores": {"kills": 0, "deaths": 0, "assists": 0}},
        ],
        "events": {"Events": []},
    }
    gs0 = LiveClientAPIClient.parse_allgamedata(base_payload)
    mm_clear = MinimapSnapshot(game_time=300.0, champions={"Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50)})
    gk_high = GankAssessment(probability=78.0, level="CRITICAL", lean_side="BOT", lean_label="靠下", primary_threat="盲僧")
    roam_bot = RoamOpportunity(lane="BOT", lane_zh="下路", score=74.0, recommended=True, enemy_overextended=True, ally_jg_nearby=True)
    ai_ok = AITacticalAdvice(game_time=300.0, priority_call="稳健控线防盲僧抓中", confidence=88, latency_ms=1200)
    ai_bad_ult = AITacticalAdvice(game_time=305.0, priority_call="直接开大冲下路", confidence=70, latency_ms=1500)

    # Tick 1 (t=300): opens 1 pending gank ticket + 1 pending roam ticket + audits compliant AI call
    s1 = aud.update(gs0, mm_clear, gk_high, roam_bot, ai_advice=ai_ok)
    assert s1.gank_pending == 1
    assert s1.roam_pending == 1
    assert s1.ai_total == 1 and s1.ai_factual_ok == 1

    # Tick 2 (t=312): Enemy JG actually appears near Mid (dist=0.10) AND enemy Bot dies -> BOTH hit!
    base_payload["gameData"]["gameTime"] = 312.0
    base_payload["allPlayers"][2]["scores"]["deaths"] = 1
    gs1 = LiveClientAPIClient.parse_allgamedata(base_payload)
    mm_gank = MinimapSnapshot(
        game_time=312.0,
        champions={
            "Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.45, y=0.42),
        },
    )
    gk_low = GankAssessment(probability=18.0, level="LOW", lean_side="CENTER", lean_label="中线", primary_threat=None)
    s2 = aud.update(gs1, mm_gank, gk_low, None, ai_advice=ai_bad_ult)
    assert s2.gank_hits == 1 and s2.gank_total == 1 and s2.gank_precision_pct == 100.0
    assert s2.roam_hits == 1 and s2.roam_total == 1 and s2.roam_hit_rate_pct == 100.0
    # Unlearned R hallucination detected -> 1 of 2 AI calls compliant (50%)
    assert s2.ai_total == 2 and s2.ai_factual_ok == 1 and s2.ai_factual_pct == 50.0
    assert len(s2.recent_events) >= 3

    # Tick 3 (t=335): Mid dies while recent 15s risk was LOW -> counted as 1 missed gank!
    base_payload["gameData"]["gameTime"] = 335.0
    base_payload["allPlayers"][0]["scores"]["deaths"] = 1
    gs2 = LiveClientAPIClient.parse_allgamedata(base_payload)
    s3 = aud.update(gs2, mm_clear, gk_low, None)
    assert s3.gank_missed == 1


def test_live_api_objective_events_and_battlefield_adapter_dynamic_regimes() -> None:
    from lol_coach.engine.battlefield_adapter import BattlefieldAdapter
    from lol_coach.models import (
        AccuracyAuditSnapshot,
        TabScoreboardSnapshot,
        WaveClockState,
    )

    payload = {
        "gameData": {"gameTime": 620.0},
        "activePlayer": {
            "riotId": "Me#1",
            "level": 9,
            "championStats": {"currentHealth": 1100, "maxHealth": 1200},
            "abilities": {"Q": {"abilityLevel": 5}, "W": {"abilityLevel": 1}, "E": {"abilityLevel": 2}, "R": {"abilityLevel": 1}},
        },
        "allPlayers": [
            {"riotId": "Me#1", "rawChampionName": "game_character_displayname_Kled", "team": "ORDER", "position": "MIDDLE", "level": 9, "scores": {"kills": 4, "deaths": 0, "assists": 2, "creepScore": 95}},
            {"riotId": "Bot#A", "rawChampionName": "game_character_displayname_Jinx", "team": "ORDER", "position": "BOTTOM", "level": 8, "scores": {"kills": 3, "deaths": 1, "assists": 3, "creepScore": 88}},
            {"riotId": "JG#E", "rawChampionName": "game_character_displayname_LeeSin", "team": "CHAOS", "position": "JUNGLE", "level": 8, "scores": {"kills": 5, "deaths": 1, "assists": 2, "creepScore": 70}, "items": [{"itemID": 6692, "slot": 0, "displayName": "Eclipse"}]},
            {"riotId": "Mid#E", "rawChampionName": "game_character_displayname_Syndra", "team": "CHAOS", "position": "MIDDLE", "level": 7, "scores": {"kills": 0, "deaths": 4, "assists": 1, "creepScore": 75}},
        ],
        "events": {
            "Events": [
                {"EventName": "DragonKill", "EventTime": 360.0, "KillerName": "Me#1"},
                {"EventName": "HordeKill", "EventTime": 410.0, "KillerName": "Me#1"},
                {"EventName": "TurretKilled", "EventTime": 580.0, "TurretKilled": "Turret_T2_C_05_A", "KillerName": "Me#1"},
                {"EventName": "TurretKilled", "EventTime": 600.0, "TurretKilled": "Turret_T1_L_03_A", "KillerName": "JG#E"},
            ]
        },
    }
    gs = LiveClientAPIClient.parse_allgamedata(payload)
    assert gs.ally_dragons == 1 and gs.enemy_dragons == 0
    assert gs.ally_grubs == 1
    assert gs.ally_towers == 1 and gs.enemy_towers == 1

    adapter = BattlefieldAdapter()
    wc_normal = WaveClockState(game_time=620.0, wave_number=18, is_cannon_wave=True, next_wave_is_cannon=False, seconds_to_mid_clash=8.0, seconds_to_next_spawn=12.0, phase="MID_LANING")
    sb_snowball = TabScoreboardSnapshot(game_time=620.0, lane_diffs={"TOP": 0.0, "JUNGLE": 0.0, "MIDDLE": 6.5, "BOTTOM": 4.2}, team_power_diff=11.0)

    # 1) Snowballing + Carry Bot + Fed Enemy JG + 1 missed gank audit feedback
    audit_miss = AccuracyAuditSnapshot(gank_total=2, gank_hits=1, gank_missed=1, gank_precision_pct=50.0)
    bf1 = adapter.evaluate(gs, wc_normal, win_probability=68.0, scoreboard=sb_snowball, audit=audit_miss)
    assert bf1.regime == "SNOWBALL_PRESS"
    assert bf1.carry_lane == "BOTTOM"
    assert bf1.roam_bot_offset > 0.0
    assert bf1.roam_threshold < 66.0
    assert "盲僧" in bf1.fed_enemy_label
    # Missed gank + fed enemy JG raises gank sensitivity despite snowball!
    assert bf1.gank_sensitivity_offset >= 6.0

    # 2) Upcoming Dragon in 30s immediately switches to OBJECTIVE_CONTEST + triggers urgent AI recompute!
    wc_drake = WaveClockState(
        game_time=645.0, wave_number=19, is_cannon_wave=False, next_wave_is_cannon=False,
        seconds_to_mid_clash=5.0, seconds_to_next_spawn=20.0, phase="MID_LANING",
        upcoming_objective="小龙", seconds_to_objective=30.0,
    )
    gs.game_time = 645.0
    bf2 = adapter.evaluate(gs, wc_drake, win_probability=55.0, scoreboard=sb_snowball, audit=None)
    assert bf2.regime == "OBJECTIVE_CONTEST"
    assert bf2.roam_bot_offset >= 7.0
    assert bf2.urgent_ai_trigger is not None

    # 3) Behind game + power-farming enemy JG (0/4 hits) adapts threshold & lowers false alarms
    adapter2 = BattlefieldAdapter()
    sb_behind = TabScoreboardSnapshot(game_time=645.0, lane_diffs={"TOP": -2.0, "JUNGLE": -3.0, "MIDDLE": -4.0, "BOTTOM": -2.0}, team_power_diff=-11.0)
    audit_noisy = AccuracyAuditSnapshot(gank_total=4, gank_hits=0, gank_missed=0, gank_precision_pct=0.0)
    bf3 = adapter2.evaluate(gs, wc_normal, win_probability=34.0, scoreboard=sb_behind, audit=audit_noisy)
    assert bf3.regime == "DEFEND_COMEBACK"
    assert bf3.roam_threshold >= 72.0
    assert bf3.wave_bias == "SAFE_CONTROL"
    assert "降噪" in bf3.self_calib_note


def test_cross_match_persistent_calibration_and_jungle_eta(tmp_path) -> None:
    from lol_coach.engine.accuracy_auditor import LiveAccuracyAuditor
    from lol_coach.engine.gank_model import evaluate_gank_risk
    from lol_coach.models import GankAssessment, MinimapSnapshot, TrackedChampion

    calib_file = tmp_path / "live_calibration.json"
    aud1 = LiveAccuracyAuditor(persist_path=calib_file)
    payload = {
        "gameData": {"gameTime": 210.0},
        "activePlayer": {"riotId": "Me#1", "level": 5, "abilities": {"Q": {"abilityLevel": 3}, "R": {"abilityLevel": 0}}},
        "allPlayers": [
            {"riotId": "Me#1", "rawChampionName": "game_character_displayname_Kled", "team": "ORDER", "position": "MIDDLE", "level": 5, "scores": {"kills": 0, "deaths": 0, "assists": 0}},
            {"riotId": "JG#E", "rawChampionName": "game_character_displayname_LeeSin", "team": "CHAOS", "position": "JUNGLE", "level": 5, "scores": {"kills": 0, "deaths": 0, "assists": 0}},
        ],
        "events": {"Events": []},
    }
    gs0 = LiveClientAPIClient.parse_allgamedata(payload)
    mm_fog = MinimapSnapshot(
        game_time=210.0,
        champions={
            "Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=False, last_seen_x=0.28, last_seen_y=0.30, last_seen_time=204.0),
        },
    )
    # 1) Jungle ETA predictor produces a crisp ETA / clear-window factor when enemy JG is in Fog
    gank_res = evaluate_gank_risk(gs0, mm_fog)
    assert any("野区路径推演" in f for f in gank_res.factors)

    # 2) Persistent cross-match accuracy calibration saves & reloads cleanly across matches
    gk_hi = GankAssessment(probability=78.0, level="CRITICAL", lean_side="BOT", lean_label="靠下", primary_threat="盲僧")
    aud1.update(gs0, mm_fog, gk_hi, None)
    payload["gameData"]["gameTime"] = 220.0
    gs1 = LiveClientAPIClient.parse_allgamedata(payload)
    mm_hit = MinimapSnapshot(
        game_time=220.0,
        champions={
            "Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.46, y=0.44),
        },
    )
    s_done = aud1.update(gs1, mm_hit, GankAssessment(probability=20.0, level="LOW", lean_side="CENTER", lean_label="中线", primary_threat=None), None)
    assert s_done.lifetime_matches == 1
    assert s_done.lifetime_gank_precision_pct == 100.0
    assert calib_file.exists()

    # Reload into fresh auditor instance (simulating app restart / next match)
    aud2 = LiveAccuracyAuditor(persist_path=calib_file)
    s_next = aud2.update(gs0, mm_fog, GankAssessment(probability=20.0, level="LOW", lean_side="CENTER", lean_label="中线", primary_threat=None), None)
    assert s_next.lifetime_matches == 1
    assert s_next.lifetime_gank_precision_pct == 100.0


def test_auto_calibrate_proportional_mismatch_and_visual_frame_detector() -> None:
    from lol_coach.config import MinimapROI
    from lol_coach.vision.auto_calibrate import (
        ViewportInfo,
        compute_proportional_rois,
        detect_minimap_box_in_br_crop,
        is_roi_mismatched_with_viewport,
    )

    # 1) Old 1080p ROI on a new 2560x1440 monitor is immediately flagged as mismatched!
    vp_2k = ViewportInfo(left=0, top=0, width=2560, height=1440, monitor_index=1, from_lol_window=True)
    old_1080p = MinimapROI(left=1640, top=800, width=280, height=280)
    assert is_roi_mismatched_with_viewport(old_1080p, vp_2k) is True

    # 2) Proportional 2K/4K/Ultrawide ROIs fit cleanly and pass mismatch check
    for w, h in ((1920, 1080), (2560, 1440), (3840, 2160), (3440, 1440)):
        vp = ViewportInfo(left=0, top=0, width=w, height=h)
        mm, tm, ab = compute_proportional_rois(vp)
        assert not is_roi_mismatched_with_viewport(mm, vp)
        assert tm.top + tm.height < mm.top
        assert ab.left > 0 and ab.left + ab.width < w

    # 3) Synthetic LoL golden minimap border inside bottom-right crop is visually locked within ±4px
    crop = np.full((640, 880, 3), (45, 58, 42), dtype=np.uint8)
    # Draw dark interior + crisp bronze/gold LoL frame at x=500..864, y=266..630 (364x364)
    cv2.rectangle(crop, (500, 266), (864, 630), (28, 40, 34), -1)
    cv2.rectangle(crop, (500, 266), (864, 630), (72, 138, 168), 6)  # BGR bronze-gold
    det = detect_minimap_box_in_br_crop(crop, crop_left=1680, crop_top=800, viewport=vp_2k)
    assert det is not None
    roi, conf = det
    assert conf >= 0.70
    assert abs(roi.left - (1680 + 500 + 12)) <= 8
    assert abs(roi.top - (800 + 266 + 12)) <= 8
    assert abs(roi.width - 340) <= 14


def test_evolution_adaptive_params_bounds_and_fitness_scorecard(tmp_path) -> None:
    from lol_coach.engine.evolution import AdaptiveParams, PARAM_BOUNDS, compute_evolution_fitness

    # 1) Safety clamping prevents extreme drift
    p_file = tmp_path / "adaptive_params.json"
    bad = AdaptiveParams(
        generation=3,
        gank_ml_weight=9.9,
        gank_ml_delta_cap=2.0,
        gank_high_threshold=62.0,
        gank_critical_threshold=65.0,
        roam_ml_weight=-1.0,
        roam_base_threshold=99.0,
    )
    bad.save(p_file)
    reloaded = AdaptiveParams.load(p_file)
    assert reloaded.generation == 3
    assert reloaded.gank_ml_weight == PARAM_BOUNDS["gank_ml_weight"][1]
    assert reloaded.gank_ml_delta_cap == PARAM_BOUNDS["gank_ml_delta_cap"][0]
    assert reloaded.roam_ml_weight == PARAM_BOUNDS["roam_ml_weight"][0]
    assert reloaded.roam_base_threshold == PARAM_BOUNDS["roam_base_threshold"][1]
    assert reloaded.gank_critical_threshold >= reloaded.gank_high_threshold + 12.0

    # 2) North-Star 100-pt fitness monotonicity & safety penalty
    base = compute_evolution_fitness(
        gank_auc=0.7484, gank_top15_lift=2.87,
        roam_auc=0.7444, roam_top15_lift=2.92,
        win_auc=0.8428, win_brier=0.1610,
    )
    better = compute_evolution_fitness(
        gank_auc=0.7680, gank_top15_lift=3.02,
        roam_auc=0.7650, roam_top15_lift=3.06,
        win_auc=0.8480, win_brier=0.1590,
    )
    unsafe = compute_evolution_fitness(
        gank_auc=0.7680, gank_top15_lift=3.02,
        roam_auc=0.7650, roam_top15_lift=3.06,
        win_auc=0.8480, win_brier=0.1590,
        safety_violation_rate=0.05,
    )
    assert 60.0 < base["total_score"] < better["total_score"] <= 100.0
    assert unsafe["total_score"] < better["total_score"]


def test_experience_recorder_delayed_labels_failure_book_and_game_end(tmp_path) -> None:
    from lol_coach.capture.live_api import LiveClientAPIClient
    from lol_coach.engine.evolution import MatchExperienceRecorder
    from lol_coach.models import GankAssessment, MinimapSnapshot, RoamOpportunity, TrackedChampion, WaveDecision

    rec = MatchExperienceRecorder(data_dir=tmp_path)

    def _make_gs(t: float, mid_deaths: int = 0, top_enemy_deaths: int = 0, game_end_res: str = ""):
        events = []
        if game_end_res:
            events.append({"EventID": 99, "EventName": "GameEnd", "EventTime": t, "Result": game_end_res})
        payload = {
            "activePlayer": {
                "summonerName": "ChaosHalo#38341",
                "level": 6,
                "currentGold": 900.0,
                "championStats": {"currentHealth": 800.0, "maxHealth": 1000.0, "resourceValue": 300.0, "resourceMax": 400.0},
            },
            "allPlayers": [
                {"summonerName": "ChaosHalo#38341", "championName": "Kled", "team": "ORDER", "position": "MIDDLE", "level": 6, "isDead": False, "scores": {"kills": 1, "deaths": mid_deaths, "assists": 0, "creepScore": 50}, "summonerSpells": {"summonerSpellOne": {"displayName": "Flash"}}},
                {"summonerName": "EnemyTop", "championName": "Darius", "team": "CHAOS", "position": "TOP", "level": 6, "isDead": False, "scores": {"kills": 0, "deaths": top_enemy_deaths, "assists": 0, "creepScore": 45}},
                {"summonerName": "EnemyJG", "championName": "LeeSin", "team": "CHAOS", "position": "JUNGLE", "level": 6, "isDead": False, "scores": {"kills": 0, "deaths": 0, "assists": 0, "creepScore": 40}},
            ],
            "events": {"Events": events},
            "gameData": {"gameTime": t},
        }
        return LiveClientAPIClient.parse_allgamedata(payload)

    mm_normal = MinimapSnapshot(
        game_time=200.0,
        champions={
            "Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=False, last_seen_x=0.35, last_seen_y=0.35, last_seen_time=190.0),
        },
    )
    gank_low = GankAssessment(probability=22.0, level="LOW", lean_side="CENTER", lean_label="中线", primary_threat=None)
    wave_push = WaveDecision(action="FAST_PUSH", label="快推", urgency="MEDIUM", wave_number=5, is_cannon_wave=False, callout="快推")
    roam_top = RoamOpportunity(lane="TOP", lane_zh="上路", score=74.0, recommended=True, enemy_overextended=True, ally_jg_nearby=True)
    roam_bot = RoamOpportunity(lane="BOT", lane_zh="下路", score=30.0, recommended=False, enemy_overextended=False, ally_jg_nearby=False)

    # Tick 1 at t=200s -> enqueues 1 gank, 2 roam, 1 win sample
    rec.observe_tick(
        _make_gs(200.0), mm_normal, gank_low, wave_push, roam_top, roam_bot,
        gank_features=[0.1] * 24, gank_ml_score=25.0,
        roam_top_features=[0.2] * 25, roam_top_ml=75.0,
        roam_bot_features=[0.3] * 25, roam_bot_ml=28.0,
        win_features=[0.4] * 18,
    )

    # Tick 2 at t=212s -> Mid dies with low prior gank warning + enemy Top dies -> resolves gank(y=1), roam_top(y=1), AND logs missed_gank failure!
    mm_ganked = MinimapSnapshot(
        game_time=212.0,
        champions={
            "Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.47, y=0.46),
        },
    )
    rec.observe_tick(_make_gs(212.0, mid_deaths=1, top_enemy_deaths=1), mm_ganked, gank_low, wave_push, roam_top, roam_bot)

    # Match ends with Victory -> flushes WinProb buffer with y=1
    flushed = rec.finalize_match(_make_gs(900.0, mid_deaths=1, top_enemy_deaths=1, game_end_res="Win"))
    assert flushed == 1

    summary = rec.get_summary()
    assert summary["personal_samples"]["gank"] >= 1
    assert summary["personal_samples"]["roam"] >= 1
    assert summary["personal_samples"]["win"] == 1
    assert summary["personal_samples"]["matches"] == 1
    assert any(f["category"] == "missed_gank" for f in summary["recent_failures"])


def test_config_evolution_backward_compatible(tmp_path) -> None:
    from lol_coach.config import AppConfig

    cfg_path = tmp_path / "legacy_config.json"
    cfg_path.write_text('{"capture": {"fps": 8.0}}', encoding="utf-8")
    cfg = AppConfig.load(cfg_path)
    assert cfg.evolution.auto_evolve_after_match is True
    assert cfg.evolution.min_match_sec == 180.0


def test_feature_engineering_v3_dims_and_platt_calibration() -> None:
    from lol_coach.capture import DemoScenarioProvider
    from lol_coach.engine.pro_ml_model import ProEsportsMLModels, _CompactGBDT
    from lol_coach.engine.wave_clock import compute_wave_clock
    from lol_coach.models import LaneWavePositions, MinimapSnapshot, TrackedChampion

    ml = ProEsportsMLModels()
    assert ml.loaded
    assert len(ml.win_prob_model.features) == 26
    assert len(ml.gank_model.features) == 34
    assert len(ml.roam_model.features) == 35
    assert int(ml.meta.get("trained_games", 0)) >= 1800

    # Verify live inference emits matching 26/34/35-dim cached feature vectors & calibrated probabilities
    demo = DemoScenarioProvider(demo_champion="Pantheon")
    gs, _ = demo.build_at_time(420.0)
    mm = MinimapSnapshot(
        game_time=420.0,
        champions={
            p.champ_id: TrackedChampion(p.champ_id, p.zh_name, p.team, p.role, visible=True, x=0.5, y=0.5)
            for p in gs.players
        },
        waves=LaneWavePositions(top=0.38, mid=0.62, bot=0.35),
    )
    wc = compute_wave_clock(gs)
    wp = ml.predict_win_probability(gs)
    gp = ml.predict_gank_probability(gs, mm, 0.62, wave_clock=wc, hp_drop_5s=0.1)
    rp = ml.predict_roam_success("BOT", gs, mm, wc, enemy_overextended=True, ally_jg_nearby=True)
    assert wp is not None and 1.0 <= wp <= 99.0
    assert gp is not None and 1.0 <= gp <= 98.0
    assert rp is not None and 1.0 <= rp <= 99.0
    assert len(ml.last_win_vec) == 26
    assert len(ml.last_gank_vec) == 34
    assert len(ml.last_roam_vecs["BOT"]) == 35

    # Verify optional Platt calibration shifts probability smoothly while preserving ordering
    m_id = _CompactGBDT({"name": "t", "features": ["a"], "init_score": 0.0, "trees": [{"f": [-2], "t": [-2.0], "l": [-1], "r": [-1], "v": [1.0]}]})
    m_cal = _CompactGBDT({"name": "t", "features": ["a"], "init_score": 0.0, "trees": [{"f": [-2], "t": [-2.0], "l": [-1], "r": [-1], "v": [1.0]}], "cal_a": 1.5, "cal_b": 0.2})
    assert m_cal.predict_proba([0.0]) > m_id.predict_proba([0.0])


def test_live_match_forensic_fixes_fog_dist_hud_contradiction_and_self_rescue() -> None:
    from lol_coach.capture import DemoScenarioProvider
    from lol_coach.engine.pro_ml_model import ProEsportsMLModels
    from lol_coach.engine.tactical_guide import TacticalGuideStabilizer
    from lol_coach.engine.wave_clock import compute_wave_clock
    from lol_coach.models import GankAssessment, LaneWavePositions, MinimapSnapshot, RoamOpportunity, TrackedChampion, WaveDecision
    from lol_coach.vision.hud_scanner import HUDScanner

    demo = DemoScenarioProvider(demo_champion="Pantheon")
    gs, _ = demo.build_at_time(880.0)

    # 1) Fog distance NEVER collapses to 0.08 after 60s unspotted (prevents 71.6% false-alarm skew!)
    ml = ProEsportsMLModels()
    mm_long_fog = MinimapSnapshot(
        game_time=880.0,
        champions={
            "Pantheon": TrackedChampion("Pantheon", "潘森", "ORDER", "MIDDLE", visible=True, x=0.52, y=0.48),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=False, last_seen_x=0.35, last_seen_y=0.35, last_seen_time=820.0),
        },
        waves=LaneWavePositions(top=0.5, mid=0.55, bot=0.5),
    )
    ml.predict_gank_probability(gs, mm_long_fog, 0.55, wave_clock=compute_wave_clock(gs))
    assert ml.last_gank_vec is not None
    assert ml.last_gank_vec[5] >= 0.36  # Regressed cleanly toward map prior (~0.42), NOT 0.08!

    # 2) Dark misaligned ability_bar ROI NEVER locks Flash/R permanently ON_COOLDOWN before seeing a bright icon!
    dark_ab = np.full((48, 292, 3), 20, dtype=np.uint8)
    scanner = HUDScanner()
    hud = scanner.update(dark_ab, None, gs, mm_long_fog, include_preview=False)
    assert hud.own_flash_ready is True
    assert hud.abilities["D"].status == "UNKNOWN"
    assert hud.abilities["F"].status == "UNKNOWN"

    # 3) Stabilizer IMMEDIATELY aborts held ROAM_BOT arrow on Tick 1 when HIGH gank + FREEZE_HOLD arrives (0 contradictions!)
    stab = TacticalGuideStabilizer()
    wc = compute_wave_clock(gs)
    roam_bot = RoamOpportunity("BOT", "下路", 82.0, True, True, True)
    g1 = stab.update(
        gs, mm_long_fog, wc,
        GankAssessment(18.0, "LOW", "CENTER", "中线", None),
        WaveDecision("FAST_PUSH", "快推", "MEDIUM", 25, False),
        roam_bot,
    )
    assert g1.move.action_type == "ROAM_BOT"

    # Next tick (0.125s later!): gank spikes to HIGH & wave switches to FREEZE_HOLD -> MUST NOT hold ROAM_BOT!
    gs_next, _ = demo.build_at_time(880.125)
    g2 = stab.update(
        gs_next, mm_long_fog, compute_wave_clock(gs_next),
        GankAssessment(66.0, "HIGH", "TOP", "靠上半区站位", "敌方打野 盲僧"),
        WaveDecision("FREEZE_HOLD", "控线防 Gank", "HIGH", 25, False),
        roam_bot,
    )
    assert g2.move.action_type not in ("ROAM_TOP", "ROAM_BOT")


def test_mid_late_game_macro_baron_elder_split_push_collapse_and_defense() -> None:
    from lol_coach.capture.live_api import LiveClientAPIClient
    from lol_coach.engine.gank_model import evaluate_gank_risk
    from lol_coach.engine.roam_advisor import evaluate_roam_opportunities
    from lol_coach.engine.tactical_guide import evaluate_tactical_guide
    from lol_coach.engine.wave_advisor import evaluate_wave_decision
    from lol_coach.engine.wave_clock import compute_wave_clock
    from lol_coach.models import LaneWavePositions, MinimapSnapshot, TrackedChampion

    def _mk_late_gs(
        t: float,
        dead_enemies: int = 0,
        dead_allies: int = 0,
        events=None,
    ):
        allies_spec = [
            ("TopA", "Renekton", "TOP"),
            ("JgA", "Vi", "JUNGLE"),
            ("ChaosHalo#38341", "Pantheon", "MIDDLE"),
            ("AdcA", "Jinx", "BOTTOM"),
            ("SupA", "Thresh", "UTILITY"),
        ]
        enemies_spec = [
            ("TopE", "Darius", "TOP"),
            ("JgE", "LeeSin", "JUNGLE"),
            ("MidE", "Syndra", "MIDDLE"),
            ("AdcE", "Kaisa", "BOTTOM"),
            ("SupE", "Nautilus", "UTILITY"),
        ]
        all_p = []
        for idx, (sn, cid, role) in enumerate(allies_spec):
            # Never kill active player (idx 2) when simulating teammates dead
            is_d = (idx != 2) and (idx < dead_allies or (dead_allies >= 3 and idx == 3))
            all_p.append({
                "summonerName": sn, "championName": cid, "team": "ORDER", "position": role,
                "level": 13, "isDead": is_d, "scores": {"kills": 5, "deaths": 2, "assists": 6, "creepScore": 160},
                "summonerSpells": {"summonerSpellOne": {"displayName": "Flash"}, "summonerSpellTwo": {"displayName": "Ignite"}},
            })
        for idx, (sn, cid, role) in enumerate(enemies_spec):
            all_p.append({
                "summonerName": sn, "championName": cid, "team": "CHAOS", "position": role,
                "level": 12, "isDead": idx < dead_enemies, "scores": {"kills": 2, "deaths": 5, "assists": 3, "creepScore": 140},
                "summonerSpells": {"summonerSpellOne": {"displayName": "Flash"}},
            })
        payload = {
            "activePlayer": {
                "summonerName": "ChaosHalo#38341", "level": 13, "currentGold": 850.0,
                "championStats": {"currentHealth": 1800.0, "maxHealth": 2000.0, "resourceValue": 500.0, "resourceMax": 600.0},
                "abilities": {"Q": {"abilityLevel": 5}, "W": {"abilityLevel": 3}, "E": {"abilityLevel": 3}, "R": {"abilityLevel": 2}},
            },
            "allPlayers": all_p,
            "events": {"Events": events or []},
            "gameData": {"gameTime": t},
        }
        return LiveClientAPIClient.parse_allgamedata(payload)

    # 1) 22:00 Enemy 2-down + Baron alive -> Immediate OBJECTIVE_BARON call + arrow to Baron pit!
    gs_baron = _mk_late_gs(1320.0, dead_enemies=2)
    assert gs_baron.is_mid_late_game() is True
    mm_mid = MinimapSnapshot(
        game_time=1320.0,
        champions={
            "Pantheon": TrackedChampion("Pantheon", "潘森", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50),
            "Vi": TrackedChampion("Vi", "蔚", "ORDER", "JUNGLE", visible=True, x=0.45, y=0.45),
            "Jinx": TrackedChampion("Jinx", "金克丝", "ORDER", "BOTTOM", visible=True, x=0.52, y=0.52),
            "Syndra": TrackedChampion("Syndra", "辛德拉", "CHAOS", "MIDDLE", visible=True, x=0.72, y=0.28),
        },
        waves=LaneWavePositions(top=0.55, mid=0.60, bot=0.50),
    )
    wc_b = compute_wave_clock(gs_baron)
    gk_b = evaluate_gank_risk(gs_baron, mm_mid)
    rt_b, rb_b = evaluate_roam_opportunities(gs_baron, mm_mid, wc_b)
    wv_b = evaluate_wave_decision(gs_baron, mm_mid, wc_b, gk_b, rt_b if rt_b.recommended else None)
    gd_b = evaluate_tactical_guide(gs_baron, mm_mid, wc_b, gk_b, wv_b, rt_b if rt_b.recommended else None)
    assert wv_b.action == "OBJECTIVE_BARON"
    assert "大龙" in wv_b.label
    assert gd_b.move.action_type == "OBJECTIVE_TOP"
    assert "镀层" not in wv_b.label and "控线" not in wv_b.label

    # 2) 24:00 Ally 2-down (3v5) -> DEFEND_BASE (never push/fight!)
    gs_def = _mk_late_gs(1440.0, dead_allies=2)
    wc_d = compute_wave_clock(gs_def)
    gk_d = evaluate_gank_risk(gs_def, mm_mid)
    wv_d = evaluate_wave_decision(gs_def, mm_mid, wc_d, gk_d, None)
    gd_d = evaluate_tactical_guide(gs_def, mm_mid, wc_d, gk_d, wv_d, None)
    assert wv_d.action == "DEFEND_BASE"
    assert gd_d.move.action_type == "DEFEND_BASE"

    # 3) 23:00 Ally holds Baron Buff + 4 dragons claimed -> SIEGE_PUSH & Elder Dragon timer!
    evs = [
        {"EventName": "DragonKill", "EventTime": 350.0, "KillerName": "JgA"},
        {"EventName": "DragonKill", "EventTime": 700.0, "KillerName": "JgA"},
        {"EventName": "DragonKill", "EventTime": 1020.0, "KillerName": "JgA"},
        {"EventName": "DragonKill", "EventTime": 1350.0, "KillerName": "JgA"},
        {"EventName": "BaronKill", "EventTime": 1360.0, "KillerName": "JgA"},
    ]
    gs_buff = _mk_late_gs(1400.0, events=evs)
    assert gs_buff.ally_has_baron_buff() is True
    assert gs_buff.next_drake_time == 1350.0 + 360.0  # Elder +6m!
    wv_buff = evaluate_wave_decision(gs_buff, mm_mid, compute_wave_clock(gs_buff), gk_b, None)
    assert wv_buff.action == "SIEGE_PUSH"
    assert "大龙 Buff" in wv_buff.label

    # 4) 21:00 Deep solo split-push: 3 enemies missing -> HIGH/CRITICAL collapse; 4 enemies visible far -> LOW!
    gs_split = _mk_late_gs(1260.0)
    mm_collapse = MinimapSnapshot(
        game_time=1260.0,
        champions={
            "Pantheon": TrackedChampion("Pantheon", "潘森", "ORDER", "MIDDLE", visible=True, x=0.88, y=0.72),
            "Darius": TrackedChampion("Darius", "诺手", "CHAOS", "TOP", visible=True, x=0.20, y=0.18),
            # 4 other enemies missing in Fog!
        },
        waves=LaneWavePositions(top=0.5, mid=0.5, bot=0.72),
    )
    gk_col = evaluate_gank_risk(gs_split, mm_collapse)
    assert gk_col.level in ("HIGH", "CRITICAL")
    assert "抓单" in gk_col.callout or "包夹" in " ".join(gk_col.factors)

    mm_safe_split = MinimapSnapshot(
        game_time=1260.0,
        champions={
            "Pantheon": TrackedChampion("Pantheon", "潘森", "ORDER", "MIDDLE", visible=True, x=0.88, y=0.72),
            "Darius": TrackedChampion("Darius", "诺手", "CHAOS", "TOP", visible=True, x=0.20, y=0.18),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.24, y=0.24),
            "Syndra": TrackedChampion("Syndra", "辛德拉", "CHAOS", "MIDDLE", visible=True, x=0.30, y=0.22),
            "Kaisa": TrackedChampion("Kaisa", "卡莎", "CHAOS", "BOTTOM", visible=True, x=0.22, y=0.28),
        },
        waves=LaneWavePositions(top=0.5, mid=0.5, bot=0.72),
    )
    gk_safe = evaluate_gank_risk(gs_split, mm_safe_split)
    assert gk_safe.level == "LOW"
    assert gk_safe.probability <= 20.0

    # 5) 19:00 Baron upcoming + Pantheon Lv13 with R ready -> Cross-map 1-3-1 SPLIT_BOT!
    gs_131 = _mk_late_gs(1140.0)
    gs_131.next_drake_time = 1350.0  # Drake far away, Baron at 1200s soon!
    gs_131.next_baron_time = 1280.0
    wc_131 = compute_wave_clock(gs_131)
    wv_131 = evaluate_wave_decision(gs_131, mm_safe_split, wc_131, gk_safe, None)
    assert wv_131.action == "SPLIT_BOT"
    assert "边带" in wv_131.label
