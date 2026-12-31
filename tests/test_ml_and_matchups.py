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
