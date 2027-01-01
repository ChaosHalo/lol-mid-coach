from __future__ import annotations

import time

from lol_coach.capture.screen import DemoScenarioProvider
from lol_coach.config import AppConfig, MinimapROI, OverlayConfig
from lol_coach.engine.coordinator import CoachCoordinator
from lol_coach.engine.gank_model import evaluate_gank_risk
from lol_coach.engine.roam_advisor import evaluate_roam_opportunities
from lol_coach.engine.tactical_guide import evaluate_tactical_guide
from lol_coach.engine.wave_advisor import evaluate_wave_decision
from lol_coach.engine.wave_clock import compute_wave_clock
from lol_coach.models import AbilityCDState, HUDSnapshot, LaneWavePositions, MinimapSnapshot, TrackedChampion
from lol_coach.output.overlay import Win32ScreenOverlay
from lol_coach.vision.minimap_tracker import MinimapTracker


def test_tactical_guide_generates_roam_path_ult_launch_and_wards() -> None:
    demo = DemoScenarioProvider(size=280, demo_champion="Pantheon")
    t = DemoScenarioProvider.START_TIME + 205.0  # Lv6+ Pantheon, prime Bot roam window
    gs, _ = demo.build_at_time(t)
    mm = MinimapSnapshot(
        game_time=t,
        champions={
            "Pantheon": TrackedChampion("Pantheon", "潘森", "ORDER", "MIDDLE", visible=True, x=0.56, y=0.44),
            "Vi": TrackedChampion("Vi", "蔚", "ORDER", "JUNGLE", visible=True, x=0.64, y=0.72),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.22, y=0.14),
            "Kaisa": TrackedChampion("Kaisa", "卡莎", "CHAOS", "BOTTOM", visible=True, x=0.58, y=0.91),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.60, y=0.89),
        },
        waves=LaneWavePositions(top=0.5, mid=0.70, bot=0.28),
    )
    wc = compute_wave_clock(gs)
    hud_r_ready = HUDSnapshot(
        game_time=t,
        abilities={"R": AbilityCDState("R", "R 大招", level=1, ready=True, status="READY")},
        own_ult_ready=True,
        own_flash_ready=True,
    )
    gank = evaluate_gank_risk(gs, mm, hud=hud_r_ready)
    top_r, bot_r = evaluate_roam_opportunities(gs, mm, wc, hud=hud_r_ready)
    best = bot_r if bot_r.recommended else None
    wave = evaluate_wave_decision(gs, mm, wc, gank, best, hud=hud_r_ready)
    guide = evaluate_tactical_guide(gs, mm, wc, gank, wave, best, hud=hud_r_ready)

    assert guide.move.action_type == "ROAM_BOT"
    assert len(guide.move.waypoints) == 3
    assert guide.move.ult_launch_point is not None
    assert "跳大抓下路" in guide.move.label
    assert len(guide.wards) >= 1
    assert guide.banner_line1 and guide.banner_line2


def test_tactical_guide_early_raptor_ward_and_red_side_mirror() -> None:
    demo = DemoScenarioProvider(size=280, demo_champion="Kled")
    t = 180.0  # Early laning 3:00
    gs_blue, _ = demo.build_at_time(t)
    gs_blue.ally_team = "ORDER"
    mm = MinimapSnapshot(game_time=t, waves=LaneWavePositions(top=0.5, mid=0.5, bot=0.5))
    wc = compute_wave_clock(gs_blue)
    gank = evaluate_gank_risk(gs_blue, mm)
    wave = evaluate_wave_decision(gs_blue, mm, wc, gank, None)
    guide_blue = evaluate_tactical_guide(gs_blue, mm, wc, gank, wave, None)
    assert any("F6" in w.name for w in guide_blue.wards)
    blue_raptor = next(w for w in guide_blue.wards if "F6" in w.name)

    gs_red, _ = demo.build_at_time(t)
    gs_red.ally_team = "CHAOS"
    guide_red = evaluate_tactical_guide(gs_red, mm, wc, gank, wave, None)
    red_raptor = next(w for w in guide_red.wards if "F6" in w.name)
    # Red-side raptor ward must be mirrored across (0.5, 0.5)
    assert abs((blue_raptor.x + red_raptor.x) - 1.0) < 0.02
    assert abs((blue_raptor.y + red_raptor.y) - 1.0) < 0.02


def test_win32_overlay_lifecycle_start_paint_stop() -> None:
    cfg = AppConfig()
    cfg.vision.use_ddragon_icons = False
    demo = DemoScenarioProvider(size=280, demo_champion="Galio")
    tracker = MinimapTracker(cfg.vision)
    tracker.register_custom_templates(demo.get_synthetic_templates())
    coord = CoachCoordinator(cfg, tracker)
    gs, frame = demo.build_at_time(DemoScenarioProvider.START_TIME + 205.0)
    ab, tm = demo.build_hud_frames(gs.game_time, gs)
    snap, _ = coord.process_tick(gs, frame, include_preview=False, ability_frame=ab, teammates_frame=tm)
    assert snap.guide is not None

    # Smoke-test Win32 layered window creation, update, hide, and clean teardown
    ov = Win32ScreenOverlay(OverlayConfig(enabled=False), MinimapROI(left=1640, top=800, width=280, height=280))
    ov.start()
    try:
        ov.update_snapshot(snap)
        ov.update_config(OverlayConfig(enabled=True), MinimapROI(left=1640, top=800, width=280, height=280))
        time.sleep(0.15)
        ov.update_config(OverlayConfig(enabled=False))
        time.sleep(0.05)
    finally:
        ov.stop()


def test_guide_stabilizer_prevents_arrow_jitter_and_river_ward_pingpong() -> None:
    from lol_coach.engine.tactical_guide import TacticalGuideStabilizer
    from lol_coach.models import GankAssessment, WaveDecision

    demo = DemoScenarioProvider(size=280, demo_champion="Kled")
    stab = TacticalGuideStabilizer(move_hold_sec=4.0, ward_hold_sec=8.0)

    # Tick 0 at t=235s (regular laning, no objective within 50s): lean TOP -> locks TOP river ward & LEAN_TOP
    gs0, _ = demo.build_at_time(235.0)
    gs0.next_drake_time = 600.0
    gs0.next_grubs_time = 600.0
    wc0 = compute_wave_clock(gs0)
    mm0 = MinimapSnapshot(
        game_time=235.0,
        champions={"Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50)},
        waves=LaneWavePositions(top=0.5, mid=0.50, bot=0.5),
    )
    gank_top = GankAssessment(
        probability=42.0, level="MEDIUM", lean_side="TOP", lean_label="靠上半区站位",
        primary_threat=None, danger_radius_top=0.25, danger_radius_bot=0.45,
    )
    wave_hold = WaveDecision("FREEZE_HOLD", "中线稳健控线", "LOW", 7, False)
    g0 = stab.update(gs0, mm0, wc0, gank_top, wave_hold, None)
    assert g0.move.action_type == "LEAN_TOP"
    assert g0.wards[0].name == "上河道像素草"

    # Simulate noisy CV frames over next 3 seconds:
    # - 1-frame CV teleport (0.12, 0.88), micro-jitter (0.508, 0.495), and lean_side flickering TOP <-> CENTER <-> BOT
    noisy_cases = [
        (235.5, (0.12, 0.88), "CENTER", 0.30, 0.31),  # 1-frame teleport + CENTER flicker
        (236.0, (0.508, 0.495), "BOT", 0.36, 0.25),   # micro-jitter + brief BOT flip
        (236.5, None, "CENTER", 0.28, 0.29),          # 1-frame CV occlusion + CENTER
        (237.0, (0.505, 0.498), "BOT", 0.35, 0.25),   # still inside hold window
    ]
    for t_cur, pt, lean_s, d_top, d_bot in noisy_cases:
        gs, _ = demo.build_at_time(t_cur)
        gs.next_drake_time = 600.0
        gs.next_grubs_time = 600.0
        wc = compute_wave_clock(gs)
        champs = {}
        if pt is not None:
            champs["Kled"] = TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=pt[0], y=pt[1])
        mm = MinimapSnapshot(game_time=t_cur, champions=champs, waves=LaneWavePositions(top=0.5, mid=0.50, bot=0.5))
        gk = GankAssessment(
            probability=44.0, level="MEDIUM", lean_side=lean_s, lean_label="站中线",
            primary_threat=None, danger_radius_top=d_top, danger_radius_bot=d_bot,
        )
        g_cur = stab.update(gs, mm, wc, gk, wave_hold, None)
        # Origin stayed rock-solid (no teleport/jitter) and river ward NEVER flipped to BOT!
        assert g_cur.move.waypoints[0] == g0.move.waypoints[0]
        assert g_cur.move.action_type == "LEAN_TOP"
        assert g_cur.wards[0].name == "上河道像素草"

    # Emergency CRITICAL gank sustained for 2 ticks MUST preempt immediately!
    gk_crit = GankAssessment(
        probability=86.0, level="CRITICAL", lean_side="BOT", lean_label="靠下半区站位",
        primary_threat="敌方打野 盲僧", danger_radius_top=0.85, danger_radius_bot=0.10,
    )
    g_crit = None
    for t_cur in (237.5, 238.0):
        gs, _ = demo.build_at_time(t_cur)
        gs.next_drake_time = 600.0
        gs.next_grubs_time = 600.0
        g_crit = stab.update(gs, mm0, compute_wave_clock(gs), gk_crit, wave_hold, None)
    assert g_crit is not None
    assert g_crit.move.color == "red"
    assert "高危立刻后撤" in g_crit.move.label


def test_unified_zero_contradiction_banner_and_smart_non_repetitive_wards() -> None:
    import cv2
    import numpy as np
    from lol_coach.engine.tactical_guide import TacticalGuideStabilizer
    from lol_coach.models import AITacticalAdvice, GankAssessment, RoamOpportunity, WaveDecision

    demo = DemoScenarioProvider(size=280, demo_champion="Kled")
    stab = TacticalGuideStabilizer(move_hold_sec=4.0, ward_hold_sec=8.0)

    # 1) HIGH gank + FREEZE_HOLD wave must NEVER emit a contradictory ROAM_BOT arrow!
    gs1, _ = demo.build_at_time(300.0)
    gs1.next_drake_time = 600.0
    gs1.next_grubs_time = 600.0
    ap = gs1.active_player()
    assert ap is not None
    ap.ward_score = 4.0
    ap.items = ["多兰之戒", "法穿鞋", "巫妖之祸", "影焰", "风暴狂涌", "帽子"]
    ap.has_control_ward = False
    mm1 = MinimapSnapshot(
        game_time=300.0,
        champions={"Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50)},
        waves=LaneWavePositions(top=0.5, mid=0.5, bot=0.5),
    )
    gk_hi = GankAssessment(
        probability=66.0, level="HIGH", lean_side="TOP", lean_label="靠上半区站位",
        primary_threat="敌方打野 莉莉娅", danger_radius_top=0.0, danger_radius_bot=0.45,
    )
    wv_freeze = WaveDecision("FREEZE_HOLD", "控线防 Gank", "HIGH", 9, False)
    roam_bot = RoamOpportunity("BOT", "下路", 82.0, True, False, True)
    # Stale AI advice recommending an item the player ALREADY owns ('巫妖之祸') must be filtered out!
    stale_ai = AITacticalAdvice(game_time=295.0, priority_call="推线回城更新巫妖之祸", confidence=85)

    g1 = stab.update(gs1, mm1, compute_wave_clock(gs1), gk_hi, wv_freeze, roam_bot, ai_advice=stale_ai)
    assert g1.move.action_type == "LEAN_TOP"
    assert "抓下" not in g1.banner_line1
    assert "巫妖之祸" not in g1.banner_line2
    # 6-slot full bag with no control ward -> NEVER recommends CONTROL ward!
    assert all(w.ward_type != "CONTROL" for w in g1.wards)
    assert len(g1.wards) == 1
    first_ward_name = g1.wards[0].name

    # 2) Player places that ward (ward_score jumps 4.0 -> 5.2) -> spot is IMMEDIATELY suppressed!
    gs2, _ = demo.build_at_time(306.0)
    gs2.next_drake_time = 600.0
    gs2.next_grubs_time = 600.0
    ap2 = gs2.active_player()
    assert ap2 is not None
    ap2.ward_score = 5.2
    ap2.items = list(ap.items)
    ap2.has_control_ward = False
    g2 = stab.update(gs2, mm1, compute_wave_clock(gs2), gk_hi, wv_freeze, None)
    assert all(w.name != first_ward_name for w in g2.wards)

    # 3) Live minimap already has a bright green ally ward at (0.55, 0.55) -> visually detected & skipped!
    mm_img = np.full((280, 280, 3), (30, 35, 32), dtype=np.uint8)
    cv2.circle(mm_img, (int(0.55 * 280), int(0.55 * 280)), 6, (40, 240, 50), -1)  # vivid green ally ward
    g_vis = evaluate_tactical_guide(gs1, mm1, compute_wave_clock(gs1), gk_hi, wv_freeze, None, minimap_frame=mm_img)
    assert all(w.name != "下河道草丛" for w in g_vis.wards)

    # 4) Fountain guard: standing in fountain (0.05, 0.94) -> LOW gank risk, LEAVE_BASE move, ZERO ward nagging!
    mm_fount = MinimapSnapshot(
        game_time=310.0,
        champions={"Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.05, y=0.94)},
        waves=LaneWavePositions(top=0.5, mid=0.5, bot=0.5),
    )
    gk_f = evaluate_gank_risk(gs2, mm_fount)
    assert gk_f.level == "LOW" and gk_f.probability <= 5.0
    wv_f = evaluate_wave_decision(gs2, mm_fount, compute_wave_clock(gs2), gk_f, None)
    g_f = evaluate_tactical_guide(gs2, mm_fount, compute_wave_clock(gs2), gk_f, wv_f, None)
    assert g_f.move.action_type == "LEAVE_BASE"
    assert g_f.wards == []

    # 5) Fast responsive origin tracking: walking across river updates arrow start immediately without lag!
    stab_fast = TacticalGuideStabilizer()
    mm_a = MinimapSnapshot(
        game_time=320.0,
        champions={"Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50)},
        waves=LaneWavePositions(top=0.5, mid=0.5, bot=0.5),
    )
    g_a = stab_fast.update(gs2, mm_a, compute_wave_clock(gs2), gk_f, wv_f, None)
    assert g_a.move.waypoints[0] == (0.5, 0.5)
    mm_b = MinimapSnapshot(
        game_time=320.25,
        champions={"Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.62, y=0.60)},
        waves=LaneWavePositions(top=0.5, mid=0.5, bot=0.5),
    )
    g_b = stab_fast.update(gs2, mm_b, compute_wave_clock(gs2), gk_f, wv_f, None)
    # Must track >= 85% of the movement in ONE single tick (zero rubber-band lag!)
    assert g_b.move.waypoints[0][0] >= 0.60 and g_b.move.waypoints[0][1] >= 0.58
