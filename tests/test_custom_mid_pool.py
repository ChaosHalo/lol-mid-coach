from __future__ import annotations

from pathlib import Path

from lol_coach.config import AppConfig
from lol_coach.data.champions import get_champion_profile
from lol_coach.engine.gank_model import evaluate_gank_risk
from lol_coach.engine.roam_advisor import evaluate_roam_opportunities
from lol_coach.engine.wave_advisor import evaluate_wave_decision
from lol_coach.engine.wave_clock import compute_wave_clock
from lol_coach.models import (
    ActivePlayerVitals,
    GameState,
    LaneWavePositions,
    MinimapSnapshot,
    PlayerInfo,
    TrackedChampion,
)
from lol_coach.output.server import CoachRuntime


def _p(cid: str, team: str, role: str, lv: int = 6, is_dead: bool = False, is_active: bool = False) -> PlayerInfo:
    prof = get_champion_profile(cid, role)
    return PlayerInfo(
        summoner_name=cid,
        champion_name=cid,
        champ_id=prof.champ_id,
        zh_name=prof.zh_name,
        team=team,
        role=role,
        level=lv,
        is_dead=is_dead,
        is_active_player=is_active,
    )


def _mid_state(mid_cid: str, lv: int = 6, game_time: float = 380.0, res_type: str = "MANA") -> GameState:
    return GameState(
        game_time=game_time,
        ally_team="ORDER",
        players=[
            _p("Renekton", "ORDER", "TOP", 6),
            _p("Vi", "ORDER", "JUNGLE", 5),
            _p(mid_cid, "ORDER", "MIDDLE", lv, is_active=True),
            _p("Jinx", "ORDER", "BOTTOM", 5),
            _p("Thresh", "ORDER", "UTILITY", 5),
            _p("Darius", "CHAOS", "TOP", 6),
            _p("LeeSin", "CHAOS", "JUNGLE", 5),
            _p("Syndra", "CHAOS", "MIDDLE", 6),
            _p("Kaisa", "CHAOS", "BOTTOM", 5),
            _p("Nautilus", "CHAOS", "UTILITY", 5),
        ],
        active_vitals=ActivePlayerVitals(
            level=lv,
            current_gold=700.0,
            current_health=860.0,
            max_health=950.0,
            resource_value=100.0 if res_type != "MANA" else 420.0,
            resource_max=100.0 if res_type != "MANA" else 560.0,
            resource_type=res_type,
        ),
        next_drake_time=620.0,
        next_grubs_time=620.0,
    )


def test_user_mid_pool_profiles_registered() -> None:
    for cid, zh, verb in [
        ("Kled", "克烈", "开大冲"),
        ("Galio", "加里奥", "英雄登场支援"),
        ("Pantheon", "潘森", "跳大抓"),
    ]:
        prof = get_champion_profile(cid, "MIDDLE")
        assert prof.zh_name == zh
        assert prof.semi_global_ult is True
        assert prof.skirmish_power >= 0.85
        assert prof.ult_verb == verb


def test_pantheon_lv6_roam_callout_uses_semi_global_ult() -> None:
    gs = _mid_state("Pantheon", lv=6)
    mm = MinimapSnapshot(
        game_time=380.0,
        champions={
            "Pantheon": TrackedChampion("Pantheon", "潘森", "ORDER", "MIDDLE", visible=True, x=0.58, y=0.42),
            "Vi": TrackedChampion("Vi", "蔚", "ORDER", "JUNGLE", visible=True, x=0.64, y=0.72),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.22, y=0.14),
            "Kaisa": TrackedChampion("Kaisa", "卡莎", "CHAOS", "BOTTOM", visible=True, x=0.58, y=0.91),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.60, y=0.89),
        },
        waves=LaneWavePositions(top=0.5, mid=0.68, bot=0.30),
    )
    wc = compute_wave_clock(gs)
    _, bot_r = evaluate_roam_opportunities(gs, mm, wc)
    assert bot_r.recommended is True
    assert "潘森6级有大" in bot_r.callout
    assert "跳大抓下路" in bot_r.callout


def test_kled_skirmish_pushes_for_river_2v2_and_ignores_mana() -> None:
    gs = _mid_state("Kled", lv=4, game_time=245.0, res_type="COURAGE")
    gs.active_vitals.resource_value = 0.0  # Zero courage must NOT trigger low-mana recall!
    mm = MinimapSnapshot(
        game_time=245.0,
        champions={
            "Kled": TrackedChampion("Kled", "克烈", "ORDER", "MIDDLE", visible=True, x=0.52, y=0.48),
            "Vi": TrackedChampion("Vi", "蔚", "ORDER", "JUNGLE", visible=True, x=0.38, y=0.38, zone="TOP_RIVER"),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.75, y=0.75, zone="BOT_JG"),
        },
        waves=LaneWavePositions(top=0.5, mid=0.52, bot=0.5),
    )
    wc = compute_wave_clock(gs)
    gank = evaluate_gank_risk(gs, mm)
    wave_dec = evaluate_wave_decision(gs, mm, wc, gank, None)
    assert wave_dec.action == "HARD_PUSH"
    assert "2v2" in wave_dec.label


def test_galio_lv6_roam_prefers_push_for_ult_tempo() -> None:
    gs = _mid_state("Galio", lv=6, game_time=380.0)
    mm = MinimapSnapshot(
        game_time=380.0,
        champions={
            "Galio": TrackedChampion("Galio", "加里奥", "ORDER", "MIDDLE", visible=True, x=0.50, y=0.50),
            "Vi": TrackedChampion("Vi", "蔚", "ORDER", "JUNGLE", visible=True, x=0.22, y=0.72, zone="ALLY_BASE"),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.84, y=0.86, zone="BOT_LANE"),
        },
        waves=LaneWavePositions(top=0.55, mid=0.50, bot=0.55),
    )
    wc = compute_wave_clock(gs)
    gank = evaluate_gank_risk(gs, mm)
    wave_dec = evaluate_wave_decision(gs, mm, wc, gank, None)
    assert wave_dec.action == "HARD_PUSH"
    assert "英雄登场支援" in wave_dec.label


def test_runtime_demo_champion_switcher(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.voice.enabled = False
    cfg.vision.use_ddragon_icons = False
    runtime = CoachRuntime(cfg, tmp_path / "config.json", mode="demo")
    runtime.set_demo_champion("Kled")
    assert runtime.demo_provider.demo_champion == "Kled"
    loaded = AppConfig.load(tmp_path / "config.json")
    assert loaded.player.demo_champion == "Kled"
