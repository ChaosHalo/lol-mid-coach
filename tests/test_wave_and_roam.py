from __future__ import annotations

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


def _make_state(
    game_time: float,
    gold: float = 600.0,
    hp: float = 850.0,
    mana: float = 420.0,
    enemy_mid_dead: bool = False,
    next_drake: float = 300.0,
) -> GameState:
    return GameState(
        game_time=game_time,
        ally_team="ORDER",
        players=[
            _p("Renekton", "ORDER", "TOP", 6),
            _p("Vi", "ORDER", "JUNGLE", 5),
            _p("Ahri", "ORDER", "MIDDLE", 6, is_active=True),
            _p("Jinx", "ORDER", "BOTTOM", 5),
            _p("Thresh", "ORDER", "UTILITY", 5),
            _p("Darius", "CHAOS", "TOP", 6),
            _p("LeeSin", "CHAOS", "JUNGLE", 5),
            _p("Syndra", "CHAOS", "MIDDLE", 6, is_dead=enemy_mid_dead),
            _p("Kaisa", "CHAOS", "BOTTOM", 5),
            _p("Nautilus", "CHAOS", "UTILITY", 5),
        ],
        active_vitals=ActivePlayerVitals(
            level=6,
            current_gold=gold,
            current_health=hp,
            max_health=950.0,
            resource_value=mana,
            resource_max=560.0,
            resource_type="MANA",
        ),
        next_drake_time=next_drake,
        next_grubs_time=600.0,
    )


def test_pre_drake_window_recommends_hard_push() -> None:
    gs = _make_state(game_time=272.0, next_drake=300.0)
    mm = MinimapSnapshot(
        game_time=272.0,
        champions={
            "Ahri": TrackedChampion("Ahri", "阿狸", "ORDER", "MIDDLE", visible=True, x=0.52, y=0.48),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.22, y=0.14),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.84, y=0.86),
        },
        waves=LaneWavePositions(top=0.5, mid=0.52, bot=0.52),
    )
    wc = compute_wave_clock(gs)
    gank = evaluate_gank_risk(gs, mm)
    top_r, bot_r = evaluate_roam_opportunities(gs, mm, wc)
    best_roam = bot_r if bot_r.recommended else (top_r if top_r.recommended else None)
    decision = evaluate_wave_decision(gs, mm, wc, gank, best_roam)
    assert decision.action == "HARD_PUSH"
    assert "小龙" in decision.label


def test_low_mana_and_gold_cannon_wave_recommends_crash_recall() -> None:
    # Wave 9 cannon clashes around 330s
    gs = _make_state(game_time=332.0, gold=1450.0, hp=600.0, mana=110.0, next_drake=600.0)
    mm = MinimapSnapshot(
        game_time=332.0,
        champions={
            "Ahri": TrackedChampion("Ahri", "阿狸", "ORDER", "MIDDLE", visible=True, x=0.52, y=0.48),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.20, y=0.15),
        },
        waves=LaneWavePositions(top=0.5, mid=0.55, bot=0.5),
    )
    wc = compute_wave_clock(gs)
    gank = evaluate_gank_risk(gs, mm)
    decision = evaluate_wave_decision(gs, mm, wc, gank, None)
    assert decision.action == "CRASH_RECALL"
    assert wc.is_cannon_wave is True


def test_overextended_bot_and_ally_jg_triggers_bot_roam() -> None:
    gs = _make_state(game_time=370.0, enemy_mid_dead=True, next_drake=620.0)
    mm = MinimapSnapshot(
        game_time=370.0,
        champions={
            "Ahri": TrackedChampion("Ahri", "阿狸", "ORDER", "MIDDLE", visible=True, x=0.58, y=0.42),
            "Vi": TrackedChampion("Vi", "蔚", "ORDER", "JUNGLE", visible=True, x=0.65, y=0.75),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.20, y=0.15),
            "Kaisa": TrackedChampion("Kaisa", "卡莎", "CHAOS", "BOTTOM", visible=True, x=0.56, y=0.91),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.58, y=0.89),
            "Darius": TrackedChampion("Darius", "诺手", "CHAOS", "TOP", visible=True, x=0.25, y=0.10),
        },
        waves=LaneWavePositions(top=0.55, mid=0.72, bot=0.25),
    )
    wc = compute_wave_clock(gs)
    top_r, bot_r = evaluate_roam_opportunities(gs, mm, wc)
    assert bot_r.recommended is True
    assert bot_r.score >= 70.0
    assert bot_r.enemy_overextended is True
    assert bot_r.ally_jg_nearby is True
    assert bot_r.score > top_r.score

    gank = evaluate_gank_risk(gs, mm)
    wave_dec = evaluate_wave_decision(gs, mm, wc, gank, bot_r)
    assert wave_dec.action == "CRASH_ROAM"
