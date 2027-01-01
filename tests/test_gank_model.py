from __future__ import annotations

from lol_coach.data.champions import get_champion_profile
from lol_coach.engine.gank_model import evaluate_gank_risk
from lol_coach.models import (
    GameState,
    LaneWavePositions,
    MinimapSnapshot,
    PlayerInfo,
    TrackedChampion,
)


def _player(cid: str, team: str, role: str, lv: int = 5, is_dead: bool = False, is_active: bool = False, has_flash: bool = True) -> PlayerInfo:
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
        has_flash=has_flash,
    )


def _base_game(game_time: float = 205.0, ally_mid_cid: str = "Viktor", has_flash: bool = True, enemy_jg_dead: bool = False) -> GameState:
    return GameState(
        game_time=game_time,
        ally_team="ORDER",
        players=[
            _player("Renekton", "ORDER", "TOP", 5),
            _player("Vi", "ORDER", "JUNGLE", 4),
            _player(ally_mid_cid, "ORDER", "MIDDLE", 5, is_active=True, has_flash=has_flash),
            _player("Jinx", "ORDER", "BOTTOM", 4),
            _player("Thresh", "ORDER", "UTILITY", 4),
            _player("Darius", "CHAOS", "TOP", 5),
            _player("LeeSin", "CHAOS", "JUNGLE", 4, is_dead=enemy_jg_dead),
            _player("Syndra", "CHAOS", "MIDDLE", 5),
            _player("Kaisa", "CHAOS", "BOTTOM", 4),
            _player("Nautilus", "CHAOS", "UTILITY", 4),
        ],
    )


def test_enemy_jg_fog_top_raises_gank_risk_and_leans_bot() -> None:
    gs = _base_game(game_time=205.0, ally_mid_cid="Viktor", has_flash=True)
    mm = MinimapSnapshot(
        game_time=205.0,
        champions={
            "Viktor": TrackedChampion("Viktor", "维克托", "ORDER", "MIDDLE", visible=True, x=0.58, y=0.42),
            "LeeSin": TrackedChampion(
                "LeeSin", "盲僧", "CHAOS", "JUNGLE",
                visible=False, last_seen_x=0.40, last_seen_y=0.30, last_seen_time=190.0,
            ),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.84, y=0.86),
        },
        waves=LaneWavePositions(top=0.5, mid=0.65, bot=0.5),
    )
    res = evaluate_gank_risk(gs, mm)
    assert res.probability >= 60.0
    assert res.level in ("HIGH", "CRITICAL")
    assert res.lean_side == "BOT"
    assert res.primary_threat is not None and "盲僧" in res.primary_threat


def test_enemy_jg_spotted_far_bot_is_low_risk() -> None:
    gs = _base_game(game_time=240.0, ally_mid_cid="Ahri")
    mm = MinimapSnapshot(
        game_time=240.0,
        champions={
            "Ahri": TrackedChampion("Ahri", "阿狸", "ORDER", "MIDDLE", visible=True, x=0.52, y=0.48),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.88, y=0.88),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.86, y=0.86),
        },
        waves=LaneWavePositions(top=0.5, mid=0.52, bot=0.5),
    )
    res = evaluate_gank_risk(gs, mm)
    assert res.probability < 25.0
    assert res.level == "LOW"


def test_no_flash_and_immobile_increases_risk() -> None:
    mm_viktor = MinimapSnapshot(
        game_time=210.0,
        champions={
            "Viktor": TrackedChampion("Viktor", "维克托", "ORDER", "MIDDLE", visible=True, x=0.55, y=0.45),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=False, last_seen_x=0.38, last_seen_y=0.30, last_seen_time=196.0),
        },
        waves=LaneWavePositions(mid=0.60),
    )
    mm_ahri = MinimapSnapshot(
        game_time=210.0,
        champions={
            "Ahri": TrackedChampion("Ahri", "阿狸", "ORDER", "MIDDLE", visible=True, x=0.55, y=0.45),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=False, last_seen_x=0.38, last_seen_y=0.30, last_seen_time=196.0),
        },
        waves=LaneWavePositions(mid=0.60),
    )
    risk_no_flash = evaluate_gank_risk(_base_game(210.0, "Viktor", has_flash=False), mm_viktor)
    risk_mobile = evaluate_gank_risk(_base_game(210.0, "Ahri", has_flash=True), mm_ahri)
    assert risk_no_flash.probability > risk_mobile.probability


def test_dead_enemy_jg_drops_risk() -> None:
    gs = _base_game(game_time=260.0, ally_mid_cid="Ahri", enemy_jg_dead=True)
    mm = MinimapSnapshot(
        game_time=260.0,
        champions={
            "Ahri": TrackedChampion("Ahri", "阿狸", "ORDER", "MIDDLE", visible=True, x=0.60, y=0.40),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=False, is_dead=True),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.84, y=0.86),
        },
        waves=LaneWavePositions(mid=0.65),
    )
    res = evaluate_gank_risk(gs, mm)
    assert res.level == "LOW"


def test_spotted_far_enemy_jg_stays_low_even_without_flash_or_brief_flicker() -> None:
    # Even when immobile Viktor has NO Flash and is pushed deep, LeeSin visible Top Lane MUST stay LOW!
    gs = _base_game(game_time=420.0, ally_mid_cid="Viktor", has_flash=False)
    mm_vis_top = MinimapSnapshot(
        game_time=420.0,
        champions={
            "Viktor": TrackedChampion("Viktor", "维克托", "ORDER", "MIDDLE", visible=True, x=0.62, y=0.38),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.14, y=0.16, zone="TOP_LANE"),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.84, y=0.86, zone="BOT_LANE"),
        },
        waves=LaneWavePositions(mid=0.70),
    )
    res_vis = evaluate_gank_risk(gs, mm_vis_top)
    assert res_vis.level == "LOW"
    assert res_vis.probability <= 22.0
    assert res_vis.primary_threat is None
    assert any("已在上路露头" in f for f in res_vis.factors)
    assert "露头" in res_vis.callout

    # Brief 3s CV flicker after being spotted in Enemy Base MUST NOT spike or say '预计8s从下河道抵达'!
    mm_flicker = MinimapSnapshot(
        game_time=423.0,
        champions={
            "Viktor": TrackedChampion("Viktor", "维克托", "ORDER", "MIDDLE", visible=True, x=0.60, y=0.40),
            "LeeSin": TrackedChampion(
                "LeeSin", "盲僧", "CHAOS", "JUNGLE",
                visible=False, last_seen_x=0.84, last_seen_y=0.18, last_seen_time=420.0, zone="ENEMY_BASE",
            ),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.84, y=0.86, zone="BOT_LANE"),
        },
        waves=LaneWavePositions(mid=0.65),
    )
    res_fl = evaluate_gank_risk(_base_game(423.0, "Viktor", has_flash=False), mm_flicker)
    assert res_fl.level == "LOW"
    assert res_fl.probability <= 22.0
    assert not any("预计" in f for f in res_fl.factors)


def test_visible_enemy_jg_near_mid_says_spotted_not_unknown() -> None:
    gs = _base_game(game_time=300.0, ally_mid_cid="Viktor", has_flash=True)
    mm_near = MinimapSnapshot(
        game_time=300.0,
        champions={
            "Viktor": TrackedChampion("Viktor", "维克托", "ORDER", "MIDDLE", visible=True, x=0.55, y=0.45),
            "LeeSin": TrackedChampion("LeeSin", "盲僧", "CHAOS", "JUNGLE", visible=True, x=0.44, y=0.36, zone="TOP_RIVER"),
            "Nautilus": TrackedChampion("Nautilus", "泰坦", "CHAOS", "UTILITY", visible=True, x=0.84, y=0.86, zone="BOT_LANE"),
        },
        waves=LaneWavePositions(mid=0.58),
    )
    res = evaluate_gank_risk(gs, mm_near)
    assert res.level in ("HIGH", "CRITICAL")
    assert "露头" in res.callout
    assert "动向不明" not in res.callout


def test_negative_kda_enemy_jg_not_flagged_as_fed_threat() -> None:
    from lol_coach.engine.battlefield_adapter import BattlefieldAdapter
    from lol_coach.models import TabScoreboardSnapshot, WaveClockState

    gs = _base_game(game_time=1560.0, ally_mid_cid="Pantheon")
    ejg = gs.get_by_role("CHAOS", "JUNGLE")
    assert ejg is not None
    ejg.kills, ejg.deaths, ejg.completed_items = 6, 7, 2
    wc = WaveClockState(1560.0, 48, False, False, 10.0, 15.0, "LATE_GAME")
    sb = TabScoreboardSnapshot(game_time=1560.0, lane_diffs={"MIDDLE": 5.0}, team_power_diff=6.0)
    bf = BattlefieldAdapter().evaluate(gs, wc, win_probability=60.0, scoreboard=sb)
    assert bf.fed_enemy_label == ""
