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
