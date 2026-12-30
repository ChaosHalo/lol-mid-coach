from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import requests
import urllib3

from lol_coach.config import LiveAPIConfig
from lol_coach.data.champions import get_champion_profile, normalize_champ_id
from lol_coach.models import ActivePlayerVitals, GameState, PlayerInfo

# Riot's local Live Client Data API uses a self-signed cert on 127.0.0.1:2999.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)

STANDARD_ROLES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")


def _normalize_role(raw_pos: str) -> str:
    pos = (raw_pos or "").strip().upper()
    mapping = {
        "TOP": "TOP",
        "JUNGLE": "JUNGLE",
        "MIDDLE": "MIDDLE",
        "MID": "MIDDLE",
        "BOTTOM": "BOTTOM",
        "BOT": "BOTTOM",
        "ADC": "BOTTOM",
        "UTILITY": "UTILITY",
        "SUPPORT": "UTILITY",
        "SUP": "UTILITY",
    }
    return mapping.get(pos, "UNKNOWN")


def _infer_missing_roles(players: List[PlayerInfo]) -> None:
    """Fill in UNKNOWN roles per team using summoner spells (Smite) and champion role priors."""
    by_team: Dict[str, List[PlayerInfo]] = {}
    for p in players:
        by_team.setdefault(p.team, []).append(p)

    for team_players in by_team.values():
        taken = {p.role for p in team_players if p.role in STANDARD_ROLES}
        unassigned = [p for p in team_players if p.role not in STANDARD_ROLES]
        if not unassigned:
            continue

        # 1) Smite strongly identifies JUNGLE
        if "JUNGLE" not in taken:
            for p in list(unassigned):
                spells_joined = " ".join(p.summoner_spells).lower()
                if "smite" in spells_joined or "惩戒" in spells_joined:
                    p.role = "JUNGLE"
                    taken.add("JUNGLE")
                    unassigned.remove(p)
                    break

        # 2) Assign remaining roles by champion primary/secondary role affinity
        for p in list(unassigned):
            prof = get_champion_profile(p.champ_id)
            for candidate_role in prof.roles:
                if candidate_role in STANDARD_ROLES and candidate_role not in taken:
                    p.role = candidate_role
                    taken.add(candidate_role)
                    unassigned.remove(p)
                    break

        # 3) Fallback to any remaining standard roles
        remaining_roles = [r for r in STANDARD_ROLES if r not in taken]
        for p, r in zip(unassigned, remaining_roles):
            p.role = r


class LiveClientAPIClient:
    """Polls Riot's official local Live Client Data API (https://127.0.0.1:2999)."""

    def __init__(self, config: LiveAPIConfig) -> None:
        self.config = config
        self._session = requests.Session()
        self._session.verify = False
        self._session.trust_env = False  # Never route localhost:2999 through system HTTP proxy

    def poll(self) -> Optional[GameState]:
        url = f"{self.config.base_url.rstrip('/')}/liveclientdata/allgamedata"
        try:
            resp = self._session.get(url, timeout=self.config.timeout_sec)
            if resp.status_code != 200:
                return None
            payload = resp.json()
            return self.parse_allgamedata(payload)
        except requests.RequestException:
            return None
        except Exception as exc:
            logger.debug("Live API parse error: %s", exc)
            return None

    @staticmethod
    def parse_allgamedata(payload: Dict[str, Any]) -> GameState:
        game_data = payload.get("gameData", {})
        game_time = float(game_data.get("gameTime", 0.0))

        active_raw = payload.get("activePlayer", {}) or {}
        active_name = str(
            active_raw.get("riotId")
            or active_raw.get("summonerName")
            or ""
        ).strip()
        active_short = active_name.split("#")[0].lower() if active_name else ""

        stats_raw = active_raw.get("championStats", {}) or {}
        abilities_raw = active_raw.get("abilities", {}) or {}
        ability_levels: Dict[str, int] = {}
        ability_names: Dict[str, str] = {}
        for slot in ("Q", "W", "E", "R"):
            ab = abilities_raw.get(slot) or {}
            ability_levels[slot] = int(ab.get("abilityLevel", 0) or 0)
            ab_name = str(ab.get("displayName") or slot)
            ability_names[slot] = ab_name

        active_spells = active_raw.get("summonerSpells", {}) or {}
        spell_d = str(
            ((active_spells.get("summonerSpellOne") or {}).get("displayName"))
            or ((active_spells.get("summonerSpellOne") or {}).get("rawDisplayName"))
            or ""
        )
        spell_f = str(
            ((active_spells.get("summonerSpellTwo") or {}).get("displayName"))
            or ((active_spells.get("summonerSpellTwo") or {}).get("rawDisplayName"))
            or ""
        )

        vitals = ActivePlayerVitals(
            level=int(active_raw.get("level", 1) or 1),
            current_gold=float(active_raw.get("currentGold", 0.0) or 0.0),
            current_health=float(stats_raw.get("currentHealth", 600.0) or 600.0),
            max_health=float(stats_raw.get("maxHealth", 600.0) or 600.0),
            resource_value=float(stats_raw.get("resourceValue", 350.0) or 350.0),
            resource_max=float(stats_raw.get("resourceMax", 350.0) or 350.0),
            resource_type=str(stats_raw.get("resourceType", "MANA") or "MANA"),
            ability_levels=ability_levels,
            ability_names=ability_names,
            summoner_d=spell_d or "Flash",
            summoner_f=spell_f or "Ignite",
        )

        players: List[PlayerInfo] = []
        ally_team = "ORDER"

        for p_raw in payload.get("allPlayers", []) or []:
            sname = str(p_raw.get("riotId") or p_raw.get("summonerName") or "").strip()
            sname_short = sname.split("#")[0].lower() if sname else ""
            # Prefer Riot's locale-independent rawChampionName (e.g. game_character_displayname_Zoe)
            # because CN client championName returns full Chinese titles like "暮光星灵".
            raw_internal = str(p_raw.get("rawChampionName") or "")
            display_name = str(p_raw.get("championName") or "")
            raw_champ = raw_internal or display_name
            if "displayname_" in raw_champ:
                raw_champ = raw_champ.split("displayname_")[-1]

            team = str(p_raw.get("team", "ORDER")).upper()
            role = _normalize_role(str(p_raw.get("position", "")))
            cid = normalize_champ_id(raw_champ)
            prof = get_champion_profile(cid, role_hint=role)
            zh_label = prof.zh_name if prof.zh_name != prof.champ_id else (display_name or prof.zh_name)

            spells_obj = p_raw.get("summonerSpells", {}) or {}
            spells: List[str] = []
            for key in ("summonerSpellOne", "summonerSpellTwo"):
                s_item = spells_obj.get(key) or {}
                dname = str(s_item.get("displayName") or s_item.get("rawDisplayName") or "")
                if dname:
                    spells.append(dname)
            spells_lower = " ".join(spells).lower()
            has_flash = ("flash" in spells_lower) or ("闪现" in spells_lower)
            has_tp = ("teleport" in spells_lower) or ("传送" in spells_lower)

            scores = p_raw.get("scores", {}) or {}
            is_active = bool(active_short and sname_short == active_short)
            if is_active:
                ally_team = team
                # Riot's live API puts summonerSpells on allPlayers rather than activePlayer
                if not spell_d and len(spells) >= 1:
                    vitals.summoner_d = spells[0]
                if not spell_f and len(spells) >= 2:
                    vitals.summoner_f = spells[1]

            player_lv = vitals.level if (is_active and vitals.level > 0) else int(p_raw.get("level", 1) or 1)
            players.append(
                PlayerInfo(
                    summoner_name=sname,
                    champion_name=display_name or raw_champ,
                    champ_id=prof.champ_id,
                    zh_name=zh_label,
                    team=team,
                    role=role,
                    level=player_lv,
                    is_dead=bool(p_raw.get("isDead", False)),
                    respawn_timer=float(p_raw.get("respawnTimer", 0.0) or 0.0),
                    cs=int(scores.get("creepScore", 0) or 0),
                    kills=int(scores.get("kills", 0) or 0),
                    deaths=int(scores.get("deaths", 0) or 0),
                    assists=int(scores.get("assists", 0) or 0),
                    summoner_spells=spells,
                    is_active_player=is_active,
                    has_flash=has_flash,
                    has_teleport=has_tp,
                )
            )

        _infer_missing_roles(players)

        # Parse objective timers from game events
        events_raw = (payload.get("events", {}) or {}).get("Events", []) or []
        next_drake = 300.0  # 5:00 first dragon
        next_grubs = 360.0  # 6:00 first Voidgrubs
        for ev in events_raw:
            ev_name = str(ev.get("EventName", ""))
            ev_time = float(ev.get("EventTime", 0.0) or 0.0)
            if ev_name == "DragonKill":
                next_drake = ev_time + 300.0
            elif ev_name in ("HordeKill", "HeraldKill"):
                next_grubs = ev_time + 240.0

        return GameState(
            game_time=game_time,
            ally_team=ally_team,
            players=players,
            active_vitals=vitals,
            source="live",
            connected=True,
            next_drake_time=next_drake,
            next_grubs_time=next_grubs,
            recent_events=events_raw[-12:],
        )
