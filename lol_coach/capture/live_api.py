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

# Trinkets, consumables, starter/support-quest items, boots & common mid-tier components
_TRINKET_IDS = {3340, 3363, 3364, 3513}
_STARTER_OR_CONSUMABLE_IDS = {
    1054, 1055, 1056, 1082, 1083, 1101, 1102, 1103, 1104,
    2003, 2031, 2033, 2055, 2138, 2139, 2140, 3865, 3866, 3867,
}
_BOOT_IDS = {1001, 2422, 3006, 3009, 3020, 3047, 3111, 3117, 3158, 3010}
_MID_COMPONENT_IDS = {
    1011, 1026, 1027, 1028, 1029, 1031, 1033, 1036, 1037, 1038, 1042, 1043,
    1052, 1053, 1057, 1058, 2015, 2020, 2021, 2022, 2420, 2421, 3024, 3044,
    3051, 3057, 3066, 3067, 3070, 3076, 3077, 3082, 3086, 3105, 3108, 3113,
    3114, 3123, 3133, 3134, 3140, 3144, 3145, 3147, 3155, 3191, 3211, 3801,
    3802, 3803, 3916, 4630, 4632, 4642, 6029, 6660, 6670, 6690,
}
_DEFENSIVE_ACTIVE_IDS = {3157, 3026, 3102, 3814, 3139, 2420}
_LUCIDITY_BOOTS_ID = 3158
_CONTROL_WARD_ID = 2055


def _is_completed_legendary(item_id: int, consumable: bool, slot: int) -> bool:
    if consumable or slot == 6 or item_id <= 0:
        return False
    if item_id in _TRINKET_IDS or item_id in _STARTER_OR_CONSUMABLE_IDS or item_id in _BOOT_IDS:
        return False
    if item_id in _MID_COMPONENT_IDS:
        return False
    return item_id >= 2500


def _compute_player_power(
    level: int,
    completed_items: int,
    kills: int,
    deaths: int,
    assists: int,
    cs: int,
) -> float:
    """Composite combat power index combining level, completed item spikes, KDA, and farm."""
    return round(
        level * 2.2
        + completed_items * 4.5
        + kills * 1.15
        + assists * 0.45
        - deaths * 0.85
        + cs * 0.045,
        2,
    )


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
            if not isinstance(payload, dict) or payload.get("errorCode"):
                return None
            if not (payload.get("allPlayers") or []):
                return None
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
        active_riot_id = str(active_raw.get("riotId") or "").strip().lower()
        active_game_name = str(active_raw.get("riotIdGameName") or "").strip().lower()
        active_sum_name = str(active_raw.get("summonerName") or "").strip().lower()
        active_name = active_riot_id or active_game_name or active_sum_name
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
            p_riot_id = str(p_raw.get("riotId") or "").strip()
            p_game_name = str(p_raw.get("riotIdGameName") or "").strip()
            p_sum_name = str(p_raw.get("summonerName") or "").strip()
            sname = p_riot_id or p_sum_name or p_game_name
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

            # Parse Tab Scoreboard items & runes!
            items_raw = p_raw.get("items", []) or []
            item_names: List[str] = []
            item_ids: List[int] = []
            completed_cnt = 0
            has_lucidity = False
            has_defensive = False
            has_cward = False
            for it in items_raw:
                if not isinstance(it, dict):
                    continue
                iid = int(it.get("itemID", 0) or 0)
                slot = int(it.get("slot", 0) or 0)
                consumable = bool(it.get("consumable", False))
                it_name = str(it.get("displayName") or "").strip()
                if iid > 0:
                    item_ids.append(iid)
                if iid == _LUCIDITY_BOOTS_ID:
                    has_lucidity = True
                if iid in _DEFENSIVE_ACTIVE_IDS:
                    has_defensive = True
                if iid == _CONTROL_WARD_ID:
                    has_cward = True
                if _is_completed_legendary(iid, consumable, slot):
                    completed_cnt += 1
                if it_name and slot != 6 and not consumable and iid not in _TRINKET_IDS:
                    item_names.append(it_name)

            runes_raw = p_raw.get("runes", {}) or {}
            keystone = str(((runes_raw.get("keystone") or {}).get("displayName")) or "").strip()
            pri_tree_id = int(((runes_raw.get("primaryRuneTree") or {}).get("id")) or 0)
            sec_tree_id = int(((runes_raw.get("secondaryRuneTree") or {}).get("id")) or 0)
            has_insp = (pri_tree_id == 8300) or (sec_tree_id == 8300)

            scores = p_raw.get("scores", {}) or {}
            kills = int(scores.get("kills", 0) or 0)
            deaths = int(scores.get("deaths", 0) or 0)
            assists = int(scores.get("assists", 0) or 0)
            cs_val = int(scores.get("creepScore", 0) or 0)
            ward_sc = float(scores.get("wardScore", 0.0) or 0.0)

            # 3-tier exact/short name match for active player
            is_active = bool(
                (active_riot_id and p_riot_id.lower() == active_riot_id)
                or (active_game_name and p_game_name.lower() == active_game_name)
                or (active_sum_name and p_sum_name.lower() == active_sum_name)
                or (active_short and sname_short == active_short)
            )
            if is_active:
                ally_team = team
                # Riot's live API puts summonerSpells on allPlayers rather than activePlayer
                if not spell_d and len(spells) >= 1:
                    vitals.summoner_d = spells[0]
                if not spell_f and len(spells) >= 2:
                    vitals.summoner_f = spells[1]

            player_lv = vitals.level if (is_active and vitals.level > 0) else int(p_raw.get("level", 1) or 1)
            power = _compute_player_power(player_lv, completed_cnt, kills, deaths, assists, cs_val)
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
                    cs=cs_val,
                    kills=kills,
                    deaths=deaths,
                    assists=assists,
                    summoner_spells=spells,
                    is_active_player=is_active,
                    has_flash=has_flash,
                    has_teleport=has_tp,
                    is_bot=bool(p_raw.get("isBot", False)),
                    items=item_names,
                    item_ids=item_ids,
                    completed_items=completed_cnt,
                    has_lucidity_boots=has_lucidity,
                    has_defensive_active=has_defensive,
                    has_control_ward=has_cward,
                    keystone=keystone,
                    has_inspiration_tree=has_insp,
                    ward_score=ward_sc,
                    power_score=power,
                )
            )

        # Tier-4 active player fallback: if playing a solo bot/practice game and name matching failed,
        # auto-detect the sole human (non-bot) player!
        if players and not any(p.is_active_player for p in players):
            humans = [p for p in players if not p.is_bot]
            if len(humans) == 1:
                humans[0].is_active_player = True
                ally_team = humans[0].team
                if vitals.level > 0:
                    humans[0].level = vitals.level
                if not spell_d and len(humans[0].summoner_spells) >= 1:
                    vitals.summoner_d = humans[0].summoner_spells[0]
                if not spell_f and len(humans[0].summoner_spells) >= 2:
                    vitals.summoner_f = humans[0].summoner_spells[1]

        _infer_missing_roles(players)

        # Parse objective timers & exact live objective counts from Riot events
        events_raw = (payload.get("events", {}) or {}).get("Events", []) or []
        name_to_team: Dict[str, str] = {}
        for p in players:
            sn = (p.summoner_name or "").strip().lower()
            if sn:
                name_to_team[sn] = p.team
                name_to_team[sn.split("#")[0]] = p.team

        def _event_killer_team(ev_obj: Dict[str, Any]) -> Optional[str]:
            kn = str(ev_obj.get("KillerName") or "").strip().lower()
            if kn in name_to_team:
                return name_to_team[kn]
            kn_short = kn.split("#")[0]
            if kn_short in name_to_team:
                return name_to_team[kn_short]
            if "order" in kn or "t100" in kn:
                return "ORDER"
            if "chaos" in kn or "t200" in kn:
                return "CHAOS"
            return None

        next_drake = 300.0  # 5:00 first dragon
        next_grubs = 360.0  # 6:00 first Voidgrubs
        next_baron = 1200.0  # 20:00 first Baron Nashor
        baron_buff_until = {"ORDER": 0.0, "CHAOS": 0.0}
        counts = {
            "ORDER": {"towers": 0, "inhibs": 0, "dragons": 0, "barons": 0, "grubs": 0, "heralds": 0},
            "CHAOS": {"towers": 0, "inhibs": 0, "dragons": 0, "barons": 0, "grubs": 0, "heralds": 0},
        }
        for ev in events_raw:
            ev_name = str(ev.get("EventName", ""))
            ev_time = float(ev.get("EventTime", 0.0) or 0.0)
            if ev_name == "DragonKill":
                kt = _event_killer_team(ev)
                if kt in counts:
                    counts[kt]["dragons"] += 1
                # After a team reaches 4 dragons (Soul), next pit spawn is Elder Dragon (+6:00 = 360s)
                soul_claimed = max(counts["ORDER"]["dragons"], counts["CHAOS"]["dragons"]) >= 4
                next_drake = ev_time + (360.0 if soul_claimed else 300.0)
            elif ev_name == "HordeKill":
                next_grubs = ev_time + 240.0
                kt = _event_killer_team(ev)
                if kt in counts:
                    counts[kt]["grubs"] += 1
            elif ev_name == "HeraldKill":
                next_grubs = ev_time + 240.0
                kt = _event_killer_team(ev)
                if kt in counts:
                    counts[kt]["heralds"] += 1
            elif ev_name == "BaronKill":
                next_baron = ev_time + 360.0
                kt = _event_killer_team(ev)
                if kt in counts:
                    counts[kt]["barons"] += 1
                    baron_buff_until[kt] = max(baron_buff_until[kt], ev_time + 180.0)
            elif ev_name == "TurretKilled":
                t_str = str(ev.get("TurretKilled") or "")
                if "_T1_" in t_str or "Order" in t_str:
                    counts["CHAOS"]["towers"] += 1
                elif "_T2_" in t_str or "Chaos" in t_str:
                    counts["ORDER"]["towers"] += 1
                else:
                    kt = _event_killer_team(ev)
                    if kt in counts:
                        counts[kt]["towers"] += 1
            elif ev_name == "InhibKilled":
                i_str = str(ev.get("InhibKilled") or "")
                if "_T1_" in i_str or "Order" in i_str:
                    counts["CHAOS"]["inhibs"] += 1
                elif "_T2_" in i_str or "Chaos" in i_str:
                    counts["ORDER"]["inhibs"] += 1
                else:
                    kt = _event_killer_team(ev)
                    if kt in counts:
                        counts[kt]["inhibs"] += 1

        enemy_team = "CHAOS" if ally_team == "ORDER" else "ORDER"
        ac = counts.get(ally_team, counts["ORDER"])
        ec = counts.get(enemy_team, counts["CHAOS"])

        return GameState(
            game_time=game_time,
            ally_team=ally_team,
            players=players,
            active_vitals=vitals,
            source="live",
            connected=True,
            next_drake_time=next_drake,
            next_grubs_time=next_grubs,
            next_baron_time=next_baron,
            ally_baron_buff_until=baron_buff_until.get(ally_team, 0.0),
            enemy_baron_buff_until=baron_buff_until.get(enemy_team, 0.0),
            ally_towers=ac["towers"],
            enemy_towers=ec["towers"],
            ally_inhibs=ac["inhibs"],
            enemy_inhibs=ec["inhibs"],
            ally_dragons=ac["dragons"],
            enemy_dragons=ec["dragons"],
            ally_barons=ac["barons"],
            enemy_barons=ec["barons"],
            ally_grubs=ac["grubs"],
            enemy_grubs=ec["grubs"],
            ally_heralds=ac["heralds"],
            enemy_heralds=ec["heralds"],
            recent_events=events_raw[-20:],
        )
