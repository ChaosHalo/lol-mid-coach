from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ChampionProfile:
    champ_id: str  # Riot Data Dragon canonical key, e.g. "LeeSin", "Ahri"
    zh_name: str
    roles: Tuple[str, ...]
    gank_threat: float = 0.55       # 0..1 how dangerous as a ganker (JG/SUP/roamer)
    early_gank_time: float = 195.0  # seconds when first serious gank threat begins
    level6_spike: float = 0.45      # 0..1 jump in gank/kill threat at Lv6
    cc_setup: float = 0.50          # 0..1 reliability of setting up / chaining ganks
    mobility: float = 0.50          # 0..1 self-peel / escape mobility
    waveclear: float = 0.55         # 0..1 wave pushing speed
    roam_affinity: float = 0.50     # 0..1 suitability for roaming side lanes
    semi_global_ult: bool = False   # True for Pantheon / Galio / Kled / TwistedFate / Taliyah / Shen
    skirmish_power: float = 0.55    # 0..1 early 2v2 river skirmish strength
    anti_gank_turn: float = 0.45    # 0..1 survivability / 1v2 turnaround potential
    ult_verb: str = ""              # Short Chinese verb for Lv6 ult roam callout


@dataclass
class PlayerInfo:
    summoner_name: str
    champion_name: str        # Raw display name from API
    champ_id: str             # Normalized canonical key
    zh_name: str
    team: str                 # "ORDER" (Blue) or "CHAOS" (Red)
    role: str                 # "TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY", "UNKNOWN"
    level: int = 1
    is_dead: bool = False
    respawn_timer: float = 0.0
    cs: int = 0
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    summoner_spells: List[str] = field(default_factory=list)
    is_active_player: bool = False
    has_flash: bool = True
    has_teleport: bool = False
    is_bot: bool = False
    items: List[str] = field(default_factory=list)
    item_ids: List[int] = field(default_factory=list)
    completed_items: int = 0
    has_lucidity_boots: bool = False
    has_defensive_active: bool = False
    has_control_ward: bool = False
    keystone: str = ""
    has_inspiration_tree: bool = False
    ward_score: float = 0.0
    power_score: float = 0.0


@dataclass
class ActivePlayerVitals:
    level: int = 1
    current_gold: float = 500.0
    current_health: float = 600.0
    max_health: float = 600.0
    resource_value: float = 350.0
    resource_max: float = 350.0
    resource_type: str = "MANA"
    ability_levels: Dict[str, int] = field(
        default_factory=lambda: {"Q": 1, "W": 0, "E": 0, "R": 0}
    )
    ability_names: Dict[str, str] = field(default_factory=dict)
    summoner_d: str = "Flash"
    summoner_f: str = "Ignite"

    @property
    def hp_ratio(self) -> float:
        return max(0.0, min(1.0, self.current_health / self.max_health)) if self.max_health > 0 else 1.0

    @property
    def resource_ratio(self) -> float:
        if self.resource_max <= 0:
            return 1.0
        return max(0.0, min(1.0, self.resource_value / self.resource_max))


@dataclass
class AbilityCDState:
    slot: str                     # "Q" | "W" | "E" | "R" | "D" | "F"
    label: str                    # Display name (e.g. "Q", "闪现", "点燃")
    level: int = 1                # 0 = unlearned for Q/W/E/R; 1 for D/F
    ready: bool = True
    status: str = "READY"         # "READY" | "ON_COOLDOWN" | "UNLEARNED" | "UNKNOWN"
    cooldown_elapsed: float = 0.0
    estimated_remaining: float = 0.0
    confidence: float = 0.0


@dataclass
class TeammateHUDState:
    champ_id: str
    zh_name: str
    role: str
    level: int = 1
    is_dead: bool = False
    respawn_timer: float = 0.0
    hp_ratio: float = 1.0         # 0..1 measured from portrait HP bar (or 0 if dead)
    mana_ratio: float = 1.0       # 0..1 measured from portrait mana bar
    ult_ready: Optional[bool] = None  # True/False from green ult gem when Lv>=6, None if <6 or unknown
    status: str = "HEALTHY"       # "HEALTHY" | "HALF_HP" | "LOW_HP" | "IN_BASE" | "DEAD"
    status_zh: str = "状态健康"
    zone: str = "UNKNOWN"
    confidence: float = 0.0


@dataclass
class HUDSnapshot:
    game_time: float = 0.0
    abilities: Dict[str, AbilityCDState] = field(default_factory=dict)
    teammates: List[TeammateHUDState] = field(default_factory=list)
    own_ult_ready: bool = False
    own_flash_ready: bool = True
    frame_ms: float = 0.0
    ability_preview_b64: Optional[str] = None
    teammates_preview_b64: Optional[str] = None

    def get_teammates_by_roles(self, roles: Tuple[str, ...]) -> List[TeammateHUDState]:
        return [t for t in self.teammates if t.role in roles]

    def get_teammate_by_role(self, role: str) -> Optional[TeammateHUDState]:
        for t in self.teammates:
            if t.role == role:
                return t
        return None


@dataclass
class GameState:
    game_time: float
    ally_team: str = "ORDER"          # "ORDER" (Blue, bottom-left) or "CHAOS" (Red, top-right)
    players: List[PlayerInfo] = field(default_factory=list)
    active_vitals: ActivePlayerVitals = field(default_factory=ActivePlayerVitals)
    source: str = "demo"              # "live" | "video" | "demo"
    connected: bool = False
    next_drake_time: Optional[float] = 300.0
    next_grubs_time: Optional[float] = 360.0
    next_baron_time: Optional[float] = 1200.0
    ally_baron_buff_until: float = 0.0
    enemy_baron_buff_until: float = 0.0
    ally_towers: int = 0
    enemy_towers: int = 0
    ally_inhibs: int = 0
    enemy_inhibs: int = 0
    ally_dragons: int = 0
    enemy_dragons: int = 0
    ally_barons: int = 0
    enemy_barons: int = 0
    ally_grubs: int = 0
    enemy_grubs: int = 0
    ally_heralds: int = 0
    enemy_heralds: int = 0
    recent_events: List[Dict[str, Any]] = field(default_factory=list)

    def allies(self) -> List[PlayerInfo]:
        return [p for p in self.players if p.team == self.ally_team]

    def enemies(self) -> List[PlayerInfo]:
        return [p for p in self.players if p.team != self.ally_team]

    def get_by_role(self, team: str, role: str) -> Optional[PlayerInfo]:
        for p in self.players:
            if p.team == team and p.role == role:
                return p
        return None

    def active_player(self) -> Optional[PlayerInfo]:
        for p in self.players:
            if p.is_active_player:
                return p
        return self.get_by_role(self.ally_team, "MIDDLE")

    def effective_active_level(self) -> int:
        """Authoritative active player level (prefers Riot activePlayer.level in live games)."""
        ap = self.active_player()
        if self.source == "live":
            if self.active_vitals.level > 0:
                return int(self.active_vitals.level)
            return int(ap.level) if ap else 1
        if ap is not None and ap.level > 0:
            return int(ap.level)
        return max(1, int(self.active_vitals.level or 1))

    def is_ult_learned(self) -> bool:
        """True only when the active player is at least Lv.6 AND has learned R (when ability levels are known)."""
        lv = self.effective_active_level()
        if lv < 6:
            return False
        ab_lvs = self.active_vitals.ability_levels or {}
        # In live games (or whenever real ability levels were populated), require R level >= 1
        if self.source == "live" or sum(int(v or 0) for v in ab_lvs.values()) >= 2:
            return int(ab_lvs.get("R", 0) or 0) > 0
        return True

    def is_mid_late_game(self) -> bool:
        """True once turret plates fall (>=14:00) or >=3 outer towers are down (laning phase ended)."""
        return self.game_time >= 840.0 or (self.ally_towers + self.enemy_towers) >= 3

    def ally_has_baron_buff(self) -> bool:
        return self.ally_baron_buff_until > self.game_time

    def enemy_has_baron_buff(self) -> bool:
        return self.enemy_baron_buff_until > self.game_time


@dataclass
class TrackedChampion:
    champ_id: str
    zh_name: str
    team: str
    role: str
    visible: bool = False
    x: Optional[float] = None          # Normalized minimap X in [0, 1] (0=left, 1=right)
    y: Optional[float] = None          # Normalized minimap Y in [0, 1] (0=top, 1=bottom)
    last_seen_x: Optional[float] = None
    last_seen_y: Optional[float] = None
    last_seen_time: Optional[float] = None
    vx: float = 0.0                    # Normalized units / sec
    vy: float = 0.0
    confidence: float = 0.0
    is_dead: bool = False
    zone: str = "UNKNOWN"              # e.g., TOP_LANE, MID_LANE, BOT_LANE, TOP_RIVER, BOT_RIVER, TOP_JG, BOT_JG

    def missing_seconds(self, game_time: float) -> float:
        if self.is_dead:
            return 0.0
        if self.visible:
            return 0.0
        if self.last_seen_time is None:
            return max(0.0, game_time - 90.0)
        return max(0.0, game_time - self.last_seen_time)


@dataclass
class LaneWavePositions:
    """Normalized push progress for each lane from ALLY perspective:
    0.0 = near ally base/inner tower, 0.5 = center/river, 1.0 = pushed into enemy tower.
    """
    top: float = 0.5
    mid: float = 0.5
    bot: float = 0.5
    confidence: float = 0.0


@dataclass
class MinimapSnapshot:
    game_time: float
    champions: Dict[str, TrackedChampion] = field(default_factory=dict)
    waves: LaneWavePositions = field(default_factory=LaneWavePositions)
    detected_enemies: int = 0
    detected_allies: int = 0
    frame_ms: float = 0.0


@dataclass
class WaveClockState:
    game_time: float
    wave_number: int
    is_cannon_wave: bool
    next_wave_is_cannon: bool
    seconds_to_mid_clash: float
    seconds_to_next_spawn: float
    phase: str  # "PRE_MINIONS" | "EARLY_LANING" | "MID_LANING" | "MID_GAME" | "LATE_GAME"
    upcoming_objective: Optional[str] = None  # "河蟹" | "小龙" | "巢虫" | "先锋"
    seconds_to_objective: Optional[float] = None


@dataclass
class GankAssessment:
    probability: float             # 0..100
    level: str                     # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    lean_side: str                 # "TOP" | "BOT" | "CENTER"
    lean_label: str                # Human-readable Chinese instruction
    primary_threat: Optional[str]  # e.g. "敌方打野 盲僧"
    danger_radius_top: float = 0.0
    danger_radius_bot: float = 0.0
    factors: List[str] = field(default_factory=list)
    callout: str = ""


@dataclass
class WaveDecision:
    action: str                    # "HARD_PUSH" | "SLOW_PUSH" | "FREEZE_HOLD" | "CRASH_RECALL" | "CRASH_ROAM" | "PLAY_SAFE"
    label: str                     # Chinese action label
    urgency: str                   # "LOW" | "MEDIUM" | "HIGH"
    wave_number: int
    is_cannon_wave: bool
    reasons: List[str] = field(default_factory=list)
    callout: str = ""


@dataclass
class RoamOpportunity:
    lane: str                      # "TOP" | "BOT"
    lane_zh: str                   # "上路" | "下路"
    score: float                   # 0..100
    recommended: bool
    enemy_overextended: bool
    ally_jg_nearby: bool
    reasons: List[str] = field(default_factory=list)
    callout: str = ""


@dataclass
class VoiceAlert:
    category: str                  # "gank" | "wave" | "roam" | "objective"
    priority: int                  # Higher = more urgent (1..100)
    text: str
    game_time: float


@dataclass
class OpeningMatchupPlan:
    lane_plan: str = ""
    jg_warning: str = ""
    roam_target: str = ""
    gank_bias: float = 0.0        # -15..+15 tuning applied to Fast Brain gank prob
    roam_top_bias: float = 0.0    # -15..+15 tuning applied to Fast Brain TOP roam score
    roam_bot_bias: float = 0.0    # -15..+15 tuning applied to Fast Brain BOT roam score
    provider: str = ""
    model: str = ""
    latency_ms: int = 0


@dataclass
class AITacticalAdvice:
    game_time: float = 0.0
    wave_action: str = ""
    priority_call: str = ""
    reasoning: List[str] = field(default_factory=list)
    confidence: int = 0
    used_screenshot: bool = False
    provider: str = ""
    model: str = ""
    latency_ms: int = 0
    error: str = ""


@dataclass
class WardSpot:
    x: float                      # Normalized minimap X in [0, 1]
    y: float                      # Normalized minimap Y in [0, 1]
    name: str                     # e.g. "敌方F6入口眼", "上河道像素草"
    ward_type: str = "STEALTH"    # "STEALTH" (黄眼/饰品眼) | "CONTROL" (真眼/控制守卫)
    priority: int = 1             # 1 = primary, 2 = secondary
    reason: str = ""


@dataclass
class MoveGuidance:
    action_type: str              # "ROAM_TOP" | "ROAM_BOT" | "OBJECTIVE_TOP" | "OBJECTIVE_BOT" | "LEAN_TOP" | "LEAN_BOT" | "RECALL" | "HOLD_MID"
    label: str                    # Crisp Chinese movement instruction
    color: str = "cyan"           # "green" | "cyan" | "gold" | "red"
    waypoints: List[Tuple[float, float]] = field(default_factory=list)
    ult_launch_point: Optional[Tuple[float, float]] = None  # For Pantheon/Kled/Galio Lv6 R launch


@dataclass
class TacticalGuide:
    move: MoveGuidance
    wards: List[WardSpot] = field(default_factory=list)
    banner_line1: str = ""        # Ultra-short primary HUD banner line
    banner_line2: str = ""        # Secondary HUD banner line (ward / AI advice)


@dataclass
class EnemyFlashTimer:
    champ_id: str
    zh_name: str
    role: str                      # "TOP" | "JUNGLE" | "MIDDLE" | "BOTTOM" | "UTILITY"
    role_zh: str                   # "上单" | "打野" | "中单" | "下路" | "辅助"
    has_flash: bool = True         # False if enemy didn't bring Flash
    status: str = "READY"          # "READY" | "ON_COOLDOWN" | "SOON_READY" | "NO_FLASH"
    used_at: Optional[float] = None
    ready_at: Optional[float] = None
    remaining_sec: float = 0.0
    cooldown_total: float = 300.0
    hotkey: str = ""               # "Alt+1" .. "Alt+5"
    cd_hint: str = ""              # e.g. "明朗鞋273s"


@dataclass
class ScoreboardRow:
    champ_id: str
    zh_name: str
    team: str
    role: str
    role_zh: str
    level: int = 1
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    cs: int = 0
    is_dead: bool = False
    is_active_player: bool = False
    keystone: str = ""
    items: List[str] = field(default_factory=list)
    completed_items: int = 0
    has_defensive_active: bool = False
    has_lucidity_boots: bool = False
    power_score: float = 0.0


@dataclass
class TabScoreboardSnapshot:
    game_time: float = 0.0
    allies: List[ScoreboardRow] = field(default_factory=list)
    enemies: List[ScoreboardRow] = field(default_factory=list)
    lane_diffs: Dict[str, float] = field(default_factory=dict)  # TOP / JUNGLE / MIDDLE / BOTTOM
    team_power_diff: float = 0.0
    tab_captured_at: Optional[float] = None
    tab_preview_b64: Optional[str] = None


@dataclass
class AccuracyAuditSnapshot:
    gank_total: int = 0
    gank_hits: int = 0
    gank_pending: int = 0
    gank_missed: int = 0
    gank_precision_pct: Optional[float] = None
    roam_total: int = 0
    roam_hits: int = 0
    roam_pending: int = 0
    roam_hit_rate_pct: Optional[float] = None
    ai_total: int = 0
    ai_factual_ok: int = 0
    ai_factual_pct: Optional[float] = None
    ai_avg_conf: float = 0.0
    ai_avg_ms: int = 0
    lifetime_matches: int = 0
    lifetime_gank_precision_pct: Optional[float] = None
    lifetime_roam_hit_rate_pct: Optional[float] = None
    recent_events: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class BattlefieldState:
    regime: str = "EVEN_LANING"          # "SNOWBALL_PRESS" | "DEFEND_COMEBACK" | "OBJECTIVE_CONTEST" | "CHAOS_SKIRMISH" | "SPLIT_LATE" | "EVEN_LANING"
    regime_zh: str = "均势对线发育"
    regime_color: str = "cyan"           # "green" | "red" | "gold" | "purple" | "cyan"
    regime_reason: str = ""
    momentum_score: float = 0.0          # -100..+100 recent 90s battlefield tempo swing
    kills_last_90s: int = 0
    win_prob_delta_60s: float = 0.0
    carry_lane: Optional[str] = None     # "TOP" | "BOTTOM" | "JUNGLE" | "MIDDLE"
    carry_lane_zh: str = ""
    fed_enemy_label: str = ""
    gank_sensitivity_offset: float = 0.0
    roam_top_offset: float = 0.0
    roam_bot_offset: float = 0.0
    roam_threshold: float = 66.0
    wave_bias: str = "NEUTRAL"           # "PUSH_TEMPO" | "SAFE_CONTROL" | "OBJ_PRIO" | "NEUTRAL"
    self_calib_note: str = ""
    adjustments: List[str] = field(default_factory=list)
    urgent_ai_trigger: Optional[str] = None


@dataclass
class CoachSnapshot:
    timestamp: float
    game_state: GameState
    minimap: MinimapSnapshot
    wave_clock: WaveClockState
    gank: GankAssessment
    wave: WaveDecision
    roam_top: RoamOpportunity
    roam_bot: RoamOpportunity
    best_roam: Optional[RoamOpportunity] = None
    alerts_log: List[Dict[str, Any]] = field(default_factory=list)
    minimap_jpeg_b64: Optional[str] = None
    hud: Optional[HUDSnapshot] = None
    guide: Optional[TacticalGuide] = None
    enemy_flashes: List[EnemyFlashTimer] = field(default_factory=list)
    scoreboard: Optional[TabScoreboardSnapshot] = None
    opening_plan: Optional[OpeningMatchupPlan] = None
    ai_advice: Optional[AITacticalAdvice] = None
    win_probability: Optional[float] = None
    ml_model_meta: Optional[Dict[str, Any]] = None
    yolo_active: bool = False
    matchup_guide: Optional[Dict[str, Any]] = None
    accuracy_audit: Optional[AccuracyAuditSnapshot] = None
    battlefield: Optional[BattlefieldState] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
