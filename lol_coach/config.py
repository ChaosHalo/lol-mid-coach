from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class MinimapROI:
    left: int = 1640
    top: int = 800
    width: int = 280
    height: int = 280

    def to_mss_region(self) -> Dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }


@dataclass
class CaptureConfig:
    monitor_index: int = 1
    minimap_roi: MinimapROI = field(default_factory=MinimapROI)
    ability_bar_roi: MinimapROI = field(
        default_factory=lambda: MinimapROI(left=762, top=972, width=292, height=48)
    )
    teammates_hud_roi: MinimapROI = field(
        default_factory=lambda: MinimapROI(left=1636, top=715, width=278, height=78)
    )
    hud_scan_enabled: bool = True
    fps: float = 8.0


@dataclass
class LiveAPIConfig:
    base_url: str = "https://127.0.0.1:2999"
    poll_interval_sec: float = 0.5
    timeout_sec: float = 0.8


@dataclass
class VisionConfig:
    use_ddragon_icons: bool = True
    use_yolo_minimap: bool = True
    icon_cache_dir: str = "assets/champions"
    min_match_confidence: float = 0.42
    memory_timeout_sec: float = 45.0


@dataclass
class VoiceConfig:
    enabled: bool = True
    backend: str = "windows_sapi"  # windows_sapi | console | disabled
    rate: int = 2  # -10..10 for Windows SAPI
    volume: int = 90  # 0..100
    global_cooldown_sec: float = 5.5
    category_cooldowns: Dict[str, float] = field(
        default_factory=lambda: {
            "gank": 10.0,
            "wave": 16.0,
            "roam": 18.0,
            "objective": 25.0,
        }
    )


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765


@dataclass
class PlayerConfig:
    preferred_role: str = "MIDDLE"
    default_side: str = "ORDER"  # ORDER (Blue / bottom-left) or CHAOS (Red / top-right)
    favorite_champions: List[str] = field(default_factory=lambda: ["Kled", "Galio", "Pantheon"])
    demo_champion: str = "Pantheon"


@dataclass
class UpdateConfig:
    enabled: bool = True
    policy: str = "scheduled_notify"  # manual | scheduled_notify | scheduled_auto_idle
    check_interval_min: int = 30      # Periodic check interval in minutes (5..1440)
    auto_check_on_startup: bool = True
    github_repo: str = ""  # e.g. "ChaosHalo/lol-mid-coach"
    github_branch: str = "main"
    manifest_url: str = ""  # Optional custom URL (overrides github_repo if set)
    mirror_prefixes: List[str] = field(
        default_factory=lambda: [
            "",
            "https://gh-proxy.com/",
            "https://mirror.ghproxy.com/",
        ]
    )
    timeout_sec: float = 8.0


@dataclass
class LLMConfig:
    enabled: bool = False
    provider: str = "gemini"  # gemini | qwen | deepseek | zhipu | doubao | openai | ollama | custom
    api_key: str = ""
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    model: str = "gemini-3.5-flash-lite"
    thinking_level: str = "low"          # auto | low | medium | high (for Gemini 4 Neon/Carbon/Hydrogen/3.x)
    fallback_model: str = ""             # Optional fallback model when primary hits 503/429
    send_screenshot: bool = True         # Send compressed main-screen crop to vision models
    opening_plan_enabled: bool = True    # Generate 1x 0:00 matchup playbook per match
    auto_interval_sec: float = 35.0      # Periodic slow-brain analysis (0 = manual button only)
    voice_announce: bool = True          # Read short AI priority callout aloud
    timeout_sec: float = 28.0


@dataclass
class OverlayConfig:
    enabled: bool = False          # Default OFF; one-click toggle in dashboard
    show_minimap_guide: bool = True
    show_top_banner: bool = True
    show_wards: bool = True
    show_move_path: bool = True
    banner_top_offset: int = 18


@dataclass
class EvolutionConfig:
    auto_evolve_after_match: bool = True
    min_match_sec: float = 180.0


@dataclass
class AppConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    live_api: LiveAPIConfig = field(default_factory=LiveAPIConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    player: PlayerConfig = field(default_factory=PlayerConfig)
    update: UpdateConfig = field(default_factory=UpdateConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "AppConfig":
        cap_raw = dict(raw.get("capture", {}))
        roi_raw = cap_raw.pop("minimap_roi", {})
        ability_raw = cap_raw.pop("ability_bar_roi", None)
        teammates_raw = cap_raw.pop("teammates_hud_roi", None)
        capture = CaptureConfig(
            minimap_roi=MinimapROI(**roi_raw) if roi_raw else MinimapROI(),
            ability_bar_roi=MinimapROI(**ability_raw) if ability_raw else MinimapROI(left=762, top=972, width=292, height=48),
            teammates_hud_roi=MinimapROI(**teammates_raw) if teammates_raw else MinimapROI(left=1636, top=715, width=278, height=78),
            **cap_raw,
        )
        live_api = LiveAPIConfig(**raw.get("live_api", {}))
        vision = VisionConfig(**raw.get("vision", {}))
        voice = VoiceConfig(**raw.get("voice", {}))
        server = ServerConfig(**raw.get("server", {}))
        player = PlayerConfig(**raw.get("player", {}))
        update = UpdateConfig(**raw.get("update", {}))
        llm = LLMConfig(**raw.get("llm", {}))
        overlay = OverlayConfig(**raw.get("overlay", {}))
        evolution = EvolutionConfig(**raw.get("evolution", {}))
        return cls(
            capture=capture,
            live_api=live_api,
            vision=vision,
            voice=voice,
            server=server,
            player=player,
            update=update,
            llm=llm,
            overlay=overlay,
            evolution=evolution,
        )

    @classmethod
    def load(cls, path: Path) -> "AppConfig":
        cfg = cls()
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            cfg = cls.from_dict(data)
        # Load local-only API key from git-ignored secrets.local.json next to config.json
        secrets_path = path.parent / "secrets.local.json"
        if secrets_path.exists():
            try:
                sec = json.loads(secrets_path.read_text(encoding="utf-8"))
                if isinstance(sec, dict) and sec.get("llm_api_key") and not cfg.llm.api_key:
                    cfg.llm.api_key = str(sec["llm_api_key"])
            except Exception:
                pass
        return cfg

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = self.to_dict()
        # Keep config.json 100% secret-free (safe even if tracked in Git); persist key only in secrets.local.json
        api_key = str((raw.get("llm") or {}).get("api_key") or "").strip()
        if "llm" in raw:
            raw["llm"]["api_key"] = ""
        path.write_text(
            json.dumps(raw, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        secrets_path = path.parent / "secrets.local.json"
        if api_key:
            secrets_path.write_text(
                json.dumps({"llm_api_key": api_key}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        elif secrets_path.exists():
            secrets_path.write_text(json.dumps({"llm_api_key": ""}, indent=2), encoding="utf-8")
