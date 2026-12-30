from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

from lol_coach.models import EnemyFlashTimer, GameState, PlayerInfo, VoiceAlert

FLASH_BASE_COOLDOWN = 300.0
FLASH_SOON_THRESHOLD = 30.0

ROLE_ORDER = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
ROLE_ZH = {
    "TOP": "上单",
    "JUNGLE": "打野",
    "MIDDLE": "中单",
    "BOTTOM": "下路",
    "UTILITY": "辅助",
}
ROLE_HOTKEY = {
    "TOP": "Alt+1",
    "JUNGLE": "Alt+2",
    "MIDDLE": "Alt+3",
    "BOTTOM": "Alt+4",
    "UTILITY": "Alt+5",
}


def format_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60:02d}:{s % 60:02d}"


class EnemyFlashTracker:
    """Tracks manually marked enemy Flash cooldowns and fires alerts when Flash is almost back up."""

    def __init__(self, soon_threshold_sec: float = FLASH_SOON_THRESHOLD) -> None:
        self.soon_threshold_sec = soon_threshold_sec
        self._lock = threading.Lock()
        self._match_sig: str = ""
        # Keyed by canonical role ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")
        self._records: Dict[str, Dict[str, object]] = {}
        self._last_game_time: float = 0.0
        self._last_enemies_by_role: Dict[str, PlayerInfo] = {}

    def reset(self) -> None:
        with self._lock:
            self._records.clear()
            self._match_sig = ""
            self._last_enemies_by_role.clear()

    def mark_used(
        self,
        role: str,
        game_time: Optional[float] = None,
        cooldown_sec: Optional[float] = None,
        used_ago_sec: float = 0.0,
    ) -> Optional[EnemyFlashTimer]:
        """Record that the enemy in `role` just used Flash (auto-adjusts CD for Lucidity Boots from Tab)."""
        role_key = role.strip().upper()
        if role_key not in ROLE_ORDER:
            return None
        with self._lock:
            t = self._last_game_time if game_time is None else float(game_time)
            used_at = max(0.0, t - max(0.0, float(used_ago_sec)))
            enemy = self._last_enemies_by_role.get(role_key)
            if cooldown_sec is None:
                # Auto-deduct Summoner Spell Haste from Lucidity Boots (+10 haste -> ~273s)
                haste = 10.0 if (enemy is not None and enemy.has_lucidity_boots) else 0.0
                cd = round(FLASH_BASE_COOLDOWN / (1.0 + haste / 100.0), 1)
            else:
                cd = max(30.0, float(cooldown_sec))
            ready_at = used_at + cd
            self._records[role_key] = {
                "used_at": used_at,
                "ready_at": ready_at,
                "cooldown_total": cd,
                "warned_soon": False,
                "warned_ready": False,
            }
            if enemy is None:
                return None
            return self._build_item(enemy, role_key, t)

    def clear_timer(self, role: str) -> bool:
        """Reset a role's Flash timer back to READY (e.g. accidental misclick)."""
        role_key = role.strip().upper()
        with self._lock:
            return self._records.pop(role_key, None) is not None

    def adjust_cooldown(self, role: str, delta_sec: float) -> bool:
        """Adjust remaining Flash cooldown (e.g., -40s if enemy has Lucidity Boots / Cosmic Insight)."""
        role_key = role.strip().upper()
        with self._lock:
            rec = self._records.get(role_key)
            if not rec:
                return False
            new_ready = max(self._last_game_time + 1.0, float(rec["ready_at"]) + float(delta_sec))
            rec["ready_at"] = new_ready
            rec["cooldown_total"] = max(30.0, new_ready - float(rec["used_at"]))
            return True

    def update(self, game_state: GameState) -> Tuple[List[EnemyFlashTimer], List[VoiceAlert]]:
        """Update timers against current game_time and return (timers_list, triggered_alerts)."""
        t = float(game_state.game_time)
        enemies = game_state.enemies()
        sig = f"{game_state.source}|{game_state.ally_team}|" + ",".join(
            sorted(f"{p.role}:{p.champ_id}" for p in enemies)
        )

        alerts: List[VoiceAlert] = []
        timers: List[EnemyFlashTimer] = []

        with self._lock:
            if sig != self._match_sig:
                self._records.clear()
                self._match_sig = sig
            # In Demo mode when scenario loops backward in time, clear stale future timers cleanly
            if t + 10.0 < self._last_game_time:
                self._records.clear()

            self._last_game_time = t
            by_role: Dict[str, PlayerInfo] = {}
            for p in enemies:
                if p.role in ROLE_ORDER and p.role not in by_role:
                    by_role[p.role] = p
            self._last_enemies_by_role = by_role

            for role_key in ROLE_ORDER:
                enemy = by_role.get(role_key)
                if enemy is None:
                    continue

                rec = self._records.get(role_key)
                if rec is not None:
                    rem = float(rec["ready_at"]) - t
                    role_zh = ROLE_ZH[role_key]
                    if rem <= 0.0:
                        if not rec.get("warned_ready"):
                            rec["warned_ready"] = True
                            alerts.append(
                                VoiceAlert(
                                    category="flash",
                                    priority=78,
                                    text=f"注意，敌方{role_zh}{enemy.zh_name}闪现已经转好",
                                    game_time=t,
                                )
                            )
                        del self._records[role_key]
                    elif rem <= self.soon_threshold_sec and not rec.get("warned_soon"):
                        rec["warned_soon"] = True
                        alerts.append(
                            VoiceAlert(
                                category="flash",
                                priority=84,
                                text=f"敌方{role_zh}{enemy.zh_name}闪现还有{int(round(rem))}秒转好，抓紧最后无闪窗口",
                                game_time=t,
                            )
                        )

                timers.append(self._build_item(enemy, role_key, t))

        return timers, alerts

    def _build_item(self, enemy: PlayerInfo, role_key: str, t: float) -> EnemyFlashTimer:
        role_zh = ROLE_ZH.get(role_key, role_key)
        hotkey = ROLE_HOTKEY.get(role_key, "")
        hints: List[str] = []
        if enemy.has_lucidity_boots:
            hints.append("明朗鞋273s")
        if enemy.has_inspiration_tree:
            hints.append("启迪系")
        cd_hint = "+".join(hints)

        if not enemy.has_flash:
            return EnemyFlashTimer(
                champ_id=enemy.champ_id,
                zh_name=enemy.zh_name,
                role=role_key,
                role_zh=role_zh,
                has_flash=False,
                status="NO_FLASH",
                hotkey=hotkey,
                cd_hint=cd_hint,
            )

        rec = self._records.get(role_key)
        if rec is None:
            return EnemyFlashTimer(
                champ_id=enemy.champ_id,
                zh_name=enemy.zh_name,
                role=role_key,
                role_zh=role_zh,
                has_flash=True,
                status="READY",
                hotkey=hotkey,
                cd_hint=cd_hint,
            )

        rem = max(0.0, float(rec["ready_at"]) - t)
        status = "SOON_READY" if rem <= self.soon_threshold_sec else "ON_COOLDOWN"
        return EnemyFlashTimer(
            champ_id=enemy.champ_id,
            zh_name=enemy.zh_name,
            role=role_key,
            role_zh=role_zh,
            has_flash=True,
            status=status,
            used_at=round(float(rec["used_at"]), 1),
            ready_at=round(float(rec["ready_at"]), 1),
            remaining_sec=round(rem, 1),
            cooldown_total=float(rec["cooldown_total"]),
            hotkey=hotkey,
            cd_hint=cd_hint,
        )
