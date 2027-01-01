from __future__ import annotations

import base64
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from lol_coach.models import (
    AbilityCDState,
    GameState,
    HUDSnapshot,
    MinimapSnapshot,
    PlayerInfo,
    TeammateHUDState,
)


# Proportional horizontal bounds (x0, x1) for Q, W, E, R, D, F inside standard LoL bottom ability bar ROI.
ABILITY_SLOT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Q": (0.010, 0.165),
    "W": (0.175, 0.330),
    "E": (0.340, 0.495),
    "R": (0.505, 0.660),
    "D": (0.700, 0.835),
    "F": (0.845, 0.985),
}

# Approximate Lv6 base Ult cooldowns (seconds) for countdown estimation when icon turns dark.
CHAMP_ULT_BASE_CD: Dict[str, float] = {
    "Pantheon": 180.0,
    "Galio": 180.0,
    "TwistedFate": 170.0,
    "Kled": 140.0,
    "Taliyah": 160.0,
    "Shen": 200.0,
    "Ahri": 130.0,
    "Syndra": 120.0,
    "Orianna": 110.0,
    "Zoe": 11.0,
}


def _spell_zh_and_cd(raw_spell: str) -> Tuple[str, float]:
    s = (raw_spell or "").lower()
    if "flash" in s or "闪现" in s:
        return "闪现", 300.0
    if "teleport" in s or "传送" in s:
        return "传送", 300.0
    if "ignite" in s or "点燃" in s or "引燃" in s:
        return "点燃", 180.0
    if "barrier" in s or "屏障" in s:
        return "屏障", 180.0
    if "exhaust" in s or "虚弱" in s:
        return "虚弱", 210.0
    if "ghost" in s or "幽灵疾步" in s or "疾跑" in s:
        return "疾跑", 210.0
    if "heal" in s or "治疗" in s:
        return "治疗", 240.0
    if "cleanse" in s or "净化" in s:
        return "净化", 210.0
    if "smite" in s or "惩戒" in s:
        return "惩戒", 90.0
    return raw_spell or "技能", 180.0


def _is_flash_spell(raw_spell: str) -> bool:
    s = (raw_spell or "").lower()
    return ("flash" in s) or ("闪现" in s)


class HUDScanner:
    """Pure-CPU OpenCV scanner for own Q/W/E/R+D/F cooldowns and 4 teammates' HP/Mana/Ult HUD."""

    def __init__(self) -> None:
        self._peak_v: Dict[str, float] = {}
        self._cd_started_at: Dict[str, Optional[float]] = {}
        self._hp_ema: Dict[str, float] = {}
        self._mana_ema: Dict[str, float] = {}
        self._match_sig: str = ""

    def reset(self) -> None:
        self._peak_v.clear()
        self._cd_started_at.clear()
        self._hp_ema.clear()
        self._mana_ema.clear()
        self._match_sig = ""

    def update(
        self,
        ability_frame: Optional[np.ndarray],
        teammates_frame: Optional[np.ndarray],
        game_state: GameState,
        minimap: MinimapSnapshot,
        include_preview: bool = True,
    ) -> HUDSnapshot:
        t0 = time.perf_counter()

        # Reset calibration state automatically if match lineup changes
        sig = f"{game_state.source}|{game_state.ally_team}|" + ",".join(
            sorted(p.champ_id for p in game_state.players)
        )
        if sig != self._match_sig:
            self.reset()
            self._match_sig = sig

        abilities = self._scan_abilities(ability_frame, game_state)
        teammates = self._scan_teammates(teammates_frame, game_state, minimap)

        own_ult_ready = bool(abilities.get("R") and abilities["R"].ready and abilities["R"].level > 0)

        # Determine real Flash readiness from whichever slot (D or F) holds Flash
        vitals = game_state.active_vitals
        own_flash_ready = True
        if _is_flash_spell(vitals.summoner_d) and "D" in abilities:
            own_flash_ready = abilities["D"].ready
        elif _is_flash_spell(vitals.summoner_f) and "F" in abilities:
            own_flash_ready = abilities["F"].ready
        else:
            active_p = game_state.active_player()
            own_flash_ready = bool(active_p.has_flash) if active_p else True

        ab_prev = self._encode_ability_preview(ability_frame) if include_preview else None
        tm_prev = self._encode_teammates_preview(teammates_frame) if include_preview else None

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return HUDSnapshot(
            game_time=game_state.game_time,
            abilities=abilities,
            teammates=teammates,
            own_ult_ready=own_ult_ready,
            own_flash_ready=own_flash_ready,
            frame_ms=elapsed_ms,
            ability_preview_b64=ab_prev,
            teammates_preview_b64=tm_prev,
        )

    def _scan_abilities(
        self,
        frame: Optional[np.ndarray],
        game_state: GameState,
    ) -> Dict[str, AbilityCDState]:
        vitals = game_state.active_vitals
        active_p = game_state.active_player()
        champ_id = active_p.champ_id if active_p else ""
        t = game_state.game_time

        d_label, d_base_cd = _spell_zh_and_cd(vitals.summoner_d)
        f_label, f_base_cd = _spell_zh_and_cd(vitals.summoner_f)

        base_cds: Dict[str, float] = {
            "Q": 8.0,
            "W": 12.0,
            "E": 14.0,
            "R": CHAMP_ULT_BASE_CD.get(champ_id, 110.0),
            "D": d_base_cd,
            "F": f_base_cd,
        }
        labels: Dict[str, str] = {
            "Q": "Q",
            "W": "W",
            "E": "E",
            "R": "R 大招",
            "D": f"D {d_label}",
            "F": f"F {f_label}",
        }

        results: Dict[str, AbilityCDState] = {}
        has_frame = frame is not None and frame.size > 0 and frame.shape[0] >= 12 and frame.shape[1] >= 60
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if has_frame else None
        h, w = (frame.shape[:2] if has_frame else (0, 0))

        for slot in ("Q", "W", "E", "R", "D", "F"):
            lv = 1 if slot in ("D", "F") else int(vitals.ability_levels.get(slot, 1 if slot == "Q" else 0))
            if slot == "R" and active_p and active_p.level < 6 and lv == 0:
                lv = 0

            if lv <= 0:
                self._cd_started_at[slot] = None
                results[slot] = AbilityCDState(
                    slot=slot,
                    label=labels[slot],
                    level=0,
                    ready=False,
                    status="UNLEARNED",
                    confidence=1.0,
                )
                continue

            if not has_frame or hsv is None:
                results[slot] = AbilityCDState(
                    slot=slot,
                    label=labels[slot],
                    level=lv,
                    ready=True,
                    status="UNKNOWN",
                    confidence=0.0,
                )
                continue

            x0_f, x1_f = ABILITY_SLOT_BOUNDS[slot]
            # Trim outer 15% of each slot to sample only the icon interior
            sx1 = int(w * x0_f)
            sx2 = int(w * x1_f)
            pad_x = max(2, int((sx2 - sx1) * 0.14))
            pad_y = max(2, int(h * 0.14))
            patch = hsv[pad_y : max(pad_y + 4, h - pad_y), sx1 + pad_x : max(sx1 + pad_x + 4, sx2 - pad_x)]

            if patch.size == 0:
                results[slot] = AbilityCDState(slot=slot, label=labels[slot], level=lv, ready=True, status="UNKNOWN")
                continue

            v_chan = patch[:, :, 2].astype(np.float32)
            s_chan = patch[:, :, 1].astype(np.float32)
            h_chan = patch[:, :, 0]
            mean_v = float(v_chan.mean())
            mean_s = float(s_chan.mean())

            # Detect LoL's dark blue/grey cooldown sweep overlay
            dark_or_cd_mask = (v_chan < 88.0) | ((h_chan >= 92) & (h_chan <= 135) & (v_chan < 145.0))
            cd_tint_ratio = float(np.count_nonzero(dark_or_cd_mask)) / float(v_chan.size)

            # Adaptive self-calibration: learn each ability icon's ready peak brightness automatically
            prev_peak = self._peak_v.get(slot, 138.0)
            if mean_v >= 95.0 and cd_tint_ratio < 0.35:
                peak_v = max(prev_peak, min(230.0, 0.7 * prev_peak + 0.3 * mean_v) if slot in self._peak_v else mean_v)
                self._peak_v[slot] = peak_v
            else:
                peak_v = prev_peak

            # Guard against misaligned/dark ability-bar ROI locking Flash/R permanently ON_COOLDOWN:
            # Never claim ON_COOLDOWN unless this slot was observed bright (READY) at least once!
            if slot not in self._peak_v:
                self._cd_started_at[slot] = None
                results[slot] = AbilityCDState(
                    slot=slot,
                    label=labels[slot],
                    level=lv,
                    ready=True,
                    status="UNKNOWN",
                    confidence=0.0,
                )
                continue

            # Ready vs On-Cooldown classification
            is_dark = mean_v < max(68.0, peak_v * 0.68)
            is_swept = (mean_v < peak_v * 0.82) and (cd_tint_ratio > 0.45)
            on_cd = is_dark or is_swept

            if on_cd:
                started = self._cd_started_at.get(slot)
                if started is None or started > t:
                    started = t
                    self._cd_started_at[slot] = started
                elapsed = max(0.0, t - started)
                # Hard sanity cap: a cooldown cannot stay stuck longer than its real max CD (e.g., ROI shifted/alt-tab)
                if elapsed > base_cds[slot] * 1.08:
                    self._cd_started_at[slot] = None
                    results[slot] = AbilityCDState(
                        slot=slot,
                        label=labels[slot],
                        level=lv,
                        ready=True,
                        status="UNKNOWN",
                        confidence=0.0,
                    )
                    continue
                rem = max(0.0, base_cds[slot] - elapsed)
                conf = round(min(1.0, max(0.55, cd_tint_ratio + 0.25)), 2)
                results[slot] = AbilityCDState(
                    slot=slot,
                    label=labels[slot],
                    level=lv,
                    ready=False,
                    status="ON_COOLDOWN",
                    cooldown_elapsed=round(elapsed, 1),
                    estimated_remaining=round(rem, 1),
                    confidence=conf,
                )
            else:
                self._cd_started_at[slot] = None
                conf = round(min(1.0, max(0.55, mean_v / max(peak_v, 100.0))), 2)
                results[slot] = AbilityCDState(
                    slot=slot,
                    label=labels[slot],
                    level=lv,
                    ready=True,
                    status="READY",
                    confidence=conf,
                )

        return results

    def _scan_teammates(
        self,
        frame: Optional[np.ndarray],
        game_state: GameState,
        minimap: MinimapSnapshot,
    ) -> List[TeammateHUDState]:
        # Teammates displayed above the minimap are the 4 non-active allies in scoreboard order
        teammates_players: List[PlayerInfo] = [
            p for p in game_state.allies() if not p.is_active_player
        ][:4]

        has_frame = frame is not None and frame.size > 0 and frame.shape[0] >= 20 and frame.shape[1] >= 80
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) if has_frame else None
        h, w = (frame.shape[:2] if has_frame else (0, 0))

        out: List[TeammateHUDState] = []
        n_slots = max(1, len(teammates_players))

        for idx, p in enumerate(teammates_players):
            tr = minimap.champions.get(p.champ_id)
            zone = tr.zone if tr else "UNKNOWN"

            if p.is_dead:
                self._hp_ema[p.champ_id] = 0.0
                out.append(
                    TeammateHUDState(
                        champ_id=p.champ_id,
                        zh_name=p.zh_name,
                        role=p.role,
                        level=p.level,
                        is_dead=True,
                        respawn_timer=round(p.respawn_timer, 1),
                        hp_ratio=0.0,
                        mana_ratio=0.0,
                        ult_ready=False,
                        status="DEAD",
                        status_zh=f"阵亡({int(p.respawn_timer)}s)" if p.respawn_timer > 0 else "阵亡",
                        zone=zone,
                        confidence=1.0,
                    )
                )
                continue

            hp_ratio = self._hp_ema.get(p.champ_id, 1.0)
            mana_ratio = self._mana_ema.get(p.champ_id, 1.0)
            ult_ready: Optional[bool] = False if p.level < 6 else None
            conf = 0.0

            if has_frame and hsv is not None:
                sx1 = int(w * (idx / float(n_slots)))
                sx2 = int(w * ((idx + 1) / float(n_slots)))
                slot_hsv = hsv[:, sx1:sx2]
                sh, sw = slot_hsv.shape[:2]

                if sh >= 16 and sw >= 16:
                    # 1) Green HP Bar strip (bottom ~66%-86% height of teammate portrait card)
                    hp_strip = slot_hsv[int(sh * 0.66) : int(sh * 0.86), int(sw * 0.06) : int(sw * 0.94)]
                    if hp_strip.size > 0:
                        green_mask = cv2.inRange(hp_strip, np.array([35, 75, 75]), np.array([92, 255, 255]))
                        col_hits = np.any(green_mask > 0, axis=0)
                        if np.any(col_hits):
                            rightmost = int(np.max(np.where(col_hits)[0])) + 1
                            raw_hp = max(0.03, min(1.0, rightmost / float(col_hits.size)))
                            prev = self._hp_ema.get(p.champ_id)
                            hp_ratio = raw_hp if prev is None else (0.65 * raw_hp + 0.35 * prev)
                            self._hp_ema[p.champ_id] = hp_ratio
                            conf = 0.88
                        else:
                            # Check if the HP bar background is clearly visible dark grey/black (very low HP)
                            bar_v = float(hp_strip[:, :, 2].mean())
                            if bar_v < 70.0 and p.champ_id in self._hp_ema:
                                hp_ratio = min(0.08, self._hp_ema[p.champ_id] * 0.5)
                                self._hp_ema[p.champ_id] = hp_ratio
                                conf = 0.65

                    # 2) Blue Mana Bar strip (bottom ~86%-99% height)
                    mp_strip = slot_hsv[int(sh * 0.86) : sh, int(sw * 0.06) : int(sw * 0.94)]
                    if mp_strip.size > 0:
                        blue_mask = cv2.inRange(mp_strip, np.array([92, 70, 70]), np.array([135, 255, 255]))
                        col_hits_mp = np.any(blue_mask > 0, axis=0)
                        if np.any(col_hits_mp):
                            rightmost_mp = int(np.max(np.where(col_hits_mp)[0])) + 1
                            raw_mp = max(0.03, min(1.0, rightmost_mp / float(col_hits_mp.size)))
                            prev_mp = self._mana_ema.get(p.champ_id)
                            mana_ratio = raw_mp if prev_mp is None else (0.65 * raw_mp + 0.35 * prev_mp)
                            self._mana_ema[p.champ_id] = mana_ratio

                    # 3) Top-right green Ult-Ready Gem (only possible when Lv >= 6)
                    if p.level >= 6:
                        ult_patch = slot_hsv[0 : int(sh * 0.38), int(sw * 0.62) : sw]
                        if ult_patch.size > 0:
                            gem_mask = cv2.inRange(ult_patch, np.array([38, 100, 120]), np.array([88, 255, 255]))
                            gem_ratio = float(np.count_nonzero(gem_mask)) / float(gem_mask.size)
                            ult_ready = gem_ratio >= 0.045

            if zone == "ALLY_BASE" and hp_ratio < 0.92:
                status, status_zh = "IN_BASE", "泉水补给"
            elif hp_ratio < 0.35:
                status, status_zh = "LOW_HP", "残血危险"
            elif hp_ratio < 0.65:
                status, status_zh = "HALF_HP", "半血"
            else:
                status, status_zh = "HEALTHY", "状态健康"

            out.append(
                TeammateHUDState(
                    champ_id=p.champ_id,
                    zh_name=p.zh_name,
                    role=p.role,
                    level=p.level,
                    is_dead=False,
                    respawn_timer=0.0,
                    hp_ratio=round(hp_ratio, 3),
                    mana_ratio=round(mana_ratio, 3),
                    ult_ready=ult_ready,
                    status=status,
                    status_zh=status_zh,
                    zone=zone,
                    confidence=round(conf, 2),
                )
            )

        return out

    @staticmethod
    def _encode_ability_preview(frame: Optional[np.ndarray]) -> Optional[str]:
        if frame is None or frame.size == 0:
            return None
        try:
            vis = frame.copy()
            h, w = vis.shape[:2]
            for slot, (x0, x1) in ABILITY_SLOT_BOUNDS.items():
                cv2.rectangle(vis, (int(w * x0), 1), (int(w * x1), h - 2), (240, 200, 60), 1)
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None
        except Exception:
            return None

    @staticmethod
    def _encode_teammates_preview(frame: Optional[np.ndarray]) -> Optional[str]:
        if frame is None or frame.size == 0:
            return None
        try:
            vis = frame.copy()
            h, w = vis.shape[:2]
            for i in range(4):
                x1, x2 = int(w * i / 4.0), int(w * (i + 1) / 4.0)
                cv2.rectangle(vis, (x1 + 1, 1), (x2 - 1, h - 2), (80, 220, 120), 1)
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None
        except Exception:
            return None
