from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import mss
import numpy as np

from lol_coach.capture.live_api import LiveClientAPIClient  # noqa: F401
from lol_coach.config import MinimapROI
from lol_coach.data.champions import get_champion_profile
from lol_coach.models import ActivePlayerVitals, GameState, PlayerInfo


class ScreenHUDSource:
    """Pure-CPU mss capture for own ability bar (Q/W/E/R + D/F) and 4 teammates' HUD strip."""

    def __init__(self, ability_roi: MinimapROI, teammates_roi: MinimapROI) -> None:
        self.ability_roi = ability_roi
        self.teammates_roi = teammates_roi
        self._sct: Optional[mss.mss] = None

    def update_rois(self, ability_roi: MinimapROI, teammates_roi: MinimapROI) -> None:
        self.ability_roi = ability_roi
        self.teammates_roi = teammates_roi

    def _grab_roi(self, roi: MinimapROI) -> Optional[np.ndarray]:
        if self._sct is None:
            self._sct = mss.mss()
        region = roi.to_mss_region()
        if region["width"] <= 20 or region["height"] <= 12:
            return None
        try:
            raw = self._sct.grab(region)
            frame = np.asarray(raw, dtype=np.uint8)
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        except Exception:
            return None

    def grab_both(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        return self._grab_roi(self.ability_roi), self._grab_roi(self.teammates_roi)

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None


class ScreenMinimapSource:
    """Fast, pure-CPU Windows screen capture restricted strictly to the minimap ROI."""

    def __init__(self, roi: MinimapROI) -> None:
        self.roi = roi
        self._sct: Optional[mss.mss] = None

    def update_roi(self, roi: MinimapROI) -> None:
        self.roi = roi

    def grab(self) -> Optional[np.ndarray]:
        if self._sct is None:
            self._sct = mss.mss()
        region = self.roi.to_mss_region()
        if region["width"] <= 16 or region["height"] <= 16:
            return None
        try:
            raw = self._sct.grab(region)
            frame = np.asarray(raw, dtype=np.uint8)
            # mss returns BGRA -> convert to BGR
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        except Exception:
            return None

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None


class VideoMinimapSource:
    """Reads a gameplay recording or pre-cropped minimap video for offline tuning & replay verification."""

    def __init__(
        self,
        video_path: str,
        roi: Optional[MinimapROI] = None,
        loop: bool = True,
        start_game_time: float = 150.0,
    ) -> None:
        self.video_path = video_path
        self.roi = roi
        self.loop = loop
        self.start_game_time = start_game_time
        self._cap = cv2.VideoCapture(video_path)
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self._frame_idx = 0

    def update_roi(self, roi: MinimapROI) -> None:
        self.roi = roi

    @property
    def estimated_game_time(self) -> float:
        return self.start_game_time + (self._frame_idx / max(self._fps, 1.0))

    def grab(self) -> Optional[np.ndarray]:
        if not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        if not ok:
            if self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._frame_idx = 0
                ok, frame = self._cap.read()
            if not ok:
                return None
        self._frame_idx += 1

        h, w = frame.shape[:2]
        # If the video is a full gameplay frame and ROI fits inside, crop to minimap ROI.
        if self.roi is not None and w > 600 and h > 400:
            x1 = max(0, min(self.roi.left, w - 32))
            y1 = max(0, min(self.roi.top, h - 32))
            x2 = max(x1 + 32, min(x1 + self.roi.width, w))
            y2 = max(y1 + 32, min(y1 + self.roi.height, h))
            return frame[y1:y2, x1:x2].copy()
        return frame

    def close(self) -> None:
        if self._cap.isOpened():
            self._cap.release()


def _lerp(a: float, b: float, t: float) -> float:
    t_clamped = max(0.0, min(1.0, t))
    return a + (b - a) * t_clamped


def _interp_pos(p1: Tuple[float, float], p2: Tuple[float, float], t: float) -> Tuple[float, float]:
    return (_lerp(p1[0], p2[0], t), _lerp(p1[1], p2[1], t))


class DemoScenarioProvider:
    """Realistic Mid-lane simulation producing both GameState and synthetic minimap BGR frames.

    Cycles through 6 realistic Mid-lane scenarios (from 2:45 to 7:45):
      1. 2:45-3:25: Enemy LeeSin spotted top JG then enters fog while Ahri pushes past mid -> HIGH Gank Risk + Lean BOT
      2. 3:25-4:00: Enemy LeeSin appears bot crab while Ally Vi enters top river -> Low Risk + Push for prio
      3. 4:00-4:55: Pre-Drake cannon wave window -> HARD_PUSH for Drake prio
      4. 4:55-5:50: Enemy Bot overextended past river + Ally Vi in bot JG + Enemy Mid dead -> BOT ROAM window
      5. 5:50-6:35: Low mana + 1450g on cannon wave -> CRASH_RECALL window
      6. 6:35-7:45: Enemy LeeSin Lv6 + Enemy Support Nautilus missing from bot -> Double-threat CRITICAL gank warning
    """

    START_TIME = 165.0  # 2:45
    DURATION = 300.0    # 5 minutes of looping scenario (2:45 -> 7:45)

    def __init__(self, size: int = 280, demo_champion: str = "Pantheon") -> None:
        self.size = size
        self.demo_champion = demo_champion
        self._base_map = self._render_base_map(size)
        self._sim_time = self.START_TIME
        self._champ_colors: Dict[str, Tuple[int, int, int]] = {
            # Distinct interior colors/patterns for reliable synthetic CV matching even offline
            "Ahri": (235, 190, 255),
            "Pantheon": (70, 185, 240),
            "Kled": (95, 120, 235),
            "Galio": (215, 225, 235),
            "Vi": (210, 120, 230),
            "Renekton": (80, 190, 120),
            "Jinx": (250, 160, 80),
            "Thresh": (130, 235, 190),
            "Syndra": (190, 90, 210),
            "LeeSin": (60, 150, 230),
            "Darius": (60, 80, 180),
            "Kaisa": (210, 110, 160),
            "Nautilus": (90, 160, 175),
        }

    def set_demo_champion(self, champ_id: str) -> None:
        self.demo_champion = champ_id

    def get_synthetic_templates(self, icon_size: int = 24) -> Dict[str, np.ndarray]:
        """Generate matching BGR portrait patches for offline demo CV verification."""
        templates: Dict[str, np.ndarray] = {}
        for cid, bgr in self._champ_colors.items():
            patch = np.zeros((icon_size, icon_size, 3), dtype=np.uint8)
            patch[:, :] = bgr
            # Add distinct geometric signature per champion so template matching separates all 10 cleanly
            h_val = sum(ord(c) * (i + 1) for i, c in enumerate(cid))
            cx = 5 + (h_val % max(4, icon_size - 10))
            cy = 5 + ((h_val // 7) % max(4, icon_size - 10))
            accent = (
                int((bgr[0] + 110) % 255),
                int((bgr[1] + 140) % 255),
                int((bgr[2] + 90) % 255),
            )
            cv2.circle(patch, (cx, cy), max(3, icon_size // 5), accent, -1)
            cv2.line(
                patch,
                (3, (h_val % (icon_size - 4)) + 2),
                (icon_size - 4, ((h_val * 3) % (icon_size - 4)) + 2),
                (245, 245, 245),
                2,
            )
            templates[cid] = patch
        return templates

    @staticmethod
    def _render_base_map(size: int) -> np.ndarray:
        img = np.full((size, size, 3), (28, 42, 32), dtype=np.uint8)
        s = size

        # Stylized jungle terrain blocks
        cv2.rectangle(img, (int(s * 0.14), int(s * 0.14)), (int(s * 0.86), int(s * 0.86)), (24, 36, 26), -1)

        # River diagonal (top-left to bottom-right)
        cv2.line(img, (int(s * 0.18), int(s * 0.18)), (int(s * 0.82), int(s * 0.82)), (58, 46, 28), max(10, int(s * 0.06)))

        # Lanes (dark earthy roads)
        lane_color = (44, 52, 48)
        lane_w = max(8, int(s * 0.045))
        # Top lane
        cv2.line(img, (int(s * 0.09), int(s * 0.82)), (int(s * 0.09), int(s * 0.09)), lane_color, lane_w)
        cv2.line(img, (int(s * 0.09), int(s * 0.09)), (int(s * 0.82), int(s * 0.09)), lane_color, lane_w)
        # Mid lane
        cv2.line(img, (int(s * 0.15), int(s * 0.85)), (int(s * 0.85), int(s * 0.15)), lane_color, lane_w)
        # Bot lane
        cv2.line(img, (int(s * 0.18), int(s * 0.91)), (int(s * 0.91), int(s * 0.91)), lane_color, lane_w)
        cv2.line(img, (int(s * 0.91), int(s * 0.91)), (int(s * 0.91), int(s * 0.18)), lane_color, lane_w)

        # Blue & Red Nexus corners
        cv2.circle(img, (int(s * 0.10), int(s * 0.90)), int(s * 0.055), (90, 60, 35), -1)
        cv2.circle(img, (int(s * 0.90), int(s * 0.10)), int(s * 0.055), (35, 35, 90), -1)

        # Objective pits (Baron/Grubs & Dragon)
        cv2.circle(img, (int(s * 0.34), int(s * 0.30)), int(s * 0.025), (95, 65, 110), 1)
        cv2.circle(img, (int(s * 0.66), int(s * 0.70)), int(s * 0.025), (50, 95, 130), 1)
        return img

    def step(self, dt_sec: float = 1.0) -> Tuple[GameState, np.ndarray]:
        self._sim_time += dt_sec
        if self._sim_time >= self.START_TIME + self.DURATION:
            self._sim_time = self.START_TIME
        return self.build_at_time(self._sim_time)

    def build_at_time(self, t: float) -> Tuple[GameState, np.ndarray]:
        elapsed = t - self.START_TIME  # 0..300s
        # Compute levels roughly matching game time
        solo_lv = min(11, max(3, int(t // 55) + 1))
        jg_lv = min(10, max(3, int(t // 62) + 1))
        bot_lv = min(9, max(2, int(t // 72) + 1))

        # Scenario-specific player vitals & states
        mid_cid = self.demo_champion or "Pantheon"
        enemy_mid_dead = 195.0 <= elapsed <= 228.0  # ~6:00-6:33 Syndra dead for Roam window
        low_mana_recall = 230.0 <= elapsed <= 265.0  # ~6:35-7:10 Recall window
        gold = 1480.0 if low_mana_recall else 550.0 + (elapsed % 90.0) * 10.0
        hp = 390.0 if low_mana_recall else 820.0
        mana = 110.0 if low_mana_recall else 420.0
        res_type = "COURAGE" if mid_cid == "Kled" else "MANA"
        mid_spells = ["Flash", "Teleport"] if mid_cid == "Galio" else ["Flash", "Ignite"]

        def make_player(
            sname: str,
            cid: str,
            team: str,
            role: str,
            lv: int,
            is_dead: bool = False,
            is_active: bool = False,
            spells: Optional[List[str]] = None,
        ) -> PlayerInfo:
            prof = get_champion_profile(cid, role)
            sp = spells or ["Flash", "Ignite"]
            return PlayerInfo(
                summoner_name=sname,
                champion_name=prof.champ_id,
                champ_id=prof.champ_id,
                zh_name=prof.zh_name,
                team=team,
                role=role,
                level=lv,
                is_dead=is_dead,
                respawn_timer=14.0 if is_dead else 0.0,
                cs=int(max(0, (t - 105) * (0.14 if role in ("TOP", "MIDDLE", "BOTTOM") else 0.10))),
                summoner_spells=sp,
                is_active_player=is_active,
                has_flash=True,
                has_teleport=("Teleport" in sp),
            )

        players = [
            make_player("AllyTop", "Renekton", "ORDER", "TOP", solo_lv, spells=["Flash", "Teleport"]),
            make_player("AllyJG", "Vi", "ORDER", "JUNGLE", jg_lv, spells=["Flash", "Smite"]),
            make_player("ChaosHalo#38341", mid_cid, "ORDER", "MIDDLE", solo_lv, is_active=True, spells=mid_spells),
            make_player("AllyBot", "Jinx", "ORDER", "BOTTOM", bot_lv, spells=["Flash", "Barrier"]),
            make_player("AllySup", "Thresh", "ORDER", "UTILITY", bot_lv, spells=["Flash", "Ignite"]),
            make_player("EnemyTop", "Darius", "CHAOS", "TOP", solo_lv, spells=["Flash", "Ghost"]),
            make_player("EnemyJG", "LeeSin", "CHAOS", "JUNGLE", jg_lv + (1 if elapsed >= 265 else 0), spells=["Flash", "Smite"]),
            make_player("EnemyMid", "Syndra", "CHAOS", "MIDDLE", solo_lv, is_dead=enemy_mid_dead, spells=["Flash", "Teleport"]),
            make_player("EnemyBot", "Kaisa", "CHAOS", "BOTTOM", bot_lv, spells=["Flash", "Barrier"]),
            make_player("EnemySup", "Nautilus", "CHAOS", "UTILITY", bot_lv, spells=["Flash", "Ignite"]),
        ]

        ab_levels = {
            "Q": min(5, max(1, (solo_lv + 1) // 2)),
            "W": min(5, max(1, solo_lv // 2)),
            "E": 1 if solo_lv >= 3 else 0,
            "R": 1 if solo_lv >= 6 else 0,
        }

        gs = GameState(
            game_time=t,
            ally_team="ORDER",
            players=players,
            active_vitals=ActivePlayerVitals(
                level=solo_lv,
                current_gold=gold,
                current_health=hp,
                max_health=950.0,
                resource_value=100.0 if res_type == "COURAGE" else mana,
                resource_max=100.0 if res_type == "COURAGE" else 560.0,
                resource_type=res_type,
                ability_levels=ab_levels,
                summoner_d=mid_spells[0],
                summoner_f=mid_spells[1],
            ),
            source="demo",
            connected=True,
            next_drake_time=300.0 if t < 310.0 else 610.0,
            next_grubs_time=360.0 if t < 375.0 else 600.0,
        )

        # Compute animated positions (visible or hidden in fog) for all 10 champions
        visible_positions: Dict[str, Tuple[float, float]] = {}

        # Mid lane: active Mid position varies by scenario
        if elapsed < 40.0:
            # Mid pushed past center while LeeSin sneaks from top JG!
            visible_positions[mid_cid] = (0.55, 0.45)
            visible_positions["Syndra"] = (0.61, 0.39)
            visible_positions["Vi"] = (0.60, 0.72)  # Ally JG is in bot jungle
            if elapsed < 14.0:
                visible_positions["LeeSin"] = _interp_pos((0.40, 0.25), (0.43, 0.34), elapsed / 14.0)
            # 14..40s: LeeSin disappears into fog near top river!
            visible_positions["Renekton"] = (0.12, 0.30)
            visible_positions["Darius"] = (0.16, 0.20)
            visible_positions["Jinx"] = (0.76, 0.89)
            visible_positions["Thresh"] = (0.73, 0.87)
            visible_positions["Kaisa"] = (0.86, 0.82)
            visible_positions["Nautilus"] = (0.84, 0.85)
            wave_mid, wave_top, wave_bot = 0.62, 0.48, 0.55
        elif elapsed < 90.0:
            # LeeSin spotted bot river crab while Vi moves into top river -> safe to push!
            p = (elapsed - 40.0) / 50.0
            visible_positions[mid_cid] = (0.53, 0.47)
            visible_positions["Syndra"] = (0.59, 0.41)
            visible_positions["Vi"] = _interp_pos((0.42, 0.42), (0.36, 0.33), p)
            visible_positions["LeeSin"] = _interp_pos((0.68, 0.68), (0.73, 0.62), p)
            visible_positions["Renekton"] = (0.15, 0.24)
            visible_positions["Darius"] = (0.23, 0.14)
            visible_positions["Jinx"] = (0.71, 0.90)
            visible_positions["Thresh"] = (0.68, 0.88)
            visible_positions["Kaisa"] = (0.82, 0.87)
            visible_positions["Nautilus"] = (0.80, 0.89)
            wave_mid, wave_top, wave_bot = 0.54, 0.56, 0.48
        elif elapsed < 185.0:
            # Pre-Drake (5:00) & Voidgrubs (6:00) push window
            p = (elapsed - 90.0) / 95.0
            visible_positions[mid_cid] = (0.54, 0.46)
            visible_positions["Syndra"] = (0.60, 0.40)
            visible_positions["Vi"] = _interp_pos((0.55, 0.64), (0.63, 0.69), p)
            if elapsed < 140.0:
                visible_positions["LeeSin"] = (0.44, 0.26)  # Seen top side
            visible_positions["Renekton"] = (0.20, 0.16)
            visible_positions["Darius"] = (0.28, 0.11)
            visible_positions["Jinx"] = (0.78, 0.89)
            visible_positions["Thresh"] = (0.75, 0.87)
            visible_positions["Kaisa"] = (0.87, 0.80)
            visible_positions["Nautilus"] = (0.85, 0.83)
            wave_mid, wave_top, wave_bot = 0.58, 0.54, 0.58
        elif elapsed < 230.0:
            # Prime BOT ROAM window: Enemy bot pushed deep past river, Ally Vi bot JG, Syndra dead!
            visible_positions[mid_cid] = (0.58, 0.42)
            # Syndra is dead
            visible_positions["Vi"] = (0.64, 0.74)
            visible_positions["LeeSin"] = (0.26, 0.15)  # LeeSin showing Top!
            visible_positions["Renekton"] = (0.14, 0.26)
            visible_positions["Darius"] = (0.22, 0.15)
            visible_positions["Jinx"] = (0.52, 0.91)
            visible_positions["Thresh"] = (0.55, 0.88)
            visible_positions["Kaisa"] = (0.62, 0.91)     # Overextended past river into ally bot!
            visible_positions["Nautilus"] = (0.60, 0.89)  # Overextended!
            wave_mid, wave_top, wave_bot = 0.72, 0.46, 0.26
        elif elapsed < 265.0:
            # Crash & Recall window (cannon wave + 1480 gold + low HP/mana)
            visible_positions[mid_cid] = (0.56, 0.44)
            visible_positions["Syndra"] = (0.62, 0.38)
            visible_positions["Vi"] = (0.35, 0.48)
            visible_positions["LeeSin"] = (0.74, 0.62)
            visible_positions["Renekton"] = (0.18, 0.22)
            visible_positions["Darius"] = (0.26, 0.13)
            visible_positions["Jinx"] = (0.72, 0.90)
            visible_positions["Thresh"] = (0.70, 0.88)
            visible_positions["Kaisa"] = (0.83, 0.86)
            visible_positions["Nautilus"] = (0.81, 0.88)
            wave_mid, wave_top, wave_bot = 0.64, 0.50, 0.50
        else:
            # Double-threat CRITICAL gank: LeeSin Lv6 missing from top JG + Support Nautilus missing from bot!
            visible_positions[mid_cid] = (0.57, 0.43)
            visible_positions["Syndra"] = (0.62, 0.38)
            visible_positions["Vi"] = (0.24, 0.62)  # Ally JG farming far side
            # Both LeeSin and Nautilus hidden in fog!
            visible_positions["Renekton"] = (0.16, 0.24)
            visible_positions["Darius"] = (0.24, 0.14)
            visible_positions["Jinx"] = (0.75, 0.89)
            visible_positions["Thresh"] = (0.73, 0.88)
            visible_positions["Kaisa"] = (0.84, 0.85)
            wave_mid, wave_top, wave_bot = 0.66, 0.50, 0.54

        frame = self._render_frame(players, visible_positions, wave_top, wave_mid, wave_bot)
        return gs, frame

    def build_hud_frames(self, t: float, gs: GameState) -> Tuple[np.ndarray, np.ndarray]:
        """Render realistic synthetic ability-bar & 4-teammate HUD frames for Demo & CV verification."""
        elapsed = t - self.START_TIME
        # Simulate realistic cooldown cycles:
        # - During 230..265s (post-roam recall window): R & Flash on cooldown!
        # - During 265..300s (critical gank scenario): Flash on cooldown so risk spikes!
        # - Otherwise: R ready whenever Lv>=6, Flash ready!
        r_on_cd = (230.0 <= elapsed <= 275.0)
        flash_on_cd = (240.0 <= elapsed <= 295.0)
        w_on_cd = (int(elapsed) % 18) < 3

        ability_img = np.full((48, 292, 3), (20, 24, 34), dtype=np.uint8)
        slot_bounds = [
            ("Q", 0.010, 0.165, (70, 175, 240), False),
            ("W", 0.175, 0.330, (80, 220, 155), w_on_cd),
            ("E", 0.340, 0.495, (230, 155, 70), False),
            ("R", 0.505, 0.660, (190, 95, 245), r_on_cd),
            ("D", 0.700, 0.835, (60, 220, 245), flash_on_cd),
            ("F", 0.845, 0.985, (50, 115, 245), False),
        ]
        ab_lv = gs.active_vitals.ability_levels
        for slot, x0, x1, color, is_cd in slot_bounds:
            px1, px2 = int(292 * x0), int(292 * x1)
            unlearned = slot in ab_lv and ab_lv[slot] <= 0
            if unlearned or is_cd:
                # Darkened bluish-grey icon matching LoL cooldown sweep
                fill = (68, 42, 34)
                cv2.rectangle(ability_img, (px1 + 2, 4), (px2 - 2, 44), fill, -1)
                cv2.rectangle(ability_img, (px1 + 2, 4), (px2 - 2, 44), (95, 85, 75), 1)
            else:
                cv2.rectangle(ability_img, (px1 + 2, 4), (px2 - 2, 44), color, -1)
                cv2.circle(ability_img, ((px1 + px2) // 2, 24), 10, (245, 245, 245), 1)
                cv2.rectangle(ability_img, (px1 + 2, 4), (px2 - 2, 44), (170, 210, 240), 1)

        # Render 4 teammates above minimap: [Renekton, Vi, Jinx, Thresh]
        teammates = [p for p in gs.allies() if not p.is_active_player][:4]
        tm_img = np.full((78, 278, 3), (16, 22, 32), dtype=np.uint8)
        # Dynamic realistic HP / Mana / Ult states across scenarios
        if elapsed < 90.0:
            states = [(0.82, 0.0, False), (0.90, 0.85, False), (0.78, 0.72, False), (0.85, 0.68, False)]
        elif elapsed < 185.0:
            states = [(0.62, 0.0, False), (0.84, 0.75, True), (0.76, 0.70, False), (0.80, 0.65, False)]
        elif elapsed < 230.0:
            # Prime bot roam window: Vi 88% HP + R ready, Jinx 74% + R ready, Thresh 82% + R ready; Top 48% HP
            states = [(0.48, 0.0, True), (0.88, 0.78, True), (0.74, 0.66, True), (0.82, 0.70, True)]
        elif elapsed < 265.0:
            # Post-skirmish: Top low HP (24%), Vi 55%, Bot 65%
            states = [(0.24, 0.0, False), (0.55, 0.50, False), (0.65, 0.58, True), (0.70, 0.55, False)]
        else:
            # Late scenario: Top 78% R ready, Vi 42% HP, Bot 85%
            states = [(0.78, 0.0, True), (0.42, 0.45, True), (0.85, 0.80, True), (0.88, 0.75, True)]

        for i, p in enumerate(teammates):
            sx1, sx2 = int(278 * i / 4.0), int(278 * (i + 1) / 4.0)
            hp_r, mp_r, ult_up = states[i] if i < len(states) else (0.8, 0.7, False)
            cx = (sx1 + sx2) // 2
            # Portrait circle
            cv2.circle(tm_img, (cx, 28), 18, (140, 120, 95), -1)
            cv2.circle(tm_img, (cx, 28), 18, (215, 180, 80), 2)
            # Top-right Ult Ready green gem (only when Lv >= 6)
            gem_center = (sx2 - 12, 14)
            if p.level >= 6 and ult_up:
                cv2.circle(tm_img, gem_center, 6, (40, 235, 70), -1)
            else:
                cv2.circle(tm_img, gem_center, 6, (45, 48, 52), -1)
            # HP Bar (y: 54..64)
            bx1, bx2 = sx1 + 5, sx2 - 5
            cv2.rectangle(tm_img, (bx1, 54), (bx2, 64), (24, 28, 30), -1)
            hp_w = max(2, int((bx2 - bx1) * hp_r))
            cv2.rectangle(tm_img, (bx1, 54), (bx1 + hp_w, 64), (45, 220, 60), -1)
            # Mana Bar (y: 67..74)
            cv2.rectangle(tm_img, (bx1, 67), (bx2, 74), (24, 28, 30), -1)
            if mp_r > 0.05:
                mp_w = max(2, int((bx2 - bx1) * mp_r))
                cv2.rectangle(tm_img, (bx1, 67), (bx1 + mp_w, 74), (235, 155, 45), -1)

        return ability_img, tm_img

    def _render_frame(
        self,
        players: List[PlayerInfo],
        positions: Dict[str, Tuple[float, float]],
        wave_top: float,
        wave_mid: float,
        wave_bot: float,
    ) -> np.ndarray:
        frame = self._base_map.copy()
        s = self.size
        templates = self.get_synthetic_templates(icon_size=20)

        # Draw minion wave dots along Top / Mid / Bot lanes
        self._draw_wave_dots(frame, "TOP", wave_top)
        self._draw_wave_dots(frame, "MID", wave_mid)
        self._draw_wave_dots(frame, "BOT", wave_bot)

        radius = max(9, int(s * 0.044))
        for p in players:
            if p.is_dead or p.champ_id not in positions:
                continue
            nx, ny = positions[p.champ_id]
            cx, cy = int(nx * s), int(ny * s)

            # Circular portrait paste
            patch = templates.get(p.champ_id)
            if patch is not None:
                d = radius * 2
                resized = cv2.resize(patch, (d, d), interpolation=cv2.INTER_AREA)
                mask = np.zeros((d, d), dtype=np.uint8)
                cv2.circle(mask, (radius, radius), radius - 1, 255, -1)
                x1, y1 = cx - radius, cy - radius
                x2, y2 = x1 + d, y1 + d
                if 0 <= x1 and 0 <= y1 and x2 <= s and y2 <= s:
                    roi = frame[y1:y2, x1:x2]
                    roi[mask > 0] = resized[mask > 0]

            # Bright team ring (Blue for ORDER, Red for CHAOS) matching LoL minimap style
            ring_color = (245, 190, 45) if p.team == "ORDER" else (35, 35, 245)
            cv2.circle(frame, (cx, cy), radius, ring_color, 2, lineType=cv2.LINE_AA)

        return frame

    def _draw_wave_dots(self, frame: np.ndarray, lane: str, progress: float) -> None:
        s = self.size

        def lane_point(prog: float) -> Tuple[int, int]:
            p = max(0.05, min(0.95, prog))
            if lane == "MID":
                x = _lerp(0.16, 0.84, p)
                y = _lerp(0.84, 0.16, p)
            elif lane == "TOP":
                if p <= 0.5:
                    x = 0.09
                    y = _lerp(0.82, 0.09, p / 0.5)
                else:
                    x = _lerp(0.09, 0.82, (p - 0.5) / 0.5)
                    y = 0.09
            else:  # BOT
                if p <= 0.5:
                    x = _lerp(0.18, 0.91, p / 0.5)
                    y = 0.91
                else:
                    x = 0.91
                    y = _lerp(0.91, 0.18, (p - 0.5) / 0.5)
            return int(x * s), int(y * s)

        # Ally minions slightly behind clash point, enemy minions slightly ahead
        for offset in (-0.035, -0.02, -0.008):
            pt = lane_point(progress + offset)
            cv2.circle(frame, pt, 2, (255, 210, 80), -1)
        for offset in (0.008, 0.02, 0.035):
            pt = lane_point(progress + offset)
            cv2.circle(frame, pt, 2, (50, 50, 255), -1)
