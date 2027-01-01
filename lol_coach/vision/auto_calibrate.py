from __future__ import annotations

import ctypes
import logging
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import mss
import numpy as np

from lol_coach.config import MinimapROI

logger = logging.getLogger(__name__)


def enable_windows_dpi_awareness() -> None:
    """Ensure Win32 GetWindowRect, Win32 Overlay, and mss share 1:1 physical pixel coordinates."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


@dataclass
class ViewportInfo:
    left: int
    top: int
    width: int
    height: int
    monitor_index: int = 1
    from_lol_window: bool = False
    is_foreground: bool = False

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.left, self.top, self.width, self.height)


@dataclass
class AutoCalibrateResult:
    ok: bool
    method: str  # "visual_frame" | "resolution_proportional" | "failed"
    viewport: ViewportInfo
    minimap_roi: MinimapROI
    teammates_hud_roi: MinimapROI
    ability_bar_roi: MinimapROI
    visual_confidence: float = 0.0
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "method": self.method,
            "viewport": {
                "left": self.viewport.left,
                "top": self.viewport.top,
                "width": self.viewport.width,
                "height": self.viewport.height,
                "monitor_index": self.viewport.monitor_index,
                "from_lol_window": self.viewport.from_lol_window,
                "is_foreground": self.viewport.is_foreground,
            },
            "minimap_roi": self.minimap_roi.to_mss_region(),
            "teammates_hud_roi": self.teammates_hud_roi.to_mss_region(),
            "ability_bar_roi": self.ability_bar_roi.to_mss_region(),
            "visual_confidence": round(self.visual_confidence, 3),
            "message": self.message,
        }


def find_game_viewport(preferred_monitor: int = 1) -> ViewportInfo:
    """Locate the League of Legends game client viewport (multi-monitor & DPI-aware), falling back to primary monitor."""
    enable_windows_dpi_awareness()
    monitors: list = []
    try:
        with mss.mss() as sct:
            monitors = list(sct.monitors)
    except Exception as exc:
        logger.debug("mss monitor probe failed: %s", exc)

    def _pick_monitor_index(cx: int, cy: int) -> int:
        for idx in range(1, len(monitors)):
            m = monitors[idx]
            if m["left"] <= cx < m["left"] + m["width"] and m["top"] <= cy < m["top"] + m["height"]:
                return idx
        return preferred_monitor if 1 <= preferred_monitor < len(monitors) else 1

    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            hwnd = user32.FindWindowW("RiotWindowClass", None)
            if not hwnd:
                hwnd = user32.FindWindowW(None, "League of Legends (TM) Client")
            if hwnd and user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
                crect = wintypes.RECT()
                pt = wintypes.POINT(0, 0)
                if user32.GetClientRect(hwnd, ctypes.byref(crect)) and user32.ClientToScreen(hwnd, ctypes.byref(pt)):
                    cw = int(crect.right - crect.left)
                    ch = int(crect.bottom - crect.top)
                    if cw >= 640 and ch >= 480:
                        fg = int(user32.GetForegroundWindow() or 0) == int(hwnd)
                        mon_idx = _pick_monitor_index(int(pt.x) + cw // 2, int(pt.y) + ch // 2)
                        return ViewportInfo(
                            left=int(pt.x),
                            top=int(pt.y),
                            width=cw,
                            height=ch,
                            monitor_index=mon_idx,
                            from_lol_window=True,
                            is_foreground=fg,
                        )
        except Exception as exc:
            logger.debug("Win32 LoL window lookup failed: %s", exc)

    # Fallback: preferred monitor (or primary monitor 1)
    if len(monitors) > 1:
        idx = preferred_monitor if 1 <= preferred_monitor < len(monitors) else 1
        m = monitors[idx]
        return ViewportInfo(
            left=int(m["left"]),
            top=int(m["top"]),
            width=int(m["width"]),
            height=int(m["height"]),
            monitor_index=idx,
            from_lol_window=False,
            is_foreground=False,
        )
    return ViewportInfo(left=0, top=0, width=1920, height=1080, monitor_index=1)


def compute_proportional_rois(vp: ViewportInfo) -> Tuple[MinimapROI, MinimapROI, MinimapROI]:
    """Height-anchored proportional ROI defaults accurate across 1080p, 1440p (2K), 2160p (4K), 16:10, and 21:9."""
    vx, vy, vw, vh = vp.left, vp.top, vp.width, vp.height
    # Minimap sits bottom-right; size scales with viewport height (~23.8% of H at default scale)
    mm_side = max(120, int(round(vh * 0.238)))
    right_margin = max(6, int(round(vw * 0.0055)))
    bot_margin = max(8, int(round(vh * 0.0104)))
    mm_left = vx + vw - mm_side - right_margin
    mm_top = vy + vh - mm_side - bot_margin
    minimap_roi = MinimapROI(left=mm_left, top=mm_top, width=mm_side, height=mm_side)

    teammates_roi = derive_teammates_roi_from_minimap(minimap_roi, vp)
    ability_roi = derive_ability_roi_from_viewport(vp)
    return minimap_roi, teammates_roi, ability_roi


def derive_teammates_roi_from_minimap(mm: MinimapROI, vp: ViewportInfo) -> MinimapROI:
    """Derive the 4-teammate portrait/HP strip positioned directly above the minimap."""
    tm_w = max(100, int(round(mm.width * 0.98)))
    tm_h = max(44, int(round(mm.height * 0.30)))
    tm_left = max(vp.left, mm.left + int(round(mm.width * 0.01)))
    tm_top = max(vp.top, mm.top - tm_h - int(round(mm.height * 0.05)))
    return MinimapROI(left=tm_left, top=tm_top, width=tm_w, height=tm_h)


def derive_ability_roi_from_viewport(vp: ViewportInfo) -> MinimapROI:
    """Height-anchored bottom-center Q/W/E/R + D/F ability bar ROI (works on 16:9, 16:10, and 21:9)."""
    cx = vp.left + vp.width * 0.5
    ab_w = max(140, int(round(vp.height * 0.245)))
    ab_h = max(28, int(round(vp.height * 0.040)))
    ab_left = max(vp.left, int(round(cx - vp.height * 0.153)))
    ab_top = max(vp.top, int(round(vp.top + vp.height - vp.height * 0.087)))
    return MinimapROI(left=ab_left, top=ab_top, width=ab_w, height=ab_h)


def detect_minimap_box_in_br_crop(
    br_bgr: np.ndarray,
    crop_left: int,
    crop_top: int,
    viewport: ViewportInfo,
) -> Optional[Tuple[MinimapROI, float]]:
    """Visually locate the exact inner LoL minimap square inside a bottom-right BGR crop.

    Uses Sobel border gradients weighted by LoL's golden-bronze minimap frame hue so it works
    accurately across ANY resolution (1080p/2K/4K/ultrawide) and ANY in-game minimap scale (0%..100%+).
    Returns (MinimapROI, confidence_0_to_1) or None if no valid LoL minimap border is visible.
    """
    if br_bgr is None or br_bgr.size == 0 or br_bgr.ndim != 3:
        return None
    H, W = br_bgr.shape[:2]
    if H < 120 or W < 120:
        return None

    gray = cv2.cvtColor(br_bgr, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    # Bronze/gold minimap outer border mask (R > B + 12, G > B + 6, mid brightness)
    b = br_bgr[:, :, 0].astype(np.int16)
    g = br_bgr[:, :, 1].astype(np.int16)
    r = br_bgr[:, :, 2].astype(np.int16)
    gold = ((r - b >= 12) & (g - b >= 6) & (r >= 60) & (r <= 215) & (g >= 50) & (g <= 205)).astype(np.float32)

    # 1) Top border of minimap frame (horizontal line in right half of crop)
    rx0, rx1 = int(W * 0.56), int(W * 0.96)
    y0, y1 = int(H * 0.14), int(H * 0.76)
    best_top = (0.0, y0, 0.0)
    for y in range(y0, y1):
        eg = float(gy[y, rx0:rx1].mean())
        gm = float(gold[max(0, y - 3) : min(H, y + 4), rx0:rx1].mean())
        sc = eg * (0.35 + 3.2 * gm)
        if sc > best_top[0]:
            best_top = (sc, y, gm)
    top_y = best_top[1]
    top_gold = best_top[2]

    # 2) Left border of minimap frame (vertical line from top_y+20 to H-10)
    ly0, ly1 = min(H - 12, top_y + 20), H - 8
    if ly1 - ly0 < 60:
        return None
    best_left = (0.0, int(W * 0.35), 0.0)
    for x in range(int(W * 0.28), int(W * 0.84)):
        eg = float(gx[ly0:ly1, x].mean())
        gm = float(gold[ly0:ly1, max(0, x - 3) : min(W, x + 4)].mean())
        sc = eg * (0.35 + 3.2 * gm)
        if sc > best_left[0]:
            best_left = (sc, x, gm)
    left_x = best_left[1]
    left_gold = best_left[2]

    # 3) Right border (near right edge of crop) and Bottom border (near bottom edge of crop)
    best_right = (0.0, W - 2, 0.0)
    for x in range(int(W * 0.90), W - 1):
        eg = float(gx[ly0:ly1, x].mean())
        gm = float(gold[ly0:ly1, max(0, x - 3) : min(W, x + 4)].mean())
        sc = eg * (0.35 + 3.2 * gm)
        if sc > best_right[0]:
            best_right = (sc, x, gm)
    right_x = best_right[1]

    lx0, lx1 = min(right_x - 10, left_x + 20), max(left_x + 21, right_x - 8)
    best_bot = (0.0, H - 2, 0.0)
    for y in range(int(H * 0.92), H - 1):
        eg = float(gy[y, lx0:lx1].mean())
        gm = float(gold[max(0, y - 3) : min(H, y + 4), lx0:lx1].mean())
        sc = eg * (0.35 + 3.2 * gm)
        if sc > best_bot[0]:
            best_bot = (sc, y, gm)
    bot_y = best_bot[1]

    fw = right_x - left_x
    fh = bot_y - top_y
    if fw < 100 or fh < 100:
        return None

    # Validate strict squareness, realistic size ratio, and golden-border signal!
    aspect = fw / float(max(1, fh))
    if not (0.86 <= aspect <= 1.16):
        return None
    side_ratio = ((fw + fh) * 0.5) / float(max(1, viewport.height))
    if not (0.14 <= side_ratio <= 0.42):
        return None
    avg_gold = 0.5 * (top_gold + left_gold)
    if avg_gold < 0.08 or best_top[0] < 18.0 or best_left[0] < 18.0:
        return None

    # Inset cleanly inside the golden frame (~3.2% per side)
    pad = max(5, int(round(fw * 0.032)))
    mm_left = crop_left + left_x + pad
    mm_top = crop_top + top_y + pad
    mm_w = max(80, fw - 2 * pad)
    mm_h = max(80, fh - 2 * pad)
    mm_side = int(round((mm_w + mm_h) * 0.5))

    conf = min(0.99, 0.50 + min(0.35, avg_gold * 1.4) + max(0.0, 0.14 - abs(1.0 - aspect)))
    return MinimapROI(left=mm_left, top=mm_top, width=mm_side, height=mm_side), float(conf)


def is_roi_mismatched_with_viewport(roi: MinimapROI, vp: ViewportInfo) -> bool:
    """Return True if saved ROI clearly belongs to a different monitor/resolution than the current viewport."""
    # 1) Completely or partially outside current viewport
    if roi.left < vp.left - 8 or roi.top < vp.top - 8:
        return True
    if (roi.left + roi.width) > (vp.left + vp.width + 12) or (roi.top + roi.height) > (vp.top + vp.height + 12):
        return True
    # 2) Not anchored near the bottom-right corner of the viewport (e.g. 1080p ROI on a 2K/4K screen!)
    right_gap = (vp.left + vp.width) - (roi.left + roi.width)
    bot_gap = (vp.top + vp.height) - (roi.top + roi.height)
    if right_gap > max(70, int(vp.width * 0.07)) or bot_gap > max(70, int(vp.height * 0.08)):
        return True
    # 3) Unrealistic size for this viewport height
    ratio = roi.height / float(max(1, vp.height))
    if not (0.12 <= ratio <= 0.44):
        return True
    return False


def auto_calibrate_rois(
    preferred_monitor: int = 1,
    allow_visual_scan: bool = True,
) -> AutoCalibrateResult:
    """Auto-detect monitor / LoL game window and calibrate Minimap + Teammates + Ability Bar ROIs."""
    vp = find_game_viewport(preferred_monitor=preferred_monitor)
    prop_mm, prop_tm, prop_ab = compute_proportional_rois(vp)

    if allow_visual_scan and vp.width >= 640 and vp.height >= 480:
        br_w = int(vp.width * 0.36)
        br_h = int(vp.height * 0.46)
        br_left = vp.left + vp.width - br_w
        br_top = vp.top + vp.height - br_h
        try:
            with mss.mss() as sct:
                raw = sct.grab({"left": br_left, "top": br_top, "width": br_w, "height": br_h})
                br_bgr = cv2.cvtColor(np.asarray(raw, dtype=np.uint8), cv2.COLOR_BGRA2BGR)
            detected = detect_minimap_box_in_br_crop(br_bgr, br_left, br_top, vp)
            if detected is not None:
                mm_roi, conf = detected
                tm_roi = derive_teammates_roi_from_minimap(mm_roi, vp)
                return AutoCalibrateResult(
                    ok=True,
                    method="visual_frame",
                    viewport=vp,
                    minimap_roi=mm_roi,
                    teammates_hud_roi=tm_roi,
                    ability_bar_roi=prop_ab,
                    visual_confidence=conf,
                    message=(
                        f"已视觉精准锁定小地图边框（{vp.width}×{vp.height}，显示器 #{vp.monitor_index}，"
                        f"小地图 {mm_roi.left},{mm_roi.top} {mm_roi.width}×{mm_roi.height}，置信度 {int(conf*100)}%）"
                    ),
                )
        except Exception as exc:
            logger.debug("Visual minimap auto-calibration fallback to proportional: %s", exc)

    src_lbl = "英雄联盟窗口" if vp.from_lol_window else f"主显示器 #{vp.monitor_index}"
    return AutoCalibrateResult(
        ok=True,
        method="resolution_proportional",
        viewport=vp,
        minimap_roi=prop_mm,
        teammates_hud_roi=prop_tm,
        ability_bar_roi=prop_ab,
        visual_confidence=0.0,
        message=(
            f"已按{src_lbl}分辨率（{vp.width}×{vp.height}）自动适配小地图与 HUD 区域"
            "（切回游戏画面后再点一次可做像素级边框锁定）"
        ),
    )
