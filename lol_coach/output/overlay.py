from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import math
import sys
import threading
from typing import Optional, Tuple

from lol_coach.config import MinimapROI, OverlayConfig
from lol_coach.models import CoachSnapshot

logger = logging.getLogger(__name__)

# Win32 constants
WS_POPUP = 0x80000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
HWND_TOPMOST = ctypes.c_void_p(-1)

LWA_COLORKEY = 0x00000001
LWA_ALPHA = 0x00000002

SW_HIDE = 0
SW_SHOWNOACTIVATE = 4
SWP_NOACTIVATE = 0x0010
SWP_NOZORDER = 0x0004

WM_DESTROY = 0x0002
WM_PAINT = 0x000F
WM_ERASEBKGND = 0x0014
WM_USER_SYNC = 0x0401
WM_USER_CLOSE = 0x0402

PS_SOLID = 0
PS_DASH = 1
TRANSPARENT_BK = 1
NULL_BRUSH = 5
DT_LEFT = 0x00000000
DT_SINGLELINE = 0x00000020
DT_VCENTER = 0x00000004
DT_END_ELLIPSIS = 0x00008000
FW_BOLD = 700
FW_NORMAL = 400
DEFAULT_CHARSET = 1
CLEARTYPE_QUALITY = 5

SM_CXSCREEN = 0


def _rgb(r: int, g: int, b: int) -> int:
    return (b << 16) | (g << 8) | r


COLORKEY_BLACK = _rgb(0, 0, 0)
COLOR_MAP = {
    "green": _rgb(34, 225, 105),
    "cyan": _rgb(56, 210, 255),
    "gold": _rgb(250, 204, 21),
    "red": _rgb(248, 70, 70),
    "pink": _rgb(236, 120, 250),
    "white": _rgb(245, 248, 255),
    "muted": _rgb(175, 198, 232),
    "bg_dark": _rgb(14, 22, 38),
    "bg_halo": _rgb(12, 18, 30),
    "border": _rgb(48, 72, 114),
}


if sys.platform == "win32":
    LRESULT = ctypes.c_ssize_t
    WNDPROCTYPE = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROCTYPE),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HANDLE),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HANDLE),
        ]

    class PAINTSTRUCT(ctypes.Structure):
        _fields_ = [
            ("hdc", wintypes.HDC),
            ("fErase", wintypes.BOOL),
            ("rcPaint", wintypes.RECT),
            ("fRestore", wintypes.BOOL),
            ("fIncUpdate", wintypes.BOOL),
            ("rgbReserved", wintypes.BYTE * 32),
        ]

    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    _user32 = ctypes.windll.user32
    _gdi32 = ctypes.windll.gdi32
    _kernel32 = ctypes.windll.kernel32

    _user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.DefWindowProcW.restype = LRESULT
    _user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
    _user32.RegisterClassExW.restype = wintypes.ATOM
    _user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    _user32.CreateWindowExW.restype = wintypes.HWND
    _user32.SetLayeredWindowAttributes.argtypes = [wintypes.HWND, wintypes.COLORREF, wintypes.BYTE, wintypes.DWORD]
    _user32.SetLayeredWindowAttributes.restype = wintypes.BOOL
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL
    _user32.SetWindowPos.argtypes = [
        wintypes.HWND, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT
    ]
    _user32.SetWindowPos.restype = wintypes.BOOL
    _user32.InvalidateRect.argtypes = [wintypes.HWND, ctypes.c_void_p, wintypes.BOOL]
    _user32.InvalidateRect.restype = wintypes.BOOL
    _user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.PostMessageW.restype = wintypes.BOOL
    _user32.DestroyWindow.argtypes = [wintypes.HWND]
    _user32.DestroyWindow.restype = wintypes.BOOL
    _user32.BeginPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PAINTSTRUCT)]
    _user32.BeginPaint.restype = wintypes.HDC
    _user32.EndPaint.argtypes = [wintypes.HWND, ctypes.POINTER(PAINTSTRUCT)]
    _user32.EndPaint.restype = wintypes.BOOL
    _user32.FillRect.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.HBRUSH]
    _user32.FillRect.restype = ctypes.c_int
    _user32.DrawTextW.argtypes = [
        wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int, ctypes.POINTER(wintypes.RECT), wintypes.UINT
    ]
    _user32.DrawTextW.restype = ctypes.c_int
    _user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    _user32.GetMessageW.restype = wintypes.BOOL
    _user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.PostQuitMessage.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int

    _gdi32.CreateSolidBrush.argtypes = [wintypes.COLORREF]
    _gdi32.CreateSolidBrush.restype = wintypes.HBRUSH
    _gdi32.CreatePen.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.COLORREF]
    _gdi32.CreatePen.restype = wintypes.HPEN
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.DeleteObject.restype = wintypes.BOOL
    _gdi32.GetStockObject.argtypes = [ctypes.c_int]
    _gdi32.GetStockObject.restype = wintypes.HGDIOBJ
    _gdi32.MoveToEx.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _gdi32.LineTo.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    _gdi32.Ellipse.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    _gdi32.Polygon.argtypes = [wintypes.HDC, ctypes.POINTER(POINT), ctypes.c_int]
    _gdi32.Rectangle.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    _gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
    _gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
    _gdi32.CreateFontW.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        wintypes.LPCWSTR,
    ]
    _gdi32.CreateFontW.restype = wintypes.HFONT
    _kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = wintypes.HMODULE


_CLASS_SEQ = 0


class Win32ScreenOverlay:
    """Zero-dependency, pure-Win32 click-through transparent screen HUD overlay.

    Renders two ultra-lightweight topmost click-through windows:
      1) Minimap Guide Overlay (aligned to minimap_roi): move arrows, R launch star, ward diamonds.
      2) Top-Center Compact Tactical Banner: gank risk, wave action, primary ward spot, AI callout.
    """

    BANNER_W = 760
    BANNER_H = 58

    def __init__(self, config: OverlayConfig, minimap_roi: MinimapROI) -> None:
        self.config = config
        self.minimap_roi = minimap_roi
        self._lock = threading.Lock()
        self._snapshot: Optional[CoachSnapshot] = None
        self._running = False
        self._ready_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._hwnd_minimap: Optional[int] = None
        self._hwnd_banner: Optional[int] = None
        self._wndproc_cb = None

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def start(self) -> None:
        if sys.platform != "win32" or self._running:
            return
        self._running = True
        self._ready_evt.clear()
        self._thread = threading.Thread(target=self._ui_loop, name="win32-overlay", daemon=True)
        self._thread.start()
        self._ready_evt.wait(timeout=3.0)

    def stop(self) -> None:
        self._running = False
        if sys.platform != "win32":
            return
        hwnd = self._hwnd_banner or self._hwnd_minimap
        if hwnd:
            try:
                _user32.PostMessageW(hwnd, WM_USER_CLOSE, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._hwnd_minimap = None
        self._hwnd_banner = None

    def update_config(self, config: OverlayConfig, minimap_roi: Optional[MinimapROI] = None) -> None:
        with self._lock:
            self.config = config
            if minimap_roi is not None:
                self.minimap_roi = minimap_roi
        self._request_sync()

    def update_roi(self, minimap_roi: MinimapROI) -> None:
        with self._lock:
            self.minimap_roi = minimap_roi
        self._request_sync()

    def update_snapshot(self, snapshot: Optional[CoachSnapshot]) -> None:
        with self._lock:
            self._snapshot = snapshot
        if self.config.enabled:
            self._request_sync()

    def _request_sync(self) -> None:
        if sys.platform != "win32":
            return
        if self._hwnd_banner:
            _user32.PostMessageW(self._hwnd_banner, WM_USER_SYNC, 0, 0)
        elif self._hwnd_minimap:
            _user32.PostMessageW(self._hwnd_minimap, WM_USER_SYNC, 0, 0)

    def _ui_loop(self) -> None:
        global _CLASS_SEQ
        try:
            # Ensure pixel coords align 1:1 with mss physical monitor coordinates
            try:
                _user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            except Exception:
                pass

            hinst = _kernel32.GetModuleHandleW(None)
            _CLASS_SEQ += 1
            cls_name = f"LoLMidCoachOverlayCls_{_CLASS_SEQ}"

            self._wndproc_cb = WNDPROCTYPE(self._wndproc)
            wc = WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
            wc.lpfnWndProc = self._wndproc_cb
            wc.hInstance = hinst
            wc.lpszClassName = cls_name
            _user32.RegisterClassExW(ctypes.byref(wc))

            ex_style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE

            with self._lock:
                roi = self.minimap_roi
                top_off = int(self.config.banner_top_offset)

            screen_w = int(_user32.GetSystemMetrics(SM_CXSCREEN) or 1920)
            banner_x = max(0, (screen_w - self.BANNER_W) // 2)

            self._hwnd_minimap = _user32.CreateWindowExW(
                ex_style, cls_name, "LoLMinimapGuide", WS_POPUP,
                int(roi.left), int(roi.top), max(64, int(roi.width)), max(64, int(roi.height)),
                None, None, hinst, None,
            )
            self._hwnd_banner = _user32.CreateWindowExW(
                ex_style, cls_name, "LoLTopBanner", WS_POPUP,
                banner_x, top_off, self.BANNER_W, self.BANNER_H,
                None, None, hinst, None,
            )

            if self._hwnd_minimap:
                _user32.SetLayeredWindowAttributes(self._hwnd_minimap, COLORKEY_BLACK, 0, LWA_COLORKEY)
            if self._hwnd_banner:
                _user32.SetLayeredWindowAttributes(self._hwnd_banner, 0, 224, LWA_ALPHA)

            self._apply_visibility_and_geometry()
            self._ready_evt.set()

            msg = wintypes.MSG()
            while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                _user32.TranslateMessage(ctypes.byref(msg))
                _user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as exc:
            logger.warning("Win32 screen overlay error: %s", exc)
            self._ready_evt.set()
        finally:
            self._running = False

    def _apply_visibility_and_geometry(self) -> None:
        with self._lock:
            cfg = self.config
            roi = self.minimap_roi

        screen_w = int(_user32.GetSystemMetrics(SM_CXSCREEN) or 1920)
        banner_x = max(0, (screen_w - self.BANNER_W) // 2)

        if self._hwnd_minimap:
            show_mm = cfg.enabled and cfg.show_minimap_guide
            _user32.SetWindowPos(
                self._hwnd_minimap, HWND_TOPMOST,
                int(roi.left), int(roi.top), max(64, int(roi.width)), max(64, int(roi.height)),
                SWP_NOACTIVATE,
            )
            _user32.ShowWindow(self._hwnd_minimap, SW_SHOWNOACTIVATE if show_mm else SW_HIDE)
            if show_mm:
                _user32.InvalidateRect(self._hwnd_minimap, None, True)

        if self._hwnd_banner:
            show_bn = cfg.enabled and cfg.show_top_banner
            _user32.SetWindowPos(
                self._hwnd_banner, HWND_TOPMOST,
                banner_x, int(cfg.banner_top_offset), self.BANNER_W, self.BANNER_H,
                SWP_NOACTIVATE,
            )
            _user32.ShowWindow(self._hwnd_banner, SW_SHOWNOACTIVATE if show_bn else SW_HIDE)
            if show_bn:
                _user32.InvalidateRect(self._hwnd_banner, None, True)

    def _wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        if msg == WM_ERASEBKGND:
            return 1
        if msg == WM_USER_SYNC:
            self._apply_visibility_and_geometry()
            return 0
        if msg == WM_USER_CLOSE:
            if self._hwnd_minimap:
                _user32.DestroyWindow(self._hwnd_minimap)
                self._hwnd_minimap = None
            if self._hwnd_banner:
                _user32.DestroyWindow(self._hwnd_banner)
                self._hwnd_banner = None
            _user32.PostQuitMessage(0)
            return 0
        if msg == WM_PAINT:
            if hwnd == self._hwnd_minimap:
                self._paint_minimap(hwnd)
                return 0
            if hwnd == self._hwnd_banner:
                self._paint_banner(hwnd)
                return 0
        if msg == WM_DESTROY:
            return 0
        return int(_user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def _paint_minimap(self, hwnd: int) -> None:
        ps = PAINTSTRUCT()
        hdc = _user32.BeginPaint(hwnd, ctypes.byref(ps))
        try:
            with self._lock:
                snap = self._snapshot
                cfg = self.config
                w = max(64, int(self.minimap_roi.width))
                h = max(64, int(self.minimap_roi.height))

            # Clear to pure transparent colorkey black
            bg_brush = _gdi32.CreateSolidBrush(COLORKEY_BLACK)
            rc = wintypes.RECT(0, 0, w, h)
            _user32.FillRect(hdc, ctypes.byref(rc), bg_brush)
            _gdi32.DeleteObject(bg_brush)

            if snap is None or snap.guide is None:
                return

            guide = snap.guide
            _gdi32.SetBkMode(hdc, TRANSPARENT_BK)

            # 1) Draw movement / rotation path + directional arrowhead
            if cfg.show_move_path and guide.move and len(guide.move.waypoints) >= 2:
                col = COLOR_MAP.get(guide.move.color, COLOR_MAP["cyan"])
                pen = _gdi32.CreatePen(PS_SOLID, 3, col)
                old_pen = _gdi32.SelectObject(hdc, pen)
                pts = [(int(px * w), int(py * h)) for px, py in guide.move.waypoints]
                _gdi32.MoveToEx(hdc, pts[0][0], pts[0][1], None)
                for x, y in pts[1:]:
                    _gdi32.LineTo(hdc, x, y)

                # Draw filled arrowhead at final waypoint
                x1, y1 = pts[-2]
                x2, y2 = pts[-1]
                ang = math.atan2(y2 - y1, x2 - x1)
                head_len = 11.0
                left_pt = (int(x2 - head_len * math.cos(ang - 0.45)), int(y2 - head_len * math.sin(ang - 0.45)))
                right_pt = (int(x2 - head_len * math.cos(ang + 0.45)), int(y2 - head_len * math.sin(ang + 0.45)))
                tri = (POINT * 3)(POINT(x2, y2), POINT(*left_pt), POINT(*right_pt))
                brush = _gdi32.CreateSolidBrush(col)
                old_br = _gdi32.SelectObject(hdc, brush)
                _gdi32.Polygon(hdc, tri, 3)
                _gdi32.SelectObject(hdc, old_br)
                _gdi32.DeleteObject(brush)
                _gdi32.SelectObject(hdc, old_pen)
                _gdi32.DeleteObject(pen)

                # Draw R launch marker if Pantheon/Kled/Galio semi-global R launch point exists
                if guide.move.ult_launch_point is not None:
                    ux, uy = int(guide.move.ult_launch_point[0] * w), int(guide.move.ult_launch_point[1] * h)
                    upen = _gdi32.CreatePen(PS_SOLID, 2, COLOR_MAP["gold"])
                    old_p2 = _gdi32.SelectObject(hdc, upen)
                    old_b2 = _gdi32.SelectObject(hdc, _gdi32.GetStockObject(NULL_BRUSH))
                    _gdi32.Ellipse(hdc, ux - 11, uy - 11, ux + 11, uy + 11)
                    _gdi32.SelectObject(hdc, old_b2)
                    _gdi32.SelectObject(hdc, old_p2)
                    _gdi32.DeleteObject(upen)
                    self._draw_small_tag(hdc, ux - 12, uy - 24, "R起手", COLOR_MAP["gold"])

            # 2) Draw recommended ward placement diamonds + labels
            if cfg.show_wards and guide.wards:
                for wd in guide.wards:
                    wx, wy = int(wd.x * w), int(wd.y * h)
                    wcol = COLOR_MAP["pink"] if wd.ward_type == "CONTROL" else COLOR_MAP["gold"]
                    r = 7 if wd.priority == 1 else 5
                    diamond = (POINT * 4)(
                        POINT(wx, wy - r),
                        POINT(wx + r, wy),
                        POINT(wx, wy + r),
                        POINT(wx - r, wy),
                    )
                    wpen = _gdi32.CreatePen(PS_SOLID, 2, COLOR_MAP["white"])
                    wbr = _gdi32.CreateSolidBrush(wcol)
                    op = _gdi32.SelectObject(hdc, wpen)
                    ob = _gdi32.SelectObject(hdc, wbr)
                    _gdi32.Polygon(hdc, diamond, 4)
                    _gdi32.SelectObject(hdc, ob)
                    _gdi32.SelectObject(hdc, op)
                    _gdi32.DeleteObject(wbr)
                    _gdi32.DeleteObject(wpen)

                    short_label = wd.name[:5]
                    lx = max(4, min(w - 64, wx - 22))
                    ly = max(2, wy - 20) if wy > 24 else min(h - 18, wy + 10)
                    self._draw_small_tag(hdc, lx, ly, short_label, wcol)
        finally:
            _user32.EndPaint(hwnd, ctypes.byref(ps))

    def _draw_small_tag(self, hdc: int, x: int, y: int, text: str, color: int) -> None:
        # Subtle near-black halo (RGB 12,18,30 != colorkey 0,0,0) so Chinese text stays sharp on bright map
        tag_w = max(46, len(text) * 12 + 8)
        halo_rc = wintypes.RECT(x, y, x + tag_w, y + 16)
        hbr = _gdi32.CreateSolidBrush(COLOR_MAP["bg_halo"])
        _user32.FillRect(hdc, ctypes.byref(halo_rc), hbr)
        _gdi32.DeleteObject(hbr)

        font = _gdi32.CreateFontW(
            -12, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Microsoft YaHei"
        )
        old_f = _gdi32.SelectObject(hdc, font)
        _gdi32.SetTextColor(hdc, color)
        txt_rc = wintypes.RECT(x + 3, y, x + tag_w, y + 16)
        _user32.DrawTextW(hdc, text, -1, ctypes.byref(txt_rc), DT_LEFT | DT_SINGLELINE | DT_VCENTER)
        _gdi32.SelectObject(hdc, old_f)
        _gdi32.DeleteObject(font)

    def _paint_banner(self, hwnd: int) -> None:
        ps = PAINTSTRUCT()
        hdc = _user32.BeginPaint(hwnd, ctypes.byref(ps))
        try:
            with self._lock:
                snap = self._snapshot

            # Dark esports banner card
            rc = wintypes.RECT(0, 0, self.BANNER_W, self.BANNER_H)
            bg = _gdi32.CreateSolidBrush(COLOR_MAP["bg_dark"])
            _user32.FillRect(hdc, ctypes.byref(rc), bg)
            _gdi32.DeleteObject(bg)

            # Outer subtle border
            bpen = _gdi32.CreatePen(PS_SOLID, 1, COLOR_MAP["border"])
            op = _gdi32.SelectObject(hdc, bpen)
            ob = _gdi32.SelectObject(hdc, _gdi32.GetStockObject(NULL_BRUSH))
            _gdi32.Rectangle(hdc, 0, 0, self.BANNER_W, self.BANNER_H)
            _gdi32.SelectObject(hdc, ob)
            _gdi32.SelectObject(hdc, op)
            _gdi32.DeleteObject(bpen)

            accent = COLOR_MAP["cyan"]
            line1 = "LoL 中单助手屏幕提示已开启 · 等待对局数据..."
            line2 = "可在副屏看板随时一键关闭或隐藏顶部横幅"

            if snap is not None and snap.guide is not None:
                lv = snap.gank.level
                accent = (
                    COLOR_MAP["red"]
                    if lv == "CRITICAL"
                    else (COLOR_MAP["gold"] if lv == "HIGH" else COLOR_MAP.get(snap.guide.move.color, COLOR_MAP["green"]))
                )
                arrow_map = {
                    "ROAM_TOP": "↖ ",
                    "ROAM_BOT": "↘ ",
                    "OBJECTIVE_TOP": "↖ ",
                    "OBJECTIVE_BOT": "↘ ",
                    "LEAN_TOP": "↖ ",
                    "LEAN_BOT": "↘ ",
                    "RECALL": "↙ ",
                    "HOLD_MID": "● ",
                }
                prefix = arrow_map.get(snap.guide.move.action_type, "")
                line1 = prefix + snap.guide.banner_line1
                line2 = snap.guide.banner_line2

            # Left color strip
            strip_rc = wintypes.RECT(0, 0, 6, self.BANNER_H)
            sbr = _gdi32.CreateSolidBrush(accent)
            _user32.FillRect(hdc, ctypes.byref(strip_rc), sbr)
            _gdi32.DeleteObject(sbr)

            _gdi32.SetBkMode(hdc, TRANSPARENT_BK)

            # Line 1 (Primary tactical callout)
            f1 = _gdi32.CreateFontW(
                -17, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Microsoft YaHei"
            )
            of1 = _gdi32.SelectObject(hdc, f1)
            _gdi32.SetTextColor(hdc, accent)
            r1 = wintypes.RECT(16, 4, self.BANNER_W - 14, 30)
            _user32.DrawTextW(hdc, line1, -1, ctypes.byref(r1), DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS)
            _gdi32.SelectObject(hdc, of1)
            _gdi32.DeleteObject(f1)

            # Line 2 (Ward spot / Gemini callout)
            f2 = _gdi32.CreateFontW(
                -13, 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Microsoft YaHei"
            )
            of2 = _gdi32.SelectObject(hdc, f2)
            _gdi32.SetTextColor(hdc, COLOR_MAP["white"])
            r2 = wintypes.RECT(16, 30, self.BANNER_W - 14, self.BANNER_H - 4)
            _user32.DrawTextW(hdc, line2, -1, ctypes.byref(r2), DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS)
            _gdi32.SelectObject(hdc, of2)
            _gdi32.DeleteObject(f2)
        finally:
            _user32.EndPaint(hwnd, ctypes.byref(ps))
