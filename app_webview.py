"""app_webview.py — 桌面 WebView 启动器（本机 HTTP server + 原生 WebView2 窗口）

窗口用 pywebview 开「只加载本机网址」的原生 WebView2 窗口：系统内置
WebView2 runtime（不打包 Chromium → EXE 小）、无浏览器感、无登入提示。
原生窗口不带系统标题栏（深色界面顶上那条系统浅色标题栏在 Win10 上改不了颜色），
由页面顶栏兼任标题栏：最小化／最大化／关闭／拖动经本机 server 的 /api/window
落回窗口消息。前端完全通过 HTTP/SSE 与 server 沟通，**不使用 pywebview 的
js_api** —— 那一层（pythonnet 序列化 .NET 对象）正是先前踩到无限递回
死锁的元凶；改成纯加载网址后窗口稳定（实测无递回、窗口持续存活）。

启动顺序：起本机 server(只绑 127.0.0.1) → 背景加载模型 → 开原生窗口。
WebView2 不可用时 fallback：系统 Edge --app 无痕窗口 → 再不行开默认浏览器。
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
import webbrowser
from ctypes import wintypes
from pathlib import Path

from proc_guard import setup_kill_on_close_job
from webview_server import WebViewServer

APP_NAME = "语音识别小工具"
WIN_W, WIN_H = 1024, 720          # 启动默认窗口（屏幕自适应会再按工作区收敛/居中）
MIN_W, MIN_H = 900, 640           # 允许缩得更小；界面已做窄宽度自适应


# ════════════════════════════════════════════════════════
# 屏幕适配：启动时按工作区收敛窗口尺寸，任何一边不超出屏幕
# ════════════════════════════════════════════════════════
#   pywebview（winforms）稍后自己 SetProcessDPIAware，并把 create_window
#   的 width/height/x/y 当「逻辑像素（96-DPI）」乘 scale 转物理像素。本模块
#   在 webview.start() 之前查询时进程尚未 DPI 感知 → SystemParametersInfo
#   返回同一套 96-DPI 虚拟化值，单位与 pywebview 一致，可直接用于收敛尺寸。
#   工作区用 SPI_GETWORKAREA 取（主屏去掉任务栏后的矩形，任务栏靠边／
#   自动隐藏都正确；SM_CYFULLSCREEN 在自动隐藏时不扣任务栏，不可用）。
_SPI_GETWORKAREA = 0x0030
_BOTTOM_MARGIN = 8               # 底边安全边距（逻辑 px）：DPI 缩放取整可能
                                 # 让物理底边比工作区低 1~2px，压进任务栏
def _workarea_logical() -> tuple[int, int, int, int]:
    """主屏工作区（任务栏以外的矩形），逻辑像素，回 (x, y, w, h)。

    x/y 是工作区左上角的**绝对屏幕坐标**：多显示器下主屏原点不保证 (0,0)
    （外接屏设主屏、任务栏停靠左/上都会偏移），pywebview 的 x/y 又是绝对
    坐标，居中计算必须相对这个原点。非 Windows／失败回 (0, 0, 0, 0)。
    """
    if sys.platform != "win32":
        return (0, 0, 0, 0)
    try:
        from ctypes import wintypes
        u = ctypes.windll.user32
        rect = wintypes.RECT()
        if not u.SystemParametersInfoW(_SPI_GETWORKAREA, 0, ctypes.byref(rect), 0):
            return (0, 0, 0, 0)
        return (rect.left, rect.top,
                rect.right - rect.left,
                max(0, (rect.bottom - rect.top) - _BOTTOM_MARGIN))
    except Exception:
        return (0, 0, 0, 0)


def fit_window_to_screen(w: int, h: int, min_w: int, min_h: int):
    """按工作区收敛窗口与最小尺寸，并给出工作区内居中的位置。

    回 (x, y, w, h, min_w, min_h)。大屏尺寸不变、仅居中；小屏按工作区截断，
    最小尺寸同步夹紧（否则 WinForms 的 MinimumSize 大于屏幕时窗口仍会被撑
    出边缘）。位置必须显式给出：pywebview 默认 CenterScreen 以整屏（含任务
    栏空间）居中，高度贴满工作区时底边会压到任务栏之下。
    """
    wa_x, wa_y, wa_w, wa_h = _workarea_logical()
    if wa_w > 0 and wa_h > 0:
        w, h = min(w, wa_w), min(h, wa_h)
        min_w, min_h = min(min_w, w), min(min_h, h)
        x = wa_x + max(0, (wa_w - w) // 2)
        y = wa_y + max(0, (wa_h - h) // 2)
    else:
        x = y = None                  # 查询失败 → 交给 pywebview 默认居中
    return x, y, w, h, min_w, min_h


# ════════════════════════════════════════════════════════
# 标题栏配色：跟随页面主题的最深层底色 --bg-0（设计系统「仪器台」）
# ════════════════════════════════════════════════════════
#   原生窗口（WebView2）与 Edge --app 窗口的标题栏默认由 OS（DWM）绘制，跟随
#   系统深／浅色设置，与本程序当前外观设置无关。能由 DWM 直接指定的尽量指定：
#     • DWMWA_USE_IMMERSIVE_DARK_MODE   → 1 深色 / 0 浅色（决定最小化等系统图标）。
#       属性号随版本变：Win10 1809～1909 是 19，2004 起是 20 → 两个都试
#     • DWMWA_CAPTION_COLOR(35) / TEXT_COLOR(36)（Win11 22000+）→ 标题栏底色／
#       文字色，与 css token --bg-0 同值：深 #08090A / 浅 #E4E6EA
#     • DWMWA_BORDER_COLOR(34)（Win11）→ 窗口边框，与 --line / --line-2 同值
#   但 Win10 上这些多半只剩 S_OK 不见效（1909 实测：19/20/35/36 要么 E_INVALIDARG
#   要么画面不变，标题栏始终是系统浅色）。所以原生窗口不再依赖这一套——直接
#   去掉原生标题栏、由页面顶栏兼任（见下方「自绘标题栏」）；DWM 配色留给 Edge
#   --app fallback 窗口（它的标题栏去不掉）和 Win11 的窗口边框。
#   两种窗口的标题都是页面 <title>「语音识别小工具」，故可用同一支以窗口标题
#   查找 HWND 的辅助函数套用。失败（旧版 Windows / 非 win32）一律静默略过。
_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_USE_IMMERSIVE_DARK_MODE_OLD = 19      # 1809 ～ 1909 的属性号
_DWMWA_BORDER_COLOR = 34                     # Win11 22000+
_DWMWA_CAPTION_COLOR = 35                    # Win11 22000+
_DWMWA_TEXT_COLOR = 36                       # Win11 22000+
_COLOR_WHITE = 0x00FFFFFF        # COLORREF：深色标题栏的白字
_COLOR_BLACK = 0x00000000        # COLORREF：浅色标题栏的黑字
_COLOR_DARK_BG = 0x000A0908      # COLORREF 0x00BBGGRR ← #08090A（深色标题栏底，与 css --bg-0 一致）
_COLOR_LIGHT_BG = 0x00EAE6E4     # COLORREF 0x00BBGGRR ← #E4E6EA（浅色「冷白」标题栏底，与 css --bg-0 一致）
_COLOR_DARK_BORDER = 0x0026211F  # COLORREF ← #1F2126（css --line）
_COLOR_LIGHT_BORDER = 0x00D3CDC9 # COLORREF ← #C9CDD3（css --line-2）

_initial_theme = "dark"          # main() 启动时由设置填入，供窗口装饰 worker 取用初始深浅（默认深色，与 css :root 一致）
_BACKEND_REF = [None]            # main() 填入 WebBackend，closing 处理查任务状态用


def _os_dark() -> bool:
    """读 Windows 个人化设置判断系统是否为深色（AppsUseLightTheme==0）。"""
    if sys.platform != "win32":
        return False
    try:
        import winreg
        with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            v, _ = winreg.QueryValueEx(k, "AppsUseLightTheme")
            return v == 0
    except Exception:
        return False


def _resolve_dark(theme: str) -> bool:
    """外观偏好（light/dark/system）→ 是否深色。"""
    if theme == "dark":
        return True
    if theme == "light":
        return False
    return _os_dark()              # system → 跟随 OS


def _set_titlebar(hwnd: int, dark: bool) -> bool:
    """对 HWND 套用标题栏／边框配色：dark→深底白字、light→冷白底黑字。

    返回 DWMWA_CAPTION_COLOR 是否被接受（即标题栏底色确实设上了；Win10 上回 False）。
    """
    if not hwnd or sys.platform != "win32":
        return False
    try:
        dwm = ctypes.windll.dwmapi
    except Exception:
        return False

    def _set(attr: int, value: int) -> int:
        v = ctypes.c_int(value)
        return dwm.DwmSetWindowAttribute(
            wintypes_hwnd(hwnd), attr, ctypes.byref(v), ctypes.sizeof(v))

    cap = _COLOR_DARK_BG if dark else _COLOR_LIGHT_BG
    txt = _COLOR_WHITE if dark else _COLOR_BLACK
    edge = _COLOR_DARK_BORDER if dark else _COLOR_LIGHT_BORDER
    on = 1 if dark else 0
    try:        # 暗色标题栏：属性号 20（2004+）不成再试 19（1809～1909）
        if _set(_DWMWA_USE_IMMERSIVE_DARK_MODE, on) != 0:
            _set(_DWMWA_USE_IMMERSIVE_DARK_MODE_OLD, on)
    except Exception:
        pass
    ok = False
    try:
        _set(_DWMWA_BORDER_COLOR, edge)               # Win11 边框；Win10 忽略
        if _set(_DWMWA_CAPTION_COLOR, cap) == 0:      # S_OK
            ok = True
            _set(_DWMWA_TEXT_COLOR, txt)
    except Exception:
        pass
    return ok


def apply_titlebar_theme(theme: str):
    """供 webview_backend 回调：依新外观设置实时切换窗口标题栏深浅（两种窗口皆套）。"""
    dark = _resolve_dark(theme or "light")
    hwnd = _find_app_hwnd()
    if hwnd:
        _set_titlebar(hwnd, dark)


def wintypes_hwnd(hwnd: int):
    """把 Python int 包成 DWM API 接受的 HWND（c_void_p）。"""
    return ctypes.c_void_p(int(hwnd))


def _find_app_hwnd() -> int:
    """以窗口标题（APP_NAME）查找顶层窗口 HWND；找不到回 0。"""
    if sys.platform != "win32":
        return 0
    try:
        return int(ctypes.windll.user32.FindWindowW(None, APP_NAME) or 0)
    except Exception:
        return 0


# ────────────────────────────────────────────────────────
# 窗口 / 任务栏图标（assets/icon.ico：「仪器台」品牌标记，assets/make_icon.py 生成）
# ────────────────────────────────────────────────────────
#   两道保险：① webview.start(icon=…) 让 WinForms 在窗口显示前就挂好 Form.Icon
#   （标题栏小图 + 任务栏 / Alt+Tab 大图，首帧就是对的）；② 窗口建立后再用
#   Win32 `WM_SETICON` 按**当前 DPI** 的系统图标尺寸重载一遍——开发模式宿主是
#   python.exe，冻结版若漏带资源，Form.Icon 都可能回退成解释器／EXE 的图标。
#   pywebview 6.x 没有可靠的 per-window 图标 API。另设独立 AppUserModelID，
#   让任务栏不与 python.exe 共享同一颗按钮／图标。
_APP_USER_MODEL_ID = "Superce1l.STTMiniTool"
_WM_SETICON = 0x0080
_ICON_SMALL, _ICON_BIG = 0, 1
_IMAGE_ICON = 1
_LR_LOADFROMFILE = 0x00000010
_SM_CXICON, _SM_CXSMICON = 11, 12


def set_app_user_model_id():
    """让 Windows 把本进程视为独立 App（任务栏图标不跟 python.exe 绑在一起）。"""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(_APP_USER_MODEL_ID)
    except Exception:
        pass


def _resolve_icon_path() -> Path | None:
    """找出 icon.ico：开发模式在 assets/；冻结模式在 _MEIPASS／exe 旁。"""
    cands = []
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cands.append(Path(meipass) / "icon.ico")
        cands.append(Path(sys.executable).parent / "icon.ico")
    cands.append(Path(__file__).resolve().parent / "assets" / "icon.ico")
    for c in cands:
        if c and c.exists():
            return c
    return None


def _set_window_icon(hwnd: int, ico: Path) -> bool:
    """以 WM_SETICON 把 icon.ico 套到窗口（同时更新标题栏小图与任务栏大图）。

    尺寸取 GetSystemMetrics 的系统图标尺寸而非写死 16：高 DPI 下那是 24／32
    （小图）和 48／64（大图），写死 16 会被系统放大成糊图。
    """
    if not hwnd or sys.platform != "win32":
        return False
    try:
        u = ctypes.windll.user32
        # 设置 restype/argtypes：HICON 是 64 位 handle，未指定会被 ctypes 截成 int
        # → handle 失效。LoadImageW 回 HANDLE、SendMessageW 收 HWND/WPARAM/LPARAM。
        u.LoadImageW.restype = wintypes.HANDLE
        u.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                                 ctypes.c_int, ctypes.c_int, wintypes.UINT]
        u.SendMessageW.restype = ctypes.c_ssize_t
        u.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                   wintypes.WPARAM, wintypes.LPARAM]
        path = str(ico)
        sm = min(32, max(16, int(u.GetSystemMetrics(_SM_CXSMICON))))   # 小图（标题栏 / Alt+Tab 备用）
        bg = max(32, int(u.GetSystemMetrics(_SM_CXICON)))              # 大图（任务栏 / Alt+Tab）
        big = u.LoadImageW(None, path, _IMAGE_ICON, bg, bg, _LR_LOADFROMFILE)
        small = u.LoadImageW(None, path, _IMAGE_ICON, sm, sm, _LR_LOADFROMFILE)
        h = wintypes_hwnd(hwnd)
        # SendMessageTimeout 而非 SendMessage：窗口线程若卡住，这里最多等 1 秒
        u.SendMessageTimeoutW.restype = ctypes.c_ssize_t
        u.SendMessageTimeoutW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
                                          wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t)]
        for which, icon in ((_ICON_BIG, big), (_ICON_SMALL, small)):
            if icon:
                u.SendMessageTimeoutW(h, _WM_SETICON, which, icon, _SMTO_ABORTIFHUNG, 1000, None)
        return bool(big or small)
    except Exception:
        return False


# ────────────────────────────────────────────────────────
# 自绘标题栏：原生窗口去掉 WS_CAPTION，顶栏（页面 .rail）兼作标题栏
# ────────────────────────────────────────────────────────
#   为什么：Windows 10 没法给标题栏单独配色（见上），深色界面顶上永远横着一条
#   系统浅色标题栏。与其凑合，不如把原生标题栏整个去掉，标题栏该有的三件事
#   由页面顶栏 + 本节的窗口控制器分担：
#     • 拖动／双击最大化      js/windowControls.js → POST /api/window
#     • 最小化／最大化／关闭  同上（发与原生按钮相同的窗口消息，关窗拦截照常生效）
#     • 四边缩放、阴影、贴边分屏（Win + 方向键）、Alt+Space、Alt+F4
#                              全是原生行为——只去掉 WS_CAPTION，WS_THICKFRAME /
#                              WS_MAXIMIZEBOX / WS_SYSMENU 原样保留
#   无标题栏的带框窗口最大化时会盖住任务栏（系统把没有标题栏的窗口当全屏窗口
#   处理），所以给窗口换一层窗口过程接 WM_GETMINMAXINFO，把最大化矩形钳到所在
#   显示器的工作区。回调在窗口线程（主线程的 WinForms 消息循环）里执行，只做一次
#   指针改写，不碰任何 .NET 对象（js_api 那层曾在这里递归死锁）。
#   顺带在同一个窗口过程里处理 WinForms 还原后多补的那一刀尺寸、顶部框架那条
#   黑条（WM_NCCALCSIZE / WM_NCHITTEST，见下），以及窗口以 hidden=True 建出、
#   去标题栏后再 show()（见 _decorate_window_async）。
_WS_CAPTION = 0x00C00000
_GWL_STYLE = -16
_SWP_FRAMECHANGED = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0200 | 0x0020   # NOSIZE|NOMOVE|NOZORDER|NOOWNERZORDER|FRAMECHANGED|NOACTIVATE
_SWP_MOVEONLY = 0x0001 | 0x0004 | 0x0010 | 0x0200                       # NOSIZE|NOZORDER|NOACTIVATE
_WM_GETMINMAXINFO = 0x0024
_WM_SYSCOMMAND = 0x0112
_WM_CLOSE = 0x0010
_SC_MINIMIZE = 0xF020
_SC_RESTORE = 0xF120
_SW_MAXIMIZE, _SW_MINIMIZE, _SW_RESTORE = 3, 6, 9
_MONITOR_DEFAULTTONEAREST = 2
_SMTO_ABORTIFHUNG = 0x0002


class _MINMAXINFO(ctypes.Structure):
    _fields_ = [("ptReserved", wintypes.POINT), ("ptMaxSize", wintypes.POINT),
                ("ptMaxPosition", wintypes.POINT), ("ptMinTrackSize", wintypes.POINT),
                ("ptMaxTrackSize", wintypes.POINT)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]


def _win32() -> ctypes.WinDLL:
    """user32，带好签名（64 位下 handle／指针不当 int 截断）。"""
    u = ctypes.windll.user32
    for name, res, args in (
            ("GetWindowLongPtrW", ctypes.c_ssize_t, [wintypes.HWND, ctypes.c_int]),
            ("SetWindowLongPtrW", ctypes.c_ssize_t, [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]),
            ("SetWindowPos", wintypes.BOOL, [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                             ctypes.c_int, ctypes.c_int, wintypes.UINT]),
            ("GetWindowRect", wintypes.BOOL, [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]),
            ("GetClientRect", wintypes.BOOL, [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]),
            ("ClientToScreen", wintypes.BOOL, [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]),
            ("IsZoomed", wintypes.BOOL, [wintypes.HWND]),
            ("ShowWindowAsync", wintypes.BOOL, [wintypes.HWND, ctypes.c_int]),
            ("PostMessageW", wintypes.BOOL, [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]),
            ("MonitorFromWindow", wintypes.HMONITOR, [wintypes.HWND, wintypes.DWORD]),
            ("GetMonitorInfoW", wintypes.BOOL, [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]),
            ("GetDpiForWindow", wintypes.UINT, [wintypes.HWND]),
    ):
        try:
            fn = getattr(u, name)
            fn.restype, fn.argtypes = res, args
        except AttributeError:
            pass                        # GetDpiForWindow：Win10 1607 之前没有
    return u


def _has_style_api() -> bool:
    """取得到窗口样式接口（64 位恒有 GetWindowLongPtrW；32 位用 GetWindowLongW）。"""
    u = ctypes.windll.user32
    return bool(hasattr(u, "GetWindowLongPtrW") or hasattr(u, "GetWindowLongW"))


def _get_style(hwnd: int) -> int:
    u = ctypes.windll.user32
    fn = getattr(u, "GetWindowLongPtrW", None) or u.GetWindowLongW
    return int(fn(wintypes.HWND(hwnd), _GWL_STYLE) or 0) & 0xFFFFFFFF


def _set_style(hwnd: int, style: int) -> None:
    u = ctypes.windll.user32
    fn = getattr(u, "SetWindowLongPtrW", None) or u.SetWindowLongW
    fn(wintypes.HWND(hwnd), _GWL_STYLE, ctypes.c_ssize_t(style))


def _strip_caption(hwnd: int) -> bool:
    """去掉原生标题栏（WS_CAPTION），其余样式不动。回 True = 现在的窗口没有标题栏。"""
    if not hwnd or sys.platform != "win32" or not _has_style_api():
        return False
    try:
        st = _get_style(hwnd)
        if st & _WS_CAPTION:
            _set_style(hwnd, st & ~_WS_CAPTION)
            _win32().SetWindowPos(wintypes.HWND(hwnd), None, 0, 0, 0, 0, _SWP_FRAMECHANGED)
        return True
    except Exception:
        return False


def _refresh_frame(hwnd: int) -> None:
    """让系统重算一次非客户区（发 WM_NCCALCSIZE）：窗口过程装好后，客户区顶边
    立刻盖住顶部框架，不必等到第一次改尺寸。"""
    try:
        _win32().SetWindowPos(wintypes.HWND(hwnd), None, 0, 0, 0, 0, _SWP_FRAMECHANGED)
    except Exception:
        pass


def _maxinfo_fit(max_pos, max_size, mon, work):
    """把最大化矩形从「整块显示器」钳到工作区的纯计算（便于单测）。

    max_pos / max_size 是默认过程填好的 ptMaxPosition / ptMaxSize（坐标相对显示器
    左上角）；mon / work 是 (left, top, right, bottom)。默认值 = 显示器矩形向四边
    各扩一圈边框——无标题栏的窗口系统不会给任务栏让位。先由默认值反推四边边框
    厚度，再用「工作区 + 同样的边框」重算：最大化后客户区正好铺满任务栏以外的
    区域，和带标题栏的窗口一致。回 (新 ptMaxPosition, 新 ptMaxSize)。
    """
    mw, mh = mon[2] - mon[0], mon[3] - mon[1]
    fl, ft = -max_pos[0], -max_pos[1]          # 左 / 上边框
    fr, fb = max_size[0] - mw - fl, max_size[1] - mh - ft   # 右 / 下边框
    return ((work[0] - mon[0] - fl, work[1] - mon[1] - ft),
            ((work[2] - work[0]) + fl + fr, (work[3] - work[1]) + ft + fb))


def _clamp_maxinfo(hwnd: int, lparam: int) -> None:
    """WM_GETMINMAXINFO：默认过程已先算好，这里按所在显示器的工作区改写。"""
    u = _win32()
    mon = _MONITORINFO()
    mon.cbSize = ctypes.sizeof(_MONITORINFO)
    hmon = u.MonitorFromWindow(wintypes.HWND(hwnd), _MONITOR_DEFAULTTONEAREST)
    if not hmon or not u.GetMonitorInfoW(hmon, ctypes.byref(mon)):
        return
    pmi = ctypes.cast(ctypes.c_void_p(lparam & 0xFFFFFFFFFFFFFFFF),
                      ctypes.POINTER(_MINMAXINFO)).contents
    m, w = mon.rcMonitor, mon.rcWork
    (pmi.ptMaxPosition.x, pmi.ptMaxPosition.y), (pmi.ptMaxSize.x, pmi.ptMaxSize.y) = _maxinfo_fit(
        (pmi.ptMaxPosition.x, pmi.ptMaxPosition.y), (pmi.ptMaxSize.x, pmi.ptMaxSize.y),
        (m.left, m.top, m.right, m.bottom), (w.left, w.top, w.right, w.bottom))


# 直接改 GWL_WNDPROC 做子类（SetWindowSubclass 的登记表按线程存放：从工作线程调用
# 返回 TRUE 但窗口线程根本查不到，回调一次都不会来——实机踩过）。
_WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                              wintypes.LPARAM)
_GWL_WNDPROC = -4
_WM_NCDESTROY = 0x0082
_wndproc_hook = None                 # 回调对象：进程存活期间绝不释放（被 GC 即野指针）
_prev_wndprocs: dict = {}            # hwnd → 原窗口过程


def _call_prev(prev: int, hwnd, msg, wparam, lparam) -> int:
    u = ctypes.windll.user32
    u.CallWindowProcW.restype = ctypes.c_ssize_t
    u.CallWindowProcW.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT,
                                  wintypes.WPARAM, wintypes.LPARAM]
    return u.CallWindowProcW(ctypes.c_void_p(prev), wintypes.HWND(hwnd), msg, wparam, lparam)


# ── 还原后 WinForms 会多补一刀尺寸 ───────────────────────────────
#   窗口从最大化／最小化还原时，系统先按保存的正常矩形摆好；紧接着 WinForms 在
#   WM_SIZE 里按「它以为的非客户区」（FormBorderStyle 仍算着标题栏）把客户区补回
#   缓存大小 → SetWindowPos(NOMOVE|NOZORDER|NOACTIVATE) 把窗口再撑大一圈（实机
#   150%：每还原一次 +2×+36 px）。这里记下系统给的还原矩形，紧随其后那一次纯改
#   尺寸按回这个矩形——在 WM_WINDOWPOSCHANGING 里直接改 WINDOWPOS，窗口不会闪。
_WM_WINDOWPOSCHANGING = 0x0046
_WM_SIZE = 0x0005
_SWP_NOSIZE = 0x0001
_RESIZE_ONLY_FLAGS = 0x0002 | 0x0004 | 0x0010     # NOMOVE|NOZORDER|NOACTIVATE
_restore_guard: dict = {}                         # hwnd → (armed_at, cx, cy)
_win_state: dict = {}                             # hwnd → 最近一次 WM_SIZE 的 code（0 正常 / 1 最小化 / 2 最大化）


class _WINDOWPOS(ctypes.Structure):
    _fields_ = [("hwnd", wintypes.HWND), ("hwndInsertAfter", wintypes.HWND), ("x", ctypes.c_int),
                ("y", ctypes.c_int), ("cx", ctypes.c_int), ("cy", ctypes.c_int), ("flags", wintypes.UINT)]


def _window_pos(lparam: int):
    return ctypes.cast(ctypes.c_void_p(lparam & 0xFFFFFFFFFFFFFFFF), ctypes.POINTER(_WINDOWPOS)).contents


def _guard_restore(hwnd, lparam) -> None:
    p = _window_pos(lparam)
    now = time.perf_counter()
    g = _restore_guard.get(hwnd)
    if g is not None and now - g[0] >= 0.1:
        _restore_guard.pop(hwnd, None)
        g = None                                     # 过期：后面那下不是 WinForms 补的
    if g is not None:
        if p.flags & _SWP_NOSIZE:
            return                                   # 只改 Z 序／位置的消息（如模态框抢激活）：守卫继续等
        _restore_guard.pop(hwnd, None)
        if p.flags == _RESIZE_ONLY_FLAGS and (p.cx != g[1] or p.cy != g[2]):
            p.cx, p.cy = g[1], g[2]
        return
    # 还原自己的那一条 WINDOWPOSCHANGING：此刻 WS_MAXIMIZE 位已经清了（IsZoomed 不可靠），
    # 用上一条 WM_SIZE 记的状态判断——还原前窗口还在最大化 / 最小化态
    if (p.flags & _SWP_NOSIZE) or _win_state.get(hwnd, 0) == 0:
        return
    _restore_guard[hwnd] = (now, p.cx, p.cy)       # 正在还原：记下系统给的还原矩形


# ── 顶部框架那条黑条 ─────────────────────────────────────────────
#   只去 WS_CAPTION、留着 WS_THICKFRAME 时，窗口顶上仍留着一圈「框架」高度
#   （边框 + 内边距，150% 下 10 px）：DWM 在这块不画任何东西 → 显示成一条黑
#   条，深色主题下看不出来，浅色主题下就露馅。处理法同 Windows Terminal：在
#   WM_NCCALCSIZE 里把客户区顶边拉回窗口矩形顶边（左右下的默认内缩不动，1 px
#   可见边框与阴影照旧由 DWM 画）；最大化时不动——那时窗口矩形本来就比屏幕大一
#   圈，默认内缩正好让客户区从屏幕顶边开始。顶边变成客户区后系统不再把它判成
#   缩放边，所以在 WM_NCHITTEST 里自己判：窗口矩形顶上那一条 → HTTOP（含两角）。
_WM_NCCALCSIZE = 0x0083
_WM_NCHITTEST = 0x0084
_HTTOP, _HTTOPLEFT, _HTTOPRIGHT = 12, 13, 14
_frame_top: dict = {}                             # hwnd → 顶部框架高度（原过程算出的客户区顶边离窗口顶边的距离）


class _NCCALCSIZE_PARAMS(ctypes.Structure):
    _fields_ = [("rgrc", wintypes.RECT * 3), ("lppos", ctypes.POINTER(_WINDOWPOS))]


def _nc_calc_cover_top(hwnd, prev, wparam, lparam) -> int:
    """WM_NCCALCSIZE（wParam=TRUE）：先让原过程按标准框架算，再把客户区顶边拉回窗口顶边。"""
    u = _win32()
    hw = wintypes.HWND(hwnd)
    if u.IsZoomed(hw):
        return _call_prev(prev, hwnd, _WM_NCCALCSIZE, wparam, lparam)
    p = ctypes.cast(ctypes.c_void_p(lparam & 0xFFFFFFFFFFFFFFFF),
                    ctypes.POINTER(_NCCALCSIZE_PARAMS)).contents
    original_top = p.rgrc[0].top
    res = _call_prev(prev, hwnd, _WM_NCCALCSIZE, wparam, lparam)
    if res == 0:
        _frame_top[hwnd] = p.rgrc[0].top - original_top   # 记下框架高度：命中测试按它划顶边缩放带
        p.rgrc[0].top = original_top
    return res


def _nc_hit_top_band(hwnd, lparam):
    """WM_NCHITTEST：窗口矩形顶上那一条缩放带（现在是客户区）→ HTTOP / HTTOPLEFT /
    HTTOPRIGHT；其余回 None 交给原过程。缩放带高度取原过程算出的框架高度——
    实机 SM_CYPADDING 返回 1204（坏值），系统度量不可信。"""
    u = _win32()
    hw = wintypes.HWND(hwnd)
    if u.IsZoomed(hw):
        return None
    x = ctypes.c_short(lparam & 0xFFFF).value
    y = ctypes.c_short((lparam >> 16) & 0xFFFF).value
    rc = wintypes.RECT()
    u.GetWindowRect(hw, ctypes.byref(rc))
    fy = _frame_top.get(hwnd) or 8
    if rc.left <= x < rc.right and rc.top <= y < rc.top + fy:
        cr = wintypes.RECT()
        u.GetClientRect(hw, ctypes.byref(cr))
        fx = max(0, (rc.right - rc.left - cr.right) // 2)     # 左右框架（含不可见缩放边）
        if x < rc.left + fx:
            return _HTTOPLEFT
        if x >= rc.right - fx:
            return _HTTOPRIGHT
        return _HTTOP
    return None


def _hook_proc(hwnd, msg, wparam, lparam):
    """子类窗口过程：拦 WM_GETMINMAXINFO（最大化不盖任务栏）、WM_WINDOWPOSCHANGING
    （还原后 WinForms 的多余补尺寸）、WM_NCCALCSIZE / WM_NCHITTEST（顶部框架），
    其余原样交回原过程。"""
    prev = _prev_wndprocs.get(hwnd)
    try:
        if prev and msg == _WM_SIZE:
            _win_state[hwnd] = int(wparam) & 0xFFFF          # 0 正常 / 1 最小化 / 2 最大化
        if prev and msg == _WM_WINDOWPOSCHANGING:
            _guard_restore(hwnd, lparam)
    except Exception:
        pass
    try:
        if msg == _WM_NCDESTROY and prev:      # 窗口正在销毁：先交回原过程收尾，再清登记
            res = _call_prev(prev, hwnd, msg, wparam, lparam)
            _prev_wndprocs.pop(hwnd, None)
            _win_state.pop(hwnd, None)
            _restore_guard.pop(hwnd, None)
            _frame_top.pop(hwnd, None)
            return res
        if msg == _WM_GETMINMAXINFO and prev:
            res = _call_prev(prev, hwnd, msg, wparam, lparam)
            _clamp_maxinfo(hwnd, int(lparam))
            return res
        if prev and msg == _WM_NCCALCSIZE and wparam:
            return _nc_calc_cover_top(hwnd, prev, wparam, lparam)
        if prev and msg == _WM_NCHITTEST:
            hit = _nc_hit_top_band(hwnd, lparam)
            if hit is not None:
                return hit
        if prev:
            return _call_prev(prev, hwnd, msg, wparam, lparam)
    except Exception:
        pass
    u = ctypes.windll.user32
    u.DefWindowProcW.restype = ctypes.c_ssize_t
    u.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    return u.DefWindowProcW(wintypes.HWND(hwnd), msg, wparam, lparam)


def _install_maxinfo_fix(hwnd: int) -> bool:
    """给窗口换上带 WM_GETMINMAXINFO 修正的窗口过程（幂等）。"""
    global _wndproc_hook
    if not hwnd or sys.platform != "win32":
        return False
    if hwnd in _prev_wndprocs:
        return True
    try:
        if _wndproc_hook is None:
            _wndproc_hook = _WNDPROC(_hook_proc)
        u = ctypes.windll.user32
        u.SetWindowLongPtrW.restype = ctypes.c_ssize_t
        u.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        prev = u.SetWindowLongPtrW(wintypes.HWND(hwnd), _GWL_WNDPROC,
                                   ctypes.cast(_wndproc_hook, ctypes.c_void_p).value)
        if not prev:
            return False
        _prev_wndprocs[hwnd] = prev
        return True
    except Exception:
        return False


def _remove_maxinfo_fix(hwnd: int) -> None:
    """关窗前把窗口过程换回去：此后窗口线程不再进任何 Python 代码。"""
    prev = _prev_wndprocs.pop(hwnd, None)
    if not hwnd or not prev:
        return
    try:
        u = ctypes.windll.user32
        u.SetWindowLongPtrW.restype = ctypes.c_ssize_t
        u.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        u.SetWindowLongPtrW(wintypes.HWND(hwnd), _GWL_WNDPROC, prev)
    except Exception:
        pass


def _dpi_scale(hwnd: int) -> float:
    """窗口所在显示器的缩放（150% → 1.5）；取不到按 1。"""
    try:
        dpi = int(_win32().GetDpiForWindow(wintypes.HWND(hwnd)))
        return dpi / 96.0 if dpi else 1.0
    except Exception:
        return 1.0


def _work_area(hwnd: int):
    """窗口所在显示器的工作区 (left, top, right, bottom)，物理像素；失败回 None。"""
    try:
        u = _win32()
        mon = _MONITORINFO()
        mon.cbSize = ctypes.sizeof(_MONITORINFO)
        hmon = u.MonitorFromWindow(wintypes.HWND(hwnd), _MONITOR_DEFAULTTONEAREST)
        if not hmon or not u.GetMonitorInfoW(hmon, ctypes.byref(mon)):
            return None
        w = mon.rcWork
        return (w.left, w.top, w.right, w.bottom)
    except Exception:
        return None


def _window_rect(hwnd: int):
    r = wintypes.RECT()
    if not _win32().GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(r)):
        return None
    return (r.left, r.top, r.right, r.bottom)


class _WindowController:
    """页面顶栏（自绘标题栏）的窗口操作，经 /api/window 从 HTTP 线程调用。

    只用线程安全的 Win32（PostMessage / ShowWindowAsync / SetWindowPos），不进
    窗口线程、不碰 pywebview 对象。找不到窗口（已关闭）时各操作静默回 ok=False。
    """

    def _hwnd(self) -> int:
        h = _find_app_hwnd()
        if h and _get_style(h) & _WS_CAPTION:   # 句柄若被 WinForms 重建过，标题栏会回来 → 顺手再去掉
            _strip_caption(h)
            _install_maxinfo_fix(h)
        return h

    def info(self) -> dict:
        h = self._hwnd()
        zoomed = bool(_win32().IsZoomed(wintypes.HWND(h))) if h else False
        return {"native": True, "maximized": zoomed}

    def minimize(self) -> dict:
        h = self._hwnd()
        if h:
            _win32().PostMessageW(wintypes.HWND(h), _WM_SYSCOMMAND, _SC_MINIMIZE, 0)
        return {"ok": bool(h)}

    def toggle_maximize(self) -> dict:
        h = self._hwnd()
        if not h:
            return {"ok": False, "maximized": False}
        u = _win32()
        was = bool(u.IsZoomed(wintypes.HWND(h)))
        u.ShowWindowAsync(wintypes.HWND(h), _SW_RESTORE if was else _SW_MAXIMIZE)
        return {"ok": True, "maximized": not was}

    def close(self) -> dict:
        """与点原生 ✕／Alt+F4 走完全同一条路径（WM_CLOSE → pywebview closing → 关窗拦截）。"""
        h = self._hwnd()
        if h:
            _win32().PostMessageW(wintypes.HWND(h), _WM_CLOSE, 0, 0)
        return {"ok": bool(h)}

    def move(self, dx: float, dy: float) -> dict:
        """按拖动增量平移窗口。dx/dy 是 CSS 像素（页面 screenX/Y 的差），换成物理像素。"""
        h = self._hwnd()
        if not h or (not dx and not dy):
            return {"ok": bool(h)}
        r = _window_rect(h)
        if not r:
            return {"ok": False}
        s = _dpi_scale(h)
        _win32().SetWindowPos(wintypes.HWND(h), None, r[0] + round(dx * s), r[1] + round(dy * s), 0, 0,
                              _SWP_MOVEONLY)
        return {"ok": True}

    def begin_drag(self, x: float, y: float) -> dict:
        """拖动开始（mousedown）。窗口最大化着 → 先还原并挪到指针下方，回 restored=True
        让页面重设拖动基准点（与拖原生标题栏时「窗口跳到指针下」的手感一致）。"""
        h = self._hwnd()
        if not h:
            return {"ok": False, "restored": False}
        u = _win32()
        hw = wintypes.HWND(h)
        if not u.IsZoomed(hw):
            return {"ok": True, "restored": False}
        work = _work_area(h)
        s = _dpi_scale(h)
        px, py = x * s, y * s                  # 指针的物理像素位置
        u.SendMessageTimeoutW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
                                          wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_size_t)]
        u.SendMessageTimeoutW.restype = ctypes.c_ssize_t
        u.SendMessageTimeoutW(hw, _WM_SYSCOMMAND, _SC_RESTORE, 0, _SMTO_ABORTIFHUNG, 1000, None)
        r = _window_rect(h)
        if not r:
            return {"ok": False, "restored": True}
        if work:                                # 窗口按原相对位置落到指针下，别整个跑到指针一侧之外
            rel = (px - work[0]) / max(1, work[2] - work[0])
            rel = min(0.9, max(0.1, rel))
        else:
            rel = 0.5
        p = wintypes.POINT(0, 0)
        u.ClientToScreen(hw, ctypes.byref(p))
        top_inset = p.y - r[1]                  # 上边框厚度：让顶栏（而不是边框）贴在指针下
        u.SetWindowPos(hw, None, round(px - (r[2] - r[0]) * rel), round(py - top_inset - 14 * s), 0, 0,
                       _SWP_MOVEONLY)
        return {"ok": True, "restored": True}


def _native_hwnd(window) -> int:
    """从 pywebview 的窗体对象直接取 HWND（标题查找的兜底）；窗体还没建出来回 0。"""
    try:
        native = getattr(window, "native", None) if window is not None else None
        return int(native.Handle.ToInt64()) if native is not None else 0
    except Exception:
        return 0


def _decorate_window_async(native: bool, window=None):
    """背景轮询，待窗口建立后套用程序图标与标题栏处理（原生 / Edge 皆适用）。

    窗口建立有延迟，且 DWM／WM_SETICON／改样式 都需 HWND 存在后才能套 ——
    故短轮询，全部完成（或逾时）即停。独立 daemon 线程执行，不阻塞主流程。

    原生窗口是 hidden=True 建出来的：先去掉原生标题栏（WS_CAPTION）、挂上「最大化
    不盖任务栏」的修正、挂好图标，然后才 window.show()。这样首帧就是自绘标题栏，
    不会先闪一下系统标题栏（实测：不这么做会带着标题栏可见 10～35ms）。
    窗口无论如何都要放出来——装饰失败也不能把用户晾在「没有窗口」。
    """
    ico = _resolve_icon_path()
    dark = _resolve_dark(_initial_theme)

    def worker():
        themed = False
        iconed = ico is None          # 无 icon 档则视为「已处理」（只做标题栏）
        bare = not native             # Edge 窗口的标题栏去不掉 → 视为已处理
        revealed = False

        def reveal():
            nonlocal revealed
            if revealed or window is None:
                return
            revealed = True
            try:
                window.show()
            except Exception:
                pass

        try:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                hwnd = _find_app_hwnd() or _native_hwnd(window)
                if hwnd:
                    if not themed:
                        themed = _set_titlebar(hwnd, dark)
                    if not bare:
                        _strip_caption(hwnd)
                        if _install_maxinfo_fix(hwnd) and not (_get_style(hwnd) & _WS_CAPTION):
                            _refresh_frame(hwnd)
                            bare = True
                    if not iconed:
                        iconed = _set_window_icon(hwnd, ico)
                    reveal()
                    if themed and iconed and bare:
                        return
                time.sleep(0.02 if not revealed else 0.1)   # 窗口还没放出来时盯紧一点
        finally:
            reveal()

    threading.Thread(target=worker, name="window-decorate", daemon=True).start()


# ════════════════════════════════════════════════════════
# 前置检测：系统是否具备 WebView2 Runtime（原生窗口的前提）
# ════════════════════════════════════════════════════════
#   为何需要：缺 WebView2 Runtime 时，pywebview 仍会「开出窗口」但 WebView2
#   控制项初始化失败 —— edgechromium 只记 log 后 return，**不丢例外、不关窗**，
#   于是 webview.start() 既不返回也不报错 → 我们的 Edge fallback 永远不会触发，
#   使用者只看到一个空白窗口（像整个程序坏掉）。故启动前先用官方注册表键判定，
#   不具备就直接走 Edge --app（纯 Chromium，不需 WebView2/.NET）。
#   （缺 .NET 的情况则由 run_native_window 内的例外处理干净退回 Edge。）
_WEBVIEW2_CLIENT = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"


def webview2_available() -> bool:
    """检测系统是否已安装 WebView2 Runtime（Evergreen 或 per-user）。"""
    if sys.platform != "win32":
        return False
    import winreg
    for hive, path in (
        (winreg.HKEY_LOCAL_MACHINE,
         rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_CLIENT}"),
        (winreg.HKEY_LOCAL_MACHINE,
         rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_CLIENT}"),
        (winreg.HKEY_CURRENT_USER,
         rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_CLIENT}"),
    ):
        try:
            with winreg.OpenKey(hive, path) as k:
                pv, _ = winreg.QueryValueEx(k, "pv")
                if pv and pv not in ("", "0.0.0.0"):
                    return True
        except OSError:
            continue
    return False


# ════════════════════════════════════════════════════════
# 主要：原生 WebView2 窗口（pywebview，只加载网址、无 js_api）
# ════════════════════════════════════════════════════════
def _confirm_quit_with_task(label: str) -> bool:
    """有任务进行中时弹原生确认框。回 True=用户确认退出（放弃任务）。"""
    if sys.platform != "win32":
        return True
    import ctypes as _ct
    MB_OKCANCEL, MB_ICONWARNING = 0x1, 0x30
    msg = (f"{label}尚未完成。\n\n现在退出将中断该任务，未保存的识别结果会丢失。"
           "\n确定要退出吗？")
    r = _ct.windll.user32.MessageBoxW(0, msg, APP_NAME, MB_OKCANCEL | MB_ICONWARNING)
    return r == 1        # IDOK=1


def run_native_window(url: str) -> bool:
    """以原生 WebView2 窗口加载 url，阻塞至关窗回 True；不可用/失败回 False。"""
    try:
        import webview
    except Exception:
        return False
    try:
        # 允许下载：原生 WebView2 默认 ALLOW_DOWNLOADS=False 会「静默取消」<a download>，
        # 导致「字幕存档」按钮没有任何反应、也不跳存档窗口。开启后 edgechromium 会弹
        # 原生 Save 窗口让使用者选位置。
        try:
            webview.settings['ALLOW_DOWNLOADS'] = True
        except Exception:
            pass
        x, y, w, h, mn_w, mn_h = fit_window_to_screen(WIN_W, WIN_H, MIN_W, MIN_H)
        # hidden=True：窗口先建着不显示，等去掉系统标题栏 / 挂好图标后再 show()
        # （见 _decorate_window_async）。首帧就是自绘标题栏，不闪系统标题栏。
        window = webview.create_window(
            APP_NAME, url=url, hidden=True,
            x=x, y=y, width=w, height=h, min_size=(mn_w, mn_h),
        )

        # 自绘标题栏：页面顶栏的最小化／最大化／关闭／拖动经 HTTP 落到 HWND。
        # 必须在开窗前登记——页面一加载就会问 /api/window「我是不是原生窗口」。
        if _BACKEND_REF[0] is not None:
            _BACKEND_REF[0].set_window_controller(_WindowController())

        # 关窗拦截：closing 处理函数回 False → pywebview 取消本次关闭
        # （winforms.on_closing 同步执行，弹原生 MessageBox 安全）。
        def _on_closing():
            ok = _allow_close()
            if ok:
                _remove_maxinfo_fix(_find_app_hwnd())   # 摘掉子类：此后窗口线程不再进 Python
            return ok

        def _allow_close() -> bool:
            backend = _BACKEND_REF[0]
            if backend is None or not backend.has_running_tasks():
                return True                       # 无任务 → 直接关
            if not _confirm_quit_with_task(backend.running_task_label()):
                return False                      # 用户取消 → 留在程序
            try:
                backend.cancel()                  # 确认退出 → 通知转录停止
            except Exception:
                pass
            return True

        window.events.closing += _on_closing
        _decorate_window_async(native=True, window=window)   # 建窗后：去标题栏、图标、再放窗口
        ico = _resolve_icon_path()
        webview.start(icon=str(ico) if ico else None)   # 阻塞至窗口关闭（在主线程）；icon=WinForms 建窗时即挂 Form.Icon
        return True
    except Exception as e:
        print(f"[{APP_NAME}] 原生窗口失败，改用 Edge：{e}")
        return False


# ════════════════════════════════════════════════════════
# Fallback：系统 Microsoft Edge --app 无痕窗口
# ════════════════════════════════════════════════════════
def _find_edge() -> str | None:
    for c in [
        Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Edge/Application/msedge.exe",
    ]:
        if c and Path(c).is_file():
            return str(c)
    return None


def _profile_dir() -> str:
    base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME / "edge-profile"
    base.mkdir(parents=True, exist_ok=True)
    return str(base)


def open_edge_app(url: str) -> subprocess.Popen | None:
    edge = _find_edge()
    if edge:
        _, _, w, h, _, _ = fit_window_to_screen(WIN_W, WIN_H, MIN_W, MIN_H)
        args = [
            edge, f"--app={url}", "--inprivate",
            f"--user-data-dir={_profile_dir()}",
            f"--window-size={w},{h}",
            "--no-first-run", "--no-default-browser-check", "--disable-sync",
            "--disable-background-networking",
            "--disable-features=msImplicitSignin,msEdgeSyncEnabled,msEdgeWelcomePage,EdgeFollowEnabled",
        ]
        flags = 0x08000000 if sys.platform == "win32" else 0
        try:
            proc = subprocess.Popen(args, creationflags=flags)
            _decorate_window_async(native=False)   # Edge --app 窗口：标题栏去不掉，只能套 DWM 配色 + 图标
            return proc
        except Exception:
            pass
    webbrowser.open(url)
    return None


def _cli_argv() -> list[str] | None:
    """有带已知子命令（或 --help/--version）→ 返回要交给 CLI 的 argv；否则 None。

    判断刻意保守：只认 cli_mode.SUBCOMMANDS 里的字，其余一律当作「正常启动
    GUI」。这样就算使用者的捷径或文件关联打开时带了奇怪参数，也不会意外变成无头模式。
    """
    argv = sys.argv[1:]
    if not argv:
        return None
    from cli_mode import SUBCOMMANDS
    for a in argv:
        if a in SUBCOMMANDS:
            return argv
        if a in ("-h", "--help", "--version"):
            return argv
        if not a.startswith("-"):        # 第一个非标志不是子命令 → 不是 CLI
            break
    return None


def _ask_existing_instance(state: dict) -> str:
    """已有实例在运行 → 询问使用者：'focus' / 'parallel' / 'quit'。

    「是」聚焦已有窗口（默认，最安全）／「否」仍要并行／「取消」退出。
    无 tkinter 或对话框异常 → 'parallel'：守卫只提供更好的选择，绝不把
    程序挡在门外（例如服务器／无桌面环境下 tkinter 不可用）。
    """
    try:
        import tkinter as tk
        from tkinter import messagebox
    except Exception:
        return "parallel"
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            extra = ""
            if state.get("url"):
                extra = (f"\n\n已有窗口：{state['url']}"
                         f"（PID {state.get('pid', '?')}）")
            yes = messagebox.askyesnocancel(
                f"{APP_NAME} — 已在运行",
                "检测到另一个实例正在运行。" + extra +
                "\n\n「是」打开已有窗口\n"
                "「否」仍要再开一个（并行转录会争用 GPU/显存，"
                "两个实例也可能互相覆盖输出，建议只开一个）\n"
                "「取消」退出",
                parent=root)
        finally:
            root.destroy()
    except Exception:
        return "parallel"
    if yes is True:
        return "focus"
    if yes is False:
        return "parallel"
    return "quit"


def main():
    # ── MOTW 自清（onedir 发行版必需，必须最先执行）─────────────────────
    #   发行 zip 解压时 Zone.Identifier 落到 _internal 的每个 DLL，.NET 拒载
    #   带 MOTW 的程序集 → pythonnet/clr 失败、pywebview 静默回退 Edge。
    #   onefile 时代 DLL 运行时解压到 %TEMP% 无 MOTW 天然免疫；onedir 改为
    #   启动自清（详见 motw_unblock）。要在 clr 载入前 → 放 main() 第一行，
    #   CLI 分支之前（顺带让 CLI 也能清）。
    try:
        from motw_unblock import unblock_app_files
        unblock_app_files()
    except Exception:
        pass

    # ── 无头 CLI 模式（给外部 Agent／脚本）──────────────────────────────
    #   带子命令就完全不开窗口、不起 server，执行完即退出并返回退出码。
    cli = _cli_argv()
    if cli is not None:
        setup_kill_on_close_job()        # 子程序（crispasr.exe 等）仍要连带回收
        from cli_mode import main as cli_main
        sys.exit(cli_main(cli))

    # 先把自己绑进 Job Object：此后 start_load()/转录派生的 crispasr.exe、
    # chatllm main.exe（FA 对齐）等子程序都会自动纳入同一 Job，关窗时连带被杀。
    # handle 由 proc_guard 模块级变量持有（生命周期 == 进程），无须在此保管。
    setup_kill_on_close_job()

    # 设置独立 AppUserModelID（要在开任何窗口前）→ 任务栏图标不跟 python.exe 共享。
    set_app_user_model_id()

    # ── 单实例守卫 ──────────────────────────────────────────────────────
    # 安装目录是共享的（subtitles/ 输出、settings.json、logs/、crispasr/ 与
    # ffmpeg/ 的解压、ov_models/ 的下载）。两个实例并行会互相覆盖产物、并发
    # 解压／删除对方正在运行的 crispasr.exe、把日志混成一条（反馈 #6）。
    # 第二个实例先问使用者：聚焦已有窗口 / 仍要并行 / 退出。
    from instance_lock import SingleInstance
    guard = SingleInstance("STTMiniTool")
    try:
        is_first = guard.acquire()
    except Exception:
        is_first, guard = True, None      # 守卫不可用 → 照常启动，绝不挡路
    if not is_first and not guard.already_running:
        is_first, guard = True, None      # 锁文件打不开 ≠ 已有实例：照常启动
    if not is_first:
        choice = _ask_existing_instance(guard.read_state())
        if choice == "focus":
            url = str(guard.read_state().get("url") or "")
            if url:
                try:
                    open_edge_app(url)
                except Exception:
                    pass
            else:
                # 对方刚拿到锁、还没写 state（启动中）→ 没窗口可聚焦，记一笔即可
                try:
                    from applog import log_warn
                    log_warn("已有实例在运行但尚未写入窗口地址（启动中？），本次不启动。")
                except Exception:
                    pass
            return
        if choice == "quit":
            return
        # 并行：日志按 PID 分文件，避免与已有实例混流（作者要看 log 时能拆开）
        try:
            from applog import set_instance_suffix
            set_instance_suffix(f"-pid{os.getpid()}")
        except Exception:
            pass

    srv = WebViewServer(host="127.0.0.1", port=0)   # 随机空闲端口，只绑回环
    srv.start()
    _BACKEND_REF[0] = srv.backend
    # 启动横幅（pid/端口/日志路径）+ 把「已有实例」的落点写给下一个实例：
    # 双开排查时凭这一行就能分清是哪个进程、日志在哪个文件。
    try:
        from applog import log_info, log_path
        try:
            from version import __version__ as _ver
        except Exception:
            _ver = ""
        log_info(f"(pid {os.getpid()}) 启动 v{_ver}，端口 {srv.port}，"
                 f"日志 {log_path()}")
        if is_first and guard is not None:
            guard.write_state(pid=os.getpid(), port=srv.port,
                              url=srv.url, version=_ver)
    except Exception:
        pass
    quit_now = _register_quit(srv, guard, is_first)
    # 窗口外观：读持久化外观偏好决定初始标题栏深浅；注册回调，让 UI 切换主题时
    # 窗口标题栏实时跟着深/浅。
    global _initial_theme
    try:
        _initial_theme = srv.backend.persisted_theme()
        srv.backend.set_theme_callback(apply_titlebar_theme)
    except Exception:
        pass
    # 自动加载策略：只有「目前选择的模型已下载」时才自动加载（快速、无下载）。
    # 首次／模型未下载 → 不自动触发下载，停在模型页等使用者选好（可改选其它模型）
    # 并按「下载并加载模型」才开始下载。避免一开启就硬抓默认模型。
    try:
        if srv.backend.selected_model_present():
            srv.backend.start_load()
        else:
            print(f"[{APP_NAME}] 选择的模型尚未下载 → 等使用者于模型页确认后再下载。")
    except Exception:
        srv.backend.start_load()                     # 保底：判断失败仍尝试加载
    url = srv.url
    print(f"[{APP_NAME}] {url}")

    # 只有在系统具备 WebView2 Runtime 时才试原生窗口（否则会卡在空白窗，
    # 见 webview2_available 注释）；缺则直接走 Edge --app，不需 WebView2/.NET。
    # 原生窗口 URL 加 ?native=1 → 前端跳过 beforeunload 兜底（关闭确认由
    # pywebview closing 的原生 MessageBox 负责，避免二次弹窗）。
    has_wv2 = webview2_available()
    if not has_wv2:
        print(f"[{APP_NAME}] 未检测到 WebView2 Runtime，改用 Edge --app 窗口。")
    native_url = url + ("&" if "?" in url else "?") + "native=1"
    native_ok = has_wv2 and run_native_window(native_url)
    try:
        if not native_ok:                           # fallback：Edge --app 无痕 → 默认浏览器
            proc = open_edge_app(url)
            if proc is not None:
                proc.wait()
            else:
                threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        # 窗口已关 → 立即收网。先停 HTTP server（释放端口），再硬退出进程。
        # 为什么用 os._exit 而非正常 return：引擎可能持有常驻 DLL 等资源，
        # Vulkan context 刻意永不释放（见 vulkan-dual-context-crash）；正常
        # 直译器关闭会去清理这颗 DLL → 可能卡死成僵尸进程、持续占显存。
        # os._exit 跳过 atexit/GC/DLL 卸载，由 OS 直接回收进程与 GPU 资源；
        # 同一瞬间 Job handle 关闭 → 残余子程序一并被终止。
        try:
            srv.stop()
        finally:
            quit_now()


def _register_quit(srv, guard, is_first: bool):
    """两条退出路径挂同一份收尾，并返回它供 main() 的 finally 直接调用。

    ① 原生窗口关闭 → main() 的 finally；② 浏览器窗口（Edge --app）里用户确认
    关闭 → 前端 POST /api/shutdown → server 停完队列与 HTTP 后调用这里登记的
    回调。②不经过 main()：此前这条路上没人清 instance.json，磁盘上留着陈旧
    的 pid／URL。
    """
    def _quit():
        try:
            if is_first and guard is not None:
                guard.clear_state()     # 清掉 instance.json，别留陈旧 URL
        except Exception:
            pass
        _hard_exit(0)

    srv.set_shutdown_callback(_quit)
    return _quit


def _hard_exit(code: int = 0) -> None:
    """尽力 flush 标准流，然后 os._exit——flush 出任何问题都不能挡住硬退出。

    发行版以 console=False 打包：没有标准句柄时 sys.stdout / sys.stderr 是
    None（PyInstaller 6 的加载器不修补标准流）。旧实现在这里裸调
    sys.stdout.flush()，AttributeError 从嵌套 finally 逃逸，os._exit(0) 永远
    不执行——进程改走正常终结（卸载引擎 DLL），正是上面注释要避免的「可能
    卡成僵尸进程、持续占显存」路径，且发行版每次关窗都经过这里。
    """
    for _s in (sys.stdout, sys.stderr):
        try:
            if _s is not None:
                _s.flush()
        except Exception:
            pass
    os._exit(code)


if __name__ == "__main__":
    main()
