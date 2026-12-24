"""自绘标题栏：/api/window 的后端分发与最大化矩形计算（不碰真实窗口）

覆盖：
  • 没有窗口控制器（浏览器 / Edge fallback / 局域网端点）→ native=False，操作一律 ok=False
  • 有控制器：window_info 透传；五种 action 各自落到对应方法并带上数值参数
  • 数值字段清洗：NaN / inf / 字符串 → 0；超大值夹到 ±1e4
  • 控制器抛错 → ok=False + error，不把异常漏成 500；未知 action → ok=False
  • app_webview._maxinfo_fit：最大化矩形从整块显示器钳到工作区（底部 / 左侧任务栏）
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入
import app as core
from webview_backend import WebBackend


class FakeController:
    """app_webview._WindowController 的最小替身：只记录调用。"""

    def __init__(self, maximized=False, boom=False):
        self.calls = []
        self.maximized = maximized
        self.boom = boom

    def _rec(self, name, *a):
        if self.boom:
            raise RuntimeError("window gone")
        self.calls.append((name,) + a)

    def info(self):
        self._rec("info")
        return {"native": True, "maximized": self.maximized}

    def begin_drag(self, x, y):
        self._rec("begin_drag", x, y)
        return {"ok": True, "restored": self.maximized}

    def move(self, dx, dy):
        self._rec("move", dx, dy)
        return {"ok": True}

    def minimize(self):
        self._rec("minimize")
        return {"ok": True}

    def toggle_maximize(self):
        self._rec("toggle_maximize")
        return {"ok": True, "maximized": not self.maximized}

    def close(self):
        self._rec("close")
        return {"ok": True}


class _WindowApiCase(unittest.TestCase):
    def setUp(self):
        self._prev_srt = core.SRT_DIR
        self._prev_settings = core.SETTINGS_FILE
        self.d = Path(tempfile.mkdtemp()) / "subtitles"
        self.d.mkdir(parents=True)
        core.SRT_DIR = self.d
        core.SETTINGS_FILE = Path(tempfile.mkdtemp()) / "settings.json"
        core.SETTINGS_FILE.write_text("{}", encoding="utf-8")
        self.be = WebBackend()
        self.be._ensure_fa = lambda: False
        self.be._ensure_diarization = lambda: False

    def tearDown(self):
        core.SRT_DIR = self._prev_srt
        core.SETTINGS_FILE = self._prev_settings


class WindowApiWithoutController(_WindowApiCase):
    def test_info_is_not_native(self):
        self.assertEqual(self.be.window_info(), {"native": False, "maximized": False})

    def test_actions_are_noops(self):
        for body in ({"action": "close"}, {"action": "move", "dx": 3, "dy": 4},
                     {"action": "toggle-max"}, {}, None):
            res = self.be.window_action(body)
            self.assertFalse(res["ok"])
            self.assertFalse(res["native"])               # 页面据此不显示窗口按钮


class WindowApiWithController(_WindowApiCase):
    def setUp(self):
        super().setUp()
        self.ctrl = FakeController()
        self.be.set_window_controller(self.ctrl)

    def test_info_passthrough(self):
        self.assertEqual(self.be.window_info(), {"native": True, "maximized": False})
        self.ctrl.maximized = True
        self.assertTrue(self.be.window_info()["maximized"])

    def test_each_action_dispatches(self):
        self.assertEqual(self.be.window_action({"action": "minimize"}), {"ok": True})
        self.assertEqual(self.be.window_action({"action": "close"}), {"ok": True})
        self.assertTrue(self.be.window_action({"action": "toggle-max"})["maximized"])
        self.assertEqual(self.be.window_action({"action": "move", "dx": 1.5, "dy": -2}), {"ok": True})
        self.assertEqual(self.be.window_action({"action": "drag-start", "x": 100, "y": 40}),
                         {"ok": True, "restored": False})
        self.assertEqual(self.ctrl.calls, [
            ("minimize",), ("close",), ("toggle_maximize",),
            ("move", 1.5, -2.0), ("begin_drag", 100.0, 40.0)])

    def test_numbers_are_sanitised(self):
        f = WebBackend._finite
        self.assertEqual(f({"dx": "abc"}, "dx"), 0.0)
        self.assertEqual(f({"dx": None}, "dx"), 0.0)
        self.assertEqual(f({"dx": float("nan")}, "dx"), 0.0)
        self.assertEqual(f({"dx": float("inf")}, "dx"), 0.0)
        self.assertEqual(f({"dx": -float("inf")}, "dx"), 0.0)
        self.assertEqual(f({}, "dx"), 0.0)
        self.assertEqual(f({"dx": 10 ** 9}, "dx"), 1e4)
        self.assertEqual(f({"dx": -(10 ** 9)}, "dx"), -1e4)
        self.assertEqual(f({"dx": "12"}, "dx"), 12.0)
        self.be.window_action({"action": "move", "dx": float("nan"), "dy": 7})
        self.assertEqual(self.ctrl.calls[-1], ("move", 0.0, 7.0))

    def test_controller_error_is_reported_not_raised(self):
        self.be.set_window_controller(FakeController(boom=True))
        res = self.be.window_action({"action": "close"})
        self.assertFalse(res["ok"])
        self.assertIn("window gone", res["error"])
        info = self.be.window_info()
        self.assertFalse(info["native"])               # 窗口已经没了 → 页面当作非原生窗口

    def test_unknown_action(self):
        res = self.be.window_action({"action": "explode"})
        self.assertFalse(res["ok"])
        self.assertEqual(self.ctrl.calls, [])


class MaxInfoFit(unittest.TestCase):
    def _fit(self):
        from app_webview import _maxinfo_fit
        return _maxinfo_fit

    def test_bottom_taskbar(self):
        # 实机（1920×1200 @150%，任务栏在底部 60px）：默认值 = 显示器向四边各扩 10px
        fit = self._fit()
        pos, size = fit((-10, -10), (1940, 1220), (0, 0, 1920, 1200), (0, 0, 1920, 1140))
        self.assertEqual(pos, (-10, -10))              # 上边框仍在屏幕外
        self.assertEqual(size, (1940, 1160))           # 底边 = 工作区底 + 下边框 → 客户区不压任务栏
        # 客户区 = 窗口矩形去边框：正好是工作区
        self.assertEqual((pos[0] + 10, pos[1] + 10, pos[0] + size[0] - 10, pos[1] + size[1] - 10),
                         (0, 0, 1920, 1140))

    def test_left_taskbar(self):
        fit = self._fit()
        pos, size = fit((-8, -8), (1936, 1096), (0, 0, 1920, 1080), (200, 0, 1920, 1040))
        self.assertEqual(pos, (192, -8))
        self.assertEqual(size, (1736, 1056))
        self.assertEqual((pos[0] + 8, pos[1] + 8, pos[0] + size[0] - 8, pos[1] + size[1] - 8),
                         (200, 0, 1920, 1040))

    def test_workarea_equals_monitor_is_identity(self):
        fit = self._fit()
        # 任务栏自动隐藏：工作区 == 显示器 → 结果应与默认值完全一致
        self.assertEqual(fit((-10, -10), (1940, 1220), (0, 0, 1920, 1200), (0, 0, 1920, 1200)),
                         ((-10, -10), (1940, 1220)))


class WndProcHook(unittest.TestCase):
    """窗口过程子类：没登记过的窗口句柄，消息原样交给默认过程（不抛、不拦）"""

    def test_unhooked_hwnd_falls_through(self):
        from app_webview import _WM_NCHITTEST, _hook_proc
        lp = (300 << 16) | 500                       # MAKELPARAM(x=500, y=300)
        self.assertIsInstance(_hook_proc(0, _WM_NCHITTEST, 0, lp), int)
        self.assertIsInstance(_hook_proc(0, 0x0010, 0, 0), int)      # WM_CLOSE
        self.assertEqual(_hook_proc(0, 0x0082, 0, 0), 0)             # WM_NCDESTROY：无登记 → 清理为空操作


if __name__ == "__main__":
    unittest.main()
