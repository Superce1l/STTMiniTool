"""app_webview 关窗收尾：硬退出不能被标准流状态挡住；两条退出路径共用同一份收尾

回归：发行版以 console=False 打包，没有标准句柄时 sys.stdout / sys.stderr
是 None；旧实现在 main() 的嵌套 finally 里裸调 sys.stdout.flush()，
AttributeError 逃逸后 os._exit(0) 不执行，进程走正常终结（可能卡成僵尸、
持续占显存）。不启动窗口、不起 server，只测 _hard_exit 本身。

另：浏览器窗口（Edge --app）里用户确认关闭走 POST /api/shutdown，不经过
main() 的 finally——旧实现这条路上没人清 instance.json。
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入


class _Stream:
    def __init__(self, fail=False):
        self.flushed = 0
        self._fail = fail

    def flush(self):
        self.flushed += 1
        if self._fail:
            raise ValueError("flush exploded")


class _AppWebviewCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 入口模块连带 pywebview / 本机 server；没有桌面工具包的平台（如 CI 的
        # Linux runner）导入可能失败——跳过，而不是让整个发现过程报错。
        try:
            import app_webview
        except Exception as e:            # noqa: BLE001
            raise unittest.SkipTest(f"无法导入 app_webview：{type(e).__name__}: {e}")
        cls.mod = app_webview


class HardExitTest(_AppWebviewCase):
    def _exit_mock(self):
        calls = []
        return calls, mock.patch.object(self.mod.os, "_exit", side_effect=calls.append)

    def test_none_streams_do_not_prevent_exit(self):
        """无控制台启动（stdout/stderr 皆为 None）仍必须走到 os._exit(0)。"""
        calls, patch_exit = self._exit_mock()
        with mock.patch.object(self.mod.sys, "stdout", None), \
             mock.patch.object(self.mod.sys, "stderr", None), patch_exit:
            self.mod._hard_exit(0)
        self.assertEqual(calls, [0])

    def test_streams_are_flushed_when_present(self):
        calls, patch_exit = self._exit_mock()
        out, err = _Stream(), _Stream()
        with mock.patch.object(self.mod.sys, "stdout", out), \
             mock.patch.object(self.mod.sys, "stderr", err), patch_exit:
            self.mod._hard_exit(0)
        self.assertEqual((out.flushed, err.flushed), (1, 1))
        self.assertEqual(calls, [0])

    def test_flush_failure_still_exits(self):
        calls, patch_exit = self._exit_mock()
        with mock.patch.object(self.mod.sys, "stdout", _Stream(fail=True)), \
             mock.patch.object(self.mod.sys, "stderr", None), patch_exit:
            self.mod._hard_exit(3)
        self.assertEqual(calls, [3])


class RegisterQuitTest(_AppWebviewCase):
    """关窗（main 的 finally）与 POST /api/shutdown（server 调登记的回调）
    是同一份收尾：清 instance.json → 硬退出。"""

    def _walk_both_paths(self, is_first, guard, order):
        """登记后把两条路径各走一遍（server 调登记的回调 / main 的 finally）。"""
        srv = mock.Mock()
        with mock.patch.object(self.mod, "_hard_exit",
                               side_effect=lambda code: order.append(("exit", code))):
            quit_now = self.mod._register_quit(srv, guard, is_first)
            srv.set_shutdown_callback.assert_called_once()
            srv.set_shutdown_callback.call_args[0][0]()     # /api/shutdown 路径
            quit_now()                                      # 关窗路径

    def test_both_paths_clear_state_then_hard_exit(self):
        order = []
        guard = mock.Mock()
        guard.clear_state.side_effect = lambda: order.append("clear_state")
        self._walk_both_paths(True, guard, order)
        self.assertEqual(order, ["clear_state", ("exit", 0)] * 2)

    def test_parallel_instance_never_clears_state(self):
        # 并行实例（没拿到锁）不持有 instance.json：删不得，否则删掉对方的
        order = []
        self._walk_both_paths(False, mock.Mock(), order)
        self.assertEqual(order, [("exit", 0)] * 2)

    def test_guard_unavailable_still_exits(self):
        order = []
        self._walk_both_paths(True, None, order)
        self.assertEqual(order, [("exit", 0)] * 2)

    def test_clear_state_failure_does_not_block_exit(self):
        guard = mock.Mock()
        guard.clear_state.side_effect = OSError("state dir vanished")
        order = []
        self._walk_both_paths(True, guard, order)
        self.assertEqual(order, [("exit", 0)] * 2)


if __name__ == "__main__":
    unittest.main()
