"""app_webview 关窗收尾：硬退出不能被标准流状态挡住

回归：发行版以 console=False 打包，没有标准句柄时 sys.stdout / sys.stderr
是 None；旧实现在 main() 的嵌套 finally 里裸调 sys.stdout.flush()，
AttributeError 逃逸后 os._exit(0) 不执行，进程走正常终结（可能卡成僵尸、
持续占显存）。不启动窗口、不起 server，只测 _hard_exit 本身。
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


class HardExitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 入口模块连带 pywebview / 本机 server；没有桌面工具包的平台（如 CI 的
        # Linux runner）导入可能失败——跳过，而不是让整个发现过程报错。
        try:
            import app_webview
        except Exception as e:            # noqa: BLE001
            raise unittest.SkipTest(f"无法导入 app_webview：{type(e).__name__}: {e}")
        cls.mod = app_webview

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


if __name__ == "__main__":
    unittest.main()
