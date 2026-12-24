"""模型加载失败后的善后策略（issue #13：显式报错，不静默换路线）

覆盖：
  • 下载阶段失败 → 只报错、不换引擎、不改下另一套模型（有旧引擎则退回旧引擎，
    原因照样带出去）
  • 引擎本身起不来 → 仅当 OpenVINO 模型已在本地时才退回 CPU 核心
  • 终局 status 事件一定发出，且在 _loading 清掉之后（前端据此收尾）
  • 下载阶段包装 _fetch：异常标成 ModelDownloadError，带文件标签与证书标记
  • 「仅此一次」：证书不受信任也继续下载——线程局部、只这一趟、不写设置
  • downloader：TlsUntrustedError、线程级放行、失败的版本查询缓存可作废、
    保底版本下限（≥ FireRedASR2 所需的 0.8.58）与「有安装纪录就沿用」的回退次序
"""
import io
import json
import ssl
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入
import app as core
import downloader as D
import webview_backend as wb
from webview_backend import ModelDownloadError, WebBackend

CERT_MSG = ("HTTPS 证书验证失败（企业／校园网的 HTTPS 代理重签了证书，或网络被劫持）。"
            "这个文件没有哈希校验保护，为防止被替换，不再自动改为「不验证」下载。")


class _Eng:
    """最小的「已加载引擎」替身。"""

    ready = True

    def __init__(self, tag):
        self.tag = tag


def _restore_version_state():
    """用例可能动到 downloader 的进程级版本缓存：结束一律归零。"""
    D._crispasr_ver_cache = None
    D._crispasr_ver_failed = False
    D._crispasr_ver_failed_at = 0.0


class _Recorder:
    """收 SSE 事件；status 事件连带记下发出那一刻后端的 _loading。"""

    def __init__(self, be):
        self.be = be
        self.events = []
        self.done = threading.Event()

    def __call__(self, event, payload):
        self.events.append((event, dict(payload)))
        if event == "status":
            self.events[-1][1]["_loading_at_emit"] = self.be._loading
            self.done.set()

    def statuses(self):
        return [p for ev, p in self.events if ev == "status"]

    def last(self):
        st = self.statuses()
        return st[-1] if st else None

    def progress(self):
        return [str(p.get("status", "")) for ev, p in self.events if ev == "progress"]


class _LoadCase(unittest.TestCase):
    def setUp(self):
        self._prev_settings = core.SETTINGS_FILE
        core.SETTINGS_FILE = Path(tempfile.mkdtemp()) / "settings.json"
        core.SETTINGS_FILE.write_text("{}", encoding="utf-8")
        self.addCleanup(D.clear_tls_insecure_once)
        self.addCleanup(D.set_tls_insecure, False)
        self.addCleanup(_restore_version_state)
        self.rec = None
        self.be = WebBackend(on_event=self._on_event)
        self.rec = _Recorder(self.be)          # __init__ 期间不收事件
        # 首启默认即 CrispASR·Qwen3 Q4（_seed_defaults）；不碰硬件检测
        self.be._crisp_variant = lambda: "vulkan"
        self.ov = self.enterContext(mock.patch.object(self.be, "_load_openvino"))

    def tearDown(self):
        core.SETTINGS_FILE = self._prev_settings

    def _on_event(self, event, payload):
        if self.rec is not None:
            self.rec(event, payload)

    def _crisp_fails(self, exc):
        return self.enterContext(mock.patch.object(self.be, "_load_crispasr", side_effect=exc))

    def _crisp_ok(self):
        def _load():
            self.be.engine = _Eng("crisp")
        return self.enterContext(mock.patch.object(self.be, "_load_crispasr", side_effect=_load))


class TestDownloadFailure(_LoadCase):
    def test_reports_error_and_never_switches_engine(self):
        """issue #13 的原样场景：CrispASR 核心 zip 因证书被拒 → 只报错，不去下 OpenVINO。"""
        self._crisp_fails(ModelDownloadError("下载CrispASR 加速器（vulkan）失败：" + CERT_MSG,
                                             cert_untrusted=True))
        self.be._load_worker()

        self.ov.assert_not_called()                      # 旧实现：改下 1.2–4.3 GB 的 OpenVINO 模型
        self.assertIsNone(self.be.engine)
        self.assertFalse(self.be._loaded)
        st = self.rec.last()
        self.assertEqual(st["modelReady"], False)
        self.assertIn("HTTPS 证书验证失败", st["error"])
        self.assertEqual(st["errorKind"], "download")
        self.assertTrue(st["certUntrusted"])             # 界面据此给「仅此一次」入口
        self.assertTrue(st["loadDone"])                  # 终局事件标记（区别于选择变更的 status）
        self.assertFalse(st["_loading_at_emit"])         # 终局事件在 _loading 清掉之后
        # 之后读状态：同一个原因、同样的标记
        s = self.be.get_status()
        self.assertFalse(s["modelReady"])
        self.assertEqual(s["error"], st["error"])
        self.assertEqual(s["errorKind"], "download")
        self.assertTrue(s["certUntrusted"])
        # 没有 progress 说「改用 CPU 核心」
        self.assertEqual([m for m in self.rec.progress() if "改用 CPU" in m], [])

    def test_restores_previous_engine_and_still_reports_reason(self):
        old = _Eng("old")
        self.be.engine, self.be._loaded = old, True
        self.be._active_backend = "crispasr"
        self._crisp_fails(ModelDownloadError("下载CrispASR 加速器（vulkan）失败：" + CERT_MSG,
                                             cert_untrusted=True))
        self.be._load_worker()

        self.assertIs(self.be.engine, old)               # 还能用的旧引擎退回去
        self.assertTrue(self.be._loaded)
        self.ov.assert_not_called()
        st = self.rec.last()
        self.assertEqual(st["modelReady"], True)
        self.assertIn("已回退原引擎", st["error"])
        self.assertIn("HTTPS 证书验证失败", st["error"])  # 原因没有被吞掉
        self.assertEqual(st["errorKind"], "download")
        self.assertTrue(st["certUntrusted"])


class TestEngineFailure(_LoadCase):
    ENGINE_ERR = RuntimeError("找不到 crispasr.exe（已搜索 C:/x/crispasr）。")

    def test_does_not_download_other_engine(self):
        """引擎起不来、OpenVINO 模型不在本地 → 不为兜底而下载另一套模型。"""
        self._crisp_fails(self.ENGINE_ERR)
        self.enterContext(mock.patch.object(self.be, "_openvino_needs_download", return_value=True))
        self.be._load_worker()

        self.ov.assert_not_called()
        st = self.rec.last()
        self.assertEqual(st["modelReady"], False)
        self.assertIn("找不到 crispasr.exe", st["error"])
        self.assertIn("没有自动改用 OpenVINO", st["error"])   # 说明为什么没换
        self.assertEqual(st["errorKind"], "engine")
        self.assertFalse(st["certUntrusted"])
        self.assertFalse(st["_loading_at_emit"])

    def test_indeterminate_download_state_counts_as_needs_download(self):
        """判定不了 OpenVINO 缺不缺文件 → 当作要下载：宁可只报错，也不擅自下。"""
        with mock.patch.object(self.be, "_settings_raw", side_effect=OSError("disk")):
            self.assertTrue(self.be._openvino_needs_download())

    def test_falls_back_to_local_openvino_without_downloading(self):
        """引擎起不来、OpenVINO 模型已在本地 → 退回 CPU 核心（不触发新下载），原因带出去。"""
        self._crisp_fails(self.ENGINE_ERR)
        self.enterContext(mock.patch.object(self.be, "_openvino_needs_download", return_value=False))
        self.ov.side_effect = lambda: setattr(self.be, "engine", _Eng("ov"))
        self.be._load_worker()

        self.ov.assert_called_once_with()
        self.assertEqual(self.be.engine.tag, "ov")
        self.assertEqual(self.be._active_backend, "openvino")
        st = self.rec.last()
        self.assertEqual(st["modelReady"], True)
        self.assertIn("已退回 CPU(OpenVINO)", st["error"])
        self.assertIn("找不到 crispasr.exe", st["error"])
        self.assertEqual(st["errorKind"], "engine")
        # 实际加载的是 OpenVINO：标签不能再报成 settings 里选的 CrispASR 模型
        s = self.be.get_status()
        self.assertTrue(s["activeModel"].endswith("Qwen3-ASR-0.6B"), s["activeModel"])
        self.assertNotIn("CRISPASR", s["activeModel"])
        self.assertEqual(s["selectionDiffers"], True)   # 选择仍被记住 → 状态点「待切换」
        self.assertIn("crispasr 加载失败，改用 CPU 核心…", self.rec.progress())

    def test_openvino_fallback_failing_too_reports_both(self):
        self._crisp_fails(self.ENGINE_ERR)
        self.enterContext(mock.patch.object(self.be, "_openvino_needs_download", return_value=False))
        self.ov.side_effect = RuntimeError("OpenVINO 也起不来")
        self.be._load_worker()

        self.assertIsNone(self.be.engine)
        st = self.rec.last()
        self.assertEqual(st["modelReady"], False)
        self.assertIn("找不到 crispasr.exe", st["error"])
        self.assertIn("同样失败：OpenVINO 也起不来", st["error"])
        self.assertFalse(st["_loading_at_emit"])

    def test_openvino_selected_failing_reports_error_without_switch_hint(self):
        self.be.settings.update({"backend": "openvino"})
        self.ov.side_effect = ModelDownloadError("下载1.7B 模型失败：连接超时")
        self.be._load_worker()
        st = self.rec.last()
        self.assertEqual(st["modelReady"], False)
        self.assertEqual(st["errorKind"], "download")
        self.assertNotIn("没有自动改用", st["error"])    # 本来就是 OpenVINO，不提「没换引擎」


class TestLoadLifecycle(_LoadCase):
    def test_success_clears_previous_error(self):
        self.be._set_load_err("上次的失败", RuntimeError("x"))
        seen = {}

        def _load():
            seen["err_during_load"] = self.be._load_err   # 新的一趟开始即清掉，不等成功
            self.be.engine = _Eng("crisp")
        self.enterContext(mock.patch.object(self.be, "_load_crispasr", side_effect=_load))
        self.be._load_worker()

        self.assertIsNone(seen["err_during_load"])
        self.assertEqual(self.be.engine.tag, "crisp")
        self.assertIsNone(self.be._load_err)
        self.assertIsNone(self.be._load_err_meta)
        self.assertEqual(self.rec.last(),
                         {"modelReady": True, "loadDone": True, "_loading_at_emit": False})
        s = self.be.get_status()
        self.assertTrue(s["modelReady"])
        self.assertIsNone(s["errorKind"])
        self.assertFalse(s["certUntrusted"])

    def test_selection_change_status_is_not_a_load_terminal_event(self):
        """status 事件有两个来源：加载线程的终局事件（带 loadDone）与选择变更时的
        状态刷新（_emit_status，只带 modelReady）。前端靠 loadDone 区分——不区分
        的话，加载途中的一次选择变更会被当成「加载成功」提前收尾。"""
        self._crisp_ok()
        self.be._load_worker()
        self.assertTrue(self.rec.last()["loadDone"])
        self.rec.events.clear()
        self.be._emit_status()
        st = self.rec.last()
        self.assertNotIn("loadDone", st)
        self.assertEqual(set(st), {"modelReady", "_loading_at_emit"})

    def test_failure_handling_itself_failing_still_emits_terminal_event(self):
        """善后逻辑自己出错也不能没有终局事件——否则前端永远停在「加载中」。"""
        self._crisp_fails(RuntimeError("boom"))
        self.enterContext(mock.patch.object(self.be, "_load_failed",
                                            side_effect=OSError("日志盘坏了")))
        self.be._load_worker()
        st = self.rec.last()
        self.assertEqual(st["modelReady"], False)
        self.assertEqual(st["error"], "boom")
        self.assertFalse(st["_loading_at_emit"])

    def test_previous_engine_kept_when_new_one_fails(self):
        old = _Eng("old")
        self.be.engine, self.be._loaded = old, True
        self._crisp_fails(RuntimeError("boom"))
        self.be._load_worker()
        self.assertIs(self.be.engine, old)               # 失败 → 旧引擎原样留着
        st = self.rec.last()
        self.assertEqual(st["modelReady"], True)
        self.assertIn("已回退原引擎：boom", st["error"])

    def test_real_crispasr_download_path_raises_model_download_error(self):
        """按真实调用链走 issue 日志里的那一步：加速器 zip 因证书被拒。"""
        def refuse(*a, **k):
            raise D.TlsUntrustedError(CERT_MSG)
        with mock.patch.object(D, "quick_check_crispasr", return_value=False), \
             mock.patch.object(D, "crispasr_core_issue", return_value="缺 crispasr.exe"), \
             mock.patch.object(D, "download_crispasr_core", side_effect=refuse):
            with self.assertRaises(ModelDownloadError) as cm:
                self.be._load_crispasr()
        self.assertTrue(cm.exception.cert_untrusted)
        self.assertIn("下载CrispASR 加速器（vulkan）失败：", str(cm.exception))
        self.assertIn("HTTPS 证书验证失败", str(cm.exception))

    def test_aligner_download_failure_leaves_a_visible_notice(self):
        """对齐器没下到 → 仍退回后端自带时间轴，但原因进 warnings（不再只有一行 traceback）。"""
        class _FakeCrispEngine:
            def load(self, **kw):
                self.kw = kw

        def core_ready(*a, **k):          # 加速器与 GGUF 都已在本地
            return True

        def aligner_down(*a, **k):
            raise urllib.error.URLError(OSError(10060, "连接尝试失败"))

        import crisp_engine
        with mock.patch.object(D, "quick_check_crispasr", side_effect=core_ready), \
             mock.patch.object(wb, "_qwen_casr_dl", return_value=(
                 lambda q: "qwen3-asr-1.7b-q4.gguf", core_ready, mock.Mock())), \
             mock.patch.object(D, "find_aligner_gguf", return_value=None), \
             mock.patch.object(D, "download_aligner_gguf", side_effect=aligner_down), \
             mock.patch.object(crisp_engine, "CrispAsrEngine", _FakeCrispEngine):
            self.be._load_crispasr()

        self.assertIsInstance(self.be.engine, _FakeCrispEngine)
        self.assertIsNone(self.be.engine.kw["aligner_path"])      # 退路本身保留
        self.assertEqual(len(self.be._load_notices), 1)
        self.assertIn("下载时间轴对齐器失败：无法连接", self.be._load_notices[0])
        self.assertIn("后端自带时间轴", self.be._load_notices[0])
        self.assertEqual(self.be._notice_fields(), {"warnings": self.be._load_notices})
        # 没有退路说明时不带 warnings 字段（成功事件保持原样）
        self.be._load_notices = []
        self.assertEqual(self.be._notice_fields(), {})


class TestDownloadWrapping(unittest.TestCase):
    def test_wraps_network_errors_with_file_label(self):
        cases = [
            (urllib.error.HTTPError("u", 404, "Not Found", {}, None), "服务器返回 HTTP 404"),
            (urllib.error.URLError(OSError(10060, "连接尝试失败")), "无法连接"),
            (TimeoutError("timed out"), "连接超时"),
            (OSError(28, "No space left on device"), "No space left on device"),
        ]
        be = WebBackend.__new__(WebBackend)              # _fetch 不碰实例状态
        for raised, expect in cases:
            with self.subTest(expect):
                fn = mock.Mock(side_effect=raised)
                with self.assertRaises(ModelDownloadError) as cm:
                    be._fetch("Qwen3-ASR-1.7B Q8 GGUF", fn, 1, x=2)
                self.assertTrue(
                    str(cm.exception).startswith("下载Qwen3-ASR-1.7B Q8 GGUF失败："),
                    str(cm.exception))
                self.assertIn(expect, str(cm.exception))
                self.assertFalse(cm.exception.cert_untrusted)
                self.assertIs(cm.exception.__cause__, raised)
                fn.assert_called_once_with(1, x=2)

    def test_policy_sentences_kept_verbatim_and_marked(self):
        be = WebBackend.__new__(WebBackend)
        with self.assertRaises(ModelDownloadError) as cm:
            be._fetch("x", mock.Mock(side_effect=D.TlsUntrustedError(CERT_MSG)))
        self.assertTrue(str(cm.exception).endswith(CERT_MSG))
        self.assertTrue(cm.exception.cert_untrusted)
        # 已是 ModelDownloadError → 原样穿过，不再套一层标签
        inner = ModelDownloadError("下载y失败：z", cert_untrusted=True)
        with self.assertRaises(ModelDownloadError) as cm:
            be._fetch("x", mock.Mock(side_effect=inner))
        self.assertIs(cm.exception, inner)

    def test_return_value_passthrough(self):
        be = WebBackend.__new__(WebBackend)
        self.assertEqual(be._fetch("x", lambda a, b: a + b, 1, 2), 3)


class TestAllowUnverifiedOnce(_LoadCase):
    def _run_once(self, allow):
        seen = {}

        def _load():
            seen["ok"] = D._tls_insecure_ok()
            seen["thread"] = threading.current_thread().name
            self.be.engine = _Eng("crisp")
        with mock.patch.object(self.be, "_load_crispasr", side_effect=_load):
            self.be.start_load(allow_unverified_once=allow)
            self.assertTrue(self.rec.done.wait(10))
        return seen

    def test_once_is_thread_scoped_and_consumed(self):
        self.assertFalse(D._tls_insecure_ok())
        seen = self._run_once(True)
        self.assertTrue(seen["ok"])                      # 加载线程里：放行生效
        self.assertEqual(seen["thread"], "model-loader")
        self.assertFalse(D._tls_insecure_ok())           # 其它线程：不受影响
        self.assertFalse(self.be._tls_once)
        self.assertNotIn("tls_allow_unverified", self.be.settings.read())   # 不写设置

        self.rec.done.clear()
        seen = self._run_once(False)                     # 下一趟：放行已用掉
        self.assertFalse(seen["ok"])

    def test_once_cleared_even_when_load_fails(self):
        self._crisp_fails(ModelDownloadError("x", cert_untrusted=True))
        self.be.start_load(allow_unverified_once=True)
        self.assertTrue(self.rec.done.wait(10))
        self.assertEqual(self.rec.last()["modelReady"], False)
        self.assertFalse(D._tls_insecure_ok())
        self.assertFalse(self.be._tls_once)

    def test_ignored_request_while_busy_leaves_no_allowance_behind(self):
        self.be._loading = True
        self.be.start_load(allow_unverified_once=True)   # 忙碌 → 被忽略
        self.assertFalse(self.be._tls_once)
        self.be._loading = False
        seen = self._run_once(False)
        self.assertFalse(seen["ok"])

    def test_request_load_passes_flag_through(self):
        with mock.patch.object(self.be, "start_load") as sl:
            self.assertTrue(self.be.request_load(allow_unverified_once=True)["ok"])
            sl.assert_called_once_with(allow_unverified_once=True)
            sl.reset_mock()
            self.be.request_load()
            sl.assert_called_once_with(allow_unverified_once=False)

    def test_enabling_setting_refreshes_failed_version_cache(self):
        with mock.patch.object(D, "_crispasr_ver_cache", "0.8.33"), \
             mock.patch.object(D, "_crispasr_ver_failed", True), \
             mock.patch.object(D, "_crispasr_ver_failed_at", time.monotonic()):   # 刚失败：节流窗口内
            self.be._apply_tls_insecure(True)
            self.assertTrue(D._tls_insecure_ok())
            self.assertIsNone(D._crispasr_ver_cache)     # 网络策略变了 → 立即作废，不受节流
            self.be._apply_tls_insecure(False)
        self.assertFalse(D._tls_insecure_ok())

    def test_once_allowance_refreshes_version_lookup_immediately(self):
        """「仅此一次」刚改变了网络策略：哪怕节流窗口内也立即重查版本（否则拿不到真实最新版）。"""
        seen = {}

        def _load():
            seen["cache"] = D._crispasr_ver_cache
            self.be.engine = _Eng("crisp")
        with mock.patch.object(D, "_crispasr_ver_cache", "0.8.33"), \
             mock.patch.object(D, "_crispasr_ver_failed", True), \
             mock.patch.object(D, "_crispasr_ver_failed_at", time.monotonic()), \
             mock.patch.object(self.be, "_load_crispasr", side_effect=_load):
            self.be.start_load(allow_unverified_once=True)
            self.assertTrue(self.rec.done.wait(10))
        self.assertIsNone(seen["cache"])

    def test_explicit_load_retries_failed_version_lookup_after_throttle_window(self):
        """显式发起的 CrispASR 加载会作废「查询失败得来」的版本缓存（issue 日志：0.8.33）。

        「早就失败过」要用相对时间写：CI 的 Windows runner 是刚开机的虚拟机，
        time.monotonic() 可能还不到节流窗口的秒数，写死 0.0 并不代表「很久以前」。
        """
        long_ago = time.monotonic() - D._CRISPASR_VER_RETRY_SECS - 1
        with mock.patch.object(D, "_crispasr_ver_cache", "0.8.33"), \
             mock.patch.object(D, "_crispasr_ver_failed", True), \
             mock.patch.object(D, "_crispasr_ver_failed_at", long_ago):
            self._crisp_ok()
            self.be._load_worker()
            self.assertIsNone(D._crispasr_ver_cache)     # 已作废，下次用到时重新查询

    def test_explicit_load_keeps_fresh_failed_version_lookup(self):
        """刚失败不久（节流窗口内）的普通加载不重查：GitHub 不可达时别每次都白等超时。"""
        with mock.patch.object(D, "_crispasr_ver_cache", "0.8.33"), \
             mock.patch.object(D, "_crispasr_ver_failed", True), \
             mock.patch.object(D, "_crispasr_ver_failed_at", time.monotonic()):
            self._crisp_ok()
            self.be._load_worker()
            self.assertEqual(D._crispasr_ver_cache, "0.8.33")


class TestDownloaderSupport(unittest.TestCase):
    def setUp(self):
        self.addCleanup(D.set_tls_insecure, False)
        self.addCleanup(D.clear_tls_insecure_once)
        self.addCleanup(_restore_version_state)

    def test_tls_untrusted_error_is_a_runtime_error(self):
        self.assertTrue(issubclass(D.TlsUntrustedError, RuntimeError))

    def test_fallback_core_version_covers_every_backend(self):
        """保底版本不得低于目录里最新后端的核心要求：FireRedASR2-AED 需 0.8.58+。

        它只在查不到最新版本、且本机什么都没装时被下载；低于下限时，模型目录里
        的 FireRedASR2 模型选了也必然起不来。格式还须与 crispasr_version() 认的
        tag 一致。
        """
        ver = D._CRISPASR_FALLBACK_VERSION
        self.assertRegex(ver, r"^\d+\.\d+\.\d+$")
        self.assertGreaterEqual(tuple(int(x) for x in ver.split(".")), (0, 8, 58))

    # ── 查询失败时的「已安装版本」回退 ─────────────────────────────────
    def _with_installed_marker(self, version):
        """在隔离目录里放一份 crispasr_build.json（version=None 表示没有纪录档）。"""
        td = Path(self.enterContext(tempfile.TemporaryDirectory())) / "crispasr"
        td.mkdir()
        if version is not None:
            (td / "crispasr_build.json").write_text(
                json.dumps({"version": version, "variant": "vulkan"}), encoding="utf-8")
        self.enterContext(mock.patch.object(D, "_CRISPASR_DEFAULT_DIR", td))

    def _api_down(self):
        return mock.patch.object(D.urllib.request, "urlopen",
                                 side_effect=urllib.error.URLError(OSError(10060, "x")))

    def test_lookup_failure_keeps_any_installed_version(self):
        """有安装纪录就沿用——哪怕它比保底版本还旧：查询失败多半是断网／被墙，
        这时升级下不动，装好的核心能用就用（否则离线时能用的核心会被判成
        「需要下载」）。不低于保底版本时同理（限流 403 别把刚装好的核心重下一遍）。"""
        floor = D._CRISPASR_FALLBACK_VERSION
        newer = ".".join(str(int(floor.split(".")[i]) + (1 if i == 2 else 0))
                         for i in range(3))
        for installed in ("0.8.33", floor, newer):
            _restore_version_state()
            self._with_installed_marker(installed)
            with self._api_down():
                self.assertEqual(D.crispasr_version(), installed)
                self.assertTrue(D.crispasr_version_lookup_failed())

    def test_lookup_failure_without_marker_uses_floor(self):
        """什么都没装 + 查询失败 → 保底版本（issue #13 的日志：这里曾回退 0.8.33）。"""
        self._with_installed_marker(None)
        with self._api_down():
            self.assertEqual(D.crispasr_version(), D._CRISPASR_FALLBACK_VERSION)
            self.assertTrue(D.crispasr_version_lookup_failed())

    def test_lookup_failure_keeps_malformed_marker_verbatim(self):
        """纪录档写什么就沿用什么（与 quick_check_crispasr 的比较口径一致）：
        手改坏的版本号不会被换成别的值而误触发重下。"""
        for odd in ("abc", "0.8"):
            _restore_version_state()
            self._with_installed_marker(odd)
            with self._api_down():
                self.assertEqual(D.crispasr_version(), odd)

    def test_refused_downgrade_raises_typed_error(self):
        """名单内主机 + 无哈希保护 + 未放行 → TlsUntrustedError（且不发第二次请求）。"""
        calls = []

        def fake(req, timeout=None, context=None):
            calls.append(context)
            raise urllib.error.URLError(reason=ssl.SSLCertVerificationError(1, "verify failed"))
        td = self.enterContext(tempfile.TemporaryDirectory())
        dest = Path(td) / "a.bin"
        with mock.patch.object(D.urllib.request, "urlopen", side_effect=fake):
            with self.assertRaises(D.TlsUntrustedError) as cm:
                D._download_file("https://github.com/o/r/releases/download/v1/x.zip", dest)
        self.assertIn("没有哈希校验保护", str(cm.exception))
        self.assertEqual(len(calls), 1)
        self.assertFalse(dest.exists())

    def test_once_flag_downgrades_in_same_thread_only(self):
        self.assertFalse(D._tls_insecure_ok())
        seen = {}

        def work():
            D.set_tls_insecure_once(True)
            seen["inside"] = D._tls_insecure_ok()
            D.clear_tls_insecure_once()
            seen["cleared"] = D._tls_insecure_ok()

        t = threading.Thread(target=work)
        t.start()
        t.join()
        self.assertEqual(seen, {"inside": True, "cleared": False})
        self.assertFalse(D._tls_insecure_ok())           # 另一线程从未被打开

        D.set_tls_insecure_once(True)
        self.assertTrue(D._tls_insecure_ok())            # 本线程：放行与持久开关取「或」
        D.clear_tls_insecure_once()
        self.assertFalse(D._tls_insecure_ok())

    def test_failed_version_lookup_is_refreshable(self):
        ok_resp = io.BytesIO(json.dumps({"tag_name": "v0.8.99"}).encode())

        def lookup_failed(req, timeout=None, context=None):
            raise urllib.error.URLError(OSError(10060, "连接尝试失败"))

        with mock.patch.object(D.urllib.request, "urlopen", side_effect=lookup_failed), \
             mock.patch.object(D, "installed_crispasr_info", return_value={}):
            self.assertEqual(D.crispasr_version(), D._CRISPASR_FALLBACK_VERSION)
            self.assertTrue(D.crispasr_version_lookup_failed())
        D.refresh_crispasr_version()                      # 刚失败：节流窗口内，普通刷新不动
        self.assertEqual(D._crispasr_ver_cache, D._CRISPASR_FALLBACK_VERSION)
        D.refresh_crispasr_version(force=True)            # 网络策略变了 → 立即作废
        self.assertIsNone(D._crispasr_ver_cache)

        with mock.patch.object(D.urllib.request, "urlopen", return_value=ok_resp):
            self.assertEqual(D.crispasr_version(), "0.8.99")
        self.assertFalse(D.crispasr_version_lookup_failed())
        D.refresh_crispasr_version(force=True)            # 查询成功的缓存：不动
        self.assertEqual(D._crispasr_ver_cache, "0.8.99")

    def test_failed_version_lookup_retried_after_throttle_window(self):
        """节流窗口：刚失败不重查，过了窗口才重查。

        时钟从一个很小的开机时间起算——CI 的 Windows runner 是刚开机的虚拟机，
        time.monotonic() 可能还不到 _CRISPASR_VER_RETRY_SECS 秒，节流不能依赖
        「单调时钟的绝对值很大」。
        """
        def lookup_failed(req, timeout=None, context=None):
            raise urllib.error.URLError(OSError(10060, "连接尝试失败"))
        boot = 120.0                                            # 开机才两分钟
        with mock.patch.object(D.time, "monotonic", return_value=boot) as clock, \
             mock.patch.object(D.urllib.request, "urlopen", side_effect=lookup_failed), \
             mock.patch.object(D, "installed_crispasr_info", return_value={}):
            D.crispasr_version()                                # 失败一次 → 回退并缓存
            self.assertEqual(D._crispasr_ver_cache, D._CRISPASR_FALLBACK_VERSION)
            self.assertEqual(D._crispasr_ver_failed_at, boot)
            D.refresh_crispasr_version()                        # 窗口内：不动
            self.assertEqual(D._crispasr_ver_cache, D._CRISPASR_FALLBACK_VERSION)
            clock.return_value = boot + D._CRISPASR_VER_RETRY_SECS + 1   # 过了节流窗口
            D.refresh_crispasr_version()
            self.assertIsNone(D._crispasr_ver_cache)
            D.crispasr_version()                                # 下次用到时重新查询（这里仍失败 → 再次回退）
            self.assertEqual(D._crispasr_ver_cache, D._CRISPASR_FALLBACK_VERSION)
            self.assertEqual(D._crispasr_ver_failed_at, clock.return_value)
            self.assertTrue(D.crispasr_version_lookup_failed())

    def test_version_lookup_cert_failure_uses_once_allowance(self):
        """「仅此一次」放行中的线程查版本也降级重试（否则拿不到真实的最新版本）。"""
        contexts = []
        ok_resp = io.BytesIO(json.dumps({"tag_name": "v0.8.77"}).encode())

        def first_fails(req, timeout=None, context=None):
            contexts.append(context)
            if len(contexts) == 1:
                raise urllib.error.URLError(
                    reason=ssl.SSLCertVerificationError(1, "CERTIFICATE_VERIFY_FAILED"))
            return ok_resp

        D.set_tls_insecure_once(True)
        with mock.patch.object(D.urllib.request, "urlopen", side_effect=first_fails):
            self.assertEqual(D.crispasr_version(), "0.8.77")
        self.assertEqual(len(contexts), 2)
        self.assertEqual(contexts[1].verify_mode, ssl.CERT_NONE)


if __name__ == "__main__":
    unittest.main()
