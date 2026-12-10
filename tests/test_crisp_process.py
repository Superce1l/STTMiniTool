"""crisp_engine 子进程与路径防线：取消即杀、非 ASCII 路径、--server 参数口径

不起 crispasr.exe：取消用例拿 Python 自己当「打印一行后沉默」的子进程；其余
用例把 _run_streaming 换成假实现，只验证交给它的命令行与临时目录的收尾。
"""
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入
import crisp_engine
from crisp_engine import CrispWhisperEngine

SRT = "1\n00:00:00,000 --> 00:00:01,000\n你好\n\n"


def _tmpdir(test, prefix):
    """测试专属临时目录，用例结束即删（不在 %TEMP% 留垃圾）。"""
    d = Path(tempfile.mkdtemp(prefix=prefix))
    test.addCleanup(shutil.rmtree, d, ignore_errors=True)
    return d


def _engine(backend="whisper"):
    eng = CrispWhisperEngine()
    # 只借一个不存在的路径占位：命令行参数测试不看文件是否存在
    eng._exe = Path(tempfile.gettempdir()) / "stt_absent" / "crispasr.exe"
    eng._model_path = eng._exe.parent / "ggml-base.bin"
    eng._backend = backend
    return eng


class CancelKillsSilentChild(unittest.TestCase):
    def test_cancel_kills_child_that_prints_nothing_more(self):
        """回归：取消置位后看门狗线程直接 return，并不杀进程。

        子进程打印一行后沉默：读取循环阻塞在 stdout 上，要等子进程自己退出
        （或 180 秒停滞看门狗）才醒——点了取消迟迟不生效。
        """
        eng = _engine()
        cmd = [sys.executable, "-c",
               "import time; print('crispasr: progress = 1%', flush=True); time.sleep(60)"]
        procs, box, first_line = [], {}, threading.Event()
        real_popen = subprocess.Popen             # 先留真身：下面的替身里还要调它

        def spy(*a, **k):
            p = real_popen(*a, **k)
            procs.append(p)
            return p

        def run():
            try:
                eng._run_streaming(cmd, lambda *a: first_line.set())
                box["result"] = "ok"
            except Exception as e:            # noqa: BLE001
                box["err"] = e

        with patch.object(crisp_engine.subprocess, "Popen", spy):
            t = threading.Thread(target=run, daemon=True)
            t.start()
            deadline = time.monotonic() + 15
            while not procs and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(procs, "子进程没有启动")
            self.assertTrue(first_line.wait(15), "没读到进度行")
            eng.cancel_event.set()            # 此后子进程再无输出
            t.join(8)
        self.assertFalse(t.is_alive(), "取消后读取循环仍阻塞在子进程 stdout 上")
        self.assertIsInstance(box.get("err"), RuntimeError, box)
        self.assertIn("已取消", str(box["err"]))
        self.assertIsNotNone(procs[0].poll(), "子进程在取消后仍活着")
        self.assertFalse(eng.cancel_event.is_set())    # 复位，下一片不会被误杀


class AsciiPathHelpers(unittest.TestCase):
    def setUp(self):
        crisp_engine._ASCII_TMP_CACHE.clear()
        self.addCleanup(crisp_engine._ASCII_TMP_CACHE.clear)

    def test_ascii_path_is_returned_untouched(self):
        self.assertEqual(crisp_engine._ascii_path("plain/x.wav"), "plain/x.wav")
        self.assertEqual(crisp_engine._cli("plain/x.wav"), "plain/x.wav")

    def test_non_ascii_dir_gets_short_name_when_the_volume_has_them(self):
        d = _tmpdir(self, "stt_short_") / "中文 目录"
        d.mkdir()
        p = crisp_engine._ascii_path(d)
        if p is None:                          # 卷上关了 8.3 短名 → 本用例不适用
            self.skipTest("8.3 短名不可用")
        self.assertTrue(crisp_engine._is_ascii(p))
        self.assertTrue(Path(p).is_dir())      # 短名指向同一个目录
        self.assertTrue(Path(p).samefile(d))

    def test_no_short_name_means_unfixable(self):
        with patch.object(crisp_engine, "_short_path", lambda p: None):
            self.assertIsNone(crisp_engine._ascii_path("D:/音频/a.wav"))
            # 命令行参数退回原样（让子进程自己报错），不是 None / 空串
            self.assertEqual(crisp_engine._cli("D:/音频/a.wav"), "D:/音频/a.wav")
        with patch.object(crisp_engine, "_short_path", lambda p: "D:/短~1/x"):
            self.assertIsNone(crisp_engine._ascii_path("D:/短名/x"))   # 短名仍非 ASCII

    def test_ascii_tmpdir_is_ascii_and_writable(self):
        d = crisp_engine.ascii_tmpdir()
        self.assertIsNotNone(d)
        self.assertTrue(crisp_engine._is_ascii(d))
        with tempfile.TemporaryDirectory(dir=d) as td:
            (Path(td) / "x").write_bytes(b"1")

    def test_non_ascii_temp_dir_is_not_chosen(self):
        """回归：用户名是中文时 %TEMP% 含非 ASCII，旧的音频副本复制进 %TEMP%
        等于没防（输出目录更是从来没防过）→ 退到程序目录。"""
        fake_tmp = _tmpdir(self, "stt_faketmp_") / "临时"
        fake_tmp.mkdir()
        with patch.object(crisp_engine.tempfile, "gettempdir", lambda: str(fake_tmp)), \
             patch.object(crisp_engine, "_short_path", lambda p: None):
            d = crisp_engine.ascii_tmpdir()
            self.assertEqual(d, str(crisp_engine.BASE_DIR))
            # 结果被缓存：第二次不再探测
            self.assertEqual(crisp_engine.ascii_tmpdir(), d)
        self.assertEqual(crisp_engine._ASCII_TMP_CACHE, [str(crisp_engine.BASE_DIR)])

    def test_no_ascii_directory_anywhere_yields_none(self):
        with patch.object(crisp_engine.tempfile, "gettempdir", lambda: "D:/临时"), \
             patch.object(crisp_engine, "_short_path", lambda p: None), \
             patch.object(crisp_engine, "BASE_DIR", Path("D:/程序")):
            self.assertIsNone(crisp_engine.ascii_tmpdir())


class _WorkspaceCase(unittest.TestCase):
    def setUp(self):
        self.root = _tmpdir(self, "stt_ws_")
        self.work_root = _tmpdir(self, "stt_work_")
        # 强制「短名不可用」：否则 _ascii_path 直接给出短名，走不到复制分支
        for p, v in ((patch.object(crisp_engine, "_short_path", lambda p: None), None),
                     (patch.object(crisp_engine, "ascii_tmpdir", lambda: str(self.work_root)), None)):
            p.start()
            self.addCleanup(p.stop)

    def test_ascii_audio_is_passed_through_without_copy(self):
        a = self.root / "clip.wav"
        a.write_bytes(b"RIFF")
        with crisp_engine._ascii_workspace(a) as (src, work):
            self.assertEqual(Path(src), a)
            self.assertEqual(work.parent, self.work_root)
            work = str(work)
        self.assertFalse(Path(work).exists())           # 退出即清

    def test_non_ascii_audio_is_copied_into_ascii_workdir(self):
        a = self.root / "录音 片段.wav"
        a.write_bytes(b"RIFFDATA")
        with crisp_engine._ascii_workspace(a) as (src, work):
            self.assertTrue(crisp_engine._is_ascii(src), src)
            self.assertEqual(Path(src).parent, work)
            self.assertEqual(Path(src).suffix, ".wav")
            self.assertEqual(Path(src).read_bytes(), b"RIFFDATA")

    def test_suffix_rules_for_the_copy(self):
        for name, want in (("clip", ".flac"), ("clip.音频", ".flac"), ("clip.webm", ".webm")):
            a = self.root / f"录音 {name}"
            a.write_bytes(b"x")
            with crisp_engine._ascii_workspace(a) as (src, _w):
                self.assertEqual(Path(src).suffix, want, name)

    def test_copy_failure_falls_back_and_leaves_nothing_behind(self):
        """复制不了 → 照原路径传；旧实现此时把 mkdtemp 的目录留在 %TEMP%。"""
        missing = self.root / "不存在.wav"
        before = set(self.work_root.iterdir())
        with crisp_engine._ascii_workspace(missing) as (src, work):
            self.assertEqual(Path(src), missing)
            self.assertTrue(work.exists())
        self.assertEqual(set(self.work_root.iterdir()), before)


class ProcessFileHandsAsciiPathsToChild(unittest.TestCase):
    def test_audio_and_output_paths_are_ascii_and_temp_is_cleaned(self):
        root = _tmpdir(self, "stt_pf_")
        work_root = _tmpdir(self, "stt_pfwork_")
        audio = root / "录音.wav"
        audio.write_bytes(b"RIFFDATA")
        eng = _engine()
        seen = {}

        def fake_run(cmd, progress_cb=None):
            seen["audio"] = Path(cmd[-1])
            seen["audio_bytes"] = Path(cmd[-1]).read_bytes()     # 副本此时还在
            out_base = Path(cmd[cmd.index("-of") + 1])
            seen["out_dir"] = out_base.parent
            out_base.with_suffix(".srt").write_text(SRT, encoding="utf-8")

        eng._run_streaming = fake_run
        with patch.object(crisp_engine, "_short_path", lambda p: None), \
             patch.object(crisp_engine, "ascii_tmpdir", lambda: str(work_root)):
            res = eng.process_file(audio)
            self.assertTrue(crisp_engine._is_ascii(str(seen["audio"])))
            self.assertEqual(seen["out_dir"].parent, work_root)
            self.assertEqual(seen["audio_bytes"], b"RIFFDATA")            # 副本内容一致
        self.assertEqual(list(work_root.iterdir()), [])                   # 转录后整目录清掉
        self.assertEqual(res.output.parent, root)                         # 字幕写在原音频旁
        self.assertEqual(res.output.name, "录音.srt")
        self.assertEqual([s["text"] for s in res.segments_rich], ["你好"])


class ServerArgv(unittest.TestCase):
    def _dir_with_lid_model(self):
        d = _tmpdir(self, "stt_lid_")
        f = d / "ggml-tiny.bin"
        with open(f, "wb") as fh:                # 稀疏文件：_lid_model_path 要求 >10MB
            fh.seek(11 * 1024 * 1024)
            fh.write(b"\0")
        return d

    def test_cohere_v2_server_gets_no_lid_model(self):
        """cohere_v2 的语言检测是模型原生的；--lid-model 只属于 qwen3（见 _build_cmd）。"""
        d = self._dir_with_lid_model()
        eng = _engine("cohere_v2")
        eng._exe = d / "crispasr.exe"
        argv = eng._server_argv()
        self.assertIn("cohere_v2", argv)
        self.assertNotIn("--lid-model", argv)

    def test_qwen3_server_gets_lid_model(self):
        d = self._dir_with_lid_model()
        eng = _engine("qwen3")
        eng._exe = d / "crispasr.exe"
        argv = eng._server_argv()
        self.assertEqual(argv[argv.index("--lid-model") + 1], str(d / "ggml-tiny.bin"))

    def test_file_paths_in_argv_use_ascii_form(self):
        eng = _engine("qwen3")
        eng._exe = Path("D:/工具/crispasr.exe")
        eng._model_path = Path("D:/工具/ggml-base.bin")
        with patch.object(crisp_engine, "_short_path", lambda p: None):
            self.assertEqual(eng._server_argv()[0], str(eng._exe))       # 无短名 → 原样
        short_dir = str(Path("D:/GONGJU~1"))
        with patch.object(crisp_engine, "_short_path",
                          lambda p: short_dir + "\\" + Path(p).name):
            argv = eng._server_argv()
            self.assertEqual(argv[0], short_dir + "\\crispasr.exe")
            self.assertEqual(argv[argv.index("-m") + 1], short_dir + "\\ggml-base.bin")


if __name__ == "__main__":
    unittest.main()
