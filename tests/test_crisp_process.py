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
from crisp_engine import CrispAsrEngine

SRT = "1\n00:00:00,000 --> 00:00:01,000\n你好\n\n"


def _tmpdir(test, prefix):
    """测试专属临时目录，用例结束即删（不在 %TEMP% 留垃圾）。"""
    d = Path(tempfile.mkdtemp(prefix=prefix))
    test.addCleanup(shutil.rmtree, d, ignore_errors=True)
    return d


def _sparse(path: Path, size: int) -> None:
    """按指定字节数生成稀疏文件（NTFS 不占空间，瞬间完成），用于模型档大小判定。"""
    with open(path, "wb") as f:
        f.truncate(size)


def _engine(backend="qwen3-1.7b"):
    eng = CrispAsrEngine()
    # 只借一个不存在的路径占位：命令行参数测试不看文件是否存在
    eng._exe = Path(tempfile.gettempdir()) / "stt_absent" / "crispasr.exe"
    eng._model_path = eng._exe.parent / "qwen3-asr-1.7b-q8_0.gguf"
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

        def fake_run(cmd, progress_cb=None, audio_secs=None):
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
    def test_backend_is_always_explicit_and_no_lid_passthrough(self):
        """本工具的模型皆非 whisper 架构 → 一律显式 --backend；qwen3 的 LID 模型
        由 crispasr 自行解析，本工具不再把本地 whisper ggml 挂成 --lid-model。"""
        for backend in ("qwen3", "qwen3-1.7b", "cohere_v2"):
            eng = _engine(backend)
            argv = eng._server_argv()
            self.assertEqual(argv[argv.index("--backend") + 1], backend)
            self.assertNotIn("--lid-model", argv)
            self.assertNotIn("-sow", argv)

    def test_file_paths_in_argv_use_ascii_form(self):
        eng = _engine("qwen3-1.7b")
        eng._exe = Path("D:/工具/crispasr.exe")
        eng._model_path = Path("D:/工具/qwen3-asr-1.7b-q8_0.gguf")
        with patch.object(crisp_engine, "_short_path", lambda p: None):
            self.assertEqual(eng._server_argv()[0], str(eng._exe))       # 无短名 → 原样
        short_dir = str(Path("D:/GONGJU~1"))
        with patch.object(crisp_engine, "_short_path",
                          lambda p: short_dir + "\\" + Path(p).name):
            argv = eng._server_argv()
            self.assertEqual(argv[0], short_dir + "\\crispasr.exe")
            self.assertEqual(argv[argv.index("-m") + 1],
                             short_dir + "\\qwen3-asr-1.7b-q8_0.gguf")


class BuildCmd(unittest.TestCase):
    def test_file_mode_has_no_whisper_only_flags(self):
        """OpenAI Whisper 系列已移除：文件转录命令不再挂 whisper 专用的 -sow，
        且 --backend 必须显式给出（省略时 crispasr 会走 whisper 主路径）。"""
        eng = _engine("qwen3-1.7b")
        cmd = eng._build_cmd(Path("a.wav"), Path("out"), "Chinese", word_level=True)
        self.assertEqual(cmd[cmd.index("--backend") + 1], "qwen3-1.7b")
        self.assertNotIn("-sow", cmd)
        self.assertNotIn("--lid-model", cmd)
        self.assertEqual(cmd[cmd.index("-l") + 1], "zh")
        # 实时（纯文字）模式同样显式后端
        rt = eng._build_cmd(Path("a.wav"), Path("out"), "English", word_level=False)
        self.assertEqual(rt[rt.index("--backend") + 1], "qwen3-1.7b")
        self.assertNotIn("-sow", rt)

    def test_load_rejects_whisper_backend_and_unknown_models(self):
        d = _tmpdir(self, "stt_ld_")
        (d / "crispasr.exe").write_bytes(b"MZ")                  # 只需存在
        (d / "ggml-base.bin").write_bytes(b"ggml")               # Whisper GGML
        model = d / "qwen3-asr-1.7b-q8_0.gguf"
        model.write_bytes(b"GGUF")
        eng = CrispAsrEngine()
        with self.assertRaises(ValueError):
            eng.load(model, crispasr_dir=d, backend="whisper")  # 显式 whisper 后端
        with self.assertRaises(ValueError):
            eng.load(d / "ggml-base.bin", crispasr_dir=d)       # 无法识别的模型文件
        self.assertFalse(eng.ready)


class FireRedArgs(unittest.TestCase):
    """FireRedASR2-AED（firered-asr）：自回归解码 → JSON 输出、显式切片、关 LID、显式标点模型。"""

    def _engine(self, punc=True):
        eng = _engine("firered-asr")
        eng._model_path = Path(tempfile.gettempdir()) / "stt_absent" / "firered-asr2-aed-q4_k.gguf"
        eng._aligner_path = Path(tempfile.gettempdir()) / "stt_absent" / "qwen3-forced-aligner-0.6b-q5_0.gguf"
        eng._punc_path = (Path(tempfile.gettempdir()) / "stt_absent" / "fireredpunc-q8_0.gguf"
                          if punc else None)
        eng.use_aligner = True
        return eng

    def test_file_mode_uses_json_with_chunk_and_punc_flags(self):
        eng = self._engine()
        cmd = eng._build_cmd(Path("a.wav"), Path("out"), "Chinese", word_level=True, context="人名")
        i = cmd.index
        self.assertEqual(cmd[i("--backend") + 1], "firered-asr")
        self.assertIn("-ojf", cmd)
        self.assertNotIn("-osrt", cmd)                      # SRT 不带标点，不走它
        self.assertNotIn("-pp", cmd)
        self.assertEqual(cmd[i("-ck") + 1], "30")
        self.assertEqual(cmd[i("--chunk-overlap") + 1], "0")
        self.assertEqual(cmd[i("--lcs-dedup") + 1], "off")
        self.assertEqual(cmd[i("--lid-backend") + 1], "off")
        self.assertTrue(cmd[i("--punc-model") + 1].endswith("fireredpunc-q8_0.gguf"))
        self.assertEqual(cmd[i("-am") + 1], str(eng._aligner_path))
        self.assertIn("-falign", cmd)
        self.assertNotIn("-l", cmd)                         # 语言选择对该模型无效
        self.assertNotIn("--prompt", cmd)                   # CTC 解码无提示机制
        self.assertNotIn("--lid-model", cmd)
        # 没有标点模型 → 显式 none（不让 crispasr 自己联网拉）
        cmd2 = self._engine(punc=False)._build_cmd(Path("a.wav"), Path("out"), None, True)
        self.assertEqual(cmd2[cmd2.index("--punc-model") + 1], "none")
        # 实时（纯文字）模式
        rt = eng._build_cmd(Path("a.wav"), Path("out"), "English", word_level=False)
        self.assertIn("-otxt", rt)
        self.assertNotIn("-ojf", rt)
        self.assertNotIn("-am", rt)
        self.assertIn("--punc-model", rt)

    def test_server_argv_matches(self):
        argv = self._engine()._server_argv()
        self.assertEqual(argv[argv.index("--backend") + 1], "firered-asr")
        for flag in ("--lid-backend", "--punc-model", "-ck", "--chunk-overlap", "--lcs-dedup"):
            self.assertIn(flag, argv, flag)
        self.assertNotIn("-am", argv)

    def test_aligner_cannot_be_disabled(self):
        eng = self._engine()
        eng.use_aligner = False
        self.assertTrue(eng.use_aligner)                    # FireRed 的字级时间轴只能靠对齐器

    def test_load_requires_aligner(self):
        d = _tmpdir(self, "stt_fr_")
        (d / "crispasr.exe").write_bytes(b"MZ")
        _sparse(d / "fireredpunc-q8_0.gguf", 108_664_800)          # 完整档大小
        model = d / "firered-asr2-aed-q4_k.gguf"
        model.write_bytes(b"GGUF")
        eng = CrispAsrEngine()
        with patch.object(crisp_engine, "_DEFAULT_OV_MODEL_DIR", d):
            with self.assertRaisesRegex(FileNotFoundError, "对齐器"):
                eng.load(model, crispasr_dir=d)             # 没有对齐器 → 明确报错
            (d / "qwen3-forced-aligner-0.6b-q5_0.gguf").write_bytes(b"GGUF")
            msgs = []
            eng.load(model, crispasr_dir=d, cb=msgs.append)  # 标点模型自动找到
            self.assertEqual(eng._backend, "firered-asr")
            self.assertEqual(eng._punc_path.name, "fireredpunc-q8_0.gguf")
            self.assertTrue(eng.use_aligner)
            self.assertTrue(any("FireRedPunc" in m for m in msgs))

    def test_punc_lookup_skips_truncated_and_prefers_q8(self):
        """残档／LFS 指针不交给 crispasr；多档并存优先 q8_0；都没有 → 显式 none。"""
        d = _tmpdir(self, "stt_fr_p_")
        truncated = d / "fireredpunc-q8_0.gguf"
        _sparse(truncated, 101 * 1024 * 1024)                # 下到一半
        self.assertIsNone(crisp_engine._find_firered_punc(d))
        _sparse(d / "fireredpunc-q4_k-imatrix.gguf", 60 * 1024 * 1024)
        _sparse(d / "fireredpunc-q4_k.gguf", 57_886_944)
        self.assertEqual(crisp_engine._find_firered_punc(d).name, "fireredpunc-q4_k.gguf")
        _sparse(truncated, 108_664_800)
        self.assertEqual(crisp_engine._find_firered_punc(d).name, "fireredpunc-q8_0.gguf")
        # 显式传入的路径不复查（调用端已按 quick_check 把过关）
        eng = _engine("firered-asr")
        eng._punc_path = None
        self.assertEqual(eng._firered_args()[-2:], ["--punc-model", "none"])


_SILENT_CHILD = ("import sys, time; print('start', flush=True); "
                 "time.sleep(1.2); sys.exit(0)")


class StallWatchdog(unittest.TestCase):
    """无输出看门狗：固定 180 秒对 firered-asr 会误杀长音频（该后端解码全程零输出，
    250 秒样本实测 70 秒里只有开头 10 秒有行）。用「印一行后沉默 1.2 秒再正常退出」
    的子进程验证：阈值缩到 0.5 秒后，其它后端照旧判挂死，firered-asr 不受影响。"""

    def _run(self, backend, audio_secs=None, progress=None):
        eng = _engine(backend)
        with patch.object(crisp_engine, "_PROC_STALL_TIMEOUT_SECS", 0.5):
            return eng._run_streaming([sys.executable, "-c", _SILENT_CHILD],
                                      progress_cb=progress, audio_secs=audio_secs)

    def test_other_backends_still_stall_fast(self):
        t0 = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "疑似挂死"):
            self._run("qwen3-1.7b")
        self.assertLess(time.monotonic() - t0, 5)

    def test_firered_silent_child_is_not_killed(self):
        self.assertEqual(self._run("firered-asr", audio_secs=600.0), 0)
        self.assertEqual(self._run("firered-asr", audio_secs=None), 0)

    def test_firered_progress_is_time_estimated_and_capped(self):
        seen = []
        eng = _engine("firered-asr")
        with patch.object(crisp_engine, "_PROC_STALL_TIMEOUT_SECS", 0.5):
            rc = eng._run_streaming([sys.executable, "-c", _SILENT_CHILD],
                                    progress_cb=lambda p, t, m: seen.append(p),
                                    audio_secs=10.0)
        self.assertEqual(rc, 0)
        self.assertTrue(seen)                      # 解码没输出也有进度在动
        self.assertLessEqual(max(seen), 95)        # 真实输出到来前不报满
        self.assertEqual(seen, sorted(seen))       # 不回退

    def test_rtf_estimate_uses_last_measurement_with_margin(self):
        eng = _engine("firered-asr")
        eng._gpu_backend = "cuda"
        self.assertEqual(eng._firered_rtf_est(), crisp_engine._FIRERED_RTF_GPU)
        eng._gpu_backend = None
        self.assertEqual(eng._firered_rtf_est(), crisp_engine._FIRERED_RTF_CPU)
        eng._firered_rtf = 0.28                    # 跑过一次后改用实测值（加 10% 余量）
        self.assertAlmostEqual(eng._firered_rtf_est(), 0.308)
        eng._firered_rtf = 0.10
        self.assertAlmostEqual(eng._firered_rtf_est(), 0.11)


if __name__ == "__main__":
    unittest.main()
