"""audio_io / ffmpeg_utils 的 ffmpeg 后援：临时目录清理、超时、错误上报

不依赖真 ffmpeg：用一个 Python 脚本冒充 ffmpeg（经 .cmd 包装，Windows 上
subprocess 可直接执行 .cmd）。三种行为各一个包装：正常出 0.1 秒的 wav、报错退出、
挂起不返回。
"""
import glob
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入
import soundfile as sf
from audio_io import load_audio_16k_mono
from ffmpeg_utils import extract_audio_to_wav

FAKE_SCRIPT = textwrap.dedent("""
    import sys, time, wave
    mode = sys.argv[1]
    if mode == "hang":
        time.sleep(8)                     # 被杀后即便残留也很快自己退出
        sys.exit(1)
    if mode == "fail":
        sys.stderr.write("Invalid data found when processing input\\n")
        sys.exit(1)
    with wave.open(sys.argv[-1], "wb") as w:        # 最后一个参数 = 输出文件
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\\x00\\x01" * 1600)         # 0.1 秒
""")


def _make_fakes():
    """返回 {ok, fail, hang} → 各自的 .cmd 包装路径（同一目录，退出即删）。"""
    d = Path(tempfile.mkdtemp(prefix="stt_fakeff_"))
    script = d / "fake_ffmpeg.py"
    script.write_text(FAKE_SCRIPT, encoding="utf-8")
    out = {}
    for mode in ("ok", "fail", "hang"):
        cmd = d / f"ffmpeg_{mode}.cmd"
        cmd.write_text(f'@"{sys.executable}" "{script}" {mode} %*\r\n', encoding="ascii")
        out[mode] = cmd
    return d, out


@unittest.skipUnless(sys.platform == "win32", "假 ffmpeg 用 .cmd 包装，仅 Windows")
class AudioIoFallbackCleanup(unittest.TestCase):
    """soundfile 读不了的格式 → ffmpeg 后援：临时 wav 与目录读完即删。"""

    @classmethod
    def setUpClass(cls):
        cls.fake_dir, cls.ff = _make_fakes()

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.fake_dir, ignore_errors=True)

    def setUp(self):
        self.src = Path(tempfile.mkdtemp(prefix="stt_aio_")) / "clip.m4a"
        self.addCleanup(shutil.rmtree, self.src.parent, ignore_errors=True)
        self.src.write_bytes(b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 64)   # soundfile 读不了
        with self.assertRaises(sf.LibsndfileError):
            sf.read(str(self.src))                     # 前提：确实要走后援

    def _aio_dirs(self):
        return set(glob.glob(str(Path(tempfile.gettempdir()) / "aio_*")))

    def test_temp_wav_removed_after_read(self):
        """回归：旧实现读完就丢，每个 m4a/aac/wma 文件在 %TEMP% 漏一个 aio_* 目录。"""
        before = self._aio_dirs()
        with patch("ffmpeg_utils.find_ffmpeg", lambda: self.ff["ok"]):
            data, sr = load_audio_16k_mono(self.src)
        self.assertEqual((sr, len(data)), (16000, 1600))
        self.assertEqual(self._aio_dirs(), before)

    def test_ffmpeg_failure_removes_dir_and_reraises(self):
        before = self._aio_dirs()
        with patch("ffmpeg_utils.find_ffmpeg", lambda: self.ff["fail"]):
            with self.assertRaises(sf.LibsndfileError):   # 原始读不了的错误照常上抛
                load_audio_16k_mono(self.src)
        self.assertEqual(self._aio_dirs(), before)

    def test_missing_ffmpeg_leaves_nothing(self):
        before = self._aio_dirs()
        with patch("ffmpeg_utils.find_ffmpeg", lambda: None):
            with self.assertRaises(sf.LibsndfileError):
                load_audio_16k_mono(self.src)
        self.assertEqual(self._aio_dirs(), before)


@unittest.skipUnless(sys.platform == "win32", "假 ffmpeg 用 .cmd 包装，仅 Windows")
class ExtractAudio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fake_dir, cls.ff = _make_fakes()
        cls.out_dir = Path(tempfile.mkdtemp(prefix="stt_xtr_"))

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.fake_dir, ignore_errors=True)
        shutil.rmtree(cls.out_dir, ignore_errors=True)

    def test_success_writes_wav(self):
        out = self.out_dir / "ok.wav"
        extract_audio_to_wav(Path("in.mp4"), out, self.ff["ok"])
        data, sr = sf.read(str(out), dtype="float32")
        self.assertEqual((sr, len(data)), (16000, 1600))

    def test_failure_reports_last_stderr_line(self):
        with self.assertRaisesRegex(RuntimeError, "Invalid data found"):
            extract_audio_to_wav(Path("in.mp4"), self.out_dir / "bad.wav", self.ff["fail"])

    def test_hung_ffmpeg_times_out(self):
        """回归：旧实现没有超时——ffmpeg 挂死会把持有忙碌门的这次转录永久卡住。

        假 ffmpeg 经 .cmd 包装，挂起的是孙进程：只杀直接子进程的话，孙进程握着
        管道不放，排空管道还会再等到它寿命结束——所以必须整棵树一起杀。
        """
        with patch("ffmpeg_utils._EXTRACT_TIMEOUT_SECS", 1.5):
            t0 = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "超时"):
                extract_audio_to_wav(Path("in.mp4"), self.out_dir / "hang.wav",
                                     self.ff["hang"])
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 5)                     # 远早于挂起脚本的 8 秒
        self.assertFalse(self._hung_children_alive(), "挂起的子进程没有被杀干净")

    def _hung_children_alive(self):
        """挂起的那个 python 是否还在（新版 Windows 11 可能没有 wmic → 无从查证，按不在算）。"""
        try:
            out = subprocess.run(
                ["wmic", "process", "where",
                 f"name='python.exe' and commandline like '%{self.fake_dir.name}%'",
                 "get", "processid"], capture_output=True, text=True, errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout
        except OSError:
            return False
        return any(line.strip().isdigit() for line in out.splitlines()[1:])


if __name__ == "__main__":
    unittest.main()
