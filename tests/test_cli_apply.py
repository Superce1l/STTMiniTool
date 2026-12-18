"""cli apply --base 合并语义（apply_merge_segments 纯函数，不落盘）

锁定的契约（与 GUI/Agent 工作流约定）：
  • 时间轴与说话者永远取基准（--base）——校正端常把时间字段改坏；
  • text 永远采用校正稿；
  • 按 1-based 序号 i 对齐，校正稿缺段时该段保留基准原文；
  • base 为空时原样返回校正稿。
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入
import cli_mode
from cli_mode import apply_merge_segments


def _seg(i, start, end, text, speaker=None):
    d = {"i": i, "start": start, "end": end, "text": text}
    if speaker is not None:
        d["speaker"] = speaker
    return d


class TestApplyMerge(unittest.TestCase):
    def test_base_none_returns_edited_as_is(self):
        segs = [_seg(1, 0.0, 1.0, "校正")]
        self.assertIs(apply_merge_segments(segs, None), segs)
        self.assertIs(apply_merge_segments(segs, []), segs)

    def test_text_from_edited_timeline_from_base(self):
        base = [_seg(1, 0.0, 1.0, "原始", speaker=1)]
        edited = [_seg(1, 99.0, 999.0, "校正稿")]     # 时间字段被校正端改坏
        out = apply_merge_segments(edited, base)
        self.assertEqual(out, [{"i": 1, "start": 0.0, "end": 1.0,
                                "text": "校正稿", "speaker": 1}])

    def test_missing_edited_segment_keeps_base_text(self):
        base = [_seg(1, 0.0, 1.0, "第一句"), _seg(2, 1.0, 2.0, "第二句")]
        edited = [_seg(1, 0, 0, "第一句校正")]
        out = apply_merge_segments(edited, base)
        self.assertEqual([s["text"] for s in out], ["第一句校正", "第二句"])
        self.assertEqual([s["start"] for s in out], [0.0, 1.0])

    def test_segments_beyond_base_are_dropped(self):
        # 校正稿比基准多出的段无处安放时间轴 → 丢弃（现行为锁定）
        base = [_seg(1, 0.0, 1.0, "only")]
        edited = [_seg(1, 0, 0, "only"), _seg(2, 0, 0, "多出来的")]
        out = apply_merge_segments(edited, base)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["text"], "only")

    def test_noncontiguous_i_alignment(self):
        base = [_seg(3, 5.0, 6.0, "三"), _seg(7, 8.0, 9.0, "七")]
        edited = [_seg(3, 0, 0, "三改"), _seg(7, 0, 0, "七改")]
        out = apply_merge_segments(edited, base)
        self.assertEqual([(s["i"], s["text"]) for s in out],
                         [(3, "三改"), (7, "七改")])

    def test_speaker_taken_from_base_not_edited(self):
        base = [_seg(1, 0.0, 1.0, "原始", speaker=2)]
        edited = [_seg(1, 0, 0, "改", speaker=9)]   # 校正稿的 speaker 不采信
        out = apply_merge_segments(edited, base)
        self.assertEqual(out[0]["speaker"], 2)


class TestCliEntry(unittest.TestCase):
    """main() 的小契约：--version、apply 的自覆盖保护、临时设置目录的清理登记、
    transcribe 的输入先查后加载。都不加载模型、不碰 GUI 的设置文件。"""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="stt_cli_"))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli_mode.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_version(self):
        from version import __version__
        rc, out, _err = self._run(["--version"])
        self.assertEqual((rc, out.strip()), (0, f"STTMiniTool {__version__}"))
        rc, out, _err = self._run(["--version", "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out), {"ok": True, "version": __version__})

    def test_version_print_is_safe_without_stdout(self):
        """冻结成无控制台的 EXE 且没有重定向时 sys.stdout 是 None。"""
        with mock.patch.object(cli_mode.sys, "stdout", None):
            self.assertEqual(cli_mode.main(["--version"]), 0)
            self.assertEqual(cli_mode.main(["--version", "--json"]), 0)

    def _json(self, name, text="校正"):
        p = self.dir / name
        p.write_text(json.dumps([_seg(1, 0.0, 1.0, text)], ensure_ascii=False),
                     encoding="utf-8")
        return p

    def test_apply_refuses_to_overwrite_its_input(self):
        src = self._json("edited.json")
        before = src.read_bytes()
        rc, _out, err = self._run(["apply", str(src), "-o", str(src), "-f", "txt"])
        self.assertEqual(rc, 2)
        self.assertIn("同一个文件", err)
        self.assertEqual(src.read_bytes(), before)      # 原稿没被字幕文本盖掉

    def test_apply_refuses_to_overwrite_base_file(self):
        src, base = self._json("edited.json"), self._json("base.json", "原始")
        before = base.read_bytes()
        rc, _out, _err = self._run(["apply", str(src), "--base", str(base),
                                    "-o", str(base)])
        self.assertEqual(rc, 2)
        self.assertEqual(base.read_bytes(), before)

    def test_apply_writes_elsewhere(self):
        src = self._json("edited.json")
        dest = self.dir / "out.srt"
        rc, out, _err = self._run(["apply", str(src), "-o", str(dest), "--json"])
        self.assertEqual(rc, 0)
        self.assertTrue(dest.exists())
        self.assertEqual(json.loads(out)["count"], 1)

    def test_scratch_settings_dir_is_cleaned_at_exit(self):
        """回归：每次 CLI 运行在 %TEMP% 留一个 sttminitool-cli-* 目录。"""
        real = self._json("settings.json", "x")        # 只借个已存在的路径当「真实设置」
        core = types.SimpleNamespace(SETTINGS_FILE=real)
        registered = []
        with mock.patch.object(cli_mode, "_ORIG_SETTINGS", None), \
             mock.patch.object(cli_mode.atexit, "register",
                               side_effect=lambda fn, *a, **k: registered.append((fn, a))):
            tmp = cli_mode._use_scratch_settings(core)
        self.addCleanup(shutil.rmtree, tmp.parent, ignore_errors=True)
        self.assertEqual(Path(core.SETTINGS_FILE), tmp)
        self.assertEqual(len(registered), 1)
        fn, args = registered[0]
        self.assertIs(fn, shutil.rmtree)
        self.assertEqual(Path(args[0]), tmp.parent)
        fn(*args)                                     # atexit 到期会做的同一件事
        self.assertFalse(tmp.parent.exists())
        self.assertTrue(real.exists())                # 真实设置文件没被动

    # ── transcribe：输入先查后加载 ────────────────────────────────────
    def _transcribe(self, argv):
        """跑 transcribe；后端构造与模型加载换成桩。返回 (rc, out, err, 桩们)。"""
        be = mock.Mock()
        be.transcribe.return_value = {"segments": [], "srtPath": "out.srt"}
        with mock.patch.object(cli_mode, "_make_backend", return_value=(be, None)) as make, \
                mock.patch.object(cli_mode, "_load") as load:
            rc, out, err = self._run(argv)
        return rc, out, err, be, make, load

    def test_transcribe_missing_inputs_is_usage_error_without_loading_model(self):
        """回归：旧实现先把模型加载完（几十秒，首次还会下载）才逐个报找不到文件。"""
        gone = self.dir / "nope.wav"
        for extra in ([], ["--json"]):
            rc, out, err, _be, make, load = self._transcribe(
                ["transcribe", *extra, str(gone)])
            self.assertEqual((rc, out), (2, ""), extra)  # 参数错误：stdout 不给 JSON
            make.assert_not_called()                    # 连后端都不建
            load.assert_not_called()
            self.assertIn(f"找不到文件：{gone}", err)

    def test_transcribe_partially_missing_still_transcribes_the_rest(self):
        have, gone = self.dir / "have.wav", self.dir / "gone.wav"
        have.write_bytes(b"RIFF")
        rc, out, _err, be, make, load = self._transcribe(
            ["transcribe", "--json", str(have), str(gone)])
        self.assertEqual(rc, 1)                         # 有失败的 → 仍是转录失败
        make.assert_called_once()
        load.assert_called_once()
        self.assertEqual(be.transcribe.call_count, 1)   # 在的那一个照常转了
        results = json.loads(out)["results"]
        self.assertEqual([r["ok"] for r in results], [True, False])
        self.assertEqual(results[1]["error"], "找不到文件")

    def test_whisper_profile_is_gone(self):
        """OpenAI Whisper 系列已移除：--profile 只剩 zh|ja，whisper 直接判参数错误。"""
        ap = cli_mode.build_parser()
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
            ap.parse_args(["transcribe", "a.wav", "--profile", "whisper"])
        self.assertEqual(cm.exception.code, 2)
        self.assertIsNone(cli_mode._profile_pick(mock.Mock(), "whisper", hw={}))
        for key in ("zh", "ja"):
            self.assertIsNotNone(cli_mode._profile_pick(mock.Mock(), key, hw={}))


if __name__ == "__main__":
    unittest.main()
