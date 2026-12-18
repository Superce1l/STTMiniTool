"""SRT 解析与 CrispASR 字符级 SRT 的重建工具"""
import unittest

from common import *  # noqa: F401,F403

import json

import crisp_engine
from crisp_engine import (_audio_secs, _firered_ends_sentence, _firered_polish,
                          _firered_stall_limit, _firered_truecase,
                          _fix_leading_punct, _infer_backend, _interpolate_chars,
                          _parse_firered_json, _parse_srt_words)
from webview_backend import _parse_srt, parse_srt_to_segments

SRT = """1
00:00:01,000 --> 00:00:02,000
你好

2
00:00:02,500 --> 00:00:03,200
说话者1：世界

"""


class TestParseSrt(unittest.TestCase):
    def test_basic(self):
        segs = _parse_srt(SRT)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0]["start"], 1.0)
        self.assertAlmostEqual(segs[1]["end"], 3.2)
        self.assertEqual(segs[1]["text"], "说话者1：世界")

    def test_missing_file_returns_empty(self):
        import tempfile
        from pathlib import Path
        segs = parse_srt_to_segments(
            Path(tempfile.gettempdir()) / "stt_nonexist_file.srt")
        self.assertEqual(segs, [])

    def test_speaker_split(self):
        import tempfile, os
        from pathlib import Path
        with tempfile.NamedTemporaryFile("w", suffix=".srt", delete=False,
                                         encoding="utf-8") as f:
            f.write(SRT)
            p = f.name
        try:
            segs = parse_srt_to_segments(p)
            self.assertIsNone(segs[0]["speaker"])
            self.assertEqual(segs[1]["speaker"], 1)
            self.assertEqual(segs[1]["text"], "世界")
        finally:
            os.unlink(p)


class TestSrtWords(unittest.TestCase):
    def test_char_level_roundtrip(self):
        srt = """1
00:00:00,000 --> 00:00:00,200
你

2
00:00:00,200 --> 00:00:00,400
好

3
00:00:00,400 --> 00:00:00,500
，

4
00:00:00,500 --> 00:00:00,700
世

"""
        items, raw = _parse_srt_words(srt, drop_punct=True)
        self.assertEqual([t for t, _s, _e in items], ["你", "好", "世"])
        self.assertEqual(raw, "你好，世")

    def test_whitespace_boundary(self):
        srt = """1
00:00:00,000 --> 00:00:00,200
 Hi

2
00:00:00,200 --> 00:00:00,400
 there

"""
        items, raw = _parse_srt_words(srt)
        self.assertEqual(raw, " Hi there")
        self.assertEqual([t for t, _s, _e in items], ["Hi", "there"])

    def test_interpolate_chars(self):
        out = _interpolate_chars([("你好", 1.0, 2.0)])
        self.assertEqual([(t, round(s, 4), round(e, 4)) for t, s, e in out],
                         [("你", 1.0, 1.5), ("好", 1.5, 2.0)])
        # 单字符原样保留
        self.assertEqual(_interpolate_chars([("x", 0.0, 1.0)]), [("x", 0.0, 1.0)])

    def test_fix_leading_punct(self):
        # 契约：行首标点移回前一行行尾，其余文字仍独立成行
        lines5 = [(0.0, 1.0, "你好", None, []),
                  (2.0, 3.0, "，世界", None, [])]
        out = _fix_leading_punct(lines5)
        self.assertEqual(out[0][2], "你好，")
        self.assertEqual(out[1][2], "世界")
        self.assertEqual(out[1][0], 2.0)   # 时间轴归属不动

    def test_fix_leading_punct_first_line(self):
        out = _fix_leading_punct([(0.0, 1.0, "。开头", None, [])])
        self.assertEqual(out[0][2], "开头")


class TestFireredJson(unittest.TestCase):
    """FireRedASR2 路径：-ojf JSON → 字级时间轴 + 带标点原文（0.8.58 实测格式）。"""

    def _json(self, segs):
        return json.dumps({"crispasr": {"backend": "firered-asr"},
                           "transcription": segs}, ensure_ascii=False)

    def _seg(self, text, words, frm=0, to=1000):
        return {"timestamps": {"from": "00:00:00,000", "to": "00:00:01,000"},
                "offsets": {"from": frm, "to": to}, "text": text,
                "words": [{"text": t, "t0": a // 10, "t1": b // 10,
                           "offsets": {"from": a, "to": b}} for t, a, b in words]}

    def test_tokens_take_case_from_text_and_keep_punct_as_cut_points(self):
        raw = self._json([self._seg(
            "HELLO EVERYONE! TODAY WE ARE TALKING.",
            [("HELLO", 80, 400), ("EVERYONE", 480, 1040), ("TODAY", 1440, 1760),
             ("WE", 1760, 1920), ("ARE", 1920, 2080), ("TALKING", 2080, 2480)])])
        items, text = _parse_firered_json(raw)
        self.assertEqual([t for t, _s, _e in items],
                         ["Hello", "everyone", "Today", "we", "are", "talking"])
        self.assertEqual(items[0][1:], (0.08, 0.4))
        self.assertEqual(text, "Hello everyone! Today we are talking.")
        # 分行器在标点处切行：标点只留在 raw_text，不进 items
        from subtitle_lines import _ts_chatllm_to_subtitle_lines
        lines = _ts_chatllm_to_subtitle_lines(items, text, 0.0, None, with_words=True)
        self.assertEqual([l[2] for l in lines], ["Hello everyone", "Today we are talking"])
        self.assertEqual([w["text"] for w in lines[0][4]], ["Hello", "everyone"])

    def test_mixed_zh_en_punct_width_and_acronyms(self):
        raw = self._json([self._seg(
            "大家好,今天测试AI和GPU.IT WORKS ON A PC.",
            [("大", 0, 100), ("家", 100, 200), ("好", 200, 300), ("今", 400, 500),
             ("天", 500, 600), ("测", 600, 700), ("试", 700, 800), ("AI", 800, 900),
             ("和", 900, 1000), ("GPU", 1000, 1100), ("IT", 1200, 1300),
             ("WORKS", 1300, 1500), ("ON", 1500, 1600), ("A", 1600, 1700),
             ("PC", 1700, 1900)])])
        items, text = _parse_firered_json(raw)
        self.assertEqual(text, "大家好，今天测试AI和GPU. It works on a PC.")
        self.assertEqual("".join(t for t, _s, _e in items), "大家好今天测试AI和GPUItworksonaPC")
        toks = [t for t, _s, _e in items]
        self.assertEqual(toks[7:11], ["AI", "和", "GPU", "It"])

    def test_truecase_helpers(self):
        self.assertEqual(_firered_truecase("I'M OK WITH NVIDIA'S NEW API"),
                         "I'm OK with nvidia's new API")
        # 缩略语在句首也保持大写（先于句首判定，不能变成 "Ai is"）
        self.assertEqual(_firered_polish("AI IS EVERYWHERE. GPU TOO."),
                         "AI is everywhere. GPU too.")
        self.assertEqual(_firered_polish("HELLO WORLD"), "Hello world")
        self.assertEqual(_firered_polish("Hello World"), "Hello World")   # 已混合大小写不碰
        self.assertEqual(_firered_polish("文字.HELLO, 今天"), "文字。Hello, 今天")
        # 已含小写字母的文本只补空格、不改大小写（未来核心若输出混合大小写不会被误改）
        self.assertEqual(_firered_polish("Hello,WORLD again"), "Hello, WORLD again")
        self.assertEqual(_firered_polish("RECOGNITION,IT WORKS"), "Recognition, it works")
        self.assertEqual(_firered_polish("HELLO EVERYONE!TODAY WE TALK"),
                         "Hello everyone! Today we talk")
        self.assertEqual(_firered_polish("GPU.IT WORKS"), "GPU. It works")
        self.assertEqual(_firered_polish("3.5 版本"), "3.5 版本")          # 数字内部句点不动
        self.assertEqual(_firered_polish("visit www.example.com today"), "visit www.example.com today")
        self.assertEqual(_firered_polish(""), "")

    def test_sentence_start_state_crosses_chunk_boundaries(self):
        """切片接缝落在句中：下一段首词不能被当成句首大写。"""
        self.assertEqual(_firered_truecase("WORKS OFFLINE", at_start=False), "works offline")
        self.assertEqual(_firered_truecase("WORKS OFFLINE", at_start=True), "Works offline")
        self.assertTrue(_firered_ends_sentence("HELLO WORLD."))
        self.assertTrue(_firered_ends_sentence("你好。"))
        self.assertFalse(_firered_ends_sentence("TODAY WE ARE TALKING,"))   # 逗号收尾＝句中
        self.assertFalse(_firered_ends_sentence("然后我们说："))
        self.assertTrue(_firered_ends_sentence("TALKING"))    # 没有收尾标点 → 按新句
        raw = self._json([
            self._seg("WE ARE TALKING,", [("WE", 0, 100), ("ARE", 100, 200), ("TALKING", 200, 400)]),
            self._seg("IT WORKS.", [("IT", 1000, 1100), ("WORKS", 1100, 1400)]),
            self._seg("WORKS FINE.", [("WORKS", 2000, 2100), ("FINE", 2100, 2400)]),
            self._seg("HELLO AGAIN", [("HELLO", 3000, 3100), ("AGAIN", 3100, 3400)]),
        ])
        items, text = _parse_firered_json(raw)
        self.assertEqual(text, "We are talking, it works. Works fine. Hello again")
        self.assertEqual([t for t, _s, _e in items],
                         ["We", "are", "talking", "it", "works", "Works", "fine", "Hello", "again"])

    def test_stall_limit_and_audio_secs(self):
        """firered-asr 解码期间零输出：无输出上限按时长放宽；时长未知给 1 小时。"""
        base = crisp_engine._PROC_STALL_TIMEOUT_SECS
        self.assertEqual(_firered_stall_limit(None), 3600.0)
        self.assertEqual(_firered_stall_limit(0), 3600.0)
        self.assertEqual(_firered_stall_limit(10.0), float(base))            # 短音频维持 180
        self.assertEqual(_firered_stall_limit(30.0), 3.0 * 30.0 + 120.0)     # 210
        self.assertEqual(_firered_stall_limit(600.0), 3.0 * 600.0 + 120.0)   # 10 分钟 → 32 分钟
        self.assertEqual(_firered_stall_limit(3600.0), 3.0 * 3600.0 + 120.0)
        self.assertIsNone(_audio_secs(Path(tempfile.gettempdir()) / "stt_absent_xyz.wav"))
        self.assertIsNone(_audio_secs(__file__))        # 非音频文件 → None，不抛

    def test_missing_timestamps_are_interpolated_or_rejected(self):
        seg = self._seg("AB", [("A", 0, 400), ("B", 0, 0)])
        for w in seg["words"][1:]:
            w["offsets"] = {"from": -10, "to": -10}
        seg["words"][1]["t0"] = seg["words"][1]["t1"] = -1
        items, _text = _parse_firered_json(self._json([seg]))
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0][1:], (0.0, 0.4))
        self.assertGreater(items[1][2], items[1][1])          # 内插出的时间段
        self.assertGreaterEqual(items[1][1], items[0][2])
        # t0/t1（厘秒）仍有效时用它
        seg2 = self._seg("AB", [("A", 100, 300), ("B", 400, 600)])
        for w in seg2["words"]:
            w["offsets"] = {"from": -10, "to": -10}
        items2, _t = _parse_firered_json(self._json([seg2]))
        self.assertEqual(items2[1][1:], (0.4, 0.6))
        # 全部缺失 → 明确报错（没有对齐器就没有字级时间轴）
        seg3 = self._seg("AB", [("A", 0, 0), ("B", 0, 0)])
        for w in seg3["words"]:
            w["offsets"] = {"from": -10, "to": -10}
            w["t0"] = w["t1"] = -1
        with self.assertRaisesRegex(RuntimeError, "对齐器"):
            _parse_firered_json(self._json([seg3]))

    def test_segments_are_joined_and_zero_spans_get_min_length(self):
        raw = self._json([
            self._seg("你好。", [("你", 0, 200), ("好", 200, 400)]),
            self._seg("谢谢。", [("谢", 1000, 1200), ("谢", 1200, 1200)]),
        ])
        items, text = _parse_firered_json(raw)
        self.assertEqual(text, "你好。 谢谢。")
        self.assertEqual(items[3][1:], (1.2, 1.21))             # 零长 span 给 10ms
        with self.assertRaises(RuntimeError):
            _parse_firered_json("{not json")
        self.assertEqual(_parse_firered_json(self._json([])), ([], ""))


class TestInferBackend(unittest.TestCase):
    def test_cohere(self):
        self.assertEqual(_infer_backend("cohere-transcribe-2-nano-q8_0.gguf"), "cohere_v2")

    def test_firered(self):
        for name in ("firered-asr2-aed-q4_k.gguf", r"D:\x\FireRed-ASR2-AED-Q8_0.GGUF",
                     "fireredasr2-aed.gguf"):
            self.assertEqual(_infer_backend(name), "firered-asr", name)
        # FireRedPunc 是 FireRed 路径的标点模型，不是 ASR 主模型
        with self.assertRaises(ValueError):
            _infer_backend("fireredpunc-q8_0.gguf")
        # FireRedASR2-LLM（8B）CrispASR 没有实现 → 明确报错，不落到 firered-asr
        with self.assertRaisesRegex(ValueError, "LLM"):
            _infer_backend("firered-asr2-llm-q4_k.gguf")

    def test_whisper_ggml_is_rejected(self):
        """OpenAI Whisper 系列已移除：不再默认落到 whisper 主路径，而是明确报错。"""
        for name in ("ggml-base.bin", r"C:\x\whisper large-v3.bin",
                     "ggml-large-v3-turbo.bin"):
            with self.assertRaises(ValueError, msg=name):
                _infer_backend(name)

    def test_qwen3(self):
        self.assertEqual(_infer_backend("qwen3-asr-1.7b-q4_k.gguf"), "qwen3-1.7b")
        self.assertEqual(_infer_backend("qwen3-asr-0.6b.gguf"), "qwen3")


if __name__ == "__main__":
    unittest.main()
