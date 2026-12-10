"""app.py 分段/断句工具与引擎契约"""
import unittest

from common import *  # noqa: F401,F403

import numpy as np
from engine_types import TranscribeResult
from app import (GAP_SEC, SAMPLE_RATE, ASREngine, _assign_ts, _resolve_backend,
                 _split_to_lines)


class TestSplitToLines(unittest.TestCase):
    def test_punct_split(self):
        self.assertEqual(_split_to_lines("你好，世界。"), ["你好", "世界"])

    def test_max_chars(self):
        text = "字" * 45
        lines = _split_to_lines(text)
        self.assertGreater(len(lines), 1)
        self.assertEqual("".join(lines), text)

    def test_latin_words(self):
        lines = _split_to_lines("hello world this is a long sentence ok")
        for l in lines:
            self.assertLessEqual(len(l), 20)
        self.assertIn("hello", lines[0])

    def test_asr_text_tag(self):
        self.assertEqual(_split_to_lines("<asr_text>内容</asr_text>"),
                         ["内容"])

    def test_apostrophe_and_hyphen_stay_inside_word(self):
        """回归：don't 被拆成「don' t」、state-of-the-art 被拆成「state- of- the- art」。"""
        self.assertEqual(_split_to_lines("I don't know"), ["I don't know"])
        self.assertEqual(_split_to_lines("state-of-the-art"), ["state-of-the-art"])
        # 超长仍按 MAX_CHARS 切行，但词本身不被拆开
        self.assertEqual(_split_to_lines("a state-of-the-art model"),
                         ["a state-of-the-art", "model"])
        self.assertEqual(_split_to_lines("GPT-4 is out"), ["GPT-4 is out"])
        # 词尾／独立的连字符不算词内
        self.assertEqual(_split_to_lines("well - known"), ["well - known"])

    def test_decimal_and_thousands_are_not_boundaries(self):
        """回归：3.14 在小数点处被切成两行，1,000 在千分位处被切。"""
        self.assertEqual(_split_to_lines("Pi is 3.14 ok"), ["Pi is 3.14 ok"])
        self.assertEqual(_split_to_lines("spent 1,000 yuan"), ["spent 1,000 yuan"])
        # 真正的句末／句中标点照常切
        self.assertEqual(_split_to_lines("He paid 3. Then he left."),
                         ["He paid 3", "Then he left"])
        self.assertEqual(_split_to_lines("In 2024, we won."),
                         ["In 2024", "we won"])


class TestAssignTs(unittest.TestCase):
    def test_proportional(self):
        out = _assign_ts(["短", "比上一次更长的一句话"], 0.0, 10.0)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0][0], 0.0)
        self.assertGreaterEqual(out[-1][1], 10.0)   # 末行结束不早于段尾
        for (s0, e0, _t0), (s1, _e1, _t1) in zip(out, out[1:]):
            self.assertAlmostEqual(s1, e0 + GAP_SEC, places=6)

    def test_empty(self):
        self.assertEqual(_assign_ts([], 0, 1), [])


class TestEnforceChunkLimit(unittest.TestCase):
    def test_split_overlong(self):
        eng = ASREngine()
        eng.max_chunk_secs = 10
        sr = SAMPLE_RATE
        chunk = np.random.default_rng(1).normal(0, 0.1, sr * 35).astype(np.float32)
        groups = [(0.0, 35.0, chunk, None)]
        out = eng._enforce_chunk_limit(groups)
        self.assertGreaterEqual(len(out), 3)
        for t0, t1, piece, spk in out:
            self.assertLessEqual(len(piece), 10 * sr)
            self.assertGreaterEqual(len(piece), sr)          # ≥1s
            self.assertIsNone(spk)

    def test_passthrough(self):
        eng = ASREngine()
        sr = SAMPLE_RATE
        chunk = np.zeros(sr, dtype=np.float32)
        out = eng._enforce_chunk_limit([(5.0, 6.0, chunk, "说话者1")])
        self.assertEqual(out, [(5.0, 6.0, chunk, "说话者1")])


class TestResolveBackend(unittest.TestCase):
    def test_whisper(self):
        self.assertEqual(_resolve_backend("Whisper (CRISPASR)", "Whisper Large Turbo"),
                         ("crispasr", "turbo"))
        self.assertEqual(_resolve_backend("Whisper", "Whisper Base"), ("crispasr", "base"))

    def test_openvino(self):
        self.assertEqual(_resolve_backend("Qwen", "Qwen3-ASR-1.7B INT8"), ("openvino", "1.7B"))
        self.assertEqual(_resolve_backend("Qwen", "Qwen3-ASR-0.6B"), ("openvino", "0.6B"))


class TestEngineContract(unittest.TestCase):
    """两引擎的取消事件契约与结构化返回值（webview_backend 统一依赖）"""

    def test_cancel_event_present(self):
        from crisp_engine import CrispWhisperEngine
        for eng in (ASREngine(), CrispWhisperEngine()):
            self.assertTrue(hasattr(eng, "cancel_event"))
            self.assertFalse(eng.cancel_event.is_set())
            eng.cancel_event.set()
            self.assertTrue(eng.cancel_event.is_set())
            eng.cancel_event.clear()

    def test_transcribe_result_defaults(self):
        r = TranscribeResult()
        self.assertIsNone(r.output)
        self.assertIsNone(r.segments_rich)
        self.assertIsNone(r.diag)
        self.assertFalse(r.cancelled)
        self.assertEqual(r.degenerate, 0)


class TestQuietSplitPos(unittest.TestCase):
    """向量化切点吸附：与朴素逐位置实现对拍（数值等价）+ 边界行为。"""

    @staticmethod
    def _naive(chunk, target, lo, hi):
        win, hop = 400, 200
        lo = max(lo, win)
        hi = min(hi, len(chunk))
        if lo >= hi:
            return target
        best, best_e = target, None
        for p in range(lo, hi + 1, hop):
            seg = chunk[p - win:p]
            e = float(np.mean(seg * seg))
            if best_e is None or e < best_e:
                best, best_e = p, e
        return best

    def test_matches_naive_on_random_chunks(self):
        rng = np.random.default_rng(7)
        sp = ASREngine._quiet_split_pos
        for trial in range(8):
            n = int(rng.integers(16000, 48000))
            chunk = rng.normal(0, 0.1, n).astype(np.float32)
            # 挖一个安静谷（吸附目标应落在谷内）
            g0 = int(rng.integers(4000, n - 4000))
            chunk[g0:g0 + 1200] *= 0.01
            lo, hi = g0 - 2000, g0 + 2000
            self.assertEqual(sp(chunk, g0, lo, hi),
                             self._naive(chunk, g0, lo, hi),
                             f"trial {trial}")

    def test_invalid_range_returns_target(self):
        chunk = np.ones(2000, dtype=np.float32)
        sp = ASREngine._quiet_split_pos
        self.assertEqual(sp(chunk, 123, 0, 150), 123)   # lo>=hi 截断后无效
        self.assertEqual(sp(chunk, 77, 500, 400), 77)

    def test_energy_valley_wins(self):
        chunk = np.ones(16000, dtype=np.float32)
        chunk[8000:8400] *= 0.001          # 唯一安静谷：窗 [p-400,p] 完全落入谷内
        self.assertEqual(ASREngine._quiet_split_pos(chunk, 9000, 400, 12000), 8400)


if __name__ == "__main__":
    unittest.main()
