"""webview_server 流式 multipart 解析：边界情况与内容精确性"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

from common import *  # noqa: F401,F403,E402

from webview_server import _BadBody, _disp_param, _parse_multipart_stream  # noqa: E402

BND = b"----WebKitFormBoundaryABC123"


def build(file_bytes, fname="audio.wav", with_fields=True):
    parts = [b"--" + BND + b"\r\n"]
    if with_fields:
        parts += [b'Content-Disposition: form-data; name="language"\r\n\r\n',
                  b"Chinese\r\n--" + BND + b"\r\n",
                  b'Content-Disposition: form-data; name="diarize"\r\n\r\n1\r\n--',
                  BND, b"\r\n"]
    parts += [b'Content-Disposition: form-data; name="file"; filename="',
              fname.encode(), b'"\r\nContent-Type: audio/wav\r\n\r\n',
              file_bytes, b"\r\n--" + BND, b"--\r\n"]
    return b"".join(parts)


class _ChunkedReader:
    """按固定块大小吐出 body，模拟任意分包的 socket 读取"""

    def __init__(self, body, chunk):
        self.body, self.chunk = body, chunk

    def read(self, n):
        take = min(n, self.chunk)
        r, self.body = self.body[:take], self.body[take:]
        return r


class TestMultipartStream(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def _parse(self, body, chunk=1 << 20):
        return _parse_multipart_stream(_ChunkedReader(body, chunk), BND,
                                       self.dir, len(body))

    def test_binary_exact_across_chunk_sizes(self):
        data = bytes(range(256)) * 41 + b"\r\n\xff\x00tail\r\n"
        body = build(data)
        for chunk in (1, 3, 7, 64, 1 << 20):
            fields, files = self._parse(body, chunk)
            self.assertEqual(fields, {"language": "Chinese", "diarize": "1"})
            self.assertEqual(files["file"][0], "audio.wav")
            self.assertEqual(files["file"][1].read_bytes(), data, f"chunk={chunk}")

    def test_false_boundary_inside_content(self):
        # 内容里出现「边界前缀但后面不是 \r\n/--」→ 按内容处理
        tricky = b"hello\r\n--" + BND[:10] + b"\r\nworld\r\n--" + BND + b"X"
        _f, files = self._parse(build(tricky), chunk=5)
        self.assertEqual(files["file"][1].read_bytes(), tricky)

    def test_empty_file(self):
        _f, files = self._parse(build(b""))
        self.assertEqual(files["file"][1].stat().st_size, 0)

    def test_file_before_field(self):
        parts = [b"--" + BND + b"\r\n",
                 b'Content-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n',
                 b"BIN\r\nDATA\r\n", b"--" + BND + b"\r\n",
                 b'Content-Disposition: form-data; name="hint"\r\n\r\n',
                 "歌词，测试".encode("utf-8") + b"\r\n", b"--" + BND + b"--\r\n"]
        body = b"".join(parts)
        fields, files = self._parse(body, chunk=2)
        self.assertEqual(fields["hint"], "歌词，测试")
        self.assertEqual(files["file"][1].read_bytes(), b"BIN\r\nDATA")

    def test_no_boundary_garbage(self):
        fields, files = self._parse(b"not multipart at all")
        self.assertEqual((fields, files), ({}, {}))

    def test_filename_suffix_sanitized(self):
        _f, files = self._parse(build(b"x", fname='weird.<>?".wav'))
        self.assertTrue(str(files["file"][1]).endswith(".wav"))


def _one_part(disposition: bytes, content: bytes = b"BIN") -> bytes:
    """单个部件的完整请求体（声明长度即实际长度）。"""
    return b"--" + BND + b"\r\n" + disposition + b"\r\n\r\n" + content \
        + b"\r\n--" + BND + b"--\r\n"


class TestMultipartRejection(unittest.TestCase):
    """残缺 / 超限的请求体必须报错，不能当成正常上传收下。"""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def _parse(self, body, declared, chunk=1 << 20):
        return _parse_multipart_stream(_ChunkedReader(body, chunk), BND,
                                       self.dir, declared)

    def test_truncated_mid_file_raises(self):
        """声明 10 字节只来 5 字节（上传中途断开）→ 报错。

        旧实现把 EOF 当正常结束：写了前半段的文件被送去转录，用户拿到半版字幕。
        """
        full = build(bytes(range(256)) * 64)
        cut = full[: len(full) // 2]
        with self.assertRaisesRegex(_BadBody, "上传未完成"):
            self._parse(cut, len(full))
        with self.assertRaisesRegex(_BadBody, "上传未完成"):
            self._parse(cut, len(full), chunk=7)

    def test_truncated_after_boundary_only_raises(self):
        """只来了边界就断：此时 files 还空，靠 remaining>0 判定。"""
        head = b"--" + BND + b"\r\n"
        with self.assertRaisesRegex(_BadBody, "上传未完成"):
            self._parse(head, len(head) + 500)

    def test_missing_closing_boundary_raises(self):
        """声明长度与实际一致、但没有关闭边界 → 同样是残档。"""
        full = build(b"data")
        body = full[: full.rindex(b"\r\n--" + BND + b"--")]
        self.assertTrue(body.endswith(b"data"))
        with self.assertRaisesRegex(_BadBody, "上传未完成"):
            self._parse(body, len(body))

    def test_header_without_terminator_is_capped(self):
        """部件头里始终没有 CRLFCRLF：旧实现把整个请求体读进内存再找。"""
        body = b"--" + BND + b"\r\n" + b"X" * (200 * 1024)
        with self.assertRaisesRegex(_BadBody, "部件头过大"):
            self._parse(body, len(body), chunk=64 * 1024)

    def test_oversized_field_is_capped(self):
        """普通字段进内存：超过 1MB 报错，而不是陪着 10GB 上限一起涨。"""
        body = (b"--" + BND + b'\r\nContent-Disposition: form-data; name="hint"'
                b"\r\n\r\n" + b"x" * (2 * 1024 * 1024)
                + b"\r\n--" + BND + b"--\r\n")
        with self.assertRaisesRegex(_BadBody, "表单字段过大"):
            self._parse(body, len(body))

    def test_normal_field_sizes_are_unaffected(self):
        hint = "上下文提示" * 2000            # 约 12KB 的文本，远在上限之内
        body = (b"--" + BND + b'\r\nContent-Disposition: form-data; name="hint"'
                b"\r\n\r\n" + hint.encode("utf-8")
                + b"\r\n--" + BND + b"--\r\n")
        fields, files = self._parse(body, len(body))
        self.assertEqual(fields, {"hint": hint})
        self.assertEqual(files, {})


class TestContentDisposition(unittest.TestCase):
    def _filename(self, disposition: bytes) -> str:
        body = _one_part(disposition)
        _f, files = _parse_multipart_stream(_ChunkedReader(body, 1 << 20), BND,
                                            Path(tempfile.mkdtemp()), len(body))
        return files["file"][0]

    def test_semicolon_inside_quotes_is_part_of_name(self):
        """浏览器对这种文件名一律加引号；旧实现按分号硬切，文件名被截成 "lec"。"""
        fn = self._filename(b'Content-Disposition: form-data; name="file"; '
                            b'filename="lec; part 1.mp4"')
        self.assertEqual(fn, "lec; part 1.mp4")

    def test_escaped_quote_inside_quotes(self):
        fn = self._filename(b'Content-Disposition: form-data; name="file"; '
                            b'filename="say \\"hi\\".wav"')
        self.assertEqual(fn, 'say "hi".wav')

    def test_unquoted_value(self):
        fn = self._filename(b"Content-Disposition: form-data; name=file; "
                            b"filename=clip.mp3")
        self.assertEqual(fn, "clip.mp3")

    def test_malformed_quoting_falls_back_to_lenient(self):
        """引号没转义的畸形值：保持旧行为（只剥首尾引号），不丢后半截扩展名。"""
        fn = self._filename(b'Content-Disposition: form-data; name="file"; '
                            b'filename="weird.<>?".wav"')
        self.assertEqual(fn, 'weird.<>?".wav')

    def test_disp_param_units(self):
        self.assertEqual(_disp_param(' filename="a b.mp4"', "filename"), "a b.mp4")
        self.assertEqual(_disp_param(" filename*=", "filename"), None)     # RFC 5987 变体不取
        self.assertEqual(_disp_param(" name=", "name"), "")
        self.assertIsNone(_disp_param(" xfilename=\"a\"", "filename"))


if __name__ == "__main__":
    unittest.main()
