"""界面字体随程序内置：样式表引用的文件都在，页面不再依赖外网字体

字体原先每次启动从 fonts.googleapis.com 现取——不可达（被墙、断网）时首屏要等到
请求超时才画出来，离线也用不了。这里守住「本地内置」这件事本身（离线、秒级）；
字体实际渲染是否正常由无头浏览器/肉眼负责。
"""
import re
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))       # common（单跑时）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # 项目根

import common  # noqa: F401  测试隔离（临时 BASE_DIR / STATE_DIR），须先于项目模块导入

WEBVIEW = Path(__file__).resolve().parents[1] / "webview"
CSS = WEBVIEW / "css" / "fonts.css"
_URL_RE = re.compile(r'url\("([^"]+)"\)')


def _referenced() -> set[Path]:
    """fonts.css 引用的字体文件（解析成绝对路径）。"""
    return {(CSS.parent / u).resolve() for u in _URL_RE.findall(CSS.read_text(encoding="utf-8"))}


def _is_woff2(path: Path) -> bool:
    """WOFF2 头里的 length 字段必须等于文件大小——半截文件过不了。"""
    data = path.read_bytes()
    return (len(data) >= 48 and data[:4] == b"wOF2"
            and struct.unpack(">I", data[8:12])[0] == len(data))


class TestLocalFonts(unittest.TestCase):
    def test_stylesheet_references_only_local_files(self):
        urls = _URL_RE.findall(CSS.read_text(encoding="utf-8"))
        self.assertTrue(urls, "fonts.css 里没有任何 url()")
        for u in urls:
            self.assertFalse(u.startswith(("http:", "https:", "//", "data:")), u)

    def test_every_referenced_file_exists_and_is_whole(self):
        files = _referenced()
        self.assertGreater(len(files), 50)          # 三套字体、CJK 多切片
        for p in files:
            self.assertTrue(p.is_file(), f"fonts.css 引用了不存在的文件：{p.name}")
            self.assertTrue(_is_woff2(p), f"不是完整的 WOFF2（下载半截？）：{p.name}")

    def test_no_orphan_font_files(self):
        """fonts/ 里不该有样式表没引用的文件（换了版本却没清旧文件）。"""
        used = _referenced()
        for p in (WEBVIEW / "fonts").glob("*.woff2"):
            self.assertIn(p.resolve(), used, f"样式表没引用：{p.name}")

    def test_three_families_declared_with_license(self):
        css = CSS.read_text(encoding="utf-8")
        self.assertEqual(set(re.findall(r"font-family:\s*'([^']+)'", css)),
                         {"Space Grotesk", "Noto Sans SC", "Space Mono"})
        for slug in ("space-grotesk", "noto-sans-sc", "space-mono"):
            lic = WEBVIEW / "fonts" / f"OFL-{slug}.txt"      # OFL 要求再分发时附带
            self.assertTrue(lic.is_file(), f"缺少许可文本：{lic.name}")
            self.assertIn("SIL OPEN FONT LICENSE", lic.read_text(encoding="utf-8"))

    def test_page_links_local_stylesheet_and_no_remote_fonts(self):
        html = (WEBVIEW / "index.html").read_text(encoding="utf-8")
        self.assertRegex(html, r'<link rel="stylesheet" href="css/fonts\.css')
        # 只看真正会发请求的标签（注释里提到 fonts.googleapis.com 不算）
        remote = re.search(r"<(?:link|script)\b[^>]*\b(?:href|src)\s*=\s*[\"']"
                           r"(?:https?:)?//[^\"']*fonts\.(?:googleapis|gstatic)\.com", html)
        self.assertIsNone(remote, "页面又从外网取字体了")
        self.assertNotIn("@import", html)


if __name__ == "__main__":
    unittest.main()
