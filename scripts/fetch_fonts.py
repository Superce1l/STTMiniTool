"""fetch_fonts.py — 把界面用到的三套字体取到本地（webview/fonts/ + css/fonts.css）

界面的字体（Space Grotesk / Noto Sans SC / Space Mono，均为 SIL OFL 1.1）原先每次
启动从 fonts.googleapis.com 现取：不可达（被墙、断网）时首屏干等，发行版还带着一个
不必要的外网依赖。现在随程序内置。

做法与浏览器拿到的一致：向 Google Fonts CSS API 要样式表（Chrome UA → woff2 +
unicode-range 切片），把其中引用的每个 woff2 取到 fonts/，再生成一份只改了两处的
本地样式表 css/fonts.css：
  • url() 指向本地文件
  • font-display 由 swap 改为 block：本地文件几毫秒就到，不值得先用回退字体画一遍
    再换（启动时闪一下）

CJK 按 Google 的切片原样保留（Noto Sans SC 100 多片）：浏览器只加载页面上实际出现
的字符所在的切片，整字体（十几 MB）不必一次读进内存。

用法（需要联网；仅标准库）：
    python scripts/fetch_fonts.py                # 写入 webview/fonts/ 与 webview/css/fonts.css
    python scripts/fetch_fonts.py --out DIR      # 取到别的目录，先看一眼再拷进仓库

三套字体的许可文本随字体一并取自 google/fonts 仓库（OFL 要求再分发时附带）。
字体内容随请求的 User-Agent 而变，UA 钉死在下面；换 UA 取到的就是另一套文件。
"""
from __future__ import annotations

import argparse
import datetime
import re
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS_URL = ("https://fonts.googleapis.com/css2"
           "?family=Space+Grotesk:wght@500;600;700"
           "&family=Noto+Sans+SC:wght@400;500;700"
           "&family=Space+Mono:wght@400;700&display=swap")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
# 字体族 → （本地文件名前缀，google/fonts 仓库 ofl/ 下的目录名）
FAMILIES = {
    "Space Grotesk": ("space-grotesk", "spacegrotesk"),
    "Noto Sans SC": ("noto-sans-sc", "notosanssc"),
    "Space Mono": ("space-mono", "spacemono"),
}
OFL_URL = "https://raw.githubusercontent.com/google/fonts/main/ofl/{}/OFL.txt"

# 一条 @font-face 及其紧前的 /* 子集名 */ 注释
_FACE_RE = re.compile(r"(?:/\*\s*([^*]+?)\s*\*/\s*)?@font-face\s*\{([^}]*)\}", re.S)


def _get(url: str, attempts: int = 4) -> bytes:
    """取一个 URL，连接类错误与 5xx 退避重试（raw.githubusercontent.com 实测会直接断开）。"""
    last: Exception | None = None
    for i in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500:
                raise                 # 4xx 是确定性错误，重试没有意义
            last = e
        except OSError as e:          # 连接被重置 / 对端断开 / 超时
            last = e
        if i < attempts:
            time.sleep(2 * i)
    raise SystemExit(f"取不到（已试 {attempts} 次）：{url}\n  最后一次的错误：{type(last).__name__}: {last}")


def _is_woff2(data: bytes) -> bool:
    """WOFF2 头里的 length 字段必须等于文件大小——防半截文件混进仓库。"""
    return (len(data) >= 48 and data[:4] == b"wOF2"
            and struct.unpack(">I", data[8:12])[0] == len(data))


def _parse(css: str) -> list[dict]:
    faces = []
    for m in _FACE_RE.finditer(css):
        body = m.group(2)

        def field(name: str) -> str:
            mm = re.search(rf"(?:^|\n)\s*{name}\s*:\s*([^;]+);", body)
            return mm.group(1).strip() if mm else ""

        src = re.search(r"url\(([^)]+)\)", body)
        fam = field("font-family").strip("'\"")
        if not (src and fam in FAMILIES):
            continue                      # 取到了没预期的字体族 → 不认
        url = src.group(1)
        # 子集名：CJK 切片没有 /* 子集名 */ 注释，但 URL 以 .<编号>.woff2 结尾
        num = re.search(r"\.(\d+)\.woff2$", url)
        subset = f"[{num.group(1)}]" if num else (m.group(1) or "").strip()
        faces.append({"family": fam, "style": field("font-style"),
                      "weight": field("font-weight"), "range": field("unicode-range"),
                      "url": url, "subset": subset})
    return faces


def main() -> int:
    ap = argparse.ArgumentParser(description="取界面字体到本地并生成 fonts.css")
    ap.add_argument("--out", type=Path, default=ROOT / "webview",
                    help="输出根目录（其下建 fonts/ 与 css/）；默认 webview/")
    args = ap.parse_args()
    fonts_dir, css_dir = args.out / "fonts", args.out / "css"

    faces = _parse(_get(CSS_URL).decode("utf-8"))
    if not faces:
        print("样式表里没有可识别的 @font-face（Google Fonts 的返回格式变了？）", file=sys.stderr)
        return 1

    # 每个 woff2 只取一次。可变字体（Space Grotesk / Noto Sans SC）各字重共用同一个
    # 文件；静态字体（Space Mono）每个字重一个 → 文件名带上字重才不撞。
    urls_by_subset: dict[tuple[str, str], set[str]] = {}
    for f in faces:
        urls_by_subset.setdefault((f["family"], f["subset"]), set()).add(f["url"])
    names: dict[str, str] = {}
    for f in faces:
        if f["url"] in names:
            continue
        base = f"{FAMILIES[f['family']][0]}-{f['subset'].strip('[]') or 'all'}"
        if len(urls_by_subset[(f["family"], f["subset"])]) > 1:
            base += f"-{f['weight'] or '400'}"
        name = base + ".woff2"
        if name in names.values():
            print(f"文件名撞车：{name}", file=sys.stderr)
            return 1
        names[f["url"]] = name
    fonts_dir.mkdir(parents=True, exist_ok=True)
    css_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for url, name in names.items():
        data = _get(url)
        if not _is_woff2(data):
            print(f"不是完整的 WOFF2 文件：{url}", file=sys.stderr)
            return 1
        (fonts_dir / name).write_bytes(data)
        total += len(data)
    print(f"字体 {len(names)} 个文件，{total / 1048576:.2f} MB → {fonts_dir}")

    # 许可文本：取不到就算失败（缺了它不满足 OFL 的再分发条件）
    for family, (_, repo_dir) in FAMILIES.items():
        text = _get(OFL_URL.format(repo_dir))
        if b"SIL OPEN FONT LICENSE" not in text:
            print(f"许可文本内容不对：{family}", file=sys.stderr)
            return 1
        (fonts_dir / f"OFL-{FAMILIES[family][0]}.txt").write_bytes(
            text.replace(b"\r\n", b"\n"))     # 仓库里的行尾不统一，取平成 LF
    print(f"许可文本 {len(FAMILIES)} 份 → {fonts_dir}")

    out = [
        "/* 由 scripts/fetch_fonts.py 生成——不要手改，要更新字体就重跑它。",
        f" * 来源：Google Fonts CSS API（{datetime.date.today().isoformat()} 取得）。",
        " * 与线上版本的差别只有两处：url() 指向本地文件；font-display 由 swap 改为 block。",
        " * 三套字体均为 SIL Open Font License 1.1，许可见 fonts/OFL-*.txt。 */",
        "",
    ]
    for f in faces:
        if f["subset"]:
            out.append(f"/* {f['subset']} */")
        out += [
            "@font-face {",
            f"  font-family: '{f['family']}';",
            f"  font-style: {f['style'] or 'normal'};",
            f"  font-weight: {f['weight'] or '400'};",
            "  font-display: block;",
            f'  src: url("../fonts/{names[f["url"]]}") format("woff2");',
        ]
        if f["range"]:
            out.append(f"  unicode-range: {f['range']};")
        out += ["}", ""]
    css_path = css_dir / "fonts.css"
    css_path.write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"{len(faces)} 条 @font-face → {css_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
