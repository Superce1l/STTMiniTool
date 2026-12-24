"""make_icon.py — 生成「仪器台」品牌图标：石墨面板 + 一列四条静音波形。

设计系统见 docs/design/DESIGN.md。图标与界面顶栏的品牌标记
（webview/index.html 的 .brand .logo）是同一几何——18×18 视图盒里的四条圆头
竖条，x = 1 / 5.5 / 10 / 14.5，宽 2，高 6 / 12 / 18 / 9——放进圆角面板：

  面板   --bg-2 → --bg-0 的冷灰竖向渐变（#16171B → #0B0C0E），一圈 --line-2 发丝边
  第 1/2/4 条   墨色 --ink（#ECEEF1）
  第 3 条（最高） 冷光 --signal（#7DD5F2）——「结构＝墨色、活动＝冷光」

小尺寸（16 / 20 / 24 px）不用等比缩放：按像素网格手工排条（整像素、无半透明
边缘），否则 2 px 宽的条缩完两边各糊一半像素。其余尺寸按 8 倍超采样绘制后
Lanczos 收敛。

只依赖 Pillow（旧版用 PyMuPDF 光栅化 SVG；现在是纯程序化绘制，无需外部渲染器）。

产出：
  assets/icon.png        512px（文档 / README 展示用）
  assets/icon.ico        16/20/24/32/48/64/128/256（PyInstaller --icon、窗口 / 任务栏图标）
  assets/icon_src.svg    同一几何的矢量源（便于在设计软件里继续改）
  webview/favicon.png    64px
  webview/favicon.ico    16/32/48（浏览器标签页 / Edge fallback 窗口）
"""
from __future__ import annotations

import struct
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

ASSETS = Path(__file__).resolve().parent
WEBVIEW = ASSETS.parent / "webview"

INK = (236, 238, 241, 255)         # --ink      #ECEEF1
SIGNAL = (125, 213, 242, 255)      # --signal   #7DD5F2
TILE_TOP = (22, 23, 27, 255)       # --bg-2 偏亮 #16171B
TILE_BOTTOM = (11, 12, 14, 255)    # --bg-0      #0B0C0E
EDGE = (58, 62, 69, 190)           # --line-2 #3A3E45，七成不透明

# 品牌标记在 18×18 视图盒里的四条竖条：(x, y, 宽, 高)
MARK_BARS = [(1, 6, 2, 6), (5.5, 3, 2, 12), (10, 0, 2, 18), (14.5, 4.5, 2, 9)]
MARK_BOX = 18.0
MARK_SPAN = (1.0, 16.5)            # 条在 x 方向的占用范围（1 → 14.5 + 2）

SS = 8                             # 超采样倍数


def _lerp(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(4))


def _tile(size: int, radius: float, edge: float):
    """圆角面板（SS 倍超采样）：竖向渐变底 + 可选发丝边。返回 RGBA。"""
    n = size * SS
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    grad = Image.new("RGBA", (1, n))
    px = grad.load()
    for y in range(n):
        px[0, y] = _lerp(TILE_TOP, TILE_BOTTOM, y / max(1, n - 1))
    grad = grad.resize((n, n))
    mask = Image.new("L", (n, n), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, n - 1, n - 1), radius=round(radius * SS), fill=255)
    img.paste(grad, (0, 0), mask)
    if edge > 0:
        w = max(1, round(edge * SS))
        ImageDraw.Draw(img).rounded_rectangle(
            (w // 2, w // 2, n - 1 - w // 2, n - 1 - w // 2), radius=round(radius * SS) - w // 2,
            outline=EDGE, width=w)
    return img


def _bars(img, rects):
    """在超采样图上画圆头竖条；第 3 条用冷光色。"""
    d = ImageDraw.Draw(img)
    for i, (x, y, w, h) in enumerate(rects):
        x0, y0, x1, y1 = (v * SS for v in (x, y, x + w, y + h))
        d.rounded_rectangle((x0, y0, x1 - 1, y1 - 1), radius=(x1 - x0) / 2,
                            fill=SIGNAL if i == 2 else INK)


def _big_layout(size: int):
    """≥ 32px：18 格的标记等比放进 size × 0.56 的方框，整体居中。"""
    unit = size * 0.56 / MARK_BOX
    span = MARK_SPAN[1] - MARK_SPAN[0]
    x0 = (size - span * unit) / 2
    y0 = (size - MARK_BOX * unit) / 2
    rects = [(x0 + (x - MARK_SPAN[0]) * unit, y0 + y * unit, w * unit, h * unit)
             for x, y, w, h in MARK_BARS]
    radius = size * 0.222
    edge = max(1.0, size / 170) if size >= 32 else 0      # 32→1px，256→1.5px，512→3px
    return rects, radius, (edge if size >= 40 else 0)


# 小尺寸手工像素网格：xs = 四条左边，w = 条宽，hs = 四条高（底边贴 y = top + h）
_SMALL = {
    16: dict(xs=(2, 5, 8, 11), w=2, hs=(6, 10, 14, 8), radius=4, edge=0),
    20: dict(xs=(3, 7, 11, 15), w=2, hs=(8, 12, 18, 10), radius=5, edge=0),
    24: dict(xs=(3, 8, 13, 18), w=3, hs=(8, 16, 22, 12), radius=6, edge=0),
}


def _small_layout(size: int):
    g = _SMALL[size]
    rects = [(x, (size - h) // 2, g["w"], h) for x, h in zip(g["xs"], g["hs"])]
    return rects, g["radius"], g["edge"]


def render(size: int) -> Image.Image:
    """某一尺寸的图标（RGBA，size×size）。"""
    rects, radius, edge = _small_layout(size) if size in _SMALL else _big_layout(size)
    img = _tile(size, radius, edge)
    _bars(img, rects)
    return img.resize((size, size), Image.LANCZOS)


def _ico_bytes(frames: list[tuple[int, Image.Image]]) -> bytes:
    """手写 ICO 容器：每个尺寸用对应的 PNG 帧（Vista+ 支持 PNG 压缩帧）。
    不走 Pillow 的 ICO 保存器——它会按自己的规则挑帧再缩放，手工排好的 16/20/24
    帧会被替换掉。"""
    out = BytesIO()
    count = len(frames)
    out.write(struct.pack("<HHH", 0, 1, count))
    blobs = []
    for size, im in frames:
        b = BytesIO()
        im.save(b, "PNG", optimize=True)
        blobs.append(b.getvalue())
    offset = 6 + 16 * count
    for (size, _im), blob in zip(frames, blobs):
        out.write(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(blob), offset))
        offset += len(blob)
    for blob in blobs:
        out.write(blob)
    return out.getvalue()


def _svg() -> str:
    """与程序化绘制同一几何的矢量源（512 视图盒）。"""
    rects, _radius, _edge = _big_layout(512)
    bars = "".join(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{w / 2:.1f}" '
        f'fill="#{"7DD5F2" if i == 2 else "ECEEF1"}"/>'
        for i, (x, y, w, h) in enumerate(rects))
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">'
        '<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#16171B"/><stop offset="1" stop-color="#0B0C0E"/>'
        '</linearGradient></defs>'
        '<rect x="1.5" y="1.5" width="509" height="509" rx="113.7" fill="url(#g)" stroke="#3A3E45" stroke-opacity=".75" stroke-width="3"/>'
        f"{bars}</svg>\n")


def main():
    frames = [(s, render(s)) for s in (16, 20, 24, 32, 48, 64, 128, 256)]
    (ASSETS / "icon.ico").write_bytes(_ico_bytes(frames))
    print(f"saved {ASSETS / 'icon.ico'} sizes={[s for s, _ in frames]} ({(ASSETS / 'icon.ico').stat().st_size // 1024} KB)")

    render(512).save(ASSETS / "icon.png", "PNG", optimize=True)
    print(f"saved {ASSETS / 'icon.png'} (512px)")

    (ASSETS / "icon_src.svg").write_text(_svg(), encoding="utf-8")
    print(f"saved {ASSETS / 'icon_src.svg'}")

    WEBVIEW.mkdir(parents=True, exist_ok=True)
    render(64).save(WEBVIEW / "favicon.png", "PNG", optimize=True)
    (WEBVIEW / "favicon.ico").write_bytes(_ico_bytes([(s, render(s)) for s in (16, 32, 48)]))
    print(f"saved {WEBVIEW / 'favicon.png'} (64px) and favicon.ico (16/32/48)")


if __name__ == "__main__":
    main()
