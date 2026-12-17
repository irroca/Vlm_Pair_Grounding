"""Generate vector interval plots and annotated COCO crops for the final report."""

import base64
import io
import json
from PIL import Image, ImageOps
from stage4.core import ROOT, OUT
from task import load_jsonl, iou

DEST = ROOT / "figures"
INK = "#122f43"
TEAL = "#007766"
GOLD = "#ad501e"


def text(x, y, content, fill=INK, weight=500, anchor="start", fs=18):
    return f'<text x="{x}" y="{y}" font-size="{fs}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{content}</text>'


def write(name, w, h, items):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">'
    (DEST / name).write_text(svg + "".join(items) + "</svg>\n")


def intervals():
    tables = [
        json.loads((OUT / f"metrics-{s}.json").read_text())["differences"]
        for s in ("test", "confirm")
    ]
    items = ['<rect width="900" height="306" fill="#f4f7f7" rx="12"/>']

    def x(val):
        return 304 + val * 78

    for n in range(-1, 6):
        color = "#506979" if n == 0 else "#d4dfe0"
        items.append(
            f'<line x1="{x(n)}" x2="{x(n)}" y1="48" y2="268" stroke="{color}" stroke-width="1.4"/>'
        )
        items.append(text(x(n), 291, n, anchor="middle", fs=16))
    items += [
        text(24, 31, "几何联合成功率增量（百分点）", weight=700),
        text(439, 31, "●   主测试", TEAL, 700),
        text(565, 31, "◆   独立复验", GOLD, 700),
        text(876, 31, "校正后 98.33% 区间", anchor="end", fs=16),
    ]
    for i, (key, title) in enumerate(
        [
            ("base", "标准整图"),
            ("random", "等次数随机重定位"),
            ("matched", "等视觉成本整图混合"),
        ]
    ):
        y = 86 + i * 74
        items.append(text(24, y + 4, title, weight=650, fs=17))
        for j, (m, c) in enumerate(zip(tables, [TEAL, GOLD], strict=True)):
            a = m["route-" + key]
            lo, hi = a["ci_adjusted"]
            cy = y - 14 + j * 28
            cx = x(a["pp"])
            items.append(
                f'<path d="M {x(lo)} {cy} H {x(hi)} M {x(lo)} {cy - 6} v 12 M {x(hi)} {cy - 6} v 12" stroke="{c}" stroke-width="2.6"/>'
            )
            items.append(
                f'<circle cx="{cx}" cy="{cy}" r="6.5" fill="{c}"/>'
                if j == 0
                else f'<path d="M {cx} {cy - 8} l 8 8 -8 8 -8 -8 z" fill="{c}"/>'
            )
            items.append(
                text(
                    875,
                    cy + 5,
                    f"{a['pp']:+.2f}   [{lo:+.2f}, {hi:+.2f}]",
                    c,
                    650,
                    "end",
                    17,
                )
            )
    write("intervals.svg", 900, 306, items)


def jpg(im):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=94, optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def photo(im, x, y, w, h):
    return f'<image href="data:image/jpeg;base64,{jpg(im)}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none"/>'


def annotated(idx, flip):
    r = next(
        r
        for r in load_jsonl(OUT / "decisions-test-s42.jsonl")
        if (r["id"], r["flip"]) == (idx, flip)
    )
    with Image.open(ROOT / "data/images" / f"{idx}.jpg") as src:
        im = src.convert("RGB")
    if flip:
        im = ImageOps.mirror(im)
    l, t, right, b = r["crop"]
    thumb = im.crop(r["crop"]).resize((384, 384), Image.Resampling.BICUBIC)
    k = r["role"]
    old, new, gt = r["pred_" + k], r["new_" + k], r["gt_" + k]
    items = ['<rect width="900" height="274" fill="#edf3f3" rx="10"/>']
    items.append(text(12, 26, "首轮整图与裁剪区域", weight=650))
    scale = min(354 / im.width, 222 / im.height)
    w, h = im.width * scale, im.height * scale
    x, y = 12 + (354 - w) / 2, 40 + (222 - h) / 2
    items.append(photo(im, x, y, w, h))
    items.append(
        f'<rect x="{x + l * scale}" y="{y + t * scale}" width="{(right - l) * scale}" height="{(b - t) * scale}" fill="none" stroke="#ffce3f" stroke-width="3"/>'
    )
    for j, (box, label, c) in enumerate(
        [(old, "原框", "#ffb735"), (new, "融合框", "#36e9db")]
    ):
        x = 393 + 251 * j
        items.append(photo(thumb, x, 40, 222, 222))
        items.append(text(x, 26, f"{label}    IoU {iou(box, gt):.3f}", weight=650))
        for values, stroke, dashed in [(box, c, False), (gt, "white", True)]:
            x0, y0, x1, y1 = values
            ax, ay = 222 / (right - l), 222 / (b - t)
            px = x + (x0 * im.width / 1000 - l) * ax
            py = 40 + (y0 * im.height / 1000 - t) * ay
            pw = (x1 - x0) * im.width / 1000 * ax
            ph = (y1 - y0) * im.height / 1000 * ay
            dash = ' stroke-dasharray="6 4"' if dashed else ""
            for color, width in [("#152534", 4.5), (stroke, 2.7)]:
                items.append(
                    f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>'
                )
    write(f"example-{idx}.svg", 900, 274, items)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    intervals()
    annotated(27696, True)
    annotated(217285, False)
