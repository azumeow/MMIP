#!/usr/bin/env python3
"""把多張照片排版成一張拼貼（collage），可加標題與每張照片的說明文字。

版型（--layout）：
  grid    ：等大格子，自動決定幾列幾欄
  mosaic  ：第一張放大當主圖，其餘照片排在旁邊（或下方）
  strip   ：底片條，所有照片排成一列（或用 --vertical 排成一欄）

尺寸（--preset 或 --size）見 references/presets.md。
結果以 JSON 印在 stdout。

用法：
  python make_collage.py IMG1 IMG2 ... | FOLDER  --out OUT.jpg
         [--layout grid|mosaic|strip] [--preset instagram_square|instagram_portrait|story|postcard|a4|banner]
         [--size WxH] [--gutter 12] [--bg "#ffffff"] [--fit cover|contain]
         [--title "標題"] [--captions "說明1|說明2|..."] [--vertical] [--anchor center|top]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

SKILL_DIR = Path(__file__).resolve().parent.parent
FONT = SKILL_DIR / "assets" / "NotoSansCJKtc-Regular.otf"
PRESETS = {
    "instagram_square": (1080, 1080), "instagram_portrait": (1080, 1350), "story": (1080, 1920),
    "postcard": (1800, 1200), "a4": (2480, 3508), "banner": (1920, 640),
}
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_images(items: list[str]) -> list[Path]:
    paths: list[Path] = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            paths += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
        elif p.exists():
            paths.append(p)
        else:
            hint = ""
            if p.parent.is_dir():   # 列出同一資料夾的實際檔名，方便修正打錯的路徑
                near = sorted(f.name for f in p.parent.iterdir() if f.suffix.lower() in EXTS)[:12]
                hint = f"（{p.parent} 裡實際的圖片：{near}；也可以直接傳資料夾路徑）"
            raise FileNotFoundError(f"找不到：{it}{hint}")
    if not paths:
        raise ValueError("沒有可用的圖片")
    return paths


def place(img: Image.Image, w: int, h: int, fit: str, bg, anchor: str = "center") -> Image.Image:
    """cover：裁切填滿格子；contain：完整保留、留白補滿。anchor=top 時裁切保留上方（高樓、人像頭部）。"""
    if fit == "cover":
        return ImageOps.fit(img, (w, h), Image.LANCZOS, centering=(0.5, 0.0 if anchor == "top" else 0.5))
    canvas = Image.new("RGB", (w, h), bg)
    im = ImageOps.contain(img, (w, h), Image.LANCZOS)
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return canvas


def grid_shape(n: int, W: int, H: int) -> tuple[int, int]:
    """挑選讓每一格最接近 4:3 或 3:4（依畫布方向）的列數 × 欄數。"""
    best, best_cost = (1, n), 1e9
    for rows in range(1, n + 1):
        cols = math.ceil(n / rows)
        cell_ratio = (W / cols) / (H / rows)
        cost = abs(math.log(cell_ratio / (4 / 3 if W >= H else 3 / 4))) + 0.15 * (rows * cols - n)
        if cost < best_cost:
            best, best_cost = (rows, cols), cost
    return best


def cells_for(layout: str, n: int, W: int, H: int, g: int, vertical: bool) -> list[tuple[int, int, int, int]]:
    if layout == "grid":
        rows, cols = grid_shape(n, W, H)
        cw, ch = (W - g * (cols + 1)) / cols, (H - g * (rows + 1)) / rows
        return [(int(g + (i % cols) * (cw + g)), int(g + (i // cols) * (ch + g)), int(cw), int(ch)) for i in range(n)]
    if layout == "strip":
        if vertical:
            ch = (H - g * (n + 1)) / n
            return [(g, int(g + i * (ch + g)), W - 2 * g, int(ch)) for i in range(n)]
        cw = (W - g * (n + 1)) / n
        return [(int(g + i * (cw + g)), g, int(cw), H - 2 * g) for i in range(n)]
    # mosaic：主圖佔 2/3，其他照片在旁邊排成一欄（橫式畫布）或下方排成一列（直式畫布）
    if n == 1:
        return [(g, g, W - 2 * g, H - 2 * g)]
    rest = n - 1
    if W >= H:
        mw = int((W - 3 * g) * 2 / 3)
        cells = [(g, g, mw, H - 2 * g)]
        ch = (H - g * (rest + 1)) / rest
        cells += [(2 * g + mw, int(g + i * (ch + g)), W - 3 * g - mw, int(ch)) for i in range(rest)]
    else:
        mh = int((H - 3 * g) * 2 / 3)
        cells = [(g, g, W - 2 * g, mh)]
        cw = (W - g * (rest + 1)) / rest
        cells += [(int(g + i * (cw + g)), 2 * g + mh, int(cw), H - 3 * g - mh) for i in range(rest)]
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="圖片路徑，或包含圖片的資料夾")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", default="grid", choices=["grid", "mosaic", "strip"])
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--size", help="自訂畫布大小，例如 1600x900")
    ap.add_argument("--gutter", type=int, default=12, help="照片間距（像素）")
    ap.add_argument("--bg", default="#ffffff", help="背景顏色")
    ap.add_argument("--fit", default="cover", choices=["cover", "contain"])
    ap.add_argument("--title", help="畫布上方的標題")
    ap.add_argument("--captions", help="每張照片的說明，以 | 分隔，順序與照片相同")
    ap.add_argument("--vertical", action="store_true", help="strip 版型改為直向排列")
    ap.add_argument("--anchor", default="center", choices=["center", "top"], help="cover 裁切時保留的位置")
    a = ap.parse_args()

    try:
        paths = load_images(a.images)
    except (FileNotFoundError, ValueError) as e:
        print(json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False))
        return 1
    n = len(paths)
    if a.size:
        W, H = (int(x) for x in a.size.lower().split("x"))
    elif a.preset:
        W, H = PRESETS[a.preset]
    elif a.layout == "strip":
        W, H = (600, 600 * n) if a.vertical else (600 * n, 600)
    else:
        W, H = PRESETS["instagram_square"]

    title_h = 0
    font_title = None
    if a.title:
        font_title = ImageFont.truetype(str(FONT), max(24, min(W, H) // 16))
        title_h = int(font_title.size * 1.8)
    canvas = Image.new("RGB", (W, H), a.bg)
    body = cells_for(a.layout, n, W, H - title_h, a.gutter, a.vertical)
    captions = a.captions.split("|") if a.captions else []
    font_cap = ImageFont.truetype(str(FONT), max(16, min(W, H) // 40))
    draw = ImageDraw.Draw(canvas)

    for i, (p, (x, y, w, h)) in enumerate(zip(paths, body)):
        y += title_h
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        canvas.paste(place(im, w, h, a.fit, a.bg, a.anchor), (x, y))
        if i < len(captions) and captions[i].strip():
            text = captions[i].strip()
            tw = draw.textlength(text, font=font_cap)
            pad = font_cap.size // 3
            draw.rectangle([x, y + h - font_cap.size - 2 * pad, x + tw + 2 * pad, y + h], fill=(0, 0, 0))
            draw.text((x + pad, y + h - font_cap.size - 1.6 * pad), text, font=font_cap, fill=(255, 255, 255))
    if a.title:
        tw = draw.textlength(a.title, font=font_title)
        dark = sum(Image.new("RGB", (1, 1), a.bg).getpixel((0, 0))) < 384
        draw.text(((W - tw) / 2, (title_h - font_title.size) / 2 - font_title.size * 0.1), a.title,
                  font=font_title, fill=(255, 255, 255) if dark else (25, 25, 25))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(a.out, quality=92)
    print(json.dumps({"ok": True, "output": a.out, "size": f"{W}x{H}", "layout": a.layout, "images": n,
                      "inputs": [str(p) for p in paths], "title": a.title, "captions": captions},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
