#!/usr/bin/env python3
"""把多張（已掃描整理好的）圖片合併成一份多頁 PDF。

用法：python images_to_pdf.py PAGE1.jpg PAGE2.jpg ... --out document.pdf [--dpi 150]
"""
import argparse
import json
from pathlib import Path
import sys

from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pages", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args()
    imgs = [Image.open(p).convert("RGB") for p in a.pages]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(a.out, "PDF", resolution=a.dpi, save_all=True, append_images=imgs[1:])
    print(json.dumps({"ok": True, "output": a.out, "pages": len(imgs)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
