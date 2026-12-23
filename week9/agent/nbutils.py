"""Notebook 顯示用的小工具（縮圖、並排、音訊播放器），只影響呈現，不影響 Agent 行為。"""
from __future__ import annotations

import io
import json

import cv2
import numpy as np
from IPython.display import Audio, HTML, Image, display

from .paths import resolve


def _thumb_bytes(path: str, max_w: int = 1000, max_h: int = 700) -> bytes:
    img = cv2.imdecode(np.fromfile(str(resolve(path)), np.uint8), cv2.IMREAD_COLOR)
    s = min(1.0, max_w / img.shape[1], max_h / img.shape[0])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def show_image(path: str, title: str | None = None, max_w: int = 1000, max_h: int = 700) -> None:
    if title:
        display(HTML(f"<b>{title}</b>　<code>{path}</code>"))
    display(Image(data=_thumb_bytes(path, max_w, max_h)))


def contact_sheet(paths: list[str], height: int = 160, gap: int = 6) -> None:
    """把多張圖等高縮小後並排顯示（例如拼接前的原始照片）。"""
    tiles = []
    for p in paths:
        img = cv2.imdecode(np.fromfile(str(resolve(p)), np.uint8), cv2.IMREAD_COLOR)
        tiles.append(cv2.resize(img, (int(img.shape[1] * height / img.shape[0]), height)))
        tiles.append(np.full((height, gap, 3), 255, np.uint8))
    sheet = np.hstack(tiles[:-1])
    if sheet.shape[1] > 1400:
        sheet = cv2.resize(sheet, (1400, int(sheet.shape[0] * 1400 / sheet.shape[1])))
    display(Image(data=cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()))


def show_audio(path: str, label: str = "") -> None:
    display(HTML(f"<b>{label}</b>　<code>{path}</code>"))
    display(Audio(filename=str(resolve(path))))


def output_images(result) -> list[str]:
    """從一次 ReAct 執行中，依序找出工具產生的圖片檔。"""
    out = []
    for s in result.steps:
        if s.kind == "action" and s.tool_ok and s.observation:
            try:
                obs = json.loads(s.observation)
            except json.JSONDecodeError:
                continue
            if isinstance(obs, dict) and str(obs.get("output_path", "")).lower().endswith((".jpg", ".png")):
                if obs["output_path"] not in out:
                    out.append(obs["output_path"])
    return out


def pretty(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def show_gif(path: str, title: str | None = None, width: int = 480) -> None:
    """在 Notebook 中播放 GIF 動畫（直接嵌入檔案內容）。"""
    import base64
    data = base64.b64encode(resolve(path).read_bytes()).decode()
    cap = f"<b>{title}</b>　<code>{path}</code><br>" if title else ""
    display(HTML(f'{cap}<img src="data:image/gif;base64,{data}" width="{width}">'))
