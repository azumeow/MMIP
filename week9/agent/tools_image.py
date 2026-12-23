"""作業二：影像相關 Function。

| # | 名稱            | 用途                                              | 實作                         |
|---|-----------------|---------------------------------------------------|------------------------------|
| 6 | stitch_images   | 把多張有重疊的照片拼接成全景圖 / 完整掃描頁       | OpenCV Stitcher              |
| 7 | edit_image      | 影像編修：裁黑邊、裁切、縮放、旋轉、增強、灰階、加文字 | OpenCV + Pillow（中文字型）   |
| 8 | describe_image  | 讓「看不見」的文字 LLM 透過視覺模型理解圖片內容   | Ollama gemma3:12b（本地 VLM） |
| 9 | fetch_images    | 上網搜尋並下載照片（附作者與授權資訊）            | Wikimedia Commons API        |

設計原則（對應投影片 p.74–76「LLM 不一定要看得見」）：
主控 LLM 是純文字模型，影像一律以「檔案路徑」在工具之間傳遞；
需要理解畫面內容時才呼叫 describe_image，把視覺資訊轉成文字放回 Observation。
"""
from __future__ import annotations

import base64
import glob
import hashlib
import html
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from .llm import OllamaLLM
from .paths import DATA_DIR, FONT_PATH, OUTPUT_DIR, rel, resolve
from .registry import FOREVER, Tool

HEADERS = {"User-Agent": "MMIP-HW-Agent/1.0 (educational use)"}
VISION_MODEL = "gemma3:12b"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# 共用小工具
# ---------------------------------------------------------------------------
def _read(path: str) -> np.ndarray:
    p = resolve(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到圖片：{path}")
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"無法讀取圖片（格式不支援或檔案損毀）：{path}")
    return img


def _write(img: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, 92] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"無法寫入圖片：{path}")
    buf.tofile(str(path))
    return rel(path)


def _size(img: np.ndarray) -> str:
    return f"{img.shape[1]}x{img.shape[0]}"


def _auto_output(prefix: str, *key_parts) -> Path:
    """依輸入內容產生固定的輸出檔名（同樣的輸入 → 同樣的檔名，方便快取與重現）。"""
    h = hashlib.sha1(json.dumps(key_parts, ensure_ascii=False, default=str).encode()).hexdigest()[:8]
    return OUTPUT_DIR / "images" / f"{prefix}_{h}.jpg"


def _expand_paths(image_paths) -> list[str]:
    """接受：路徑列表、資料夾路徑、或萬用字元（*.jpg）。"""
    if isinstance(image_paths, str):
        p = resolve(image_paths)
        if p.is_dir():
            files = sorted(str(f) for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        elif any(c in image_paths for c in "*?["):
            files = sorted(glob.glob(str(p)))
        else:
            files = [str(p)]
    else:
        files = [str(resolve(x)) for x in image_paths]
    return files


# ---------------------------------------------------------------------------
# 6. stitch_images
# ---------------------------------------------------------------------------
_STITCH_STATUS = {
    1: ("ERR_NEED_MORE_IMGS", "找不到足夠的重疊特徵點：照片之間可能沒有重疊，或不是同一個場景。"),
    2: ("ERR_HOMOGRAPHY_EST_FAIL", "無法估計照片之間的幾何關係：重疊區域太少或畫面差異太大。"),
    3: ("ERR_CAMERA_PARAMS_ADJUST_FAIL", "相機參數調整失敗：可嘗試改用另一種 mode。"),
}


def stitch_images(image_paths, mode: str = "panorama", output_path: str | None = None,
                  max_side: int = 1200) -> dict:
    """把多張有重疊區域的照片拼接成一張。

    mode="panorama"：相機原地旋轉拍攝的風景（球面投影）。
    mode="scans"   ：平面物體分段拍攝，例如報紙、地圖、白板（仿射模型）。
    """
    files = _expand_paths(image_paths)
    if len(files) < 2:
        return {"error": f"至少需要 2 張圖片才能拼接，目前只有 {len(files)} 張：{[rel(f) for f in files]}"}
    mode = mode.lower().strip()
    if mode not in ("panorama", "scans"):
        return {"error": f"mode 只能是 'panorama' 或 'scans'，收到 {mode!r}"}
    if output_path and Path(output_path).suffix.lower() not in (".jpg", ".jpeg", ".png"):
        # 作業三測試時，Agent 以為給 .gif 檔名就能做出動畫（OpenCV 會默默存成單張 GIF）
        return {"error": f"output_path 只能是 .jpg 或 .png，收到 {output_path!r}",
                "hint": "stitch_images 只會把有重疊的照片接成一張靜態圖，不能做 GIF 動畫或影片。"}

    imgs = []
    for f in files:
        img = _read(f)
        s = min(1.0, max_side / max(img.shape[:2]))      # 先縮小，加快特徵比對
        imgs.append(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img)

    t0 = time.perf_counter()
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA if mode == "panorama" else cv2.Stitcher_SCANS)
    status, pano = stitcher.stitch(imgs)
    secs = time.perf_counter() - t0
    if status != cv2.Stitcher_OK:
        code, why = _STITCH_STATUS.get(status, (f"STATUS_{status}", "未知錯誤"))
        other = "scans" if mode == "panorama" else "panorama"
        return {"error": f"拼接失敗（{code}）：{why}",
                "inputs": [rel(f) for f in files], "mode": mode,
                "hint": f"確認照片屬於同一場景且彼此有重疊；也可以嘗試 mode='{other}'。"}

    out = resolve(output_path) if output_path else _auto_output(
        f"stitch_{mode}", [Path(f).name for f in files], mode, max_side)
    # 全景圖四周常有黑色無效區，提醒 LLM 可以裁掉
    black_ratio = float((cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY) < 3).mean())
    return {"output_path": _write(pano, out), "mode": mode, "num_inputs": len(files),
            "inputs": [rel(f) for f in files], "input_size_each": _size(imgs[0]),
            "output_size": _size(pano), "black_border_ratio": round(black_ratio, 3),
            "stitch_seconds": round(secs, 2),
            "note": "四周有黑邊，可用 edit_image 的 crop_black_borders 裁掉" if black_ratio > 0.01 else ""}


# ---------------------------------------------------------------------------
# 7. edit_image
# ---------------------------------------------------------------------------
def _crop_black_borders(img: np.ndarray, tol: float = 0.002) -> np.ndarray:
    """找出「完全沒有黑邊」的最大內部矩形：從外框開始，每次把黑點最多的一邊往內收。"""
    mask = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 3).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return img
    top, bottom, left, right = ys.min(), ys.max(), xs.min(), xs.max()
    step_y, step_x = max(1, img.shape[0] // 400), max(1, img.shape[1] // 400)
    for _ in range(4000):
        sub = mask[top:bottom + 1, left:right + 1]
        edges = {"top": 1 - sub[0].mean(), "bottom": 1 - sub[-1].mean(),
                 "left": 1 - sub[:, 0].mean(), "right": 1 - sub[:, -1].mean()}
        side, worst = max(edges.items(), key=lambda kv: kv[1])
        if worst <= tol or bottom - top < 10 or right - left < 10:
            break
        if side == "top":
            top += step_y
        elif side == "bottom":
            bottom -= step_y
        elif side == "left":
            left += step_x
        else:
            right -= step_x
    return img[top:bottom + 1, left:right + 1]


def _enhance(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """自動增強：CLAHE 提升局部對比 + 提高飽和度 + 輕微銳化。"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.5 + strength, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1 + 0.15 * strength), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 2)
    return cv2.addWeighted(out, 1 + 0.4 * strength, blur, -0.4 * strength, 0)


def _bands_file(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".bands.json")


def _add_text(img: np.ndarray, text: str, position: str = "bottom", font_size: int | None = None,
              used: int = 0) -> tuple[np.ndarray, int]:
    """在圖片上方或下方加一條半透明底的文字帶（支援中文、多行，\\n 換行）。

    used：該側已被先前文字帶佔用的高度；新的文字帶會疊在它們旁邊，不會蓋掉。回傳 (新圖, 新的佔用高度)。
    """
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    W, H = pil.size
    fs = int(font_size or max(18, min(W, H) // 18))     # 依短邊決定字級，直式照片的字才不會太小
    font = ImageFont.truetype(str(FONT_PATH), fs)
    lines = str(text).replace("\\n", "\n").split("\n")
    line_h = int(fs * 1.35)
    pad = fs // 2
    band_h = line_h * len(lines) + pad * 2
    y0 = H - used - band_h if position == "bottom" else used
    overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([0, y0, W, y0 + band_h], fill=(0, 0, 0, 140))
    for i, line in enumerate(lines):
        draw.text((pad * 2, y0 + pad + i * line_h), line, font=font, fill=(255, 255, 255, 255))
    out = Image.alpha_composite(pil, overlay).convert("RGB")
    return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR), used + band_h


EDIT_OPERATIONS = {
    "crop_black_borders": "裁掉拼接後四周的黑色無效區域（不需參數）",
    "crop": "裁切，params: x, y, w, h（像素；或 0~1 的比例）",
    "resize": "縮放，params: width 或 height（像素，另一邊等比例），或 scale（倍率）",
    "rotate": "旋轉，params: angle（逆時針角度，90 / 180 / 270 或任意角度）",
    "enhance": "自動增強對比、色彩與銳利度，params: strength（0.5~2，預設 1）",
    "grayscale": "轉成灰階（不需參數）",
    "add_text": "加上文字帶，params: text（可用 \\n 換行）, position（bottom/top）, font_size（選填）",
}


def edit_image(image_path: str, operation: str, params: dict | None = None,
               output_path: str | None = None, **kwargs) -> dict:
    """對一張圖片做一種編修操作，結果存成新檔案（不覆蓋原圖）。"""
    params = {**(params or {}), **kwargs}       # 容忍 LLM 把參數攤平放在最外層
    op = operation.lower().strip()
    if op not in EDIT_OPERATIONS:
        return {"error": f"不支援的 operation：{operation!r}", "supported": EDIT_OPERATIONS}
    if output_path and Path(output_path).suffix.lower() not in (".jpg", ".jpeg", ".png"):
        return {"error": f"output_path 只能是 .jpg 或 .png，收到 {output_path!r}",
                "hint": "edit_image 一次只處理一張靜態圖，不能做 GIF 動畫或影片。"}
    img = _read(image_path)
    H, W = img.shape[:2]

    if op == "crop_black_borders":
        out = _crop_black_borders(img)
    elif op == "crop":
        x, y, w, h = (float(params.get(k, d)) for k, d in (("x", 0), ("y", 0), ("w", W), ("h", H)))
        if max(x, y, w, h) <= 1:                       # 比例
            x, y, w, h = x * W, y * H, w * W, h * H
        x, y = int(max(0, x)), int(max(0, y))
        out = img[y:min(H, y + int(h)), x:min(W, x + int(w))]
        if out.size == 0:
            return {"error": f"裁切範圍超出圖片（圖片大小 {W}x{H}）"}
    elif op == "resize":
        if "scale" in params:
            s = float(params["scale"])
            size = (max(1, int(W * s)), max(1, int(H * s)))
        elif "width" in params:
            w = int(params["width"]); size = (w, max(1, int(H * w / W)))
        elif "height" in params:
            h = int(params["height"]); size = (max(1, int(W * h / H)), h)
        else:
            return {"error": "resize 需要 width、height 或 scale 其中一個參數"}
        out = cv2.resize(img, size, interpolation=cv2.INTER_AREA if size[0] < W else cv2.INTER_CUBIC)
    elif op == "rotate":
        angle = float(params.get("angle", 90)) % 360
        fixed = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
        if angle in fixed:
            out = cv2.rotate(img, fixed[angle])
        else:
            M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
            cos, sin = abs(M[0, 0]), abs(M[0, 1])
            nW, nH = int(H * sin + W * cos), int(H * cos + W * sin)
            M[0, 2] += nW / 2 - W / 2; M[1, 2] += nH / 2 - H / 2
            out = cv2.warpAffine(img, M, (nW, nH))
    elif op == "enhance":
        out = _enhance(img, float(params.get("strength", 1.0)))
    elif op == "grayscale":
        out = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    else:  # add_text
        if not params.get("text"):
            return {"error": "add_text 需要 text 參數"}
        pos = params.get("position", "bottom")
        # 作業二第一次完整執行時發現：Agent 先加標題、查完天氣再加一條，第二條把標題蓋掉了。
        # 因此記錄每張圖已有的文字帶高度（.bands.json），再次加文字時往上（或往下）疊。
        bands_in = _bands_file(resolve(image_path))
        bands = json.loads(bands_in.read_text()) if bands_in.exists() else {}
        out, used = _add_text(img, params["text"], pos, params.get("font_size"), bands.get(pos, 0))
        bands[pos] = used

    dest = resolve(output_path) if output_path else _auto_output(
        f"{op}", rel(resolve(image_path)), _size(img), params)
    written = _write(out, dest)
    result = {"output_path": written, "operation": op, "params": params,
              "input_path": rel(resolve(image_path)), "input_size": f"{W}x{H}", "output_size": _size(out)}
    if op == "add_text":
        _bands_file(dest).write_text(json.dumps(bands))
        if len(bands) and bands_in.exists():
            result["note"] = "圖上原本已有文字帶，新的文字帶已疊在旁邊，不會蓋住原本的文字"
    elif _bands_file(dest).exists():
        _bands_file(dest).unlink()           # 其他操作會改變版面，舊的文字帶紀錄不再適用
    return result


# ---------------------------------------------------------------------------
# 8. describe_image（視覺模型）
# ---------------------------------------------------------------------------
_vlm: OllamaLLM | None = None


def _vision_llm() -> OllamaLLM:
    global _vlm
    if _vlm is None:
        _vlm = OllamaLLM(VISION_MODEL, temperature=0.0, num_ctx=4096, num_predict=600, keep_alive="30m")
    return _vlm


def _encode_for_vlm(path: str) -> tuple[str, np.ndarray]:
    img = _read(path)
    s = min(1.0, 1280 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    return base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode(), img


def describe_image(image_path, question: str = "請詳細描述這張圖片的內容。") -> dict:
    """把圖片交給本地視覺語言模型（VLM）回答問題，讓文字 LLM 能「看見」圖片。

    image_path 可以是一張圖片，或最多 4 張圖片的列表（用來比較、挑選）。
    """
    paths = [image_path] if isinstance(image_path, str) else list(image_path)
    if not 1 <= len(paths) <= 4:
        return {"error": "image_path 必須是一張圖片路徑，或 1~4 張圖片路徑的列表"}
    encoded = [_encode_for_vlm(p) for p in paths]
    if len(paths) == 1:
        prompt = question
    else:
        names = "、".join(f"第 {i + 1} 張（{Path(p).name}）" for i, p in enumerate(paths))
        prompt = f"以下依序提供 {len(paths)} 張圖片：{names}。\n{question}\n請用「第 N 張」指稱圖片。"
    prompt += "\n\n請用繁體中文回答，內容具體、條理清楚，不要超過 250 字。"
    resp = _vision_llm().chat([{"role": "user", "content": prompt, "images": [b for b, _ in encoded]}])
    out = {"image_path": rel(resolve(paths[0])) if len(paths) == 1 else [rel(resolve(p)) for p in paths],
           "image_size": _size(encoded[0][1]) if len(paths) == 1 else [_size(im) for _, im in encoded],
           "question": question, "answer": resp.text.strip(), "vision_model": VISION_MODEL}
    return out


# ---------------------------------------------------------------------------
# 9. fetch_images（上網取得照片）
# ---------------------------------------------------------------------------
def _strip_html(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def _slug(s: str) -> str:
    return re.sub(r"[^\w]+", "_", s.lower()).strip("_")[:40] or "query"


def fetch_images(query: str, n: int = 3, orientation: str = "any", min_width: int = 800) -> dict:
    """從 Wikimedia Commons 搜尋並下載照片（皆為自由授權，會一併回傳作者與授權）。"""
    n = max(1, min(int(n), 6))
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap", "gsrnamespace": 6, "gsrlimit": 20,
        "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1280,
    }
    data, retries = {}, 0
    for attempt in range(4):                     # Wikimedia 搜尋偶爾回「too busy」，指數退避重試
        r = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers=HEADERS, timeout=20)
        r.raise_for_status()
        data = r.json()
        if "error" not in data:
            break
        retries += 1
        time.sleep(2 ** attempt)
    if "error" in data:
        return {"error": f"Wikimedia API 錯誤（已重試 {retries} 次）：{data['error'].get('info', data['error'])}"}
    pages = sorted(r.json().get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    if not pages:
        hint = "Wikimedia Commons 以英文標註為主，請改用英文關鍵字（例如 Taipei 101）。" \
            if re.search(r"[\u4e00-\u9fff]", query) else "請換個關鍵字再試一次。"
        return {"error": f"找不到與「{query}」相關的照片。{hint}"}

    folder = DATA_DIR / "downloads" / _slug(query)
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for p in pages:
        info = (p.get("imageinfo") or [{}])[0]
        w, h = info.get("width", 0), info.get("height", 0)
        if info.get("mime") not in ("image/jpeg", "image/png") or w < min_width:
            continue
        if orientation == "landscape" and w < h or orientation == "portrait" and h < w:
            continue
        url = info.get("thumburl") or info.get("url")
        resp = requests.get(url, headers=HEADERS, timeout=30)
        if resp.status_code != 200:
            continue
        name = f"{folder.name}_{len(images) + 1}.jpg"      # 簡短、規律的檔名，降低 LLM 抄錯路徑的機率
        path = folder / name
        path.write_bytes(resp.content)
        meta = info.get("extmetadata", {})
        img = _read(str(path))
        images.append({
            "path": rel(path), "title": p["title"], "size": _size(img),
            "author": _strip_html(meta.get("Artist", {}).get("value", ""))[:80],
            "license": meta.get("LicenseShortName", {}).get("value", ""),
            "source": info.get("descriptionurl", ""),
        })
        if len(images) >= n:
            break
    if not images:
        return {"error": f"有搜尋結果，但沒有符合條件（寬度 ≥ {min_width}、方向 {orientation}）的照片"}
    (folder / "attribution.json").write_text(json.dumps(images, ensure_ascii=False, indent=2))
    # 給 LLM 的 Observation 只留必要欄位（完整出處另存 attribution.json），避免太長的 Observation 干擾模型
    brief = [{"path": im["path"], "size": im["size"], "title": im["title"].removeprefix("File:"),
              "license": im["license"]} for im in images]
    return {"query": query, "count": len(images), "images": brief, "api_retries": retries,
            "attribution_file": rel(folder / "attribution.json"),
            "note": "照片內容未經確認；需要挑選時，可把多張路徑以列表一次交給 describe_image 比較。"}


# ---------------------------------------------------------------------------
# 註冊
# ---------------------------------------------------------------------------
IMAGE_TOOLS = [
    Tool("stitch_images",
         "把多張「彼此有重疊」的照片拼接成一張全景圖或完整掃描頁，結果存成新檔案並回傳 output_path",
         {"image_paths": "字串或字串列表，必填，照片所在資料夾路徑，或照片路徑列表",
          "mode": "字串，選填，'panorama'（風景全景，預設）或 'scans'（平面物體如報紙、地圖分段拍攝）",
          "output_path": "字串，選填，輸出檔路徑；省略則自動命名"},
         stitch_images, [{"image_paths": "data/hw2/stitch/example", "mode": "panorama"}],
         cache_ttl=FOREVER, file_args=("image_paths",)),
    Tool("edit_image",
         "對一張圖片做一種編修並存成新檔案。可用 operation：" +
         "；".join(f"{k}（{v}）" for k, v in EDIT_OPERATIONS.items()),
         {"image_path": "字串，必填，要處理的圖片路徑",
          "operation": f"字串，必填，{' / '.join(EDIT_OPERATIONS)} 其中之一",
          "params": "物件，選填，該操作的參數，例如 {\"width\": 1280}",
          "output_path": "字串，選填，輸出檔路徑；省略則自動命名"},
         edit_image, [{"image_path": "outputs/hw2/images/a.jpg", "operation": "resize", "params": {"width": 1280}}],
         cache_ttl=FOREVER, file_args=("image_path",)),
    Tool("describe_image",
         "用視覺模型「看」一張圖片並回答問題（描述內容、辨識地點或物體、讀出文字、評估畫質）。"
         "你本身看不到圖片，需要知道圖片內容時必須使用這個工具",
         {"image_path": "字串或字串列表，必填，一張圖片路徑；或 2~4 張圖片路徑的列表（一次比較、挑選多張）",
          "question": "字串，選填，想問的問題，預設為詳細描述內容"},
         describe_image, [{"image_path": "outputs/hw2/images/a.jpg", "question": "這張照片在哪裡拍的？"}],
         cache_ttl=FOREVER, file_args=("image_path",)),
]

FETCH_TOOL = Tool(
    "fetch_images",
    "上網（Wikimedia Commons）搜尋並下載自由授權的照片，回傳每張照片的本地路徑、尺寸、作者與授權",
    {"query": "字串，必填，搜尋關鍵字，請使用英文（例如 \"Taipei 101\"）",
     "n": "整數，選填，下載張數 1~6，預設 3",
     "orientation": "字串，選填，'landscape'（橫式）、'portrait'（直式）或 'any'（預設）"},
    fetch_images, [{"query": "Taipei 101", "n": 3}],
    cache_ttl=24 * 60 * 60)
