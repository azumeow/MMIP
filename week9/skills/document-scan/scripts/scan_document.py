#!/usr/bin/env python3
"""把手機翻拍的文件照片整理成「掃描檔」。

步驟：偵測紙張四角 → 透視校正（拉正）→ 自動轉正（0/90/180/270 度）→ 去除陰影與光線不均 → 輸出。
結果以 JSON 印在 stdout，方便 Agent 讀取。

用法：
  python scan_document.py INPUT --out OUTPUT [--mode color|gray|bw] [--rotate auto|0|90|180|270]
                          [--no-warp] [--pdf OUTPUT.pdf] [--debug DEBUG.jpg]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. 偵測紙張四角
# ---------------------------------------------------------------------------
def _order(pts: np.ndarray) -> np.ndarray:
    """排成 左上、右上、右下、左下。"""
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def find_page(img: np.ndarray) -> tuple[np.ndarray | None, str]:
    """回傳 (四角座標, 使用的方法)。找不到時回傳 (None, 原因)。"""
    H, W = img.shape[:2]
    scale = 1000 / max(H, W)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    area_min = 0.15 * small.shape[0] * small.shape[1]

    candidates = []
    # 方法 A：紙張通常「亮且不飽和」
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    paper = ((hsv[..., 1] < 70) & (hsv[..., 2] > 110)).astype(np.uint8) * 255
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    candidates.append(("brightness", paper))
    # 方法 B：邊緣
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 150)
    candidates.append(("edges", cv2.dilate(edges, np.ones((5, 5), np.uint8))))

    for method, mask in candidates:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
            if cv2.contourArea(c) < area_min:
                break
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            for eps in (0.01, 0.02, 0.03, 0.05):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4:
                    return _order(approx) / scale, method
    return None, "找不到四邊形的紙張輪廓（可能已經是正面掃描，或背景與紙張顏色太接近）"


def warp(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    M = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_CUBIC)


# ---------------------------------------------------------------------------
# 2. 自動轉正（不需要 OCR）
# ---------------------------------------------------------------------------
def _binarize(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = 1000 / max(g.shape)
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)


def _line_score(b: np.ndarray) -> float:
    """文字行是水平的時候，逐列（row）投影會在「行」與「行距」之間劇烈變化。"""
    return float(np.var(np.diff(b.mean(1))))


def _updown_score(b: np.ndarray) -> tuple[float, int]:
    """拉丁文字的上伸部（b d f h k l t 與大寫）比下伸部（g j p q y）多。
    對每一行文字找出 x-height 核心區，比較「核心以上」與「核心以下」的墨跡量。
    回傳 (分數, 使用的文字行數)。分數 > 0 傾向正立，< 0 傾向倒立。"""
    p = b.mean(1)
    rows = p > p.mean() * 0.5
    votes, i, n = [], 0, len(p)
    while i < n:
        if rows[i]:
            j = i
            while j < n and rows[j]:
                j += 1
            if 5 <= j - i <= 50:
                lo, hi = max(0, i - 8), min(n, j + 8)          # 往外擴張以涵蓋上伸部與下伸部
                prof = b[lo:hi].astype(np.float32).mean(1)
                core = np.nonzero(prof >= prof.max() * 0.5)[0]
                asc, desc = prof[:core.min()].sum(), prof[core.max() + 1:].sum()
                if asc + desc > 0:
                    votes.append((asc - desc) / (asc + desc))
            i = j
        else:
            i += 1
    return (float(np.median(votes)) if votes else 0.0), len(votes)


def detect_rotation(img: np.ndarray) -> tuple[int, dict]:
    """回傳需要「逆時針」旋轉的角度（0/90/180/270）與判斷依據。"""
    b = _binarize(img)
    h, v = _line_score(b), _line_score(b.T)
    base = 0 if h >= v else 90          # 文字行是直的 → 先轉 90 度
    rotated = b if base == 0 else np.ascontiguousarray(np.rot90(b))   # np.rot90 = 逆時針
    ud, n_lines = _updown_score(rotated)
    angle = base if ud >= 0 else (base + 180) % 360
    confidence = "high" if abs(h - v) / max(h, v) > 0.25 else "low"
    return angle, {"horizontal_line_score": round(h, 1), "vertical_line_score": round(v, 1),
                   "updown_score": round(ud, 4), "text_lines_used": n_lines,
                   "orientation_90_confidence": confidence,
                   "updown_note": "0° 與 180° 的分辨是啟發式（適用拉丁文字），有視覺能力時請再確認"}


def rotate_ccw(img: np.ndarray, angle: int) -> np.ndarray:
    return {0: img, 90: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
            180: cv2.rotate(img, cv2.ROTATE_180), 270: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)}[angle]


# ---------------------------------------------------------------------------
# 3. 去陰影、增強
# ---------------------------------------------------------------------------
def clean(img: np.ndarray, mode: str) -> np.ndarray:
    """以大範圍模糊估計「紙張背景」，再除掉它 → 陰影與光線不均消失，紙張變白。"""
    k = max(31, (min(img.shape[:2]) // 12) | 1)
    bg = cv2.medianBlur(cv2.dilate(img, np.ones((7, 7), np.uint8)), k)
    norm = cv2.divide(img, bg, scale=255)
    if mode == "color":
        lab = cv2.cvtColor(norm, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    if mode == "gray":
        return cv2.cvtColor(cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12)
    return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="color", choices=["color", "gray", "bw"])
    ap.add_argument("--rotate", default="auto", choices=["auto", "0", "90", "180", "270"],
                    help="逆時針旋轉角度；auto = 自動判斷")
    ap.add_argument("--no-warp", action="store_true", help="不做透視校正（已經是正面掃描時）")
    ap.add_argument("--pdf", help="另外輸出成 PDF")
    ap.add_argument("--debug", help="輸出標出偵測到的紙張四角的除錯圖")
    a = ap.parse_args()

    img = cv2.imread(a.input)
    if img is None:
        p = Path(a.input)
        why = "這是資料夾；本腳本一次處理一張圖片（多張分段照片請先拼接成一張）" if p.is_dir() else "檔案不存在或不是圖片"
        if not p.exists() and p.parent.is_dir():
            why += f"（{p.parent} 裡的檔案：{sorted(f.name for f in p.parent.iterdir())[:12]}）"
        print(json.dumps({"ok": False, "error": f"無法讀取圖片：{a.input}，{why}"}, ensure_ascii=False))
        return 1
    result = {"ok": True, "input": a.input, "input_size": f"{img.shape[1]}x{img.shape[0]}"}

    if a.no_warp:
        page, result["page_detection"] = img, "skipped (--no-warp)"
    else:
        quad, method = find_page(img)
        if quad is None:
            page, result["page_detection"] = img, f"failed: {method}；已改用整張圖片"
        else:
            page = warp(img, quad)
            result["page_detection"] = method
            result["page_corners_tl_tr_br_bl"] = [[round(float(x), 1), round(float(y), 1)] for x, y in quad]
            if a.debug:
                dbg = img.copy()
                cv2.polylines(dbg, [quad.astype(np.int32)], True, (0, 0, 255), max(3, img.shape[1] // 300))
                Path(a.debug).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(a.debug, dbg)
                result["debug_image"] = a.debug

    if a.rotate == "auto":
        angle, info = detect_rotation(page)
        result["orientation"] = info
    else:
        angle = int(a.rotate)
    page = rotate_ccw(page, angle)
    result["rotated_ccw_degrees"] = angle

    out = clean(page, a.mode)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, out)
    result.update({"output": a.out, "output_size": f"{out.shape[1]}x{out.shape[0]}", "mode": a.mode})
    if a.pdf:
        from PIL import Image
        Path(a.pdf).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).save(a.pdf, "PDF", resolution=150)
        result["pdf"] = a.pdf
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
