"""作業三：自行撰寫程式碼（Dynamic Code Generation，投影片 p.44–51 的 CodeAct 概念）。

Agent 在 Function 與 Skill 都沒有合適的功能時，可以自己寫 Python 程式碼並執行：
- 程式碼存成檔案（outputs/hw3/code/），方便事後檢查。
- 在獨立的子行程中執行：限時 120 秒、限制執行緒數，工作目錄為專案根目錄。
- 執行前做靜態檢查，擋下明顯危險的操作（刪檔、開子行程、連網）。這不是完整的沙箱，只能防止意外，不能防止惡意。
- 回傳 stdout、錯誤訊息（traceback）與新產生的檔案。執行失敗時，Agent 可以讀錯誤訊息後修正再試（CodeAct 的自我除錯）。
"""
from __future__ import annotations

import ast
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

from .paths import PROJECT_ROOT, rel
from .registry import Tool

CODE_DIR = PROJECT_ROOT / "outputs" / "hw3" / "code"
WATCH_DIR = PROJECT_ROOT / "outputs"
BLOCKED_MODULES = {"subprocess", "socket", "requests", "urllib", "http", "ftplib", "smtplib", "ctypes", "multiprocessing"}
BLOCKED_CALLS = {"remove", "unlink", "rmdir", "removedirs", "rmtree", "system", "popen", "execv", "execve",
                 "spawnv", "kill", "eval", "exec", "__import__"}


def check_code(code: str) -> str | None:
    """回傳 None 代表通過；否則回傳不通過的原因。"""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"語法錯誤（第 {e.lineno} 行）：{e.msg}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m.split(".")[0] in BLOCKED_MODULES:
                    return f"不允許匯入 {m}（禁止開子行程與連網）"
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name in BLOCKED_CALLS:
                return f"不允許呼叫 {name}()（禁止刪除檔案、執行外部指令與動態執行程式碼）"
    return None


# 限制執行緒數：本機有 72 核心，OpenCV/OpenBLAS 預設會開大量執行緒、預留大量虛擬記憶體
_ENV = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
        "PYTHON_COLORS": "0", "NO_COLOR": "1"}


def _snapshot() -> dict[str, float]:
    return {str(p): p.stat().st_mtime for p in WATCH_DIR.rglob("*") if p.is_file() and CODE_DIR not in p.parents}


_counter = 0
_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"}


def file_info(path: str) -> dict:
    """新產生檔案的基本規格，讓 Agent 能對照使用者的要求自我檢查（尺寸、張數、每張時間…）。"""
    p = PROJECT_ROOT / path
    info = {"bytes": p.stat().st_size}
    if p.suffix.lower() in _IMAGE_EXT:
        try:
            from PIL import Image
            with Image.open(p) as im:
                info["size"] = f"{im.width}x{im.height}"
                info["mode"] = im.mode
                n = getattr(im, "n_frames", 1)
                if n > 1:
                    durs = []
                    for i in range(n):
                        im.seek(i)
                        durs.append(im.info.get("duration"))
                    loop = im.info.get("loop")
                    loop_text = ("無限循環（loop=0）" if loop == 0 else "只播放一次（沒有 loop 設定）" if loop is None
                                 else f"重複 {loop} 次（loop={loop}）")
                    info.update({"frames": n, "duration_ms_each": sorted({d if d is not None else 0 for d in durs}),
                                 "loop": loop_text})
        except Exception as e:  # noqa: BLE001
            info["error"] = f"無法以圖片開啟：{e}"
    return info


def write_code(code: str, purpose: str = "") -> dict:
    """撰寫並執行一段 Python 程式碼，回傳輸出、錯誤與新產生的檔案。"""
    global _counter
    code = code.strip().removeprefix("```python").removeprefix("```").removesuffix("```").strip()
    problem = check_code(code)
    if problem:
        return {"error": f"程式碼未執行：{problem}", "hint": "請修改程式碼後再試。"}
    _counter += 1
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    path = CODE_DIR / f"code_{_counter:02d}_{hashlib.sha1(code.encode()).hexdigest()[:6]}.py"
    path.write_text(f"# 用途：{purpose}\n{code}\n", encoding="utf-8")
    before = _snapshot()
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, str(path)], cwd=PROJECT_ROOT, capture_output=True, text=True,
                           timeout=120, env=_ENV)
        exit_code, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        exit_code, out, err = -1, (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), "執行超過 120 秒，已中止"
    after = _snapshot()
    new_files = sorted(rel(f) for f, m in after.items() if before.get(f) != m)
    result = {"code_path": rel(path), "exit_code": exit_code, "seconds": round(time.perf_counter() - t0, 2),
              "stdout": out.strip()[-1500:], "new_or_modified_files": new_files,
              "file_info": {f: file_info(f) for f in new_files[:10]}}
    if exit_code != 0:
        result["error"] = "程式執行失敗，請閱讀 stderr 修正程式碼後再試"
        result["stderr"] = err.strip()[-1500:]
    elif not out.strip():
        # 作業三測試時發現：Agent 以為最後一行的運算式會像 Jupyter 一樣自動顯示，stdout 是空的，卻在回答中編造數值
        last = ast.parse(code).body[-1] if code.strip() else None
        tip = ""
        if isinstance(last, ast.Expr) and not isinstance(last.value, ast.Call):
            tip = f"最後一行 `{ast.unparse(last)[:60]}` 是運算式，以腳本執行時不會顯示任何東西；"
        result["warning"] = (tip + "這次執行沒有任何 stdout 輸出。需要的數值請用 print() 印出後再回答，"
                             "不要自己推測或編造結果。")
    return result


CODE_TOOL = Tool(
    "write_code",
    "【自行撰寫程式碼】自己撰寫 Python 程式碼並執行。這是最後手段：只有在 Function 與 Skill 都沒有合適的功能時才使用。"
    "可用套件：cv2、numpy、PIL（Pillow）、scipy、sklearn、matplotlib 與 Python 標準函式庫；沒有安裝 imageio、moviepy、skimage，也不能安裝新套件。"
    "不能連網、不能刪檔、不能開子行程。工作目錄為專案根目錄；"
    "輸出檔請存到 outputs/hw3/ 底下，並用 print 印出結果（例如輸出路徑、計算數值）。"
    "回傳的 file_info 會列出新檔案的尺寸、張數、每張時間，請對照使用者的要求檢查，不符合就修正程式碼再執行",
    {"code": "字串，必填，完整可執行的 Python 程式碼",
     "purpose": "字串，選填，這段程式碼的用途（一句話）"},
    write_code, [{"code": "import cv2\nimg = cv2.imread('a.jpg')\nprint(img.shape)", "purpose": "讀取圖片尺寸"}])
