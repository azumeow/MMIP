"""產生 hw3_skills_codegen.ipynb（之後再用 nbconvert 執行）。"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "mmip", "display_name": "Python (mmip)", "language": "python"}
cells = []
md = lambda s, **meta: cells.append(nbf.v4.new_markdown_cell(s.strip(), metadata=meta))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# ===========================================================================
md(r"""
# 作業三：Agent Skills 與自行撰寫程式碼

多模態影像資料處理 Week 12｜Function Calling、Agent Skills、Dynamic Code Generation

| 項目 | 內容 | 對應章節 |
|---|---|---|
| 基礎（6） | 設計 2 個 Agent Skills，用商用 AI Agent（**Claude Code**）測試，並說明用途 | §1 |
| 基礎（4） | 設計一個影像處理任務，至少用到 1 個 Skill | §2 |
| 基礎（10） | 加入「自行撰寫程式碼」機制：Agent 讀完 Skill 後發現沒有合適的程式碼，自己寫程式完成任務 | §3 |
| 進階（5） | 展開 ReAct，證明 Agent 每一步都在「2 個 Skill、11 個 Function、自行撰寫程式碼」之中做選擇 | §4 |

## 系統設計：三層決策空間

作業二的 Agent 只有 11 個 Function。作業三加入另外兩種能力，Agent 每一步都要從三類方式中選一個：

| 類別 | 內容 | Agent 如何使用 | 投影片 |
|---|---|---|---|
| **A. Function**（11 個） | 作業一的 5 個（天氣、匯率、計算機、維基百科、時間）＋作業二的 6 個（拼接、編修、看圖、上網找圖、TTS、STT） | 直接呼叫 | p.10–20 |
| **B. Agent Skill**（2 個） | `document-scan`（文件翻拍 → 掃描檔）、`photo-collage`（多張照片排版） | 漸進式揭露：Level 1 描述一直在 prompt 中；需要時 `load_skill` 讀 Level 2 說明；再用 `run_skill_script` 執行 Level 3 腳本 | p.22–41 |
| **C. 自行撰寫程式碼** | `write_code`：自己寫 Python 並在子行程中執行 | Function 與 Skill 都做不到時才使用；失敗時讀錯誤訊息自行修正 | p.44–51 |

**Skill 與 Function 的差別**（投影片 p.24–30）：Function 是一個固定介面的動作；Skill 是一包「說明＋腳本＋參考資料」，平常只佔幾十個 token 的描述，用到時才把說明讀進 context，腳本本身的原始碼**永遠不進 context**，只有執行結果會進來。

**三個讓決策「可被驗證」的機制**（§3、§4 會實際展示它們的效果）
1. **決策宣告**：每一步的 Thought 開頭必須寫「決策：Function／Skill／自行撰寫」，宣告和實際動作不一致時，動作會被退回。
2. **先查 Skill 再寫程式**：呼叫 `write_code` 前，必須讀過 Skill 的完整說明，或在 Thought 中逐一點名每個 Skill、說明為什麼不適用。
3. **驗收員**：Agent 想結束時，由 LLM 把使用者的要求抽成規格（寬度、張數、每張時間…），再由**程式**量測輸出檔並比對，不符合就退回。

**程式結構**（延續作業一、二的 `agent/` 套件）
```
skills/
├── document-scan/                 # Skill 1
│   ├── SKILL.md                   #   Level 1（frontmatter）＋ Level 2（說明）
│   ├── scripts/scan_document.py   #   Level 3：透視校正、自動轉正、去陰影、輸出 PDF
│   ├── scripts/images_to_pdf.py
│   └── references/modes.md        #   Level 3：輸出模式的選擇
└── photo-collage/                 # Skill 2
    ├── SKILL.md
    ├── scripts/make_collage.py    #   Level 3：grid / mosaic / strip 三種版型
    ├── references/presets.md      #   Level 3：社群平台常用尺寸
    └── assets/NotoSansCJKtc-Regular.otf
agent/
├── skills.py      # 作業三：SkillLibrary（Level 1/2/3 漸進式揭露、存取紀錄）
├── codeexec.py    # 作業三：write_code（靜態檢查、子行程執行、量測輸出檔）
├── hw3.py         # 作業三：組裝 Agent、決策宣告檢查、驗收員、決策分類
├── prompts.py     # 新增 hw3() system prompt
├── react.py       # 新增 action_check（執行前檢查）、重複輸出偵測
└── ...            # 作業一、二的 Function 與工具
```
Skill 的格式（`SKILL.md` 的 YAML frontmatter ＋ 說明 ＋ `scripts/`、`references/`、`assets/`）與 Claude Code 的 Agent Skills 相同，所以**同一份資料夾可以直接複製到 `.claude/skills/` 給 Claude Code 使用**（§1-4），也可以給本作業自己寫的 ReAct Agent 使用（§2–§4）。
""")

md("## 0. 環境設定")
code(r"""
import json, os, re, shutil, subprocess, sys, time, dataclasses
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import requests
from IPython.display import display, Markdown, HTML

from agent.hw3 import (build_agent, decision_space, classify, declared, step_table, summarize,
                       produced_files, compare_spec, ungrounded_values, FUNCTIONS, SKILL_TOOL_NAMES)
from agent.skills import SkillLibrary
from agent.codeexec import write_code, check_code, file_info, CODE_TOOL
from agent.registry import ToolRegistry
from agent.tools_image import describe_image, VISION_MODEL, _vision_llm
from agent.llm import OllamaLLM
from agent.react import print_trace
from agent.nbutils import show_image, contact_sheet, show_gif, pretty

pd.set_option("display.max_colwidth", 100)
BRAIN = "qwen2.5:14b"
RESULTS = Path("results/hw3"); RESULTS.mkdir(parents=True, exist_ok=True)
OUT = Path("outputs/hw3"); OUT.mkdir(parents=True, exist_ok=True)

# 清掉上次執行產生的檔案（保留 Claude Code 測試的工作區，它由 results/hw3/run_cc_tests.sh 產生）
for p in OUT.iterdir():
    if p.name != "claude_code":
        shutil.rmtree(p) if p.is_dir() else p.unlink()

print("Ollama 版本：", requests.get("http://127.0.0.1:11434/api/version").json()["version"])
print(f"主控 LLM：{BRAIN}　熱機 {OllamaLLM(BRAIN, num_ctx=24576, keep_alive='30m').warmup():.1f}s")
print(f"視覺模型：{VISION_MODEL}　熱機 {_vision_llm().warmup():.1f}s")
print("今天：", time.strftime("%Y-%m-%d %H:%M"))

ALL_RUNS = {}   # 所有 Agent 執行紀錄，最後存成 results/hw3/all_runs.json

def verify_gif(path, width, frames, ms):
    # 獨立驗證 GIF（不依賴 Agent 的說法）
    from PIL import Image
    if not Path(path).exists():
        return {"存在": False}
    im = Image.open(path)
    durs = []
    for i in range(getattr(im, "n_frames", 1)):
        im.seek(i); durs.append(im.info.get("duration"))
    return {"存在": True, "尺寸": f"{im.width}x{im.height}", "寬度正確": im.width == width,
            "張數": getattr(im, "n_frames", 1), "張數正確": getattr(im, "n_frames", 1) == frames,
            "每張(ms)": sorted(set(durs), key=str), "時間正確": all(d == ms for d in durs), "無限循環": im.info.get("loop") == 0}

def gif_ok(v):
    return all(v.get(k) for k in ("存在", "寬度正確", "張數正確", "時間正確", "無限循環"))

def evaluate(tag, r):
    # 每次執行結束後「立刻」檢查輸出檔（之後的執行會覆蓋同名檔案）。回傳 (是否達成, 說明)
    base = tag.split("_")[0]
    files = produced_files(r.steps)
    if base == "K1":
        imgs = [p for p in files if p.lower().endswith((".jpg", ".jpeg", ".png"))]
        pdfs = [p for p in files if p.lower().endswith(".pdf")]
        sim = page_ssim(imgs[-1]) if imgs else 0.0
        # 門檻 0.4：原始照片 0.19、只缺透視校正或只缺旋轉都 < 0.17；三種輸出模式中 bw 最低（約 0.48，見 §1-3）
        return (bool(r.finished and imgs and pdfs and sim > 0.4 and "捷克" in (r.final_answer or "")),
                f"SSIM={sim:.3f}, PDF={'有' if pdfs else '無'}")
    if base == "G1":
        v = verify_gif("outputs/hw3/boat.gif", 800, 6, 500)
        ratio = "比例正確" if v.get("尺寸") == "800x533" else "比例失真（原圖 3:2 應為 800x533）" if v.get("存在") else ""
        return bool(r.finished and gif_ok(v)), str({k: v.get(k) for k in ("尺寸", "張數", "每張(ms)", "無限循環")}) + " " + ratio
    if base == "G2":
        pairs = re.findall(r"#([0-9a-fA-F]{6})[^\d#]{0,40}?(\d+(?:\.\d+)?)\s*%", r.final_answer or "")
        total = sum(float(p) for _, p in pairs)
        bad = ungrounded_values(r.steps, r.final_answer or "", r.question)
        ok = (r.finished and "outputs/hw3/palette.png" in files and len(pairs) >= 5 and 95 <= total <= 105 and not bad)
        note = f"回答中的「色碼＋比例」{len(pairs)} 組，比例加總 {total:.1f}%，" + ("數值都出現在程式輸出中" if not bad else "有數值不在程式輸出中（編造）")
        return bool(ok), note
    if base == "M1":
        v = verify_gif("outputs/hw3/boat_600.gif", 600, 6, 400)
        jpg = [p for p in files if p.lower().endswith(".jpg")]
        weather = any(s.kind == "action" and s.action == "get_weather" and s.tool_ok for s in r.steps)
        return (bool(r.finished and gif_ok(v) and jpg and weather),
                f"拼貼={'有' if jpg else '無'}, GIF={v.get('尺寸')}/{v.get('張數')}張/{v.get('每張(ms)')}, 天氣={'有' if weather else '無'}")
    return r.finished, ""

def run_task(tag, question, verbose=True, **kw):
    agent, lib, functions = build_agent(**kw)
    r = agent.run(question, verbose=verbose)
    r.skill_access = list(lib.access_log)
    r.verifier_log = list(getattr(agent.final_check, "log", []) or [])
    r.ok, r.ok_note = evaluate(tag, r)
    ALL_RUNS[tag] = r
    if verbose:
        print(f"【獨立檢查】{'達成' if r.ok else '未達成'}：{r.ok_note}")
    return r
""")

# ===========================================================================
md(r"""
## 1.（基礎 6 分）兩個 Agent Skills

| Skill | 用途 | 為什麼做成 Skill，而不是 Function |
|---|---|---|
| `document-scan` | 把手機**斜拍**的文件照片（報紙、講義、收據、合約）整理成像掃描器掃出來的檔案：偵測紙張四角做透視校正、自動判斷 0/90/180/270 度旋轉、去除陰影與光線不均，可輸出 PDF | 這是一套有判斷的流程：什麼時候用、什麼時候不要用（風景照、多張要先拼接）、三種輸出模式怎麼選、偵測失敗時怎麼辦。這些知識寫在 `SKILL.md` 與 `references/` 中，只在需要時才讀進 context |
| `photo-collage` | 把多張照片排成一張拼貼圖：格狀、一大多小（mosaic）、底片條（strip）三種版型，內建 Instagram、限時動態、明信片、A4 等尺寸，可加中文標題與說明 | 版型與尺寸的選擇屬於「領域知識」（`references/presets.md`），字型屬於「資源」（`assets/`），都不必每次都塞進 prompt |

兩個 Skill 都是作業二沒有的能力：作業二的 `stitch_images` 處理**有重疊**的照片，`edit_image` 處理單張；這裡處理的是「一張斜拍的紙」和「多張不重疊的照片」。

### 1-1. Skill 的檔案內容
""")
code(r"""
lib = SkillLibrary()
for s in lib.skills.values():
    files = sorted(str(p.relative_to(s.root)) for p in s.root.rglob("*") if p.is_file())
    print(f"skills/{s.name}/")
    for f in files:
        print(f"  ├── {f}  ({(s.root / f).stat().st_size:,} bytes)")
    print()
""")
code(r"""
for name in lib.names():
    display(Markdown(f"#### `skills/{name}/SKILL.md`\n```markdown\n{(lib.skills[name].root / 'SKILL.md').read_text()}\n```"))
""")

md(r"""
### 1-2. 漸進式揭露：每一層佔多少 context

投影片 p.26–30：Skill 的內容分三層，越深的內容越晚、越少被讀進 context。以下用 `qwen2.5:14b` 的 tokenizer 實際量測每一層的 token 數（把文字送進 Ollama，讀回 `prompt_eval_count`，扣掉空訊息的基準值）。
""")
code(r"""
_tok_llm = OllamaLLM(BRAIN, num_ctx=24576, num_predict=1, keep_alive="30m")
_base = _tok_llm.chat([{"role": "user", "content": ""}]).prompt_tokens
def count_tokens(text):
    return _tok_llm.chat([{"role": "user", "content": text}]).prompt_tokens - _base

rows = [{"層級": "Level 1：名稱＋描述（2 個 Skill 合計）", "何時進入 context": "一直在 system prompt 中",
         "tokens": count_tokens(lib.metadata_prompt())}]
for name, s in lib.skills.items():
    rows.append({"層級": f"Level 2：{name} 的 SKILL.md 說明", "何時進入 context": "load_skill 之後",
                 "tokens": count_tokens(s.body)})
    for f in sorted((s.root / "references").glob("*")):
        rows.append({"層級": f"Level 3：{name}/references/{f.name}", "何時進入 context": "read_skill_file 之後",
                     "tokens": count_tokens(f.read_text())})
    for f in sorted((s.root / "scripts").glob("*.py")):
        rows.append({"層級": f"Level 3：{name}/scripts/{f.name}（原始碼）", "何時進入 context": "永遠不進入（只有執行結果會進來）",
                     "tokens": count_tokens(f.read_text())})
tok_df = pd.DataFrame(rows)
display(tok_df)
lvl1 = tok_df.tokens[0]
never = tok_df[tok_df["何時進入 context"].str.startswith("永遠")].tokens.sum()
print(f"平常只佔 {lvl1} tokens；全部內容合計 {tok_df.tokens.sum()} tokens，其中 {never} tokens 的腳本原始碼永遠不會進入 context。")
tok_df.to_csv(RESULTS / "skill_tokens.csv", index=False)
""")

md(r"""
### 1-3. 直接執行 Skill 的腳本（不經過 Agent）

先確認兩個 Skill 的腳本本身是正確的。

**測試照片** `data/hw3/doc_photo.jpg`：把 OpenCV 測試資料集的報紙頁面（作業二 §1 拼接出來的那一頁）合成到木紋桌面上，加上透視變形、**橫躺 90 度**、陰影與不均勻光線，模擬手機斜拍。因為是合成的，所以有**標準答案**：紙張四角座標、正確方向、原始頁面（`doc_page_truth.png`），可以客觀評分。
""")
code(r"""
def run_script(skill, script, *args):
    p = subprocess.run([sys.executable, f"skills/{skill}/scripts/{script}", *map(str, args)],
                       capture_output=True, text=True, env={**os.environ, "PYTHON_COLORS": "0", "NO_COLOR": "1"})
    return json.loads(p.stdout) if p.stdout.strip().startswith("{") else {"exit": p.returncode, "stderr": p.stderr[-500:]}

truth = json.loads(Path("data/hw3/doc_photo_truth.json").read_text())
scan = run_script("document-scan", "scan_document.py", "data/hw3/doc_photo.jpg", "--out", OUT / "direct/scan.jpg",
                  "--mode", "gray", "--pdf", OUT / "direct/scan.pdf", "--debug", OUT / "direct/debug.jpg")
pretty(scan)
contact_sheet(["data/hw3/doc_photo.jpg", scan["debug_image"], scan["output"]], height=330)
print("左：輸入照片　中：偵測到的紙張四角（紅框）　右：輸出的掃描檔")
""")
code(r"""
# 客觀評分 1：四角座標誤差
est = np.array(scan["page_corners_tl_tr_br_bl"]); gt = np.array(truth["corners_tl_tr_br_bl"])
err = np.linalg.norm(est - gt, axis=1)
print("四角誤差（像素）：", dict(zip(["左上", "右上", "右下", "左下"], err.round(1))), f"　平均 {err.mean():.1f} px")
print("偵測到的旋轉：逆時針", scan["rotated_ccw_degrees"], "度　標準答案：", truth["rotation_needed"])

# 客觀評分 2：和原始頁面的結構相似度（SSIM）。原始頁面轉正後，與輸出縮到相同大小再比較
def ssim(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b); va, vb, cov = g(a * a) - ma ** 2, g(b * b) - mb ** 2, g(a * b) - ma * mb
    return float((((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))).mean())

TRUTH_PAGE = cv2.rotate(cv2.imread("data/hw3/doc_page_truth.png", 0), cv2.ROTATE_90_COUNTERCLOCKWISE)
def page_ssim(path):
    H, W = TRUTH_PAGE.shape; size = (W // 2, H // 2)
    t = cv2.resize(TRUTH_PAGE, size, interpolation=cv2.INTER_AREA)
    im = cv2.resize(cv2.imread(str(path), 0), size, interpolation=cv2.INTER_AREA)
    return ssim(t, im)

variants = {"原始照片（不處理）": "data/hw3/doc_photo.jpg"}
for label, extra in [("完整流程（gray）", []), ("完整流程（color）", ["--mode", "color"]), ("完整流程（bw）", ["--mode", "bw"]),
                     ("消融：不做透視校正", ["--no-warp"]), ("消融：不做旋轉", ["--rotate", "0"])]:
    out = OUT / f"direct/ablation_{len(variants)}.jpg"
    args = ["--mode", "gray"] + extra if "--mode" not in extra else extra
    run_script("document-scan", "scan_document.py", "data/hw3/doc_photo.jpg", "--out", out, *args)
    variants[label] = str(out)
abl = pd.DataFrame([{"處理方式": k, "SSIM（越高越像原始頁面）": round(page_ssim(v), 3)} for k, v in variants.items()])
display(abl)
abl.to_csv(RESULTS / "scan_ablation.csv", index=False)
contact_sheet(list(variants.values()), height=230)
""")
code(r"""
# 客觀評分 3：方向判斷。把原始頁面（與作業二拼接出的報紙）轉成 4 種方向，檢查腳本能否轉回來
rot_rows = []
# 作業二拼接出的報紙本身是橫躺的（寬 > 高，§2 的 K1 也會遇到），先轉正再當作 0 度
_stitched = sorted(Path("outputs").glob("hw2/images/stitch_scans_*.jpg"))
sources = {"原始頁面": TRUTH_PAGE,
           "作業二拼接的報紙（轉正後）": cv2.rotate(cv2.imread(str(_stitched[0]), 0), cv2.ROTATE_90_COUNTERCLOCKWISE) if _stitched else None}
for src_name, page in sources.items():
    if page is None:
        continue
    for a in (0, 90, 180, 270):
        test = {0: page, 90: cv2.rotate(page, cv2.ROTATE_90_COUNTERCLOCKWISE), 180: cv2.rotate(page, cv2.ROTATE_180),
                270: cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)}[a]
        path = OUT / f"direct/orient_{len(rot_rows)}.jpg"; cv2.imwrite(str(path), test)
        r = run_script("document-scan", "scan_document.py", path, "--out", OUT / f"direct/orient_out_{len(rot_rows)}.jpg", "--no-warp")
        want = (360 - a) % 360
        rot_rows.append({"頁面": src_name, "測試圖逆時針轉了": a, "腳本判斷要逆時針轉": r["rotated_ccw_degrees"],
                         "正確": "✓" if r["rotated_ccw_degrees"] == want else "✗",
                         "上下判斷分數": r["orientation"].get("updown_score")})
display(pd.DataFrame(rot_rows))
""")
code(r"""
# photo-collage：三種版型 × 不同尺寸
boat = sorted(str(p) for p in Path("data/hw2/stitch/boat").glob("*.jpg"))
t101 = sorted(str(p) for p in Path("data/hw2/downloads/taipei_101").glob("*.jpg"))
c1 = run_script("photo-collage", "make_collage.py", *boat, "--out", OUT / "direct/grid.jpg", "--preset", "instagram_portrait",
                "--title", "聖彼得堡．涅瓦河")
c2 = run_script("photo-collage", "make_collage.py", *t101, "--out", OUT / "direct/mosaic.jpg", "--layout", "mosaic",
                "--preset", "postcard", "--anchor", "top", "--captions", "主圖|夜景|遠眺")
c3 = run_script("photo-collage", "make_collage.py", "data/hw3/doc_photo.jpg", scan["output"], "--out", OUT / "direct/strip.jpg",
                "--layout", "strip", "--size", "1600x900", "--fit", "contain", "--captions", "翻拍原圖|document-scan 輸出")
for c in (c1, c2, c3):
    print({k: c[k] for k in ("output", "layout", "size", "images")})
contact_sheet([c1["output"], c2["output"], c3["output"]], height=320)
print("錯誤處理：preset 名稱打錯時，腳本回報可用的名稱（Agent 可以據此修正）")
pretty(run_script("photo-collage", "make_collage.py", *boat[:2], "--out", OUT / "direct/x.jpg", "--preset", "instagram-post"))
""")

md(r"""
### 1-4. 用 Claude Code 測試兩個 Skill

測試方式（腳本：`results/hw3/run_cc_tests.sh`）：
- 每個測試建立一個**乾淨的工作區**，把 `skills/` 底下的兩個資料夾複製到工作區的 `.claude/skills/`，再放入測試照片。
- 以非互動模式執行 `claude -p "<任務>" --model sonnet --output-format stream-json`，只開放 `Skill`、`Read`、`Write`、`Bash(python …)` 等工具，完整的事件紀錄存成 `results/hw3/claude_code/*.jsonl`。
- 4 個測試：兩個 Skill 各一個；一個與 Skill 無關的問題（看 Claude Code 會不會誤用 Skill）；一個 Skill 做不到、必須自己寫程式的任務（對照 §3）。

Claude Code 的執行需要登入且會產生費用，所以本 Notebook **不重新執行**，而是解析當時保存的事件紀錄。Claude Code 的環境中除了這 2 個 Skill，還有使用者帳號原本就裝的其他 Skill（共 40 個），所以這也測試了 Skill 描述能不能讓 Agent 在眾多 Skill 中挑對。
""")
code(r"""
CC = Path("results/hw3/claude_code")
CC_TASKS = {"cc1_document_scan": "document-scan", "cc2_photo_collage": "photo-collage", "cc3_no_skill": "（不應使用 Skill）",
            "cc4_gif": "（Skill 做不到，應自己寫程式）"}
cc_rows, cc_detail = [], {}
for name, expect in CC_TASKS.items():
    ev = [json.loads(l) for l in open(CC / f"{name}.jsonl")]
    init = next(e for e in ev if e.get("type") == "system" and e.get("subtype") == "init")
    res = next(e for e in ev if e.get("type") == "result")
    calls = [c for e in ev if e.get("type") == "assistant" for c in e["message"]["content"] if c["type"] == "tool_use"]
    skills_used = [c["input"].get("skill") or c["input"].get("command") for c in calls if c["name"] == "Skill"]
    seq = [c["name"] + (f"({c['input'].get('skill') or c['input'].get('command')})" if c["name"] == "Skill" else "") for c in calls]
    cc_detail[name] = {"calls": calls, "final": res.get("result", ""), "init": init}
    cc_rows.append({"測試": name, "預期": expect, "使用的 Skill": ", ".join(skills_used) or "（無）",
                    "工具呼叫順序": " → ".join(seq), "回合數": res["num_turns"],
                    "耗時(s)": round(res["duration_ms"] / 1000, 1), "費用(USD，牌價)": round(res["total_cost_usd"], 3),
                    "可用 Skill 數": len(init.get("skills", [])), "模型": init.get("model")})
cc_df = pd.DataFrame(cc_rows)
display(cc_df)
cc_df.to_csv(RESULTS / "claude_code_runs.csv", index=False)
print(f"4 個測試合計：{cc_df['耗時(s)'].sum():.1f} 秒，US${cc_df['費用(USD，牌價)'].sum():.2f}（Claude Code 回報的牌價估算）")
""")
code(r"""
# 每個測試的 Bash 指令與最終回答
for name, d in cc_detail.items():
    print(f"━━━━ {name} ━━━━")
    for c in d["calls"]:
        if c["name"] == "Bash":
            print("  $", c["input"]["command"][:260].replace("\n", " "))
        elif c["name"] in ("Read", "Skill"):
            print(f"  [{c['name']}]", json.dumps(c["input"], ensure_ascii=False)[:160])
    print("  最終回答：", d["final"][:600].replace("\n", " "), "\n")
""")
code(r"""
W = Path("outputs/hw3/claude_code")
show_image(str(W / "cc1_document_scan/scan.jpg"), "Claude Code × document-scan：scan.jpg", max_h=420)
show_image(str(W / "cc2_photo_collage/collage.jpg"), "Claude Code × photo-collage：collage.jpg", max_h=420)
show_gif(str(W / "cc4_gif/boat.gif"), "Claude Code 自己寫程式做的 GIF（cc4）", width=400)
print("cc4 的 GIF 規格（程式量測）：", file_info("outputs/hw3/claude_code/cc4_gif/boat.gif"))
""")
md("（討論待補）", placeholder="disc_sec1")

# ===========================================================================
md(r"""
## 2.（基礎 4 分）影像處理任務：用 Skill 整理斜拍的報紙

**任務 K1**：「`data/hw3/doc_photo.jpg` 是我用手機斜拍的一頁報紙。請幫我整理成方向正確、乾淨的掃描檔（也要 PDF），存到 `outputs/hw3/` 底下，並告訴我這份報紙是什麼語言、頁面上大約有幾篇報導。」

以下讓本作業的 ReAct Agent（大腦 `qwen2.5:14b`，看圖 `gemma3:12b`）執行，並與**拿掉 Skill 的對照組**（只有 11 個 Function ＋ 自行撰寫）比較。因為測試照片有標準答案，可以用 SSIM 客觀比較兩者的輸出。

先印出 Agent 的 system prompt（決策空間、決策規則、格式）：
""")
code(r"""
_agent, _lib, FUNCS = build_agent()
print(_agent.system_prompt)
print(f"\n（system prompt 共 {count_tokens(_agent.system_prompt)} tokens）")
""")
code(r"""
Q_K1 = ("data/hw3/doc_photo.jpg 是我用手機斜拍的一頁報紙。請幫我整理成方向正確、乾淨的掃描檔（也要 PDF），"
        "存到 outputs/hw3/ 底下，並告訴我這份報紙是什麼語言、頁面上大約有幾篇報導。")
r_k1 = run_task("K1", Q_K1)
""")
md("**對照組**：同一個問題，但 Agent 沒有任何 Skill（決策空間只剩 11 個 Function ＋ 自行撰寫）。")
code(r"""
r_k1n = run_task("K1_no_skill", Q_K1, with_skills=False)
""")
code(r"""
def first_image(result):
    imgs = [p for p in produced_files(result.steps) if p.lower().endswith((".jpg", ".jpeg", ".png"))]
    return imgs[-1] if imgs else None

def first_pdf(result):
    pdfs = [p for p in produced_files(result.steps) if p.lower().endswith(".pdf")]
    return pdfs[-1] if pdfs else None

k1_rows = []
for tag, r in [("有 Skill（K1）", r_k1), ("沒有 Skill（對照組）", r_k1n)]:
    img = first_image(r)
    k1_rows.append({**summarize(tag, r), "掃描檔": img, "PDF": first_pdf(r),
                    "SSIM": round(page_ssim(img), 3) if img else None,
                    "答出捷克語": "捷克" in (r.final_answer or ""), "達成任務": r.ok})
k1_df = pd.DataFrame(k1_rows)
display(k1_df)
print(f"參考：原始照片 SSIM = {page_ssim('data/hw3/doc_photo.jpg'):.3f}；直接執行腳本（§1-3）SSIM = {page_ssim(scan['output']):.3f}")
contact_sheet(["data/hw3/doc_photo.jpg"] + [x for x in k1_df["掃描檔"] if isinstance(x, str)], height=330)
print("左：輸入　中：有 Skill 的 Agent 輸出　右：沒有 Skill 的對照組輸出")
""")
md(r"""
**附帶實驗：掃描後，視覺模型讀字有沒有比較準？**

開發時原本以為「先掃描、再讓 VLM 讀」會讀得更準。為了驗證，請 `gemma3:12b` 逐字抄寫版面上所有標題，與 7 個標準答案標題比對，計算字元錯誤率（CER，越低越好）。
""")
code(r"""
HEADLINES = ["Žirafí samec Zuberi se po třech letech odvážil ven", "Předškoláky letos na školu přípravná třída nepřipraví",
             "Výstava mapuje rozvoj velké firmy", "V Jemnici otevřeli tajemné podzemí", "Youtubeři lákají ke studiu techniky",
             "Překrásné lilie zavoní v Žirovnici", "Želiv opět rozezní Musica Figurata"]
def _norm(s): return " ".join(re.sub(r"[^\w ]", "", s.lower()).split())
def _lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]
def headline_cer(answer):
    lines = [_norm(l) for l in answer.split("\n") if l.strip()]
    return [min(1.0, min((_lev(_norm(t), l) / len(_norm(t)) for l in lines), default=1.0)) for t in HEADLINES]

Q_OCR = "請逐字抄寫這一頁報紙上所有的標題（包含小標題），保留原文、不要翻譯，一行一個標題。"
ocr_rows = []
for label, path in [("原始照片（斜拍、橫躺）", "data/hw3/doc_photo.jpg"), ("Skill 輸出（gray）", scan["output"]),
                    ("Skill 輸出（color）", variants["完整流程（color）"])]:
    cer = headline_cer(describe_image(path, Q_OCR)["answer"])
    ocr_rows.append({"輸入": label, "平均 CER": round(float(np.mean(cer)), 3), "最大標題的 CER": round(cer[1], 2),
                     **{f"標題{i + 1}": round(c, 2) for i, c in enumerate(cer)}})
ocr_df = pd.DataFrame(ocr_rows)
display(ocr_df)
ocr_df.to_csv(RESULTS / "vlm_headline_cer.csv", index=False)
""")
md("（討論待補）", placeholder="disc_sec2")

# ===========================================================================
md(r"""
## 3.（基礎 10 分）自行撰寫程式碼

### 3-1. 機制

`write_code(code, purpose)` 是決策空間中的第三類動作（投影片 p.44–51 的 CodeAct / LATM 概念）：

| 環節 | 做法 | 目的 |
|---|---|---|
| 何時可以用 | 只有在 Function 與 Skill 都做不到時。執行前的檢查器要求 Agent 讀過 Skill 的完整說明，或在 Thought 中逐一點名每個 Skill 並說明為什麼不適用 | 落實「讀完技能、發現沒有合適的程式碼，才自己寫」 |
| 執行前 | AST 靜態檢查：禁止匯入 `subprocess`、`socket`、`requests` 等，禁止呼叫 `os.remove`、`eval`、`exec` 等 | 防止意外刪檔、連網、執行外部指令（這不是完整沙箱，只能防意外） |
| 執行 | 程式碼存成 `outputs/hw3/code/code_NN_<hash>.py`，在獨立子行程中執行，限時 120 秒、限制執行緒數 | 可以事後檢查；當掉也不影響 Agent |
| 執行後 | 回傳 stdout、錯誤時的 traceback、新產生的檔案，以及**程式量測的檔案規格**（尺寸、張數、每張時間、是否循環） | 讓 Agent 讀錯誤自行修正（CodeAct 的自我除錯），並能對照需求檢查 |
| 結束前 | 驗收員（最多退回 2 次）：(a) 最終回答提到的檔案必須存在；(b) 回答中的色碼、小數必須出現在某個工具的輸出中；(c) LLM 把需求抽成 JSON 規格 → 程式比對量測結果 | 開發時發現 Agent 會在結果不符時自稱「符合要求」、宣稱存了根本沒產生的檔案、在程式沒有輸出時編造數值 |
""")
code(r"""
print("write_code 的工具說明（Agent 在 system prompt 中看到的內容）：\n")
print(ToolRegistry([CODE_TOOL]).describe_all())

print("\n靜態檢查：")
for snippet in ["import os\nos.remove('data/hw3/doc_photo.jpg')", "import subprocess\nsubprocess.run(['ls'])",
                "import requests\nrequests.get('http://example.com')", "eval('1+1')", "import cv2\nprint(cv2.__version__)"]:
    print(f"  {snippet.splitlines()[-1]:<45} → {check_code(snippet) or '通過'}")

print("\n執行失敗時回傳 traceback：")
pretty(write_code("import imageio\nprint('hi')", "測試：使用沒有安裝的套件"))
print("\n執行成功時回傳輸出與新檔案的規格：")
pretty(write_code("import cv2\nimg = cv2.imread('data/hw2/stitch/s/s1.jpg')\ncv2.imwrite('outputs/hw3/demo_small.png', cv2.resize(img, (320, 240)))\nprint(img.shape)",
                  "測試：縮小一張圖"))
""")

md(r"""
### 3-2. 任務 G1：把連拍照片做成 GIF 動畫

「請把 `data/hw2/stitch/boat/` 裡的 6 張連拍照片依檔名順序當成 6 格畫面，做成一個 GIF 動畫：寬度 800 像素、每張停留 0.5 秒、無限循環，存成 `outputs/hw3/boat.gif`。」

11 個 Function 都不能做動畫（`stitch_images` 會把照片接成一張全景圖，**不是**動畫）；`photo-collage` 的 Level 1 描述提到「把多張照片排在一起」，看起來相關，但 Level 2 說明寫著「動畫、影片 → 本 Skill 只輸出靜態圖片」。預期 Agent 讀過 Skill、確認做不到之後，自己寫程式。
""")
code(r"""
Q_G1 = ("請把 data/hw2/stitch/boat/ 裡的 6 張連拍照片依檔名順序當成 6 格畫面，做成一個 GIF 動畫："
        "寬度 800 像素、每張停留 0.5 秒、無限循環，存成 outputs/hw3/boat.gif。")
r_g1 = run_task("G1", Q_G1)
""")
code(r"""
print("獨立驗證（不依賴 Agent 的說法）：")
pretty(verify_gif("outputs/hw3/boat.gif", 800, 6, 500))
show_gif("outputs/hw3/boat.gif", "G1 輸出", width=480)
codes = [s for s in r_g1.steps if s.kind == "action" and s.action == "write_code"]
print(f"Agent 共寫了 {len(codes)} 次程式；最後一次的程式碼：\n")
print(codes[-1].action_input["code"] if codes else "（沒有）")
""")

md(r"""
### 3-3. 任務 G2：主要顏色分析（k-means）

「請分析 `data/hw2/downloads/taipei_101/taipei_101_1.jpg` 這張照片的 5 個主要顏色（用 k-means 分群），告訴我每個顏色的 HEX 色碼與所佔比例，並畫成一張色票圖存成 `outputs/hw3/palette.png`。」

這個任務和兩個 Skill 的用途都無關（從 Level 1 描述就能判斷），用來觀察 Agent 是否會「點名每個 Skill、說明為什麼不適用」，而不是盲目載入。
""")
code(r"""
Q_G2 = ("請分析 data/hw2/downloads/taipei_101/taipei_101_1.jpg 這張照片的 5 個主要顏色（用 k-means 分群），"
        "告訴我每個顏色的 HEX 色碼與所佔比例，並畫成一張色票圖存成 outputs/hw3/palette.png。")
r_g2 = run_task("G2", Q_G2)
""")
code(r"""
# 獨立驗證：自己跑一次 k-means（不同的初始化），比較 Agent 回答的顏色與比例
from sklearn.cluster import KMeans
img = cv2.cvtColor(cv2.imread("data/hw2/downloads/taipei_101/taipei_101_1.jpg"), cv2.COLOR_BGR2RGB)
px = cv2.resize(img, (200, int(200 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(float)
km = KMeans(n_clusters=5, n_init=10, random_state=0).fit(px)
ref = sorted(((np.bincount(km.labels_, minlength=5)[i] / len(px), km.cluster_centers_[i]) for i in range(5)), key=lambda t: -t[0])

ans = r_g2.final_answer or ""
agent_colors = [(h, float(p)) for h, p in re.findall(r"#([0-9a-fA-F]{6})[^\d#]{0,40}?(\d+(?:\.\d+)?)\s*%", ans)]
rows = []
if agent_colors:
    from scipy.optimize import linear_sum_assignment       # 一對一配對（匈牙利演算法），找總 RGB 距離最小的對應
    A = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h, _ in agent_colors], float)
    R = np.array([c for _, c in ref])
    cost = np.linalg.norm(A[:, None, :] - R[None, :, :], axis=2)
    ai, ri = linear_sum_assignment(cost)
    for i, j in zip(ai, ri):
        rows.append({"Agent 的顏色": "#" + agent_colors[i][0].lower(), "Agent 的比例(%)": agent_colors[i][1],
                     "配對的參考顏色": "#%02x%02x%02x" % tuple(int(v) for v in R[j]),
                     "參考比例(%)": round(ref[j][0] * 100, 1), "RGB 距離": round(float(cost[i, j]), 1)})
    print(f"Agent 回答的比例加總：{sum(p for _, p in agent_colors):.1f}%；平均 RGB 距離 {np.mean([r['RGB 距離'] for r in rows]):.1f}"
          "（RGB 立方體對角線長 441）")
display(pd.DataFrame(rows) if rows else Markdown("（無法從最終回答中解析出顏色）"))
if Path("outputs/hw3/palette.png").exists():
    contact_sheet(["data/hw2/downloads/taipei_101/taipei_101_1.jpg", "outputs/hw3/palette.png"], height=260)
""")

md(r"""
### 3-4. 消融實驗：拿掉檢查機制會怎樣？

同樣的 G1 任務，關掉「決策宣告檢查／先查 Skill 才能寫程式」與「驗收員」，觀察 Agent 是否還會先讀 Skill、輸出是否還符合規格。
""")
code(r"""
r_g1_bare = run_task("G1_no_checks", Q_G1, action_check=False, verifier=False)
""")
code(r"""
def g1_row(tag, r):
    executed = [s for s in r.steps if s.kind == "action"]
    return {**summarize(tag, r), "讀過 Skill 說明": any(s.action == "load_skill" for s in executed),
            "宣告決策的步數": f"{sum(declared(s) is not None for s in executed)}/{len(executed)}",
            "GIF 規格全部正確": r.ok, "檢查結果": r.ok_note}

display(pd.DataFrame([g1_row("G1（完整機制）", r_g1), g1_row("G1（拿掉檢查與驗收）", r_g1_bare)]))
""")
md("（討論待補）", placeholder="disc_sec3")

# ===========================================================================
md(r"""
## 4.（進階 5 分）展開 ReAct：證明每一步都在決策空間中做選擇

### 4-1. 決策空間

Agent 每一步可選的動作共 16 個工具名稱（11 個 Function、3 個 Skill 操作工具、`write_code`、`Final Answer`），對應到下面的決策空間。Skill 的 3 個操作工具代表同一個 Skill 的不同層級（L2 讀說明、L3 讀參考文件、L3 執行腳本），所以歸類為「Skill：名稱」。
""")
code(r"""
space = decision_space(FUNCS, _lib)
display(pd.DataFrame({"類別": ["Function"] * 11 + ["Skill"] * 2 + ["自行撰寫", "結束"], "選項": space}))
print("每一步的 available_actions（記錄在每個 Step 中）：", r_k1.steps[0].available_actions)
""")

md(r"""
### 4-2. 綜合任務 M1：同一個任務中用到三類方式

「我要發一則社群貼文：(1) 把 `data/hw2/stitch/boat/` 的 6 張照片排成一張 Instagram 方形拼貼，標題「港邊散步」；(2) 同樣 6 張照片依檔名順序做成寬 600 像素、每張 0.4 秒、無限循環的 GIF，存成 `outputs/hw3/boat_600.gif`；(3) 查明天基隆的天氣，幫我寫一句貼文文案。」

預期：(1) → Skill `photo-collage`；(2) → 自行撰寫；(3) → Function `get_weather`。
""")
code(r"""
Q_M1 = ("我要發一則社群貼文：(1) 把 data/hw2/stitch/boat/ 的 6 張照片排成一張 Instagram 方形拼貼，標題「港邊散步」；"
        "(2) 同樣 6 張照片依檔名順序做成寬 600 像素、每張 0.4 秒、無限循環的 GIF，存成 outputs/hw3/boat_600.gif；"
        "(3) 查明天基隆的天氣，幫我寫一句貼文文案。")
r_m1 = run_task("M1", Q_M1)
""")
code(r"""
imgs = [p for p in produced_files(r_m1.steps) if p.endswith(".jpg")]
if imgs:
    show_image(imgs[-1], "M1 (1) 拼貼", max_h=420)
if Path("outputs/hw3/boat_600.gif").exists():
    show_gif("outputs/hw3/boat_600.gif", "M1 (2) GIF", width=360)
    pretty(verify_gif("outputs/hw3/boat_600.gif", 600, 6, 400))
""")

md(r"""
### 4-3. 每一步的決策（展開 ReAct）

下表把 K1、G1、G2、M1 的每一步展開：Agent 在 Thought 中**宣告**的決策、**實際**呼叫的工具類別、兩者是否一致，以及被退回的步驟。「被退回」的步驟工具沒有執行，原因會當作 Observation 回饋給 Agent。
""")
code(r"""
for tag in ["K1", "G1", "G2", "M1"]:
    r = ALL_RUNS[tag]
    print(f"{tag}：{'達成' if r.ok else '未達成'}（{r.ok_note}）")
    display(Markdown(f"#### {tag}：{r.question[:60]}…"))
    display(step_table(r, n_options=len(space)))
""")
code(r"""
# 每一步的 Thought 原文（證明決策理由確實寫在推理中），以 M1 為例
for s in r_m1.steps:
    cat, opt = classify(s)
    print(f"[Step {s.index}] 實際：{opt}　狀態：{s.kind}")
    print("  Thought：", (s.thought or "")[:400].replace("\n", " "))
    if s.kind in ("action_rejected", "final_rejected"):
        print("  退回原因：", s.observation[:300].replace("\n", " "))
""")

md(r"""
### 4-4. 重複執行：決策是否穩定

Ollama 在 temperature 0 下仍不是完全可重現（GPU 計算的非確定性），所以每個任務再跑 2 次（共 3 次），統計結果。
""")
code(r"""
TASKS = {"K1": Q_K1, "G1": Q_G1, "G2": Q_G2, "M1": Q_M1}
for rep in (2, 3):
    for tag, q in TASKS.items():
        t0 = time.perf_counter()
        r = run_task(f"{tag}_r{rep}", q, verbose=False)
        print(f"{tag} 第 {rep} 次：{'完成' if r.finished else '未完成'}，{len(r.steps)} 步，"
              f"{time.perf_counter() - t0:.0f}s，獨立檢查：{'達成' if r.ok else '未達成'}（{r.ok_note}）")
""")
code(r"""
rep_rows = []
for tag, r in ALL_RUNS.items():
    base = tag.split("_")[0]
    if base not in TASKS or "no" in tag:
        continue
    opts = []
    for s in r.steps:
        if s.kind == "action":
            o = classify(s)[1]
            o = re.sub(r"（.*?）", "", o)
            if o not in opts:
                opts.append(o)
    rep_rows.append({**summarize(tag, r), "達成任務（獨立檢查）": r.ok, "檢查結果": r.ok_note, "用到的選項": "、".join(opts)})
rep_df = pd.DataFrame(rep_rows).sort_values("任務").reset_index(drop=True)
display(rep_df)
rep_df.to_csv(RESULTS / "repeat_runs.csv", index=False)
""")
code(r"""
# 彙總：所有執行中，每一步的宣告 vs. 實際；被退回的原因分類
all_steps = []
for tag, r in ALL_RUNS.items():
    for s in r.steps:
        cat = classify(s)[0]
        actual = classify(type("S", (), {"kind": "action", "action": s.action, "action_input": s.action_input})())[0] \
            if s.kind == "action_rejected" else ("Final Answer" if s.kind in ("final", "final_rejected") else cat)
        reason = ""
        if s.kind == "action_rejected":
            o = s.observation
            reason = ("缺少決策宣告" if "缺少決策宣告" in o else "宣告與動作不一致" if "屬於" in o
                      else "宣告 Final Answer 卻輸出 Action" if "卻輸出了 Action" in o else "未先確認 Skill 就要寫程式" if "自行撰寫之前" in o else "其他")
        elif s.kind == "final_rejected":
            reason = "驗收未通過"
        all_steps.append({"run": tag, "kind": s.kind, "宣告": declared(s), "實際": actual, "退回原因": reason,
                          "檢查機制": "關閉" if "no_checks" in tag else "開啟"})
st = pd.DataFrame(all_steps)
on = st[st["檢查機制"] == "開啟"]
executed = on[on.kind == "action"]
print(f"檢查機制開啟的執行：{on.run.nunique()} 次，共 {len(on)} 步；實際執行的動作 {len(executed)} 步，"
      f"其中宣告與實際一致：{(executed['宣告'] == executed['實際']).sum()}/{len(executed)}")
print("\n實際執行的動作，依類別：")
display(executed["實際"].value_counts().rename("步數").to_frame())
print("被退回的步驟與原因：")
display(on[on["退回原因"] != ""].groupby("退回原因").size().rename("次數").to_frame())
off = st[(st["檢查機制"] == "關閉") & (st.kind == "action")]
print(f"對照：關閉檢查機制的執行中，宣告與實際一致：{(off['宣告'] == off['實際']).sum()}/{len(off)}")
st.to_csv(RESULTS / "all_steps.csv", index=False)
""")
code(r"""
# 決策空間的覆蓋：所有執行中，每個選項被選過幾次
cover = {o: 0 for o in space}
for tag, r in ALL_RUNS.items():
    for s in r.steps:
        if s.kind == "action":
            o = classify(s)[1]
            o = re.sub(r"（.*?）", "", o)
            cover[o] = cover.get(o, 0) + 1
        elif s.kind == "final":
            cover["Final Answer"] += 1
cov = pd.DataFrame({"選項": list(cover), "被選次數": list(cover.values())})
display(cov)
cov.to_csv(RESULTS / "decision_coverage.csv", index=False)
""")
md("（討論待補）", placeholder="disc_sec4")

# ===========================================================================
md("## 5. 結論")
md("（結論待補）", placeholder="disc_sec6")

code(r"""
# 保存所有執行紀錄
def _dump(r):
    d = dataclasses.asdict(r)
    d["skill_access"] = getattr(r, "skill_access", [])
    d["verifier_log"] = getattr(r, "verifier_log", [])
    d["ok"], d["ok_note"] = getattr(r, "ok", None), getattr(r, "ok_note", "")
    return d
(RESULTS / "all_runs.json").write_text(json.dumps({k: _dump(v) for k, v in ALL_RUNS.items()}, ensure_ascii=False, indent=1, default=str))
pd.DataFrame([summarize(k, v) for k, v in ALL_RUNS.items()]).to_csv(RESULTS / "run_summary.csv", index=False)
print("已保存：", sorted(p.name for p in RESULTS.iterdir()))
""")

nb.cells = cells
nbf.write(nb, "hw3_skills_codegen.ipynb")
print(f"已產生 hw3_skills_codegen.ipynb（{len(cells)} cells）")
