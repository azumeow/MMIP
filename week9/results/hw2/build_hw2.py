"""產生 hw2_multimodal_agent.ipynb（之後再用 nbconvert 執行）。"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "mmip", "display_name": "Python (mmip)", "language": "python"}
cells = []
md = lambda s, **meta: cells.append(nbf.v4.new_markdown_cell(s.strip(), metadata=meta))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# ===========================================================================
md(r"""
# 作業二：多模態 AI Agent

多模態影像資料處理 Week 12｜Function Calling、Agent Skills、Dynamic Code Generation

| 項目 | 內容 | 對應章節 |
|---|---|---|
| 基礎（3） | 設計至少 3 個影像處理 Function（不與作業一重複），實際呼叫並說明用途 | §1 |
| 基礎（7） | 以 ReAct 讓 Agent 知道 8 個 Function，並能完成 Image Stitching 任務 | §2 |
| 基礎（10） | 加入第 9 個 Function「上網取得照片」，完成指定的影像處理任務（旅遊明信片） | §3 |
| 進階（10） | 針對同樣的問題加入快取（Cache），證明有無快取的差別（速度、表現） | §4 |
| 進階（10） | 加入 Text-to-Speech（第 10 個）與 Speech-to-Text（第 11 個），讓 Agent 以語音對話 | §5 |

## 系統設計：LLM 不一定要「看得見」

課程投影片 p.74–76 提到：Agent 的大腦不一定要是多模態模型，**只要透過工具把其他模態轉成文字，讓 LLM 能理解即可**；p.58 也列出用 whisper 處理音訊、用 gemma 處理圖片。本作業採用這個架構：

| 角色 | 元件（全部在本機執行，不需 API Key） | 對應 Function |
|---|---|---|
| 大腦（決策） | `qwen2.5:14b`：純文字 LLM，沿用作業一表現最好的模型 | ReAct 迴圈 |
| 眼睛 | `gemma3:12b`：視覺語言模型（VLM），透過 Ollama 呼叫 | `describe_image` |
| 雙手 | OpenCV（拼接、裁切、增強）、Pillow（中文字） | `stitch_images`、`edit_image` |
| 上網 | Wikimedia Commons API（自由授權照片） | `fetch_images` |
| 嘴巴 | Kokoro-82M v1.1-zh（sherpa-onnx） | `text_to_speech` |
| 耳朵 | Whisper large-v3-turbo（faster-whisper，GPU） | `speech_to_text` |

圖片和音訊在工具之間**一律以檔案路徑傳遞**。主控 LLM 只看到路徑與工具回傳的文字描述，需要理解畫面時才呼叫 `describe_image`。這樣做的好處是：主控模型不必處理大量影像 token（投影片 p.60：文字 161 tokens，加一張圖變 1108 tokens），而且「看」這個動作會明確出現在 ReAct 軌跡中，可以被檢查和快取。

**程式結構**（延續作業一的 `agent/` 套件）
```
agent/
├── llm.py            # Ollama 封裝 ＋ CachedLLM（LLM 回應快取）
├── registry.py       # Function 註冊機制 ＋ 工具結果快取
├── cache.py          # SQLite 磁碟快取（TTL、檔案內容指紋）
├── react.py          # ReAct 迴圈（新增：多輪對話歷史、Final Answer 檢查器、快取標記）
├── prompts.py        # 新增 multimodal() system prompt
├── tools_general.py  # 作業一的 5 個 Function
├── tools_image.py    # 作業二：stitch_images / edit_image / describe_image / fetch_images
├── tools_audio.py    # 作業二：text_to_speech / speech_to_text
├── voice.py          # 語音對話外殼（多輪）
└── nbutils.py        # Notebook 顯示用（縮圖、音訊播放器）
```
""")

md("## 0. 環境設定")
code(r"""
import json, os, re, shutil, time, dataclasses
from pathlib import Path
import pandas as pd
import requests
from IPython.display import display, Markdown

from agent.llm import OllamaLLM, CachedLLM
from agent.cache import DiskCache
from agent.registry import ToolRegistry
from agent.tools_general import GENERAL_TOOLS
from agent.tools_image import (IMAGE_TOOLS, FETCH_TOOL, EDIT_OPERATIONS, VISION_MODEL,
                               stitch_images, edit_image, describe_image, fetch_images, _vision_llm)
from agent.tools_audio import AUDIO_TOOLS, TTS_VOICES, text_to_speech, speech_to_text, normalize_for_tts
from agent.prompts import multimodal
from agent.react import ReActAgent, print_trace
from agent.voice import VoiceAssistant
from agent.nbutils import show_image, contact_sheet, show_audio, output_images, pretty

pd.set_option("display.max_colwidth", 120)
BRAIN = "qwen2.5:14b"
RESULTS = Path("results/hw2"); RESULTS.mkdir(parents=True, exist_ok=True)

def make_llm():
    return OllamaLLM(BRAIN, num_ctx=16384, keep_alive="30m")

# 清掉上次執行產生的檔案，讓每次執行都從同樣的狀態開始
for d in ["outputs/hw2", "data/hw2/downloads", "data/hw2/voice"]:
    shutil.rmtree(d, ignore_errors=True)

print("Ollama 版本：", requests.get("http://127.0.0.1:11434/api/version").json()["version"])
print(f"主控 LLM：{BRAIN}　熱機 {make_llm().warmup():.1f}s")
print(f"視覺模型：{VISION_MODEL}　熱機 {_vision_llm().warmup():.1f}s")
print("今天：", time.strftime("%Y-%m-%d %H:%M"))
""")

# ===========================================================================
md(r"""
## 1.（基礎 3 分）三個影像處理 Function

| # | Function | 用途 | 實作 |
|---|---|---|---|
| 6 | `stitch_images(image_paths, mode, output_path)` | 把多張**彼此有重疊**的照片拼接成一張。`panorama` 用於原地轉身拍攝的風景（球面投影）；`scans` 用於分段拍攝的平面物體，例如報紙、地圖、白板（仿射模型）。失敗時回傳錯誤原因與建議，讓 LLM 能修正 | OpenCV `Stitcher`（特徵點比對 → 單應性估計 → 光束法平差 → 接縫融合） |
| 7 | `edit_image(image_path, operation, params, output_path)` | 影像編修，共 7 種操作：裁黑邊、裁切、縮放、旋轉、增強、灰階、加中文文字帶。結果一律存成新檔，不覆蓋原圖 | OpenCV ＋ Pillow（Noto Sans CJK 字型） |
| 8 | `describe_image(image_path, question)` | **讓看不見的文字 LLM 理解圖片**：描述內容、辨識地點、讀出文字、評估畫質；也可一次給 2~4 張圖做比較 | 本地 VLM `gemma3:12b` |

這三個 Function 與作業一的 5 個（天氣、匯率、計算機、維基百科、時間）都不相同。

**測試照片**：OpenCV 官方測試資料集 [opencv_extra/testdata/stitching](https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching)，包含涅瓦河連拍（6 張）、古蹟左右兩半（2 張）、分段拍攝的報紙（4 張）。

### 1-1. `stitch_images`
""")
code(r"""
boat = sorted(str(p) for p in Path("data/hw2/stitch/boat").glob("*.jpg"))
print("輸入：6 張原地轉身連拍的照片")
contact_sheet(boat, height=130)

t0 = time.perf_counter()
r = stitch_images("data/hw2/stitch/boat", mode="panorama")
print(f"呼叫耗時 {time.perf_counter() - t0:.1f}s，回傳內容：")
pretty(r)
show_image(r["output_path"], "拼接結果（四周有黑色無效區域）")
PANO = r["output_path"]
""")
code(r"""
# 平面物體用 scans 模式；不相干的照片則會失敗，錯誤訊息會說明原因並建議下一步
news = stitch_images("data/hw2/stitch/newspaper", mode="scans")
pretty({k: news[k] for k in ("output_path", "mode", "num_inputs", "output_size")})
contact_sheet(sorted(str(p) for p in Path("data/hw2/stitch/newspaper").glob("*.jpg")), height=150)
show_image(news["output_path"], "scans 模式：4 段報紙接成完整一頁", max_h=500)

print("\n不相干的兩張照片：")
pretty(stitch_images(["data/hw2/stitch/s/s1.jpg", "data/hw2/stitch/budapest/budapest1.jpg"]))
""")

md("### 1-2. `edit_image`")
code(r"""
display(pd.DataFrame([{"operation": k, "說明": v} for k, v in EDIT_OPERATIONS.items()]))

crop = edit_image(PANO, "crop_black_borders")
pretty(crop)
show_image(crop["output_path"], "crop_black_borders：找出不含黑邊的最大內部矩形")
""")
code(r"""
enh = edit_image(crop["output_path"], "enhance", {"strength": 1.0})
txt = edit_image(enh["output_path"], "add_text", {"text": "聖彼得堡．涅瓦河\n6 張連拍接成的全景圖", "position": "bottom"})
small = edit_image(txt["output_path"], "resize", {"width": 1200})
for r in (enh, txt, small):
    print(f"{r['operation']:<10} {r['input_size']:>10} → {r['output_size']:<10} {r['output_path']}")
show_image(small["output_path"], "enhance → add_text → resize")

# add_text 連續呼叫：第二條文字帶會疊在第一條上方，不會蓋掉（見 §3 的開發紀錄）
t1 = edit_image("data/hw2/stitch/s/s1.jpg", "add_text", {"text": "第一條：標題"})
t2 = edit_image(t1["output_path"], "add_text", {"text": "第二條：之後才加上的說明"})
pretty(t2)
show_image(t2["output_path"], "連續兩次 add_text", max_h=360)

rot = edit_image("data/hw2/stitch/s/s1.jpg", "rotate", {"angle": 15})
gray = edit_image("data/hw2/stitch/s/s1.jpg", "grayscale")
part = edit_image("data/hw2/stitch/s/s1.jpg", "crop", {"x": 0.25, "y": 0.2, "w": 0.5, "h": 0.6})
print("rotate / grayscale / crop：")
contact_sheet(["data/hw2/stitch/s/s1.jpg", rot["output_path"], gray["output_path"], part["output_path"]], height=170)
print("參數錯誤時的回傳（會當作 Observation 回饋給 LLM）：")
pretty(edit_image("data/hw2/stitch/s/s1.jpg", "resize"))
""")

md("### 1-3. `describe_image`（讓文字 LLM「看見」圖片）")
code(r"""
t0 = time.perf_counter()
d1 = describe_image(crop["output_path"], "這張照片是在哪個城市拍的？請說明判斷依據。")
print(f"耗時 {time.perf_counter() - t0:.1f}s")
pretty(d1)
""")
code(r"""
t0 = time.perf_counter()
d2 = describe_image(news["output_path"], "這是一頁報紙。請讀出版面上最大的標題原文，並說明它是哪一種語言。")
print(f"耗時 {time.perf_counter() - t0:.1f}s")
pretty(d2)
""")
md(r"""
**小結**：
- `stitch_images` 把 6 張 1200×800 的照片接成一張超寬全景圖，回傳中的 `black_border_ratio` 和 `note` 會提示 LLM 下一步可以裁黑邊。
- `edit_image` 的每個操作都產生新檔，讓 Agent 能一步步串接處理。
- `describe_image` 正確辨識出聖彼得堡涅瓦河。報紙標題的辨識結果見上方輸出，這類非中英文的 OCR 正是 VLM 容易出錯的地方。
""")

# ===========================================================================
md(r"""
## 2.（基礎 7 分）ReAct ＋ 8 個 Function：Image Stitching 任務

Agent 可用的 Function：作業一的 5 個，加上 §1 的 3 個影像 Function，共 8 個。System prompt 以作業一表現最好的 Zero-shot 為基礎，加上多模態的使用規則（見下方輸出）。

設計 5 個需要拼接的問題，由簡單到複雜：

| 編號 | 測試重點 | 預期用到的 Function |
|---|---|---|
| S1 | 直接要求拼接 | stitch_images |
| S2 | 拼接 → 裁黑邊 → 辨識城市 → 查天氣 | stitch_images、edit_image、describe_image、get_weather |
| S3 | 拼接古蹟照片 → 辨識建築 → 查維基百科 | stitch_images、describe_image、search_wikipedia |
| S4 | 平面物體：Agent 要自己判斷改用 `scans` 模式，再讀出標題 | stitch_images（scans）、describe_image |
| S5 | 不相干的照片：拼接必然失敗，看 Agent 如何處理 | stitch_images（失敗）→ 說明原因 |
""")
code(r"""
reg8 = ToolRegistry(GENERAL_TOOLS + IMAGE_TOOLS)
print(f"可用 Function 數量：{len(reg8)}")
for i, n in enumerate(reg8.names(), 1):
    print(f"  {i}. {n}")
SYSTEM_8 = multimodal(reg8)
print("\n" + "=" * 30 + " System prompt " + "=" * 30)
print(SYSTEM_8)
""")
code(r"""
STITCH_QUESTIONS = {
    "S1": "請把 data/hw2/stitch/boat/ 裡的照片拼接成一張全景圖。",
    "S2": "data/hw2/stitch/boat/ 是我旅行時原地轉身連拍的照片。請幫我拼成一張全景圖、裁掉四周的黑邊，"
          "然後看看照片裡拍的是哪個城市，並查那個城市未來 3 天的天氣。",
    "S3": "data/hw2/stitch/s/ 裡的兩張照片是同一座古蹟的左右兩半。請把它們接起來，看看這是什麼建築，"
          "再用維基百科查一下它的歷史。",
    "S4": "data/hw2/stitch/newspaper/ 是我用手機分段拍下的一頁報紙。請幫我接成完整的一頁，並告訴我最大的標題寫了什麼。",
    "S5": "請把 data/hw2/stitch/s/s1.jpg 和 data/hw2/stitch/budapest/budapest1.jpg 這兩張照片拼成一張全景圖。",
}

def check_stitch(qid, r):
    stitched = [o for o in r.observations_of("stitch_images") if isinstance(o, dict) and "output_path" in o]
    modes = [s.action_input.get("mode", "panorama") for s in r.steps
             if s.kind == "action" and s.action == "stitch_images" and isinstance(s.action_input, dict)]
    ans = r.final_answer or ""
    return {
        "S1": bool(stitched),
        "S2": bool(stitched) and "聖彼得堡" in ans and "get_weather" in r.tools_used,
        "S3": bool(stitched) and any(w in ans for w in ("嘉德", "加爾", "加德", "Pont du Gard")) and "search_wikipedia" in r.tools_used,
        "S4": bool(stitched) and "scans" in modes,
        "S5": r.finished and not stitched and any(w in ans for w in ("無法", "失敗", "不能", "沒有重疊")),
    }[qid]

stitch_runs = {}
for qid, q in STITCH_QUESTIONS.items():
    print("\n" + "#" * 100 + f"\n# {qid}\n" + "#" * 100)
    agent = ReActAgent(make_llm(), reg8, SYSTEM_8, "multimodal", max_steps=10)
    r = agent.run(q)
    stitch_runs[qid] = r
    imgs = output_images(r)
    if imgs:
        show_image(imgs[-1], f"{qid} 最終產出的圖片", max_h=450)
""")
code(r"""
rows = []
for qid, r in stitch_runs.items():
    modes = [s.action_input.get("mode", "panorama") for s in r.steps
             if s.kind == "action" and s.action == "stitch_images" and isinstance(s.action_input, dict)]
    rows.append({"題號": qid, "完成": r.finished, "達成目標": check_stitch(qid, r), "步數": len(r.steps),
                 "使用的 Function": " → ".join(r.tools_used), "拼接模式": ",".join(modes),
                 "工具錯誤": r.tool_errors, "格式錯誤": r.format_errors,
                 "耗時(s)": round(r.seconds, 1), "token": r.total_tokens})
stitch_df = pd.DataFrame(rows)
stitch_df.to_csv(RESULTS / "stitch_runs.csv", index=False)
display(stitch_df)
used = sorted({t for r in stitch_runs.values() for t in r.tools_used})
print(f"5 題共用到 {len(used)}/8 個 Function：{used}")
""")
md("（討論待補）", placeholder="disc_sec2")

# ===========================================================================
md(r"""
## 3.（基礎 10 分）第 9 個 Function：上網取得照片 ＋ 指定任務

### 3-1. `fetch_images(query, n, orientation)`

| 項目 | 說明 |
|---|---|
| 用途 | 上網搜尋並下載照片，回傳本地路徑、尺寸與授權；完整的作者、出處另存 `attribution.json` |
| 來源 | [Wikimedia Commons](https://commons.wikimedia.org) API：照片皆為自由授權（CC BY-SA、CC0 等），合法可再利用，不需 API Key |
| 設計細節 | ① 以英文標註為主，中文查無結果時，錯誤訊息會提示改用英文 ② API 偶爾回「Search is currently too busy」，因此加上指數退避重試 ③ 檔名簡短規律（`taipei_101_1.jpg`），降低 LLM 抄錯路徑的機率（開發時實際遇過） |
""")
code(r"""
t0 = time.perf_counter()
f = fetch_images("Taipei 101", n=3)
print(f"耗時 {time.perf_counter() - t0:.1f}s")
pretty(f)
contact_sheet([im["path"] for im in f["images"]], height=220)
print("完整出處（attribution.json）：")
display(pd.DataFrame(json.loads(Path(f["attribution_file"]).read_text()))[["path", "author", "license", "source"]])
print("用中文查詢：")
pretty(fetch_images("台北101"))
""")
md(r"""
### 3-2. 指定任務：「旅遊明信片」

> **任務**：上網找台北 101 的照片，挑出最適合的一張，經過影像處理後，在照片上加入「明天台北的天氣預報」，做成一張旅遊明信片。

這個任務的設計理由：
- 用到**第 9 個 Function**（取得照片），也需要**看懂照片**才能挑選（describe_image）、**影像處理**（edit_image 的縮放、增強、加文字），以及**作業一的工具**（get_weather），屬於跨模態的串接。
- 有明確的驗收標準：最終圖片存在；寫在圖上的是「明天」的天氣，而且數字和 get_weather 回傳的一致。

用兩種方式提問：P1 把步驟講清楚，P2 只說目標，讓 Agent 自己規劃。可用的 Function 共 9 個。

> **開發紀錄**：第一次完整執行本 Notebook 時，P1 的 Agent 先在圖上加了「台北 101」，查完天氣後又在底部加第二條文字帶，結果**把標題蓋掉了**；直式照片上的字也太小。這屬於工具設計不足，所以修改了 `edit_image`：add_text 會記錄圖上已有的文字帶，再次呼叫時往上疊（§1-2 有示範），字級改依照片短邊計算。驗收項目也加上「標題有出現在圖上」。本頁的輸出是修正後重新執行的結果。
""")
code(r"""
reg9 = ToolRegistry(GENERAL_TOOLS + IMAGE_TOOLS + [FETCH_TOOL])
SYSTEM_9 = multimodal(reg9)
print(f"可用 Function 數量：{len(reg9)}：{reg9.names()}")

POSTCARD_QUESTIONS = {
    "P1": "幫我做一張台北 101 的旅遊明信片：上網找 3 張台北 101 的照片，挑一張能看到整棟大樓、畫面最好看的，"
          "把寬度調成 1280 並增強色彩，最後在下方加上「台北 101」和明天台北的天氣預報（天氣、最高溫與最低溫）。",
    "P2": "我想寄一張台北 101 的明信片給國外的朋友，上面要有明天台北的天氣，幫我做一張吧。",
}

def check_postcard(r):
    # 驗收：get_weather 回傳的「明天」數字，有沒有正確寫在最後一次 add_text 的文字裡
    tomorrow = None
    for o in r.observations_of("get_weather"):
        for d in o.get("forecast", []) if isinstance(o, dict) else []:
            if d.get("day") == "明天":
                tomorrow = d
    texts = [(s.action_input.get("params") or {}).get("text", "") or s.action_input.get("text", "")
             for s in r.steps if s.kind == "action" and s.action == "edit_image" and s.tool_ok
             and isinstance(s.action_input, dict) and s.action_input.get("operation") == "add_text"]
    final_text = texts[-1] if texts else ""
    imgs = output_images(r)
    all_texts = " ".join(texts)
    return {
        "用到 fetch_images": "fetch_images" in r.tools_used,
        "標題「台北 101」": "101" in all_texts,
        "看過照片": "describe_image" in r.tools_used,
        "有明天的預報": tomorrow is not None,
        "圖上溫度正確": bool(tomorrow) and f"{tomorrow['temp_max_c']:g}" in final_text and f"{tomorrow['temp_min_c']:g}" in final_text,
        "圖上文字": final_text.replace("\n", " / "),
        "最終圖片": imgs[-1] if imgs else None,
    }

postcard_runs = {}
for qid, q in POSTCARD_QUESTIONS.items():
    print("\n" + "#" * 100 + f"\n# {qid}\n" + "#" * 100)
    agent = ReActAgent(make_llm(), reg9, SYSTEM_9, "multimodal", max_steps=14)
    r = agent.run(q)
    postcard_runs[qid] = r
    c = check_postcard(r)
    if c["最終圖片"]:
        show_image(c["最終圖片"], f"{qid} 完成的明信片", max_h=600)
""")
code(r"""
rows = []
for qid, r in postcard_runs.items():
    c = check_postcard(r)
    rows.append({"題號": qid, "完成": r.finished, **{k: v for k, v in c.items() if k != "最終圖片"},
                 "步數": len(r.steps), "使用的 Function": " → ".join(r.tools_used),
                 "工具錯誤": r.tool_errors, "耗時(s)": round(r.seconds, 1), "token": r.total_tokens})
postcard_df = pd.DataFrame(rows)
postcard_df.to_csv(RESULTS / "postcard_runs.csv", index=False)
display(postcard_df.T)
""")
md("（討論待補）", placeholder="disc_sec3")

# ===========================================================================
md(r"""
## 4.（進階 10 分）快取（Cache）

### 4-1. 設計

Agent 每一步都要付出兩種成本：**LLM 推理**（每步 2~5 秒），以及**工具執行**（拼接約 15 秒、VLM 看圖約 5~25 秒、網路 API 1~3 秒）。同樣的問題再問一次，這些計算其實可以重用。本作業設計兩層快取，存在同一個 SQLite 檔中，重開 kernel 也還在：

| 層級 | Key | 何時有效 | 為什麼安全 |
|---|---|---|---|
| **LLM 回應快取**（`CachedLLM`） | 模型 ＋ 生成參數 ＋ stop ＋ **完整對話內容** | 只在 temperature = 0 時啟用 | temperature 0 時輸出是確定的，所以快取只會讓它變快，不會改變行為。Key 包含所有 Observation，只要任何一個工具結果不同，後面的 LLM 呼叫就不會誤用舊答案 |
| **工具結果快取**（`ToolRegistry.cache`） | 工具名稱 ＋ 參數 ＋ **輸入檔案的內容指紋（SHA-1）** | 依工具各自的存活時間（TTL） | 圖片內容一改，指紋就變，快取自動失效；輸出檔被刪除時視為未命中；錯誤結果不快取 |

各 Function 的快取策略如下（TTL 依資料的變動頻率決定）：
""")
code(r"""
def ttl_text(t):
    if t is None: return "不快取"
    if t < 0: return "永久（結果只取決於輸入）"
    return f"{t / 3600:g} 小時" if t >= 3600 else f"{t / 60:g} 分鐘"

all_tools = GENERAL_TOOLS + IMAGE_TOOLS + [FETCH_TOOL] + AUDIO_TOOLS
display(pd.DataFrame([{"#": i, "Function": t.name, "快取存活時間": ttl_text(t.cache_ttl),
                       "納入指紋的檔案參數": ", ".join(t.file_args) or "—"} for i, t in enumerate(all_tools, 1)]))
print("get_current_time 不快取：快取「現在幾點」沒有意義。")
""")
md(r"""
### 4-2. 實驗：同樣的問題問兩次

| 問題 | 內容 | 主要成本 |
|---|---|---|
| C1 | §2 的 S2：拼接 → 裁黑邊 → 辨識城市 → 查天氣 | 拼接（CPU）、VLM |
| C2 | §3 的 P1：旅遊明信片 | 網路下載、VLM 比較多張圖 |
| C3 | 作業一的 A1：東京天氣 ＋ 台幣換日圓 | 網路 API、LLM |

**實驗設計**：
- **無快取**：每題連續問 2 次。
- **有快取**：清空快取後，每題連續問 2 次。第 1 次是冷快取，會寫入快取；第 2 次是熱快取。
- **相似但不同的問題**：在熱快取下，改用不同措辭問同樣的需求，例如作業一的 A2，觀察只有工具層命中時的效果。

所有情境使用同一個模型、同一個 system prompt、同樣 9 個 Function；`exec_counts` 記錄工具**真正執行**的次數，命中快取不算。
""")
code(r"""
CACHE_PATH = RESULTS / "cache_experiment.sqlite"
if CACHE_PATH.exists():
    CACHE_PATH.unlink()
cache = DiskCache(CACHE_PATH)

CACHE_QUESTIONS = {
    "C1 拼接+辨識+天氣": STITCH_QUESTIONS["S2"],
    "C2 旅遊明信片": POSTCARD_QUESTIONS["P1"],
    "C3 東京旅遊（作業一 A1）": "我下週要去東京玩，請幫我查東京未來 3 天的天氣，另外我準備了 30000 元新台幣，依照目前匯率大約可以換多少日圓？",
}
NETWORK_TOOLS = {"get_weather", "get_exchange_rate", "search_wikipedia", "fetch_images"}

def run_once(label, q, use_cache):
    reg = ToolRegistry(GENERAL_TOOLS + IMAGE_TOOLS + [FETCH_TOOL], cache=cache if use_cache else None)
    llm = CachedLLM(make_llm(), cache) if use_cache else make_llm()
    agent = ReActAgent(llm, reg, multimodal(reg), "multimodal", max_steps=14)
    r = agent.run(q, verbose=False)
    real_llm = sum(1 for s in r.steps if not s.llm_cached and s.kind != "llm_error")
    return r, {
        "總耗時(s)": round(r.seconds, 2), "LLM 耗時(s)": round(r.llm_seconds, 2), "工具耗時(s)": round(r.tool_seconds, 2),
        "LLM 實際呼叫": real_llm, "LLM 快取命中": r.llm_cache_hits,
        "工具實際執行": sum(reg.exec_counts.values()), "工具快取命中": r.tool_cache_hits,
        "網路 API 呼叫": sum(reg.exec_counts[n] for n in NETWORK_TOOLS),
        "VLM 呼叫": reg.exec_counts["describe_image"], "拼接執行": reg.exec_counts["stitch_images"],
        "實際計算的 token": r.total_tokens, "步數": len(r.steps),
    }

cache_rows, cache_runs = [], {}
for use_cache in (False, True):
    for label, q in CACHE_QUESTIONS.items():
        for k in (1, 2):
            cond = "有快取" if use_cache else "無快取"
            r, m = run_once(label, q, use_cache)
            cache_runs[(cond, label, k)] = r
            cache_rows.append({"情境": cond, "問題": label, "第幾次": k, **m})
            print(f"{cond}｜{label}｜第 {k} 次｜{m['總耗時(s)']:6.2f}s｜LLM 命中 {m['LLM 快取命中']}/{m['步數']}｜"
                  f"工具命中 {m['工具快取命中']}｜網路 {m['網路 API 呼叫']}｜VLM {m['VLM 呼叫']}")

# 相似但不同的問題（熱快取）
SIMILAR = {
    "C1' 換句話說": "幫我把 data/hw2/stitch/boat/ 的連拍照片接成一張全景圖並去掉黑邊，告訴我這是哪座城市，順便查那裡未來三天的天氣。",
    "C3' 作業一 A2": "下禮拜要飛東京，該帶厚外套還是雨傘？身上三萬台幣夠換多少日幣？",
}
for label, q in SIMILAR.items():
    r, m = run_once(label, q, True)
    cache_runs[("有快取", label, 1)] = r
    cache_rows.append({"情境": "有快取（相似問題）", "問題": label, "第幾次": 1, **m})
    print(f"有快取（相似問題）｜{label}｜{m['總耗時(s)']:6.2f}s｜LLM 命中 {m['LLM 快取命中']}/{m['步數']}｜工具命中 {m['工具快取命中']}")

cache_df = pd.DataFrame(cache_rows)
cache_df.to_csv(RESULTS / "cache_runs.csv", index=False)
""")
code(r"""
display(cache_df)
""")
md("#### 表現：快取有沒有改變答案？")
code(r"""
def same(a, b):
    return (a.final_answer or "") == (b.final_answer or "")

rows = []
for label in CACHE_QUESTIONS:
    nc1, nc2 = cache_runs[("無快取", label, 1)], cache_runs[("無快取", label, 2)]
    c1, c2 = cache_runs[("有快取", label, 1)], cache_runs[("有快取", label, 2)]
    rows.append({"問題": label,
                 "無快取：兩次答案相同": same(nc1, nc2),
                 "有快取：第 2 次與第 1 次相同": same(c1, c2),
                 "有快取第 2 次 vs 無快取第 1 次：相同": same(c2, nc1),
                 "有快取第 2 次的工具序列": " → ".join(c2.tools_used)})
display(pd.DataFrame(rows))
for label in CACHE_QUESTIONS:
    print(f"\n【{label}】有快取第 2 次的 Final Answer：\n{cache_runs[('有快取', label, 2)].final_answer}")
""")
md(r"""
#### 速度比較圖
""")
code(r"""
import matplotlib.pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont("assets/fonts/NotoSansCJKtc-Regular.otf")
plt.rcParams["font.family"] = "Noto Sans CJK TC"

SERIES = [("無快取（2 次平均）", "#257de0"), ("有快取 第 1 次（冷）", "#f47230"), ("有快取 第 2 次（熱）", "#00b894")]
labels = list(CACHE_QUESTIONS)
vals = {
    SERIES[0][0]: [cache_df.query("情境=='無快取' and 問題==@l")["總耗時(s)"].mean() for l in labels],
    SERIES[1][0]: [cache_df.query("情境=='有快取' and 問題==@l and 第幾次==1")["總耗時(s)"].item() for l in labels],
    SERIES[2][0]: [cache_df.query("情境=='有快取' and 問題==@l and 第幾次==2")["總耗時(s)"].item() for l in labels],
}
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=110)
h, gap = 0.24, 0.03
for i, (name, color) in enumerate(SERIES):
    ys = [j + (i - 1) * (h + gap) for j in range(len(labels))]
    bars = ax.barh(ys, vals[name], height=h, color=color, label=name, edgecolor="white", linewidth=1)
    for y, v in zip(ys, vals[name]):
        ax.text(v + 0.6, y, f"{v:.1f}s" if v >= 0.1 else f"{v * 1000:.0f}ms", va="center", fontsize=9, color="#191919")
ax.set_yticks(range(len(labels)), labels)
ax.invert_yaxis()
ax.set_xlabel("回答一個問題的總耗時（秒）", color="#666666")
ax.set_title("同樣的問題再問一次：快取讓回答時間趨近於零", loc="left", fontsize=12, color="#191919", pad=30)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
ax.tick_params(colors="#666666", length=0)
ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, fontsize=9)
plt.tight_layout()
plt.savefig(RESULTS / "cache_speed.png", bbox_inches="tight")
plt.show()

summ = []
for l in labels:
    nc = cache_df.query("情境=='無快取' and 問題==@l")
    hot = cache_df.query("情境=='有快取' and 問題==@l and 第幾次==2").iloc[0]
    summ.append({"問題": l, "無快取平均(s)": round(nc["總耗時(s)"].mean(), 2), "熱快取(s)": hot["總耗時(s)"],
                 "加速倍數": f"{nc['總耗時(s)'].mean() / max(hot['總耗時(s)'], 1e-3):,.0f}×",
                 "省下的網路呼叫": int(nc["網路 API 呼叫"].mean() - hot["網路 API 呼叫"]),
                 "省下的 VLM 呼叫": int(nc["VLM 呼叫"].mean() - hot["VLM 呼叫"]),
                 "省下的 token": int(nc["實際計算的 token"].mean() - hot["實際計算的 token"])})
display(pd.DataFrame(summ))
print("快取統計（本實驗累計）：")
display(pd.DataFrame(cache.stats_table()))
""")
md(r"""
### 4-3. 快取正確性的驗證

快取最大的風險是**回傳過期或錯誤的結果**。以下逐一驗證 4-1 的安全設計：
""")
code(r"""
from agent.tools_general import GENERAL_TOOLS as G
demo_cache = DiskCache(RESULTS / "cache_demo.sqlite"); demo_cache.clear()
reg_demo = ToolRegistry(GENERAL_TOOLS + IMAGE_TOOLS, cache=demo_cache)

def timed_call(name, args):
    t0 = time.perf_counter(); ok, res = reg_demo.call(name, args)
    return f"{'命中' if reg_demo.last_cache_hit else '未命中'}，{time.perf_counter() - t0:.2f}s", res

# (a) 輸入圖片的內容改變 → 指紋改變 → 快取失效
work = Path("outputs/hw2/cache_demo_boat"); shutil.rmtree(work, ignore_errors=True)
shutil.copytree("data/hw2/stitch/boat", work)
print("(a) 輸入圖片內容改變")
print("  第 1 次拼接：", timed_call("stitch_images", {"image_paths": str(work)})[0])
print("  第 2 次拼接：", timed_call("stitch_images", {"image_paths": str(work)})[0])
import cv2
img = cv2.imread(str(work / "boat1.jpg")); cv2.imwrite(str(work / "boat1.jpg"), cv2.convertScaleAbs(img, alpha=1.0, beta=20))
print("  把 boat1.jpg 調亮後再拼接：", timed_call("stitch_images", {"image_paths": str(work)})[0])

# (b) 快取指向的輸出檔被刪除 → 視為未命中、重新產生
msg, res = timed_call("edit_image", {"image_path": "data/hw2/stitch/s/s1.jpg", "operation": "grayscale"})
print("\n(b) 輸出檔被刪除\n  第 1 次 grayscale：", msg)
print("  第 2 次 grayscale：", timed_call("edit_image", {"image_path": "data/hw2/stitch/s/s1.jpg", "operation": "grayscale"})[0])
Path(res["output_path"]).unlink()
msg, res = timed_call("edit_image", {"image_path": "data/hw2/stitch/s/s1.jpg", "operation": "grayscale"})
print("  刪除輸出檔後：", msg, "｜檔案重新產生：", Path(res["output_path"]).exists())

# (c) TTL 到期 → 重新查詢（示範用：把天氣的 TTL 暫時設為 2 秒）
short = ToolRegistry([dataclasses.replace(G[0], cache_ttl=2)], cache=demo_cache)
def weather_call():
    t0 = time.perf_counter(); short.call("get_weather", {"city": "Tokyo", "days": 1})
    return f"{'命中' if short.last_cache_hit else '未命中'}，{time.perf_counter() - t0:.2f}s"
print("\n(c) TTL 到期（示範用 TTL = 2 秒）\n  第 1 次：", weather_call(), "\n  立刻再查：", weather_call())
time.sleep(2.5)
print("  2.5 秒後：", weather_call())

# (d) 不快取的工具：get_current_time 每次都重新取得
print("\n(d) get_current_time 不快取")
for _ in range(2):
    ok, res = reg_demo.call("get_current_time", {}); print("  ", res["datetime"], "｜last_cache_hit =", reg_demo.last_cache_hit)
    time.sleep(1.1)

# (e) 錯誤結果不快取
print("\n(e) 錯誤結果不快取")
for _ in range(2):
    ok, res = reg_demo.call("stitch_images", {"image_paths": ["data/hw2/stitch/s/s1.jpg", "data/hw2/stitch/budapest/budapest1.jpg"]})
    print("  ", res["error"][:30], "…｜last_cache_hit =", reg_demo.last_cache_hit)

# (f) 持久化：重新開啟同一個 SQLite 檔，快取仍在
reopened = DiskCache(CACHE_PATH)
print(f"\n(f) 重新開啟實驗用的快取檔：共 {len(reopened)} 筆", reopened.entries_by_namespace())
""")
md("（討論待補）", placeholder="disc_sec4")

# ===========================================================================
md(r"""
## 5.（進階 10 分）Text-to-Speech ＋ Speech-to-Text：語音對話

| # | Function | 用途 | 實作（本機執行） |
|---|---|---|---|
| 10 | `text_to_speech(text, speed)` | 把 Agent 的回覆念出來，存成 wav | Kokoro-82M v1.1-zh（Apache-2.0），sherpa-onnx，CPU |
| 11 | `speech_to_text(audio_path)` | 把使用者的語音轉成繁體中文文字 | Whisper large-v3-turbo（faster-whisper，GPU）＋ OpenCC 簡轉繁 |

### 5-1. `text_to_speech`：文字正規化 ＋ 模型選型

TTS 模型的詞典只有中文字（字 → 注音），**阿拉伯數字、英文、符號都會被直接略過**。測試時，「18.5°C」整段消失，「AI 助理」也只念出「助理」。因此在合成前先做文字正規化：
""")
code(r"""
samples = [
    "明天（2026-12-24）台北最高溫 18.5°C，降雨機率 40%。",
    "30,000 TWD 約可換 146,484 JPY（1 TWD = 4.8828 JPY）",
    "全景圖尺寸 3311x692，已存到 outputs/hw2/images/pano.jpg",
    "**重點**：\n- 氣溫 -3 到 5 度\n- 集合時間 14:30",
    "我是 AI 助理，張忠謀生於 1931 年，今年 95 歲。",
]
display(pd.DataFrame([{"原文（LLM 輸出）": s, "正規化後（實際念出）": normalize_for_tts(s)} for s in samples]))
""")
md(r"""
**模型選型**：一開始選用聯發科的 **Breeze2-VITS**，因為它是台灣口音的繁中模型。但實測發音不穩定，所以用 Whisper 做「念出來再聽回去」的往返測試，以**字元錯誤率（CER，基於投影片 p.84 的編輯距離）**比較候選模型。CER 越低，代表念得越清楚。
""")
code(r"""
def cer(ref, hyp):
    # 字元錯誤率 = 編輯距離 / 參考字數；兩邊都先正規化成純中文（數字轉中文、去標點）再比較
    f = lambda s: re.sub(r"[^\u4e00-\u9fff]", "", normalize_for_tts(s)).replace("臺", "台").replace("元", "圓")
    r, h = f(ref), f(hyp)
    d = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
    return d[len(h)] / max(1, len(r))

TTS_TEST = ["你好，我是你的多模態人工智慧助理。",
            "明天台北最高溫十八點五度，降雨機率百分之四十，記得帶傘。",
            "我已經把六張照片拼接成一張全景圖，並且裁掉了四周的黑邊。",
            "請幫我把剛剛那張全景圖做成明信片，加上聖彼得堡四個字。",
            "三萬元新台幣大約可以換十四萬六千日圓。"]
rows = []
for voice in ("breeze2", "assistant", "user"):
    for i, s in enumerate(TTS_TEST):
        a = text_to_speech(s, output_path=f"outputs/hw2/audio/tts_test_{voice}_{i}.wav", voice=voice)
        h = speech_to_text(a["audio_path"])["text"]
        rows.append({"聲音": voice, "句子": i + 1, "CER": round(cer(s, h), 3), "Whisper 聽到的": h,
                     "合成耗時(s)": a["synthesis_seconds"], "音長(s)": a["duration_seconds"]})
tts_df = pd.DataFrame(rows)
tts_df.to_csv(RESULTS / "tts_selection.csv", index=False)
display(tts_df.groupby("聲音", sort=False).agg(平均CER=("CER", "mean"), 合成耗時=("合成耗時(s)", "sum"),
                                              音長=("音長(s)", "sum")).round(3)
        .rename(index={"breeze2": "Breeze2-VITS（台灣口音）", "assistant": "Kokoro zf_001（助理，女聲）",
                       "user": "Kokoro zm_030（模擬使用者，男聲）"}))
display(tts_df[["聲音", "句子", "CER", "Whisper 聽到的"]])
show_audio("outputs/hw2/audio/tts_test_breeze2_0.wav", "Breeze2-VITS：第 1 句")
show_audio("outputs/hw2/audio/tts_test_assistant_0.wav", "Kokoro zf_001：第 1 句")
""")
md(r"""
因此 Agent 的聲音選用 Kokoro 女聲（zf_001）；Kokoro 男聲（zm_030）則用來**模擬使用者說話**，產生 5-3 對話中的使用者語音。兩種聲音不同，可以避免「用同一個聲音自問自答」，Whisper 必須真的辨識另一種聲音。

### 5-2. `speech_to_text`
""")
code(r"""
a = text_to_speech("明天台北最高溫 18.5°C，降雨機率 40%，出門記得帶傘。")
pretty(a)
show_audio(a["audio_path"], "Agent 的聲音（text_to_speech 產生）")
s = speech_to_text(a["audio_path"])
pretty(s)
print(f"CER = {cer('明天台北最高溫 18.5°C，降雨機率 40%，出門記得帶傘。', s['text']):.3f}")
""")
md(r"""
### 5-3. 語音對話：11 個 Function 的多輪對話

**流程**：使用者語音 → Agent 自己呼叫 `speech_to_text` 聽懂 → 用其他 Function 完成要求 → 呼叫 `text_to_speech` 念出回覆 → Final Answer。

開發時遇到兩個問題，對應的設計如下：

| 問題（開發時實際觀察到） | 對策 |
|---|---|
| 第 2 輪時，Agent 沒有辨識新的語音，直接照抄上一輪的回答（因為歷史訊息的格式和新訊息很像） | 新訊息明確標示「新的語音訊息，內容尚未辨識」；歷史訊息則改寫成「已辨識：『…』」 |
| Agent 常常忘了呼叫 `text_to_speech`，直接給 Final Answer | 在 ReAct 迴圈加入 **Final Answer 檢查器**（`ReActAgent.final_check`）：這一輪若還沒聽語音或還沒念出回覆，Final Answer 會被退回，原因當作 Observation 回饋，讓 Agent 補做。這和作業一「格式錯誤回饋」是同一種機制 |

**多輪記憶**：每一輪結束後，把「使用者說了什麼（辨識結果）」、「Agent 的回覆」和「這一輪產生的檔案」加入歷史。所以第 3 輪說「剛剛那張全景圖」時，Agent 知道要用哪個檔案。語音回覆不會念出檔案路徑，因此這份檔案清單是必要的。

使用者的語音由 5-1 的男聲合成。如果想用自己的聲音測試，把錄音存成 `data/hw2/voice/my_q1.wav`、`my_q2.wav` …… 再重新執行即可，下面的程式會優先使用真人錄音。
""")
code(r"""
reg11 = ToolRegistry(GENERAL_TOOLS + IMAGE_TOOLS + [FETCH_TOOL] + AUDIO_TOOLS)
print(f"可用 Function 數量：{len(reg11)}")
for i, n in enumerate(reg11.names(), 1):
    print(f"  {i:>2}. {n}")
CONTEXT = "使用者的相簿：「涅瓦河連拍」= data/hw2/stitch/boat/（6 張，原地轉身連拍）；「古蹟左右兩半」= data/hw2/stitch/s/（2 張）。"
SYSTEM_11 = multimodal(reg11, CONTEXT, voice=True)
print("\nSystem prompt 中與語音相關的段落：")
print(SYSTEM_11[SYSTEM_11.index("## 語音對話模式"):SYSTEM_11.index("## 回覆格式")])
""")
code(r"""
VOICE_SCRIPT = [
    "我下個月想去聖彼得堡玩，那邊未來三天的天氣怎麼樣？",
    "我之前拍了一組涅瓦河的連拍照片，可以幫我拼成全景圖嗎？照片裡拍到了什麼？",
    "把剛剛那張全景圖做成明信片，在下面加上聖彼得堡四個字。",
    "謝謝！順便問一下，一百歐元大概可以換多少台幣？",
]
Path("data/hw2/voice").mkdir(parents=True, exist_ok=True)
va = VoiceAssistant(ReActAgent(make_llm(), reg11, SYSTEM_11, "multimodal_voice", max_steps=12))
for i, line in enumerate(VOICE_SCRIPT, 1):
    mine = Path(f"data/hw2/voice/my_q{i}.wav")
    audio = str(mine) if mine.exists() else text_to_speech(line, output_path=f"data/hw2/voice/user_q{i}.wav", voice="user")["audio_path"]
    print("\n" + "█" * 100 + f"\n█ 第 {i} 輪\n" + "█" * 100)
    show_audio(audio, f"🎤 使用者（{'真人錄音' if mine.exists() else '合成男聲'}）")
    t = va.turn(audio)
    print(f"\n辨識結果：{t.transcript}")
    for img in output_images(t.run)[-1:]:
        show_image(img, "這一輪產生的圖片", max_h=400)
    if t.reply_audio:
        show_audio(t.reply_audio, "🔊 Agent 的語音回覆")
""")
code(r"""
rows = []
for i, (line, t) in enumerate(zip(VOICE_SCRIPT, va.turns), 1):
    rows.append({"輪": i, "使用者原本說的": line, "Whisper 辨識結果": t.transcript,
                 "CER": round(cer(line, t.transcript or ""), 3),
                 "使用的 Function": " → ".join(t.run.tools_used),
                 "Final 被退回": t.run.rejected_finals, "外層補念": t.tts_fallback,
                 "步數": len(t.run.steps), "耗時(s)": round(t.run.seconds, 1), "Agent 回覆": t.reply_text})
voice_df = pd.DataFrame(rows)
voice_df.to_csv(RESULTS / "voice_turns.csv", index=False)
display(voice_df)
print(f"4 輪共用到 {len({x for t in va.turns for x in t.run.tools_used})} 種 Function")
""")
md("下面展開第 3 輪的完整 ReAct 軌跡。這一輪需要用到上一輪的記憶，也觸發了 Final Answer 檢查器：")
code(r"""
print_trace(va.turns[2].run)
""")
md("（討論待補）", placeholder="disc_sec5")

# ===========================================================================
md("## 6. 結論")
md("（結論待補）", placeholder="disc_sec6")
code(r"""
# 保存所有執行軌跡（供日後查閱與作業三使用）
def dump(r):
    d = dataclasses.asdict(r)
    return d
all_runs = {"stitch": {k: dump(v) for k, v in stitch_runs.items()},
            "postcard": {k: dump(v) for k, v in postcard_runs.items()},
            "cache": {" | ".join(map(str, k)): dump(v) for k, v in cache_runs.items()},
            "voice": [dump(t.run) for t in va.turns]}
(RESULTS / "all_runs.json").write_text(json.dumps(all_runs, ensure_ascii=False, indent=1, default=str))
print("已保存：", sorted(p.name for p in RESULTS.iterdir()))
""")
md(r"""
### 資料與模型來源

| 項目 | 來源 | 授權 |
|---|---|---|
| 拼接測試照片 | [opencv/opencv_extra](https://github.com/opencv/opencv_extra/tree/4.x/testdata/stitching) testdata/stitching | OpenCV 測試資料（Apache-2.0 專案） |
| 台北 101 照片 | Wikimedia Commons，作者與出處見 `data/hw2/downloads/taipei_101/attribution.json` | CC BY-SA 3.0 等（逐張標示） |
| 主控 LLM | `qwen2.5:14b`（Alibaba Qwen） | Apache-2.0 |
| 視覺模型 | `gemma3:12b`（Google） | Gemma Terms of Use |
| TTS | Kokoro-82M v1.1-zh（hexgrad），sherpa-onnx 轉換版 | Apache-2.0 |
| TTS（比較用） | MediaTek-Research/Breeze2-VITS-onnx | 見 Hugging Face 模型頁 |
| STT | Whisper large-v3-turbo（OpenAI），faster-whisper 轉換版 | MIT |
| 中文字型 | Noto Sans CJK TC（Google / Adobe） | SIL OFL 1.1 |
""")

nb.cells = cells
nbf.write(nb, "/root/mmip_week9/hw2_multimodal_agent.ipynb")
print("written", len(cells), "cells")
