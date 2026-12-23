"""產生 hw1_llm_agent.ipynb（之後再用 nbconvert 執行）。"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "mmip", "display_name": "Python (mmip)", "language": "python"}
cells = []
md = lambda s, **meta: cells.append(nbf.v4.new_markdown_cell(s.strip(), metadata=meta))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# ---------------------------------------------------------------------------
md("""
# 作業一：LLM AI Agent（ReAct + Function Calling）

多模態影像資料處理 Week 12｜Function Calling、Agent Skills、Dynamic Code Generation

| 項目 | 內容 | 對應章節 |
|---|---|---|
| 基礎（5） | 設計 5 個 Function，實際呼叫並展示回傳內容與用途 | §1 |
| 基礎（5） | 設計 2 個任務，每個任務至少用到 2 個 Function，5 個 Function 都會被用到 | §2 |
| 基礎（10） | 以 ReAct 讓 Agent 知道 5 個 Function，同一任務用兩種方式提問 | §3 |
| 進階（5） | 2 個 LLM × 3 種 Prompting 技巧，共 6 組測試並討論 | §4 |
| 進階（5） | 選定一次測試，展開說明完整 ReAct 流程 | §5 |

**實驗環境**
- LLM：本地 [Ollama](https://ollama.com)，GPU 為 Tesla V100 32GB
  - 主要模型：`qwen2.5:14b`（Alibaba，14B 參數）
  - 對照模型：`llama3.1:8b`（Meta，8B 參數）
- ReAct 迴圈為自行實作（`agent/react.py`），未使用 LangChain 等框架，以便完整記錄每一步的 Thought / Action / Observation
- 所有外部資料來源皆為免 API Key 的公開服務

**程式結構**
```
agent/
├── llm.py            # Ollama 呼叫封裝（換模型只需改參數）
├── registry.py       # Function 註冊機制：名稱、用途、參數、執行函數
├── tools_general.py  # 本作業的 5 個 Function
├── prompts.py        # 三種 system prompt：Zero-shot / Few-shot / TRIPO
└── react.py          # ReAct 迴圈與執行紀錄
```
""")

code("""
import json, re, time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import requests

from agent.llm import OllamaLLM
from agent.react import ReActAgent, print_trace
from agent.prompts import PROMPT_STYLES, zero_shot, few_shot, tripo
from agent.tools_general import (general_registry, get_weather, get_exchange_rate,
                                 calculator, search_wikipedia, get_current_time)

pd.set_option("display.max_colwidth", 80)
RESULT_DIR = Path("results/hw1"); RESULT_DIR.mkdir(parents=True, exist_ok=True)

def show(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))

# 確認 Ollama 服務與已下載的模型
print("Ollama 版本：", requests.get("http://127.0.0.1:11434/api/version").json()["version"])
for m in requests.get("http://127.0.0.1:11434/api/tags").json()["models"]:
    d = m["details"]
    print(f"  {m['name']:15s} 參數量 {d['parameter_size']:>6s}  量化 {d['quantization_level']}")
""")

# ---------------------------------------------------------------------------
md("""
## 1.（基礎 5 分）5 個 Function 的設計與呼叫

| # | Function | 用途 | 參數 | 資料來源 |
|---|---|---|---|---|
| 1 | `get_weather` | 查詢城市未來 1～7 天的天氣預報（天氣、最高/最低溫、降雨機率） | `city`, `days` | Open-Meteo（先地名轉經緯度，再查預報） |
| 2 | `get_exchange_rate` | 查詢即時匯率：1 單位 `base` 可換多少 `target` | `base`, `target` | ExchangeRate-API |
| 3 | `calculator` | 精確計算數學算式，避免 LLM 心算出錯 | `expression` | 本地，以 Python AST 白名單解析（不使用 `eval`） |
| 4 | `search_wikipedia` | 搜尋中文維基百科並回傳條目摘要（繁體） | `query` | 維基百科 API |
| 5 | `get_current_time` | 取得指定時區今天的日期、時間、星期 | `timezone` | 本地 `zoneinfo` |

設計考量：LLM 本身**不知道即時資訊**（天氣、匯率、今天日期），**算數也容易出錯**，事實性知識可能過時或幻覺。這 5 個 Function 分別補足這三類弱點：即時資料（1、2、5）、精確計算（3）、事實查詢（4）。

每個 Function 都在 `agent/registry.py` 中註冊名稱、用途說明與參數說明。§3 的 ReAct system prompt 就是由這些註冊資訊自動產生，讓 Agent 知道有哪些 Function 可用。

以下逐一實際呼叫每個 Function 並展示回傳內容。
""")

md("### 1-1 `get_weather`：查詢天氣預報\n回傳城市名稱、國家，以及每天的天氣描述、最高/最低溫（°C）與降雨機率（%）。")
code('show(get_weather(city="東京", days=3))')

md("### 1-2 `get_exchange_rate`：查詢即時匯率\n回傳 1 單位原幣可兌換的目標幣金額，以及資料更新時間。")
code('show(get_exchange_rate(base="TWD", target="JPY"))')

md("""### 1-3 `calculator`：安全的數學計算
支援四則運算、次方、括號與 `sqrt`、`round`、`log` 等函數。因為使用 AST 白名單解析而非 `eval`，所以 LLM 產生的惡意輸入（例如 `__import__('os')`）會被拒絕，錯誤訊息會回傳給 LLM 讓它修正。""")
code("""
show(calculator(expression="30000 * 4.88"))
show(calculator(expression="round(sqrt(2) * 100, 2)"))

# 安全性測試：透過註冊機制呼叫（與 Agent 實際使用的路徑相同），錯誤會被攔截並回傳文字
registry = general_registry()
ok, msg = registry.call("calculator", {"expression": "__import__('os').system('ls')"})
print("惡意輸入 → 成功？", ok, "｜回傳：", msg.splitlines()[0])
""")

md("### 1-4 `search_wikipedia`：查詢維基百科\n先以關鍵字搜尋，取最相關條目的導言摘要（自動轉為繁體），並列出其他候選條目。")
code('show(search_wikipedia(query="張忠謀"))')

md("### 1-5 `get_current_time`：取得目前日期時間\n計算年齡、倒數天數等問題都需要知道「今天」，這是 LLM 無法從訓練資料得知的。")
code('show(get_current_time(timezone="Asia/Taipei"))\nshow(get_current_time(timezone="Asia/Tokyo"))')

# ---------------------------------------------------------------------------
md("""
## 2.（基礎 5 分）任務設計

設計 2 個任務，每個任務都需要串接 **3 個** Function，兩個任務合計涵蓋全部 5 個 Function。

| 任務 | 情境 | 預期的 Function 串接 |
|---|---|---|
| **任務 A：旅遊準備** | 下週去東京，查天氣並把 30,000 新台幣換算成日圓 | `get_weather` → `get_exchange_rate` → `calculator` |
| **任務 B：人物年齡** | 查詢張忠謀（台積電創辦人）今年幾歲 | `search_wikipedia` → `get_current_time` → `calculator` |

兩個任務的難點不同：
- 任務 A：兩個工具彼此獨立（天氣、匯率），Agent 要能分辨需要**兩類**資訊，並把匯率結果再送進計算機。
- 任務 B：工具之間**有依賴關係**。要先從百科取得出生日期，再取得今天日期，最後計算。如果問題只說「台積電創辦人」，還得先查出是誰，屬於多跳推理（multi-hop）。

為了自動評分，以下直接呼叫工具算出「標準答案」：任務 A 用即時匯率計算，任務 B 用出生日期計算。
""")
code("""
TASK_TOOLS = {
    "A": {"get_weather", "get_exchange_rate", "calculator"},
    "B": {"search_wikipedia", "get_current_time", "calculator"},
}
covered = TASK_TOOLS["A"] | TASK_TOOLS["B"]
print("兩個任務合計使用的 Function：", sorted(covered))
print("是否涵蓋全部 5 個 Function：", covered == set(registry.names()))

# 標準答案（Ground Truth）
RATE_TWD_JPY = get_exchange_rate("TWD", "JPY")["rate"]
GT_A_JPY = 30000 * RATE_TWD_JPY
today = get_current_time()["date"]
y, m, d = map(int, today.split("-"))
GT_B_AGE = y - 1931 - ((m, d) < (7, 10))     # 張忠謀生於 1931-07-10（維基百科）
print(f"任務 A 標準答案：30000 TWD × {RATE_TWD_JPY} = {GT_A_JPY:,.0f} JPY")
print(f"任務 B 標準答案：今天 {today}，張忠謀 {GT_B_AGE} 歲")
""")

# ---------------------------------------------------------------------------
md("""
## 3.（基礎 10 分）基於 ReAct 的 AI Agent

### 3-1 ReAct 迴圈的實作
ReAct（Yao et al., 2022）讓 LLM 交錯產生**推理（Thought）**與**行動（Action）**，並根據環境回饋的**觀察（Observation）**調整下一步。本作業的迴圈（`agent/react.py`）如下：

```
messages = [system_prompt（含 5 個 Function 說明）, 使用者問題]
for step in 1..max_steps:
    輸出 = LLM(messages, stop=["Observation:"])     # 讓 LLM 寫完 Action Input 就停下
    解析 Thought / Action / Action Input 或 Final Answer
    若為 Final Answer → 結束
    否則執行對應 Function → 結果當作 "Observation: ..." 放回 messages
    若格式錯誤或 Function 出錯 → 錯誤訊息也當作 Observation，讓 LLM 自我修正
```

兩個關鍵設計：
1. **停止序列（stop sequence）**：遇到 `Observation:` 就強制停止生成，避免 LLM 自己編造工具結果（幻覺）。
2. **錯誤回饋**：JSON 格式錯誤、參數錯誤、工具例外都不會讓程式中斷，而是回報給 LLM。這正是 ReAct 能夠「處理例外」的地方。

### 3-2 讓系統知道有 5 個 Function
下面是實際送給 LLM 的 system prompt（Zero-shot 版本）。其中「可用工具」一段由註冊資訊自動產生，列出 5 個 Function 的名稱、用途與參數。
""")
code("""
llm_main = OllamaLLM("qwen2.5:14b")
print(f"模型載入耗時：{llm_main.warmup():.1f}s（之後的實驗不含載入時間）\\n")
print(zero_shot(registry))
""")

md("""
### 3-3 同一個任務、兩種提問方式

| 編號 | 提問方式 | 問題 |
|---|---|---|
| A1 | 明確：指定要查什麼 | 我下週要去東京玩，請幫我查東京未來 3 天的天氣，另外我準備了 30000 元新台幣，依照目前匯率大約可以換多少日圓？ |
| A2 | 口語、隱含：沒提「天氣」「匯率」 | 下禮拜要飛東京，該帶厚外套還是雨傘？身上三萬台幣夠換多少日幣？ |
| B1 | 明確：指定資料來源與步驟 | 請查維基百科確認張忠謀的出生日期，再依照今天的日期計算他今年幾歲。 |
| B2 | 簡短、多跳：沒說人名 | 台積電創辦人現在幾歲了？ |

明確版本幾乎直接告訴 Agent 要用哪些工具。口語版本則要 Agent 自己推論：「帶外套還是雨傘」→ 需要天氣；「三萬」→ 30000；「台積電創辦人」→ 先查出是張忠謀。以下使用 `qwen2.5:14b` 搭配 Zero-shot prompt 依序執行。
""")
code("""
QUESTIONS = {
    "A1": "我下週要去東京玩，請幫我查東京未來 3 天的天氣，另外我準備了 30000 元新台幣，依照目前匯率大約可以換多少日圓？",
    "A2": "下禮拜要飛東京，該帶厚外套還是雨傘？身上三萬台幣夠換多少日幣？",
    "B1": "請查維基百科確認張忠謀的出生日期，再依照今天的日期計算他今年幾歲。",
    "B2": "台積電創辦人現在幾歲了？",
}

def numbers_in(text):
    \"\"\"取出文字中的所有數字（支援千分位與「萬」）。\"\"\"
    out = []
    for num, wan in re.findall(r"(\\d[\\d,]*(?:\\.\\d+)?)\\s*(萬)?", text or ""):
        v = float(num.replace(",", ""))
        out.append(v * 10000 if wan else v)
    return out

def evaluate(task_id, r):
    \"\"\"自動評分：答案是否正確、是否用到任務需要的工具。\"\"\"
    ans = r.final_answer or ""
    if task_id.startswith("A"):
        amount_ok = any(abs(v - GT_A_JPY) / GT_A_JPY < 0.015 for v in numbers_in(ans))
        weather_ok = bool(re.search(r"°|度|雨|晴|雲|陰|雪", ans))
        correct = amount_ok and weather_ok
    else:
        correct = str(GT_B_AGE) in ans
    used = set(r.tools_used)
    return {
        "任務": task_id, "模型": r.model, "Prompt": r.prompt_style,
        "完成": r.finished, "答案正確": correct,
        "用到所需工具": TASK_TOOLS[task_id[0]] <= used,
        "步數": len(r.steps), "工具呼叫": len(r.tools_used),
        "格式錯誤": r.format_errors, "工具錯誤": r.tool_errors,
        "耗時(s)": round(r.seconds, 1), "總token": r.total_tokens,
        "最終回答": ans,
    }

agent_zs = ReActAgent(llm_main, registry, zero_shot(registry), "zero_shot")
basic_runs = {}
""")

for qid in ["A1", "A2", "B1", "B2"]:
    md(f"#### {qid}")
    code(f'basic_runs["{qid}"] = agent_zs.run(QUESTIONS["{qid}"])')

md("#### 兩種提問方式的比較")
code("""
basic_df = pd.DataFrame([evaluate(k, r) for k, r in basic_runs.items()])
basic_df[["任務", "完成", "答案正確", "用到所需工具", "步數", "格式錯誤", "工具錯誤", "耗時(s)", "總token"]]
""")
md("（討論待補）", placeholder="disc_sec3")

# ---------------------------------------------------------------------------
md("""
## 4.（進階 5 分）2 個 LLM × 3 種 Prompting 技巧

### 4-1 三種 Prompting 技巧

| 技巧 | 設計 | 預期效果 |
|---|---|---|
| **Zero-shot** | 只說明 ReAct 格式與工具清單（即 §3 使用的版本） | 基準線 |
| **Few-shot** | Zero-shot 加上一段完整示範軌跡（台南溫差，與測試任務無關，避免洩題） | 讓模型照範例學會格式與「計算要用工具」 |
| **TRIPO** | 依課程第 20 頁的架構，分為任務、角色、互動、參數、輸出五段，並明訂規則（例如計算必須用 calculator、需要今天日期必須呼叫 get_current_time、對象不明確先查清楚） | 用明確規則約束行為 |

以下印出 Few-shot 多加的示範，以及 TRIPO 的完整 prompt：
""")
code("""
fs, zs = few_shot(registry), zero_shot(registry)
print("【Few-shot 比 Zero-shot 多出的內容】")
print(fs[fs.find("## 示範"):fs.rfind("請用繁體中文回答")])
print("=" * 80, "\\n【TRIPO prompt】")
print(tripo(registry))
""")

md("""
### 4-2 六組實驗
2 個模型 × 3 種 prompt＝**6 組設定**，每組都跑 §3 的 4 個問題（A1、A2、B1、B2），共 24 次執行。所有設定都用 `temperature=0`、`seed=42`，盡量讓結果可以重現；計時不含模型載入時間。每一步的 LLM 輸出上限為 1024 tokens（`num_predict`）：測試時 llama3.1 曾經陷入重複生成、停不下來，因此加上這個保護。若 LLM 呼叫失敗，該次執行記為未完成，不會中斷整個實驗。

評分方式（`evaluate` 函數）：
- 任務 A 答對：最終回答中有一個金額和標準答案差距 < 1.5%，而且有提到天氣
- 任務 B 答對：最終回答包含正確年齡
""")
code("""
MODELS = ["qwen2.5:14b", "llama3.1:8b"]
grid_runs = []
for model in MODELS:
    llm = OllamaLLM(model)
    llm.warmup()
    for style, build_prompt in PROMPT_STYLES.items():
        agent = ReActAgent(llm, registry, build_prompt(registry), style)
        for qid, q in QUESTIONS.items():
            r = agent.run(q, verbose=False)
            row = evaluate(qid, r)
            grid_runs.append((qid, r, row))
            print(f"{model:12s} {style:9s} {qid}  正確={row['答案正確']!s:5s} 步數={row['步數']} "
                  f"格式錯誤={row['格式錯誤']} 耗時={row['耗時(s)']:5.1f}s  工具={r.tools_used}")

grid_df = pd.DataFrame([row for _, _, row in grid_runs])
grid_df.to_csv(RESULT_DIR / "grid_results.csv", index=False)
(RESULT_DIR / "grid_runs.json").write_text(json.dumps(
    [{"task": qid, **asdict(r)} for qid, r, _ in grid_runs], ensure_ascii=False, indent=1))
""")

md("#### 六組設定的彙總")
code("""
summary = (grid_df.groupby(["模型", "Prompt"], sort=False)
           .agg(正確率=("答案正確", "mean"), 完成率=("完成", "mean"),
                用到所需工具=("用到所需工具", "mean"), 平均步數=("步數", "mean"),
                格式錯誤=("格式錯誤", "sum"), 工具錯誤=("工具錯誤", "sum"),
                平均耗時s=("耗時(s)", "mean"), 平均token=("總token", "mean"))
           .round(2))
summary["正確率"] = (summary["正確率"] * 100).map("{:.0f}%".format)
summary["完成率"] = (summary["完成率"] * 100).map("{:.0f}%".format)
summary["用到所需工具"] = (summary["用到所需工具"] * 100).map("{:.0f}%".format)
summary
""")
md("#### 每一次執行的明細")
code("""
pivot = grid_df.pivot_table(index=["模型", "Prompt"], columns="任務", values="答案正確",
                            aggfunc="first", sort=False).replace({True: "✔", False: "✘"})
display(pivot)
grid_df[["模型", "Prompt", "任務", "答案正確", "步數", "格式錯誤", "工具錯誤", "耗時(s)", "最終回答"]]
""")
md("（討論待補）", placeholder="disc_sec4")

# ---------------------------------------------------------------------------
md("""
## 5.（進階 5 分）展開一次完整的 ReAct 流程

從 24 次執行中，依固定規則挑選：**答對的執行當中，步數最多的那一次**（同步數取第一筆）。步數多代表 Agent 經歷較多輪推理與修正，最能展現 ReAct 的運作。

下面列出每一步的 Thought、Action、Observation，以及當下可選的動作（5 個 Function 或 Final Answer）、耗時與 token 用量。
""")
code("""
candidates = [(qid, r) for qid, r, row in grid_runs if row["答案正確"]]
chosen_qid, chosen = max(candidates, key=lambda x: len(x[1].steps))
print(f"選定：任務 {chosen_qid}｜{chosen.model}｜{chosen.prompt_style}｜共 {len(chosen.steps)} 步\\n")
print_trace(chosen)
""")
md("（逐步分析待補）", placeholder="disc_sec5")

md("## 6. 結論", )
md("（結論待補）", placeholder="disc_sec6")

nb.cells = cells
nbf.write(nb, "/root/mmip_week9/hw1_llm_agent.ipynb")
print("written", len(cells), "cells")
