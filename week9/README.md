# MMIP Week 9：Function Calling、Agent Skills、Dynamic Code Generation

三份作業都在本機執行：LLM 用 Ollama（qwen2.5:14b、llama3.1:8b、gemma3:12b），語音模型放在本機的 `/root/models/`。模型和中間產物太大，所以沒有放上 GitHub。三份 Notebook 都已經執行過，所有輸出（包括圖片和音訊）都存在 `.ipynb` 裡，直接打開就能看到結果。

## 資料夾總覽

```text
week9/
├─ hw1_llm_agent.ipynb          作業一：5 個 Function＋ReAct、2 模型 × 3 種 Prompt
├─ hw2_multimodal_agent.ipynb   作業二：影像 Function、Image Stitching、上網找圖、快取、TTS／STT
├─ hw3_skills_codegen.ipynb     作業三：2 個 Agent Skill、自行撰寫程式碼、可驗證的 ReAct 決策
├─ agent/        三份作業共用的 Agent 套件（ReAct 迴圈、11 個 Function、Skill 載入、write_code、驗收員）
├─ skills/       作業三的 2 個 Agent Skill（document-scan、photo-collage），格式與 Claude Code 相同
├─ data/         測試資料（OpenCV 拼接測試照片、Wikimedia Commons 照片＋授權資訊、合成語音、合成文件照片）
├─ results/      每份作業的產生腳本（build_*.py）、填討論腳本（fill_discussion_*.py）、執行紀錄（json／csv）
│  └─ hw3/claude_code/   Claude Code 測試 Skill 的原始紀錄（stream-json）
└─ assets/fonts/ 中文字型（未上傳，見下方說明）
```

只留在本機（見 `.gitignore`）：`outputs/`（Agent 產生的中間檔）、快取資料庫 `*.sqlite`、中文字型、模型檔。

## 執行環境

- Python 套件：見 [requirements.txt](requirements.txt)。Jupyter kernel 名稱是 `mmip`。
- Ollama：`ollama pull qwen2.5:14b llama3.1:8b gemma3:12b`
- 語音模型（作業二 §5）：Kokoro-82M v1.1-zh（sherpa-onnx）、Whisper large-v3-turbo，路徑設定在 [agent/paths.py](agent/paths.py) 的 `MODEL_DIR`
- 中文字型：`skills/photo-collage/assets/` 裡有一份 Noto Sans CJK TC。執行作業二之前，請先複製一份到 `assets/fonts/`：
  ```bash
  cp skills/photo-collage/assets/NotoSansCJKtc-Regular.otf assets/fonts/
  ```
- 重新產生並執行 Notebook（以作業三為例）：
  ```bash
  python results/hw3/build_hw3.py
  jupyter nbconvert --to notebook --execute --inplace hw3_skills_codegen.ipynb --ExecutePreprocessor.kernel_name=mmip --ExecutePreprocessor.timeout=3600
  python results/hw3/fill_discussion_hw3.py   # 討論段落是依照當次輸出撰寫的，重新執行後內容可能需要調整
  ```

---

# HW1：LLM AI Agent（ReAct ＋ Function Calling）

**交付檔案**：[hw1_llm_agent.ipynb](hw1_llm_agent.ipynb)，紀錄在 [results/hw1/](results/hw1/)

**做了什麼**
- 5 個 Function：`get_weather`、`get_exchange_rate`、`calculator`、`search_wikipedia`、`get_current_time`。全部使用免 API Key 的公開服務。
- 2 個任務，每個串接 3 個 Function：任務 A 是東京天氣＋換匯，任務 B 是查張忠謀今年幾歲。兩個任務合起來用到全部 5 個 Function。
- ReAct 迴圈是自己寫的，同一個任務各用「明確」和「口語」兩種方式提問。
- 進階：2 個模型（qwen2.5:14b、llama3.1:8b）× 3 種 Prompt（Zero-shot、Few-shot、TRIPO），共 6 組、24 次執行；另外逐步展開一次完整的 ReAct 流程。

**結果**

| 模型 | Zero-shot | Few-shot | TRIPO |
|---|---|---|---|
| qwen2.5:14b | 4/4 | 4/4 | 4/4 |
| llama3.1:8b | 0/4 | 1/4 | 1/4 |

28 次執行都沒有格式錯誤。

**重點發現**
- 模型能力的影響遠大於 Prompt 技巧。llama 的錯誤不是格式問題，而是推理出錯：漏掉子任務、心算錯一個數量級、把魏哲家當成台積電創辦人。
- 對弱模型，TRIPO 讓「用到所需工具」的比例從 25% 提高到 75%，但正確率沒有跟著提高。對強模型，Prompt 技巧影響的主要是成本：Few-shot 的 token 多約 35%。TRIPO 則讓回答附上數字的來源。
- 口語提問（B2「台積電創辦人現在幾歲？」）需要多跳推理。qwen 讀到 Observation 中的魏哲家條目後，會自己修正去查張忠謀，這就是 ReAct 的 *act to reason*。

---

# HW2：多模態 AI Agent

**交付檔案**：[hw2_multimodal_agent.ipynb](hw2_multimodal_agent.ipynb)，紀錄在 [results/hw2/](results/hw2/)

**架構**：主控大腦是純文字的 qwen2.5:14b，靠工具處理其他模態：
- 看圖：gemma3:12b
- 拼接、編修：OpenCV、Pillow
- 找圖：Wikimedia Commons
- 語音：TTS 用 Kokoro，STT 用 Whisper

全部在本機執行。Function 從 5 個擴充到 11 個。

**結果**

| 項目 | 結果 |
|---|---|
| 3 個影像 Function | `stitch_images`、`edit_image`（7 種操作）、`describe_image`，都實際呼叫過 |
| Image Stitching（8 個 Function） | 5 題達成 4 題。S3 失敗：VLM 把古蹟的中文名稱寫錯，加上維基百科限流，最後用完步數 |
| 第 9 個 Function＋旅遊明信片 | `fetch_images` 附授權資訊。兩種問法都做出台北 101 明信片，天氣數字也都正確 |
| 快取（進階） | 同一個問題第二次問，時間從 13～34 秒降到 0.03 秒以下（快約 1,100～1,350 倍）。換句話說再問，工具快取仍能省下最多約 35% 的時間。6 項正確性驗證全部通過 |
| TTS＋STT（進階） | 4 輪語音對話都是先聽再念，也記得上一輪產生的檔案。第 4 輪沒有查匯率就直接回答（誤差 6%） |

**重點發現**
- LLM 不一定要看得見。代價是 VLM 的錯誤會往下游傳遞，主控 LLM 無法自行驗證。
- 工具介面要為 LLM 設計：簡短的檔名、標明「今天／明天」、一次比較多張照片。這些修正都來自 ReAct 軌跡中實際發生的失敗。
- 規則寫在 Prompt 裡，模型常會忘記；寫成程式檢查才可靠。例如「回答前要念出來」，加上檢查器後 4 輪全部遵守。
- temperature 0 也不保證每次輸出一樣。快取讓結果可以重現。

---

# HW3：Agent Skills ＋ 自行撰寫程式碼

**交付檔案**：[hw3_skills_codegen.ipynb](hw3_skills_codegen.ipynb)，紀錄在 [results/hw3/](results/hw3/)，2 個 Skill 在 [skills/](skills/)

**做了什麼**
- **2 個 Skill**：`document-scan`（把斜拍的文件整理成掃描檔／PDF）、`photo-collage`（把多張照片排版成一張）。格式和 Claude Code 的 Skill 相同，採漸進式揭露：平常只佔 264 tokens，5,742 tokens 的腳本原始碼永遠不會進入 context。
- **用 Claude Code 測試**：4 題全部判斷正確。2 題觸發了正確的 Skill；1 題不需要 Skill，沒有觸發；做 GIF 那題沒有 Skill 可用，Claude Code 自己寫程式，一次做對。
- **自行撰寫程式碼**：`write_code` 會先做靜態檢查，在子行程中執行，再量測輸出檔的規格。
- **讓決策可以被驗證的三個機制**：
  - 每一步都要宣告「決策：Function／Skill／自行撰寫」，宣告和實際動作必須一致。
  - 寫程式之前，必須先確認每個 Skill 都做不到。
  - 驗收員：由 LLM 把需求抽成規格，再由程式量測輸出檔並比對。

**結果（每題 3 次，以獨立檢查判定）**

| 任務 | 用到的選項 | 達成 |
|---|---|---|
| K1 文件掃描 | Skill＋Function | 3/3（拿掉 Skill 的對照組失敗，而且謊稱已經轉正） |
| G1 做 GIF | 自行撰寫 | **1/3** |
| G2 主色分析 | 自行撰寫 | 3/3（和我另外跑的 k-means 比，顏色差距只有 1.7/441） |
| M1 混合任務 | Skill＋Function＋自行撰寫 | 3/3 |

- 每一步宣告的決策和實際動作都一致（94/94）。另外有 18 次不合規的動作，在執行前就被擋下。

**重點發現**
- Skill 讓 Agent 用更少的步數做對任務。K1 有 Skill 時用 18k tokens，沒有 Skill 時用 31k tokens，結果還是錯的。
- 自己寫程式的 Agent，最大的風險是「做錯了還說做對」。拿掉檢查機制後，Agent 把 3888 寬的 GIF 回報成「寬 800」。真正有效的防線是讓程式量測輸出，而不是讓 LLM 自我檢查。
- G1 失敗的原因：
  - 同一段錯誤的程式連續執行了 17 次，最後用完步數。
  - 用 matplotlib 做出的 GIF 是 640×480；驗收退回 2 次後到了上限，就被放行了。

