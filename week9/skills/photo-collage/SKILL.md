---
name: photo-collage
description: 把多張照片排版成一張拼貼圖（collage），可選格狀、一大多小（mosaic）、底片條（strip）三種版型，內建 Instagram 貼文、限時動態、明信片、A4 等常用尺寸，可加標題與每張照片的說明文字（支援中文）。當使用者要把多張照片「排在一起」「做成一張圖」「做成社群貼文」「前後對照」「九宮格」時使用。不會改變照片內容，也不做拼接（stitching）。
---

# Photo Collage（多張照片排版）

## 何時使用
- 使用者有 2 張以上的照片，想**並排、排版成一張圖**：社群貼文、旅遊回顧、前後對照、作品集。
- 需要固定的輸出尺寸（例如 Instagram 直式 1080×1350）。

## 不適用
- 把**有重疊的連拍照片接成全景圖** → 那是影像拼接（stitching），不是拼貼。
- 單張照片的裁切、調色、加文字 → 用一般的影像編修工具。
- 動畫、影片 → 本 Skill 只輸出靜態圖片。

## 使用方式
```bash
python scripts/make_collage.py <圖片1> <圖片2> ... | <資料夾>  --out <輸出.jpg>
       [--layout grid|mosaic|strip] [--preset <尺寸名稱>] [--size WxH]
       [--title "標題"] [--captions "說明1|說明2|..."]
       [--gutter 12] [--bg "#ffffff"] [--fit cover|contain] [--anchor center|top] [--vertical]
```
- 執行後在 stdout 印出 JSON（輸出路徑、尺寸、使用的照片）。
- 版型：
  - `grid`（預設）：等大格子，自動決定列數與欄數。
  - `mosaic`：**第一張**放大當主圖，其餘照片排在旁邊；要強調某張照片時，把它放在第一個。
  - `strip`：排成一列（`--vertical` 改成一欄），適合呈現「順序」或「前後對照」。
- 尺寸：`--preset` 的可用名稱與適用場合見 `references/presets.md`；也可以用 `--size 1600x900` 自訂。
- `--fit cover`（預設）裁切照片以填滿格子；需要完整保留照片內容時用 `--fit contain`，例如文件、截圖。直式照片中的主體在上方時（高樓、人像），加上 `--anchor top`。
- 中文字型已隨附在 `assets/`，標題與說明可以直接使用中文。

## 建議流程
1. 決定用途 → 從 `references/presets.md` 選尺寸與版型。
2. 執行 `make_collage.py`。
3. 檢查輸出：照片順序、說明文字是否對應正確。
