# 尺寸預設與版型建議

| `--preset` | 尺寸（px） | 用途 | 建議版型 |
|---|---|---|---|
| `instagram_square` | 1080 × 1080 | IG／FB 方形貼文（預設） | `grid`（4、9 張最整齊） |
| `instagram_portrait` | 1080 × 1350 | IG 直式貼文（4:5，在動態牆上佔最大面積） | `grid`、`mosaic` |
| `story` | 1080 × 1920 | IG／FB 限時動態、Reels 封面（9:16） | `strip --vertical`、`mosaic` |
| `postcard` | 1800 × 1200 | 明信片（6×4 吋，300 dpi） | `mosaic` |
| `a4` | 2480 × 3508 | A4 直式列印（300 dpi） | `grid` |
| `banner` | 1920 × 640 | 網站橫幅、YouTube 頻道橫幅 | `strip` |

## 排版小技巧
- **張數與版型**：2 張用 `strip`（前後對照）；3 張用 `mosaic`；4、6、9 張用 `grid`。
- **主角優先**：`mosaic` 的第一張是主圖，放最有代表性的照片。
- **深色背景**（`--bg "#1a1a1a"`）適合夜景與風景；白色背景適合文件與商品。
- **文件類圖片**請用 `--fit contain`，避免重要內容被裁掉。
