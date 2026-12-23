#!/bin/bash
# 用 Claude Code（非互動模式）測試兩個 Agent Skills。每個測試一個乾淨的工作區。
CLAUDE=/root/.vscode-server/extensions/anthropic.claude-code-2.1.353-linux-x64/resources/native-binary/claude
ROOT=/root/mmip_week9
OUT=$ROOT/results/hw3/claude_code
mkdir -p $OUT
setup() {  # $1 = 工作區名稱
  W=$ROOT/outputs/hw3/claude_code/$1; rm -rf $W; mkdir -p $W/.claude/skills $W/photos
  cp -r $ROOT/skills/document-scan $ROOT/skills/photo-collage $W/.claude/skills/
  echo $W
}
run() {  # $1 = 名稱, $2 = 工作區, $3 = prompt
  cd $2
  start=$(date +%s%N)
  timeout 900 $CLAUDE -p "$3" --model sonnet --max-turns 25 --output-format stream-json --verbose \
    --allowedTools "Skill" "Read" "Write" "Edit" "Glob" "Grep" "Bash(python:*)" "Bash(python3:*)" "Bash(ls:*)" \
    > $OUT/$1.jsonl 2> $OUT/$1.stderr
  echo "$1 exit=$? wall=$(( ($(date +%s%N) - start) / 1000000 ))ms" | tee -a $OUT/runs.log
  (cd $2 && find . -path ./.claude -prune -o -type f -newer $OUT/$1.stderr -print 2>/dev/null; ls -la) > $OUT/$1.files.txt
}
want() { [ -z "$ARGS" ] || [[ " $ARGS " == *" $1 "* ]]; }  # 不帶參數＝全部執行；帶參數＝只跑指定的測試
ARGS="$*"
[ -z "$ARGS" ] && : > $OUT/runs.log
want cc1_document_scan && { W=$(setup cc1_document_scan); cp $ROOT/data/hw3/doc_photo.jpg $W/photos/
run cc1_document_scan $W "photos/doc_photo.jpg 是我用手機斜拍的一頁報紙。請幫我整理成方向正確、乾淨的掃描檔，存成 scan.jpg 和 scan.pdf，並告訴我版面上最大的標題寫了什麼。"; }
want cc2_photo_collage && { W=$(setup cc2_photo_collage); cp $ROOT/data/hw2/stitch/boat/*.jpg $W/photos/
run cc2_photo_collage $W "幫我把 photos/ 裡的 6 張涅瓦河照片做成一張 Instagram 直式貼文用的拼貼圖，上方加上標題「聖彼得堡．涅瓦河」，存成 collage.jpg。"; }
want cc3_no_skill && { W=$(setup cc3_no_skill); cp $ROOT/data/hw2/stitch/boat/boat1.jpg $W/photos/
run cc3_no_skill $W "photos/boat1.jpg 這張照片的解析度是多少像素？只要回答數字即可。"; }
# 第 4 個測試：Skill 不適用、需要自己寫程式的任務（對照作業三的「自行撰寫」機制）
want cc4_gif && { W=$(setup cc4_gif); cp $ROOT/data/hw2/stitch/boat/*.jpg $W/photos/
run cc4_gif $W "請把 photos/ 裡的 6 張連拍照片依檔名順序當成 6 格畫面，做成一個 GIF 動畫：寬度 800 像素、每張停留 0.5 秒、無限循環，存成 boat.gif。"; }
echo ALL_DONE >> $OUT/runs.log
