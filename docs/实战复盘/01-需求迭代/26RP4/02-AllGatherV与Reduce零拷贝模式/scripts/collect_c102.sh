#!/bin/bash
# 从单个用例文件夹采集 HCCL-VM Checker ErrorCode 102（跨 rank Record/Wait 卡住）定位信息
# 用法: bash collect_c102.sh <用例文件夹路径>
# 只读用例文件夹，输出写到 /tmp/hccl_c102_<时间>/，不改原文件。
set -u
CASE_DIR=${1:-${CASE_DIR:-}}
if [ -z "${CASE_DIR:-}" ] || [ ! -d "$CASE_DIR" ]; then
  echo "用法: bash collect_c102.sh <用例文件夹路径>"
  echo "例:   bash collect_c102.sh ./hccl_alogtithm_hccl_test_AICPU_TS_symmetriccostmodel_00031"
  exit 1
fi
OUT=${OUT:-/tmp/hccl_c102_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUT"
say(){ printf '%s\n' "$*"; }
say "CASE_DIR=$CASE_DIR"
say "OUT=$OUT"

# 0) 目录结构概览（确认是否有 data/、ascend_log/、tools.log、json）
say; say "===== 0) 目录结构 ====="
find "$CASE_DIR" -maxdepth 8 -type f 2>/dev/null | sed "s#$CASE_DIR/##" | head -120 | tee "$OUT/00_tree.txt"

# 1) 命中 checker / 任务图 关键字的文件
say; say "===== 1) 关键文件 ====="
find "$CASE_DIR" -type f 2>/dev/null | while read -r f; do
  grep -qE "Cross-rank Record/Wait|task_graph_generator|blockedWaitNodeCount|CheckerV3" "$f" 2>/dev/null && echo "$f"
done | tee "$OUT/01_files.txt" | head -40

# 2) ErrorCode 102 上下文（从首条 Cross-rank 起往后的 checker 输出，含 blocked wait 清单）
say; say "===== 2) ErrorCode 102 上下文 ====="
HIT=$(grep -rlE "Cross-rank Record/Wait" "$CASE_DIR" 2>/dev/null)
if [ -z "$HIT" ]; then
  say "[WARN] 未找到 'Cross-rank Record/Wait'，改为按 ErrorCode/CheckerV3 兜底"
  HIT=$(grep -rlE "ErrorCode: 102|CheckerV3.*failed|checker result:.*failed" "$CASE_DIR" 2>/dev/null)
fi
for f in $HIT; do
  echo "########## $f ##########"
  awk '/Cross-rank Record\/Wait/{p=1} p' "$f" | head -250
  echo "---- 关键行 ----"
  grep -nE "ErrorCode: 102|blockedWaitNodeCount|firstBlockedWaitNode|TaskWaitAICPU|Record|Wait|notify|node=|device=|rank=" "$f" | head -150
done | tee "$OUT/02_err102.txt" | head -260

# 3) 16 rank：root-only 直写 / 对称 / 拷贝跳过（rank 号归一后计数）
say; say "===== 3) root-only / symmetric 行为（全 rank） ====="
grep -rhoE "reduce root-only direct write enabled[^\"]*|symmetric root skips final LocalCopy|InsTempAllGatherNHR\][^\"]{0,80}" "$CASE_DIR" 2>/dev/null \
  | sed -E 's/rank\[[0-9]+\]/rank[N]/g' | sort | uniq -c | sort -rn | tee "$OUT/03_rootonly.txt" | head -40

# 4) 选路 / cost 表
say; say "===== 4) 选路 / cost ====="
grep -rhoE "the selected algo type is [A-Za-z0-9]+|\[DFX_CostTableDump\][^\"]{0,160}" "$CASE_DIR" 2>/dev/null \
  | sort -u | tee "$OUT/04_algo.txt" | head -30

# 5) 拷出可能含任务图/Record-Wait 的 json/graph/task 文件（放 OUT，便于回传）
say; say "===== 5) 拷贝任务图/checker 原始文件 ====="
find "$CASE_DIR" -type f \( -iname "*.json" -o -iname "*.graph" -o -iname "*task*" -o -iname "*checker*" -o -iname "*notify*" \) 2>/dev/null \
  | while read -r f; do cp -f "$f" "$OUT/" 2>/dev/null && echo "copied: $(basename "$f")"; done | head -60

say; say "===== 完成 ====="
say "文本：$OUT/02_err102.txt 03_rootonly.txt 04_algo.txt 00_tree.txt"
say "拷出的 json/graph：$OUT/ 下 copied 的那些"
say "整包： tar czf $OUT.tgz -C $(dirname "$OUT") $(basename "$OUT")"
