#!/bin/bash
# 从用例文件夹的 data/*.db（checker 任务元数据）+ run/device-N 日志 提取 ErrorCode 102 定位信息
# 用法: bash collect_c102_db.sh <用例文件夹路径>
# 只读用例文件夹，结果写到 /tmp/hccl_c102_db_<时间>/
set -u
CASE_DIR=${1:-${CASE_DIR:-}}
if [ -z "${CASE_DIR:-}" ] || [ ! -d "$CASE_DIR" ]; then
  echo "用法: bash collect_c102_db.sh <用例文件夹路径>"; exit 1
fi
OUT=${OUT:-/tmp/hccl_c102_db_$(date +%Y%m%d_%H%M%S)}; mkdir -p "$OUT"
say(){ printf '%s\n' "$*"; }
say "CASE_DIR=$CASE_DIR"; say "OUT=$OUT"
HAVE_SQLITE=0; command -v sqlite3 >/dev/null 2>&1 && HAVE_SQLITE=1

# 0) DB 列表
say; say "===== 0) data/*.db ====="
ls -la "$CASE_DIR"/data/*.db 2>/dev/null | tee "$OUT/00_dbs.txt"

# 查一个 db：表结构 + 含 notifyId=4194306 / Wait/Record / node171 的行
grep_db(){
  local db="$1"
  [ -f "$db" ] || return 0
  echo; echo "===== DB: $db ====="
  if [ "$HAVE_SQLITE" = 1 ]; then
    echo "-- tables --"; sqlite3 "$db" ".tables" 2>/dev/null
    echo "-- schema --"; sqlite3 "$db" ".schema" 2>/dev/null | head -180
    echo "-- rows: 4194306 / TaskWait / TaskRecord / node 171 --"
    sqlite3 "$db" ".dump" 2>/dev/null \
      | grep -nE "4194306|TaskWaitAICPU|TaskRecordAICPU|nodeId[^0-9]*171|,171,|'Wait'|'Record'" | head -150
  else
    echo "[sqlite3 未安装，用 strings 兜底]"
    strings "$db" 2>/dev/null | grep -nE "4194306|TaskWait|TaskRecord|Wait|Record" | head -150
  fi
}

say; say "===== 1) 任务元数据（hccl_vm_data.db + 12-09 快照）====="
{ grep_db "$CASE_DIR/data/hccl_vm_data.db"; \
  grep_db "$CASE_DIR/data/hccl_vm_data_backup_20261209_030920.db"; } | tee "$OUT/01_db.txt" | head -260

# 2) 设备侧日志：root(device-1) vs 非root(device-2/9/16)，末段 AG notify/任务序列
say; say "===== 2) 设备侧日志（root vs 非root）====="
for d in 1 2 9 16; do
  f=$(ls "$CASE_DIR"/ascend_log/host_log_0/log/run/device-$d/device-*.log 2>/dev/null | head -1)
  echo "########## device-$d  ${f##*/}"
  [ -n "$f" ] && grep -hE "4194306|notify|Record|Wait|SendRecvBatchWrite|SendRecvBatchRead|root-only|reduceRootOnly|InsTempAllGatherNHR|PostLocalCopy" "$f" 2>/dev/null | tail -120
done | tee "$OUT/02_devices.txt" | head -200

# 3) env / 拓扑（小）
say; say "===== 3) env / topo ====="
{ echo "--- env ---"; cat "$CASE_DIR"/env/env_*.json 2>/dev/null | head -60; \
  echo "--- cluster_topo_data_output.txt ---"; cat "$CASE_DIR"/data/cluster_topo_data_output.txt 2>/dev/null | head -40; } \
  | tee "$OUT/03_env_topo.txt" | head -120

say; say "===== 完成 ====="
say "结果文件：$OUT/01_db.txt 02_devices.txt 03_env_topo.txt（整包: tar czf $OUT.tgz -C $(dirname $OUT) $(basename $OUT)）"
