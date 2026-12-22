#!/usr/bin/env bash
# 对称内存(零拷贝)使能排查 —— 只读，聚合输出关键日志
# 用法: bash diag_sym.sh [debug/plog目录]   （不给则自动探测）
#
# 适用：AGV/Reduce 等算子“到底有没有开启零拷贝”的日志定界。
# 说明：
#   - Dec 1 及更早的包没有 “symmetric memory enabled” 日志，因此用
#     “FillChannelSymWinPeerAddrs ... GetSymWinRemoteMem success”（正向判据）
#     和门禁失败日志（反向判据）来判断。
#   - 关键日志均为 INFO/WARN/ERROR 级，开 INFO 日志即可（在 debug/plog）。
set -u

PLOG="${1:-}"
if [ -z "$PLOG" ]; then
  if [ -n "${ASCEND_PROCESS_LOG_PATH:-}" ] && [ -d "$ASCEND_PROCESS_LOG_PATH" ]; then
    if [ -d "$ASCEND_PROCESS_LOG_PATH/debug/plog" ]; then
      PLOG="$ASCEND_PROCESS_LOG_PATH/debug/plog"
    else
      PLOG="$ASCEND_PROCESS_LOG_PATH"
    fi
  elif [ -d "$HOME/ascend/log/debug/plog" ]; then
    PLOG="$HOME/ascend/log/debug/plog"
  fi
fi
if [ -z "$PLOG" ] || [ ! -d "$PLOG" ]; then
  echo "[ERROR] 找不到 plog 目录；用法: bash $0 <debug/plog目录>"
  echo "        常见: ~/ascend/log/debug/plog  或  \$ASCEND_PROCESS_LOG_PATH"
  exit 1
fi

if ls "$PLOG"/*.log >/dev/null 2>&1; then
  G() { grep -hoE "$1" "$PLOG"/*.log 2>/dev/null; }
else
  G() { grep -rhoE "$1" "$PLOG" 2>/dev/null; }
fi

echo "plog 目录: $PLOG"
echo

echo "===== 1) 引擎 / 展开模式 / 选中算法 ====="
G 'SelectMinCost: selected algName=[^,]+, engine=[A-Za-z_]+|finalMode: [0-9]+|Run start, opType=[0-9]+, opExecuteConfig=[0-9]+' \
  | sort | uniq -c | sed 's/^/  /'
echo

echo "===== 2) 对称是否真的生效(正向; 有 in/out 即已开启) ====="
out=$(G 'GetSymWinRemoteMem success, remoteRank\[[0-9]+\] (in|out)' \
  | sed -E 's/.* (in|out)$/\1/' | sort | uniq -c)
if [ -z "$out" ]; then
  echo "  <无>  → 未开启(或未走到填对端地址)"
else
  echo "$out" | sed 's/^/  /'
fi
echo

echo "===== 3) 门禁/回退失败原因(反向) ====="
out=$(G 'does not support symmetric memory|LSA team does not cover all ranks|not supported by symmetric memory|symmetric direct access is disabled|symmetric windows are inconsistent|fallback to non-symmetric' \
  | sort | uniq -c)
if [ -z "$out" ]; then
  echo "  <无>  → 未见门禁失败"
else
  echo "$out" | sed 's/^/  /'
fi
echo

echo "===== 4) AGV 注册的引擎/算法(确认是否存在 AIV 算法) ====="
G 'DFX_REGISTER_ALG_ATTRS\] name=[^,]+, opType=AllGatherV, engine=[A-Za-z_]+' \
  | sort -u | sed 's/^/  /'
echo

echo "===== 5) 回退痕迹 ====="
out=$(G 'roll back AIV|try to fallback|resource unavailable|FallbackOp' | sort | uniq -c)
if [ -z "$out" ]; then
  echo "  <无>"
else
  echo "$out" | sed 's/^/  /'
fi
echo
echo "完成。把以上整段输出贴回即可。"
