#!/usr/bin/env bash
# 用法: bash find_hccl_symlog.sh [日志目录]
# 不传目录时自动探测常见路径；按类别汇总，重复消息自动合并计数，便于粘贴。
export LANG=C

if [ "$#" -ge 1 ]; then
    LOG_DIRS=("$1")
else
    LOG_DIRS=()
    for d in "$HOME/ascend/log/run" "$HOME/ascend/log/plog" "$HOME/ascend/log" "${ASCEND_PROCESS_LOG_PATH:-}"; do
        [ -n "$d" ] && [ -d "$d" ] && LOG_DIRS+=("$d")
    done
fi

if [ "${#LOG_DIRS[@]}" -eq 0 ]; then
    echo "ERROR: 未找到日志目录，请手动传入: bash $0 <日志目录>"
    exit 1
fi

echo "扫描目录:"; for d in "${LOG_DIRS[@]}"; do echo "  $d"; done

FILES=()
while IFS= read -r f; do FILES+=("$f"); done < <(
    for d in "${LOG_DIRS[@]}"; do
        find "$d" -type f \( -name '*.log' -o -name '*.log.gz' -o -name 'plog*' \) 2>/dev/null
    done | sort -u
)
if [ "${#FILES[@]}" -eq 0 ]; then
    echo "ERROR: 目录下没有 *.log / *.log.gz / plog* 文件"; exit 1
fi
echo "日志文件数: ${#FILES[@]}"; echo

grep_one() { case "$1" in
    *.gz) zgrep -HnE "$2" "$1" 2>/dev/null ;;
    *)    grep  -aHnE "$2" "$1" 2>/dev/null ;;
esac; }

show() { # $1=标题  $2=正则
    local out
    echo "==================== $1 ===================="
    out="$(for f in "${FILES[@]}"; do grep_one "$f" "$2"; done)"
    if [ -z "$out" ]; then
        echo "(无匹配)"
    else
        echo "$out" | sed -E 's#^[^:]+:[0-9]+:##' | sort | uniq -c | sort -rn \
            | sed -E 's/^ *([0-9]+) /\1 × /'
    fi
    echo
}

show "1. 拓扑形态与对称性" \
 'CalcLevel0TopoShape|Unknown topo for level 0|default topo:|ExtractNetLayerDetails|level0Symmetric|level1Symmetric|topoInstNum|CalcLevel1Nhr|Level1Nhr|level0Topo'

show "2. GCD/打平/候选裁剪" \
 'TopoMatchTwoLevel|asymmetric|GCD=|GCD\[|d0=gcd|not divisible by d0|CalcCostCoeff uncalibrated|skip algName'

show "3. 选路结果" \
 'ReduceAutoSelector|Algo match|AicpuReduceSoleNHR|CostModelManager'

show "4. 对称内存门禁与探测结果" \
 'symmetric memory|supportSymmetricMemory|does not support symmetric|SymWin|symMem|LSA|fallback to non-symmetric|HcclCommSymWinGet|HcclCommSymWinRegister|RegisterSymmetricMem|UnregisterSymmetricMem|CheckAndSetSymmetricMemory|RefreshSymmetricMemory'

show "5. 对称内存建链准备" \
 'PrepareChannelSymMemHandles|hasSymmetricMemHandles|mergedMemHandleGroups|PrepareUserChannels'

show "6. 执行器 Orchestrate（是否真正消费对称内存）" \
 'ReduceSoleExecutor.*Orchestrate|ReduceParallelExecutor.*Orchestrate|OrchestrateLoop|symmetric memory enabled'

show "7. 引擎/模式/版本/机型" \
 'GetHcommVersion|HcommVersion|hcommVersion|CommEngine|engine\[|opMode|mainboard|isUBX|isDayu|deviceType|DEV_TYPE_950|DEV_TYPE_960'

echo "==================== 关键判定提示 ===================="
echo "注意: Level0Shape 枚举 CLOS=0, MESH_1D=1, MESH_1D_CLOS=2；日志里 level0Topo[1] 表示 MESH_1D。"
echo "A) level0Topo=MESH_1D/MESH_1D_CLOS，且 第6类 出现 'symmetric memory enabled' -> 对称内存已开启。"
echo "B) level0Topo=MESH_1D/MESH_1D_CLOS，但只有 'Orchestrate Start' 无 'symmetric memory enabled' -> 执行期 flag=false，属应开未开，查 第4类 的 ret / 版本门禁。"
echo "C) 第7类看不到 hcomm 版本或低于 9.1.0 -> 会被 RefreshSymmetricMemory 静默关闭（无 enabled / 无 does not support）。"
echo "D) level0Topo=CLOS(0) 且无 UBX/Dayu -> 对称内存属设计性关闭，符合预期。"
echo "E) 出现 'does not support symmetric memory' / 'fallback to non-symmetric' -> 窗口探测失败或 LSA 未覆盖，优先看 ret 码。"
echo "提示: hasSymmetricMemHandles[1] 只表示通信域存在已注册窗口，不代表算法消费了对称内存。"
