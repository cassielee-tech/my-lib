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

show "4. 对称内存门禁与探测" \
 'symmetric memory|supportSymmetricMemory|SymWin|symMem|LSA|fallback to non-symmetric|HcclCommSymWinGet|CheckAndSetSymmetricMemory|RefreshSymmetricMemory'

show "5. 引擎/模式/版本/机型" \
 'GetHcommVersion|hcommVersion|CommEngine|engine\[|opMode|mainboard|isDayu|deviceType|960'

echo "==================== 关键判定提示 ===================="
echo "A) 出现 'Unknown topo for level 0 ... default topo:..CLOS' 或 level0Topo 非 MESH_1D/MESH_1D_CLOS -> 对称内存属设计性关闭，符合预期。"
echo "B) 出现 'symmetric memory enabled' -> 对称内存已开启。"
echo "C) 既非 A 也非 B，且出现 'does not support symmetric memory' / 'fallback to non-symmetric' -> 探测失败或 LSA 未覆盖，需看返回码与设备类型。"
