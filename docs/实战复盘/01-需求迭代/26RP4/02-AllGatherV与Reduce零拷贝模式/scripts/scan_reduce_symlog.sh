#!/usr/bin/env bash
# 用法: bash scan_reduce_symlog.sh [日志目录或文件] [rank]
# 不传目录时自动探测常见路径；按类别汇总，重复消息合并计数，便于粘贴。
# INFO 级别即可；如需第3段24项选路详情完整，可加 HCCL_DEBUG_CONFIG=ALG。
export LANG=C
set -uo pipefail

TARGET="${1:-}"
RANK="${2:-}"

if [ -n "$TARGET" ]; then
    if [ -f "$TARGET" ]; then
        FILES=("$TARGET")
    elif [ -d "$TARGET" ]; then
        LOG_DIRS=("$TARGET")
    else
        echo "ERROR: 路径不存在: $TARGET"; exit 1
    fi
else
    LOG_DIRS=()
    for d in "$HOME/ascend/log/run" "$HOME/ascend/log/plog" "$HOME/ascend/log" "${ASCEND_PROCESS_LOG_PATH:-}"; do
        [ -n "$d" ] && [ -d "$d" ] && LOG_DIRS+=("$d")
    done
fi

if [ -z "${FILES+x}" ]; then
    FILES=()
    [ "${#LOG_DIRS[@]}" -gt 0 ] || { echo "ERROR: 未找到日志目录，请手动传入: bash $0 <日志目录>"; exit 1; }
    echo "扫描目录:"; for d in "${LOG_DIRS[@]}"; do echo "  $d"; done
    while IFS= read -r f; do FILES+=("$f"); done < <(
        for d in "${LOG_DIRS[@]}"; do
            find "$d" -type f \( -name '*.log' -o -name '*.log.gz' -o -name 'plog*' \) 2>/dev/null
        done | sort -u
    )
fi

if [ "${#FILES[@]}" -eq 0 ]; then
    echo "ERROR: 没有 *.log / *.log.gz / plog* 文件"; exit 1
fi
echo "日志文件数: ${#FILES[@]}"
[ -n "$RANK" ] && echo "RANK 侧重: $RANK"
echo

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
 'CalcLevel0TopoShape|Unknown topo for level 0|default topo:|ExtractNetLayerDetails|level0Symmetric|level1Symmetric|topoInstNum|CalcLevel1Nhr|Level1Nhr|level0Topo|level0PcieMix'

show "2. 选路结果(算法/引擎/root/拓扑)" \
 'ReduceAutoSelector|Algo match|SelectMinCost: selected algName|\[SelectorEngine\].*(selected algo type|The opExecuteConfig)|op\[Reduce\].*algName\[.*root\['

show "3. 对称内存门禁与窗口探测" \
 'symmetric memory|supportSymmetricMemory|CheckAndSetSymmetricMemory|RefreshSymmetricMemory|HcclCommSymWinGet|SymWin|symMem|LSA|fallback to non-symmetric'

show "4. 对称内存是否开启(旧构建可能无此日志)" \
 'symmetric memory enabled'

show "5. ReduceNHR root-only 直写/回拷/寻址报错(仅 root rank 打印)" \
 '\[ReduceNHR\].*(symmetric root|remote root output addr is null)|FillChannelSymWinPeerAddrs'

show "6. 引擎/模式/机型" \
 'CommEngine|engine\[|opMode|mainboard|CheckDayuMainboard|isDayu|deviceType|CalcIsUBX|isUBX|level0MeshType'

show "7. 版本/环境门禁线索(常被静默挡掉，重点看)" \
 'GetHcommVersion|hcommVersion|ST_HCOMM_VERSION|CANN_VERSION|HcclCommInitClusterInfo|HcclCommInit|HCCL_ALG not parsed|Init.*EnvVarParam|HcclGetVersion|cann-9\.|cann-8\.'

show "8. 相关错误" \
 '(HCCL_ERROR|ERROR).*(ReduceNHR|CheckAndSetSymmetricMemory|sym|ReduceSole)'

if [ -n "$RANK" ]; then
    echo "==================== 9. rank[$RANK] 专属 ===================="
    { for f in "${FILES[@]}"; do
        case "$f" in
            *.gz) zgrep -HnE "userRank\[$RANK\]|rank\[$RANK\]|localRank\[$RANK\]|Rank \[$RANK\]" "$f" 2>/dev/null ;;
            *)    grep  -aHnE "userRank\[$RANK\]|rank\[$RANK\]|localRank\[$RANK\]|Rank \[$RANK\]" "$f" 2>/dev/null ;;
        esac
    done; } | sed -E 's#^[^:]+:[0-9]+:##' | sort | uniq -c | sort -rn | sed -E 's/^ *([0-9]+) /\1 × /'
    echo
fi

echo "==================== 关键判定提示 ===================="
echo "A) 出现 'Unknown topo for level 0 ... default topo:..CLOS' 或 level0Topo 非 MESH_1D([1])/MESH_1D_CLOS([2]) -> 对称内存属设计性关闭，符合预期。"
echo "B) 出现 'symmetric memory enabled' -> 对称内存已开启（注意：12-02 之后的版本才有此日志，旧构建缺失不代表未开启）。"
echo "C) 出现 'output ... does not support symmetric memory' -> 该 rank 的 recvBuf 未注册/探测失败。"
echo "D) 既非 A 也非 B，且出现 'fallback to non-symmetric' -> 探测失败或 LSA 未覆盖，需看返回码与设备类型。"
echo "E) 完全没有 'CheckAndSetSymmetricMemory' 探测日志，也没有 'FillChannelSymWinPeerAddrs' -> 执行器里 supportSymmetricMemory=false；"
echo "   多半是 RefreshSymmetricMemory 的版本门禁静默置假（GetHcommVersion()<9.1.0 或非 OPBASE），重点看第7段。"
echo "F) 判断是否 root 相关：root 不参与任何对称内存判定；第5段 'symmetric root ...' 是 root-only（非 root rank 本就不打印）。"
echo "   请用同拓扑分别跑 root=0 与 root=7 对比，若两者都无 FillChannelSymWinPeerAddrs 则与 root 无关。"
echo "G) HCCL-VM 仿真需设置 ST_HCOMM_VERSION（如 90300），否则版本门禁会把对称内存静默关掉。"
