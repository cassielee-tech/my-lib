#!/bin/bash
# 3-level topology validation for AicpuReduceSequenceNHRAicpuReduceNHR.
#
# Usage (single node):
#   bash run_reduce_3level_validation.sh
#
# Usage (multi-node, e.g. 2 superpods x 2 servers x 8 cards = 32 ranks):
#   NP_TOTAL=32 NP_PER_NODE=8 HOSTFILE=/path/to/hostfile_32p \
#     bash run_reduce_3level_validation.sh
#
# Multi-node prerequisites:
#   - hostfile format (MPICH): "<node_ip>:<processes_per_node>" per line, no "slots="
#   - every node has the same CANN installation path and this script directory
#     (including run_hccl_test.sh, executable)
#   - passwordless ssh from the launch node to all peer nodes
#
# Optional env:
#   CANN_ENV=/usr/local/Ascend/cann/set_env.sh
#   HCCL_TEST_BIN=$ASCEND_HOME_PATH/tools/hccl_test/bin
#   MPI_BIN=/usr/local/mpich/bin/mpirun
#   MPI_LIB_DIR=/usr/local/mpich/lib
#   NP_TOTAL=32 NP_PER_NODE=8 CARDS_PER_NODE=8
#   EXPECT_TOPO_LEVEL=3
#   FORCE_ALGO='reduce:sequence{nhraicpureduce,nhr}'
#   CASE_TIMEOUT=120 BUDGET=900
#   ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
fail() { log "FATAL: $*"; exit 2; }

# -------- locate CANN --------
if [[ -z "${CANN_ENV:-}" ]]; then
  for c in \
    /usr/local/Ascend/cann/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/cann-9.3.0/../cann/set_env.sh; do
    if [[ -f "$c" ]]; then CANN_ENV="$c"; break; fi
  done
fi
[[ -n "${CANN_ENV:-}" && -f "$CANN_ENV" ]] || fail "CANN_ENV not found; set CANN_ENV=/path/to/cann/set_env.sh"
# shellcheck disable=SC1090
source "$CANN_ENV"
[[ -n "${ASCEND_HOME_PATH:-}" ]] || fail "ASCEND_HOME_PATH empty after source $CANN_ENV"
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/aarch64-linux/devlib:${LD_LIBRARY_PATH:-}"

HCCL_TEST_BIN=${HCCL_TEST_BIN:-${ASCEND_HOME_PATH}/tools/hccl_test/bin}
[[ -x "${HCCL_TEST_BIN}/reduce_test" ]] || fail "reduce_test not found: ${HCCL_TEST_BIN}/reduce_test"

if [[ -z "${MPI_BIN:-}" ]]; then
  for c in /usr/local/mpich/bin/mpirun /usr/local/bin/mpirun /usr/bin/mpirun "$(command -v mpirun 2>/dev/null || true)"; do
    if [[ -n "$c" && -x "$c" ]]; then MPI_BIN="$c"; break; fi
  done
fi
[[ -n "${MPI_BIN:-}" && -x "$MPI_BIN" ]] || fail "mpirun not found; set MPI_BIN=/path/to/mpirun"
if [[ -z "${MPI_LIB_DIR:-}" ]]; then
  cand="$(dirname "$MPI_BIN")/../lib"
  [[ -d "$cand" ]] && MPI_LIB_DIR="$(cd "$cand" && pwd)"
fi
if [[ -n "${MPI_LIB_DIR:-}" ]]; then
  export LD_LIBRARY_PATH="${MPI_LIB_DIR}:${LD_LIBRARY_PATH:-}"
fi

WRAPPER=${WRAPPER:-${SCRIPT_DIR}/run_hccl_test.sh}
[[ -x "$WRAPPER" ]] || fail "wrapper not executable: $WRAPPER (chmod +x it)"
if [[ -n "${HOSTFILE:-}" ]]; then
  [[ -f "$HOSTFILE" ]] || fail "HOSTFILE not found: $HOSTFILE"
fi

NP_PER_NODE=${NP_PER_NODE:-${CARDS_PER_NODE:-8}}
NP_TOTAL=${NP_TOTAL:-$NP_PER_NODE}
EXPECT_TOPO_LEVEL=${EXPECT_TOPO_LEVEL:-3}
FORCE_ALGO=${FORCE_ALGO:-'reduce:sequence{nhraicpureduce,nhr}'}
CASE_TIMEOUT=${CASE_TIMEOUT:-120}
BUDGET=${BUDGET:-900}

if [[ -z "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
  ASCEND_RT_VISIBLE_DEVICES=$(seq -s, 0 $((NP_PER_NODE - 1)))
fi
export ASCEND_RT_VISIBLE_DEVICES
unset HCCL_ALGO
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AI_CPU}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-595}

MPI_VER=$("$MPI_BIN" --version 2>&1 | head -n 1)
MPI_IS_OPENMPI=0
echo "$MPI_VER" | grep -qi "open mpi" && MPI_IS_OPENMPI=1
mpi_base=( "$MPI_BIN" -n "$NP_TOTAL" )
if [[ -n "${HOSTFILE:-}" ]]; then
  mpi_base+=( -f "$HOSTFILE" )
fi
if [[ $MPI_IS_OPENMPI -eq 1 && "$(id -u)" -eq 0 ]]; then
  mpi_base+=( --allow-run-as-root )
fi
if [[ -n "${MPI_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  mpi_base+=( ${MPI_EXTRA_ARGS} )
fi

OUT_DIR=${OUT_DIR:-"$PWD/results_3level_reduce_$(date +%Y%m%d_%H%M%S)"}
mkdir -p "$OUT_DIR"
SUMMARY="$OUT_DIR/summary.tsv"
printf 'case\talgo_arg\tresult\trc\tselected\tmanage_topo\tok\tbad\tlog\tplog\n' > "$SUMMARY"

log "job_dir=$OUT_DIR"
log "CANN_ENV=$CANN_ENV"
log "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
log "HCCL_TEST_BIN=$HCCL_TEST_BIN"
log "MPI_BIN=$MPI_BIN ($MPI_VER)"
log "NP_TOTAL=$NP_TOTAL NP_PER_NODE=$NP_PER_NODE visible=$ASCEND_RT_VISIBLE_DEVICES hostfile=${HOSTFILE:-<none>}"
log "EXPECT_TOPO_LEVEL=$EXPECT_TOPO_LEVEL FORCE_ALGO=$FORCE_ALGO"
log "libhccl=$(ldd "${HCCL_TEST_BIN}/reduce_test" 2>/dev/null | awk '/libhccl\.so/{print $3; exit}')"

total=0
failed=0
DEADLINE=$((SECONDS + BUDGET))

run_case() {
  local name=$1 algo_arg=$2; shift 2
  local logf="${OUT_DIR}/${name}.log"
  local plog="${OUT_DIR}/plog_${name}"
  total=$((total + 1))
  mkdir -p "$plog"
  local remaining=$((DEADLINE - SECONDS))
  if [[ $remaining -le 5 ]]; then
    printf '%s\t%s\tSKIP\t-\t-\t-\t0\t0\t%s\t%s\n' "$name" "${algo_arg:--}" "$logf" "$plog" >> "$SUMMARY"
    log "SKIP ${name}: budget exhausted"
    failed=$((failed + 1)); return
  fi
  local tmo=$CASE_TIMEOUT
  [[ $tmo -gt $remaining ]] && tmo=$remaining

  local -a env_args=()
  if [[ $MPI_IS_OPENMPI -eq 1 ]]; then
    env_args=( -x "ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}"
               -x "HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE}"
               -x "HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT}"
               -x "ASCEND_PROCESS_LOG_PATH=${plog}"
               -x "CANN_ENV=${CANN_ENV}"
               -x "HCCL_TEST_BIN=${HCCL_TEST_BIN}" )
    [[ -n "${MPI_LIB_DIR:-}" ]] && env_args+=( -x "MPI_LIB_DIR=${MPI_LIB_DIR}" )
    [[ -n "$algo_arg" ]] && env_args+=( -x "HCCL_ALGO=${algo_arg}" )
  else
    env_args=( -genv ASCEND_RT_VISIBLE_DEVICES "${ASCEND_RT_VISIBLE_DEVICES}"
               -genv HCCL_OP_EXPANSION_MODE "${HCCL_OP_EXPANSION_MODE}"
               -genv HCCL_EXEC_TIMEOUT "${HCCL_EXEC_TIMEOUT}"
               -genv ASCEND_PROCESS_LOG_PATH "${plog}"
               -genv CANN_ENV "${CANN_ENV}"
               -genv HCCL_TEST_BIN "${HCCL_TEST_BIN}" )
    [[ -n "${MPI_LIB_DIR:-}" ]] && env_args+=( -genv MPI_LIB_DIR "${MPI_LIB_DIR}" )
    [[ -n "$algo_arg" ]] && env_args+=( -genv HCCL_ALGO "${algo_arg}" )
  fi

  log "RUN ${name}: algo=${algo_arg:-<auto>} reduce_test $* (timeout=${tmo}s)"
  timeout "$tmo" "${mpi_base[@]}" "${env_args[@]}" "$WRAPPER" reduce_test "$@" >"$logf" 2>&1
  local rc=$?
  local ok bad
  ok=$(grep -acE 'check_result: success|\| success' "$logf" 2>/dev/null || true); ok=${ok%%$'\n'*}
  bad=$(grep -acE 'check result failed|\| failed|ERROR|exception|abort|Segmentation' "$logf" 2>/dev/null || true); bad=${bad%%$'\n'*}

  local selected topo
  selected=$(grep -rhoE 'selected algName=[A-Za-z0-9]+|selected algo type is [A-Za-z0-9]+' "$plog" 2>/dev/null \
    | sed -E 's/.*(selected algName=|selected algo type is )//' | sort -u | tr '\n' ',' | sed 's/,$//')
  topo=$(grep -rhoE 'topoLevelNums\[[0-9]+\]|topoLevelNums=[0-9]+' "$plog" 2>/dev/null | head -n 1)

  local result=PASS
  if [[ $rc -ne 0 || $ok -eq 0 || $bad -gt 0 ]]; then result=FAIL; fi
  if [[ -n "$algo_arg" && "$selected" != *"AicpuReduceSequenceNHRAicpuReduceNHR"* ]]; then result=FAIL; fi
  if [[ -n "$EXPECT_TOPO_LEVEL" ]]; then
    if [[ -z "$topo" ]]; then
      result=FAIL
    elif [[ "$topo" != *"[${EXPECT_TOPO_LEVEL}]"* && "$topo" != *"=${EXPECT_TOPO_LEVEL}"* ]]; then
      result=FAIL
    fi
  fi
  if [[ "$result" != "PASS" ]]; then
    failed=$((failed + 1))
    log "FAIL ${name}: rc=$rc ok=$ok bad=$bad selected=[$selected] topo=[$topo]"
    tail -n 20 "$logf" >&2 || true
  else
    log "PASS ${name}: selected=[$selected] topo=[$topo]"
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$name" "${algo_arg:--}" "$result" "$rc" "${selected:--}" "${topo:--}" "$ok" "$bad" "$logf" "$plog" >> "$SUMMARY"
}

# 3-level special-dtype cases (forced routing validates algorithm execution)
run_case 3l_force_int64_sum_1024_r0   "$FORCE_ALGO" -d int64  -b 1024  -e 1024  -n 1 -w 0 -o sum  -r 0 -c 1 -p "$NP_PER_NODE" -a aicpu_ts
run_case 3l_force_int64_sum_1000_r5   "$FORCE_ALGO" -d int64  -b 1000  -e 1000  -n 1 -w 0 -o sum  -r 5 -c 1 -p "$NP_PER_NODE" -a aicpu_ts
run_case 3l_force_fp64_sum_1000_r3    "$FORCE_ALGO" -d fp64   -b 1000  -e 1000  -n 1 -w 0 -o sum  -r 3 -c 1 -p "$NP_PER_NODE" -a aicpu_ts
run_case 3l_force_uint64_max_1024_r7  "$FORCE_ALGO" -d uint64 -b 1024  -e 1024  -n 1 -w 0 -o max  -r 7 -c 1 -p "$NP_PER_NODE" -a aicpu_ts
run_case 3l_force_fp32_prod_1000_r3   "$FORCE_ALGO" -d fp32   -b 1000  -e 1000  -n 1 -w 0 -o prod -r 3 -c 1 -p "$NP_PER_NODE" -a aicpu_ts
run_case 3l_force_fp64_sum_65536_r0   "$FORCE_ALGO" -d fp64   -b 65536 -e 65536 -n 1 -w 0 -o sum  -r 0 -c 1 -p "$NP_PER_NODE" -a aicpu_ts
# auto routing: cost competition, winner may be SequenceNHRAicpuReduceNHR or SoleNHRAicpuReduce
run_case 3l_auto_int64_sum_1024_r0    ""            -d int64  -b 1024  -e 1024  -n 1 -w 0 -o sum  -r 0 -c 1 -p "$NP_PER_NODE" -a aicpu_ts

log "SUMMARY ($SUMMARY)"
cat "$SUMMARY"
if [[ $failed -gt 0 ]]; then
  log "VALIDATION_RESULT=FAIL total=$total failed=$failed"
  exit 1
fi
log "VALIDATION_RESULT=PASS total=$total failed=0"
