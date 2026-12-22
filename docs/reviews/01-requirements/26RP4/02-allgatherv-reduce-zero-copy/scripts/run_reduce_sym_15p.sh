#!/bin/bash
# 15P (2 nodes, 8+7 ranks) Reduce symmetric-memory reproduction on qrun (Ascend 950DT).
# Reproduces the test case:
#   reduce_test -d fp32 -b 268435456 -e 268435456 -n 1 -w 0 -m 1 -f 2 -o sum -r 0 -c 0
# Submit from master:
#   qrun run --topology /data/l00841484/hccl_validation/topology-15p.yaml \
#     --timeout 600 --name red-sym-15p --detach -- \
#     bash /data/l00841484/hccl_validation/run_reduce_sym_15p.sh
set -uo pipefail

log(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
fail(){ log "FATAL: $*"; exit 2; }

CANN_ENV=${CANN_ENV:-/data/l00841484/Ascend/cann/set_env.sh}
MPI_BIN=${MPI_BIN:-/data/l00841484/mpich/bin/mpirun}
HCCL_TEST_BIN=${HCCL_TEST_BIN:-/data/l00841484/Ascend/cann-9.3.0/tools/hccl_test/bin}
HOSTFILE=${HOSTFILE:-/data/l00841484/hccl_validation/hostfile_15p}
WRAPPER=${WRAPPER:-/data/l00841484/hccl_validation/run_hccl_test.sh}
OUT_DIR=${OUT_DIR:-/data/l00841484/hccl_validation/results15p/$(date +%Y%m%d_%H%M%S)}
NP_TOTAL=${NP_TOTAL:-15}
NP_PER_NODE=${NP_PER_NODE:-8}
BUDGET=${BUDGET:-540}
NODE_INDEX=${QRUN_NODE_INDEX:-0}

[[ -n "${QRUN_JOB_ID:-}" ]] || fail "QRUN_JOB_ID empty; submit through qrun"
if [[ "${NODE_INDEX}" != "0" ]]; then
  log "peer index=${NODE_INDEX}; holding reservation until qrun cancels"
  while true; do sleep 30; done
fi

[[ -f "${CANN_ENV}" ]] || fail "CANN_ENV missing: ${CANN_ENV}"
# shellcheck disable=SC1090
source "${CANN_ENV}"
[[ -n "${ASCEND_HOME_PATH:-}" ]] || fail "ASCEND_HOME_PATH empty after source"
[[ -x "${MPI_BIN}" ]] || fail "mpirun missing: ${MPI_BIN}"
[[ -x "${WRAPPER}" ]] || fail "wrapper missing: ${WRAPPER}"
[[ -f "${HOSTFILE}" ]] || fail "hostfile missing: ${HOSTFILE}"

export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/aarch64-linux/devlib:/data/l00841484/mpich/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
# test env (run_hcclvm.sh)
export HCCL_OP_EXPANSION_MODE=AI_CPU
unset RANK_TABLE_FILE

mkdir -p "${OUT_DIR}"
SUMMARY="${OUT_DIR}/summary.tsv"
printf 'case\tresult\texit\tsuccess\tfailed\tlog\n' > "${SUMMARY}"
export ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-1}
export ASCEND_PROCESS_LOG_PATH="${OUT_DIR}/plog"
mkdir -p "${ASCEND_PROCESS_LOG_PATH}"

log "job=${QRUN_JOB_ID} node=${NODE_INDEX} visible=${ASCEND_RT_VISIBLE_DEVICES}"
log "np_total=${NP_TOTAL} np_per_node=${NP_PER_NODE} hostfile=$(tr '\n' ',' < "${HOSTFILE}")"
log "libhccl=$(ldd "${HCCL_TEST_BIN}/reduce_test" 2>/dev/null | awk '/libhccl.so/{print $3; exit}')"
log "libhccl_md5=$(md5sum "${ASCEND_HOME_PATH}/aarch64-linux/lib64/libhccl.so" 2>/dev/null | awk '{print $1}')"
log "out_dir=${OUT_DIR}"

total=0; failed=0
DEADLINE=$((SECONDS + BUDGET))

run_case() {
  local name=$1 need_ok=$2
  shift 2
  local logf="${OUT_DIR}/${name}.log"
  total=$((total + 1))
  local remaining=$((DEADLINE - SECONDS))
  if [[ ${remaining} -le 5 ]]; then
    printf '%s\tSKIP\t-\t0\t0\t%s\n' "${name}" "${logf}" >>"${SUMMARY}"
    failed=$((failed + 1)); return
  fi
  local tmo=${remaining}; [[ ${tmo} -gt 150 ]] && tmo=150
  log "RUN ${name}: reduce_test $* (timeout=${tmo}s)"
  timeout "${tmo}" "${MPI_BIN}" -n "${NP_TOTAL}" -f "${HOSTFILE}" \
    -genv ASCEND_RT_VISIBLE_DEVICES "${ASCEND_RT_VISIBLE_DEVICES}" \
    "${WRAPPER}" reduce_test "$@" >"${logf}" 2>&1
  local rc=$?
  local ok bad result
  ok=$(grep -ac '| success' "${logf}" 2>/dev/null || true)
  bad=$(grep -acE 'check result failed|\| failed' "${logf}" 2>/dev/null || true)
  ok=${ok%%$'\n'*}; bad=${bad%%$'\n'*}
  if [[ ${rc} -eq 0 && ${bad} -eq 0 && ( ${need_ok} -eq 0 || ${ok} -gt 0 ) ]]; then
    result=PASS
  else
    result=FAIL; failed=$((failed + 1))
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${name}" "${result}" "${rc}" "${ok}" "${bad}" "${logf}" >>"${SUMMARY}"
  log "DONE ${name}: ${result} rc=${rc} success=${ok} failed=${bad}"
}

# g1: strict replicate (no -a, -c 0, -m 1), 256MB fp32 sum root0
run_case g1_replicate_c0 0 \
  -d fp32 -b 268435456 -e 268435456 -n 1 -w 0 -m 1 -f 2 -o sum -r 0 -c 0 -p "${NP_PER_NODE}"

# g2: AICPU_TS forced + check, sym on, 256MB
run_case g2_aicpu_sym_c1 1 \
  -a aicpu_ts -d fp32 -b 268435456 -e 268435456 -n 1 -w 0 -m 1 -f 2 -o sum -r 0 -c 1 -p "${NP_PER_NODE}"

# g3: AICPU_TS forced + check, sym off, 256MB (baseline)
run_case g3_aicpu_nosym_c1 1 \
  -a aicpu_ts -d fp32 -b 268435456 -e 268435456 -n 1 -w 0 -m 0 -f 2 -o sum -r 0 -c 1 -p "${NP_PER_NODE}"

# g4: small 1M sym on, AICPU_TS + check (fast sanity)
run_case g4_aicpu_sym_1m_c1 1 \
  -a aicpu_ts -d fp32 -b 1048576 -e 1048576 -n 1 -w 0 -m 1 -f 2 -o sum -r 0 -c 1 -p "${NP_PER_NODE}"

log "SUMMARY (${SUMMARY})"; cat "${SUMMARY}"

# evidence digest
{
  echo "== summary =="; cat "${SUMMARY}"
  echo; echo "== selected algo =="
  grep -rhE 'selected algName=|\[SelectorEngine\] The opExecuteConfig' "${ASCEND_PROCESS_LOG_PATH}" 2>/dev/null | sed -E 's/^.*(selected algName=[^ ,]+).*/\1/' | sort | uniq -c | sort -rn | head -20
  echo; echo "== symmetric memory enabled =="
  grep -rh "symmetric memory enabled" "${ASCEND_PROCESS_LOG_PATH}" 2>/dev/null | sort | uniq -c | head -20
  echo; echo "== symmetric gate failures =="
  grep -rhE "does not support symmetric memory|fallback to non-symmetric|LSA team|symmetric direct access is disabled" "${ASCEND_PROCESS_LOG_PATH}" 2>/dev/null | sort | uniq -c | head -20
  echo; echo "== topo shape =="
  grep -rhE "level0Topo\[|Level1Nhr|level0Symmetric\[|netInstNumOfLayer" "${ASCEND_PROCESS_LOG_PATH}" 2>/dev/null | sort | uniq -c | sort -rn | head -20
  echo; echo "== device sym peer addrs =="
  grep -rh "FillChannelSymWinPeerAddrs" "${ASCEND_PROCESS_LOG_PATH}" 2>/dev/null | sort | uniq -c | head -10
  echo; echo "== sym handles / probe ret =="
  grep -rh "PrepareChannelSymMemHandles done" "${ASCEND_PROCESS_LOG_PATH}" 2>/dev/null | grep -oE "hasSymmetricMemHandles\[[01]\]" | sort | uniq -c
  grep -rh "does not support symmetric memory" "${ASCEND_PROCESS_LOG_PATH}" 2>/dev/null | grep -oE "size\[[0-9]+\].*ret\[[0-9]+\]|ret\[[0-9]+\]" | sort | uniq -c | head
  echo; echo "== savedB / effB =="
  grep -rhE "savedB=|\[CalcAlgCost\]" "${ASCEND_PROCESS_LOG_PATH}" 2>/dev/null | grep -E "AicpuReduceSoleNHR|savedB=" | head -10
} > "${OUT_DIR}/analysis.txt" 2>&1

log "analysis: ${OUT_DIR}/analysis.txt"
if [[ ${failed} -gt 0 ]]; then
  log "VALIDATION_RESULT=FAIL total=${total} failed=${failed}"; exit 1
fi
log "VALIDATION_RESULT=PASS total=${total} failed=0"
