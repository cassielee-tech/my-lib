#!/bin/bash
# 16P (2 nodes x 8 cards) Reduce root=7 symmetric-memory reproduction on qrun.
# Reproduces the HCCL-VM case reported by test:
#   reduce_test -d fp32 -b 67108872 -e 67108872 -n 1 -w 0 -m 1 -f 2 -o sum -r 7 -c 0
# with HCCL_ALGO=reduce:sole{nhr}, HCCL_OP_EXPANSION_MODE=AI_CPU.
#
# Submit only from the master (qrun injects QRUN_NODE_INDEX):
#   qrun run --topology /data/l00841484/hccl_validation/topology-16p.yaml \
#     --timeout 600 --name red16p-root7-sym --detach -- \
#     bash /data/l00841484/hccl_validation/run_reduce_root7_16p.sh

set -uo pipefail

log(){ printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
fail(){ log "FATAL: $*"; exit 2; }

BASE=/data/l00841484
CANN_ENV=${CANN_ENV:-$BASE/Ascend/cann/set_env.sh}
MPI_BIN=${MPI_BIN:-$BASE/mpich/bin/mpirun}
HCCL_TEST_BIN=${HCCL_TEST_BIN:-$BASE/Ascend/cann-9.3.0/tools/hccl_test/bin}
HOSTFILE=${HOSTFILE:-$BASE/hccl_validation/hostfile_16p}
WRAPPER=${WRAPPER:-$BASE/hccl_validation/run_hccl_test.sh}
OUT_DIR=${OUT_DIR:-$BASE/hccl_validation/results16p_root7/$(date +%Y%m%d_%H%M%S)}
NP_TOTAL=${NP_TOTAL:-16}
NP_PER_NODE=${NP_PER_NODE:-8}
BUDGET=${BUDGET:-540}
NODE_INDEX=${QRUN_NODE_INDEX:-0}
# Fixed-name marker (peer /data is not shared, so master writes it on peer over SSH).
MARKER=${MARKER:-$BASE/hccl_validation/.peer_done_red16p}
PEER_HOST=${PEER_HOST:-172.16.0.136}
PEER_KEY=${PEER_KEY:-$BASE/.ssh/id_ed25519}

[[ -n "${QRUN_JOB_ID:-}" ]] || fail "QRUN_JOB_ID empty; submit through qrun"

# peer: hold the 8-card reservation until master writes the done marker (or qrun cancels)
if [[ "${NODE_INDEX}" != "0" ]]; then
  log "peer index=${NODE_INDEX}; waiting for marker=${MARKER}"
  for _ in $(seq 1 300); do
    [[ -f "${MARKER}" ]] && { log "marker seen; peer exit 0"; exit 0; }
    sleep 2
  done
  log "marker timeout; peer exit 0"
  exit 0
fi

[[ -f "${CANN_ENV}" ]] || fail "CANN_ENV not found: ${CANN_ENV}"
# shellcheck disable=SC1090
source "${CANN_ENV}"
[[ -n "${ASCEND_HOME_PATH:-}" ]] || fail "ASCEND_HOME_PATH empty after source"
[[ -x "${MPI_BIN}" ]] || fail "mpirun missing: ${MPI_BIN}"
[[ -x "${WRAPPER}" ]] || fail "wrapper missing: ${WRAPPER}"
[[ -f "${HOSTFILE}" ]] || fail "hostfile missing: ${HOSTFILE}"

export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/aarch64-linux/devlib:${BASE}/mpich/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
# original test env
export HCCL_OP_EXPANSION_MODE=AI_CPU
export HCCL_ALGO="reduce:sole{nhr}"
unset RANK_TABLE_FILE

mkdir -p "${OUT_DIR}"
SUMMARY="${OUT_DIR}/summary.tsv"
printf 'case\tresult\texit\tsuccess\tfailed\tlog\tplog\n' > "${SUMMARY}"
export ASCEND_GLOBAL_LOG_LEVEL=${ASCEND_GLOBAL_LOG_LEVEL:-1}

# clean stale done-markers (local + peer; peer /data is not shared)
rm -f "${MARKER}"
ssh -i "${PEER_KEY}" -o StrictHostKeyChecking=no -o ConnectTimeout=8 l00841484@"${PEER_HOST}" \
  "rm -f ${MARKER}" >/dev/null 2>&1 || true

log "job=${QRUN_JOB_ID} node=${NODE_INDEX} visible=${ASCEND_RT_VISIBLE_DEVICES}"
log "np_total=${NP_TOTAL} np_per_node=${NP_PER_NODE} hostfile=$(tr '\n' ',' < "${HOSTFILE}")"
log "libhccl=$(ldd "${HCCL_TEST_BIN}/reduce_test" 2>/dev/null | awk '/libhccl.so/{print $3; exit}')"
log "libhccl_md5=$(md5sum "${ASCEND_HOME_PATH}/aarch64-linux/lib64/libhccl.so" 2>/dev/null | awk '{print $1}')"
log "HCCL_ALGO=${HCCL_ALGO} HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE}"
log "out_dir=${OUT_DIR}"

total=0; failed=0
DEADLINE=$((SECONDS + BUDGET))

run_case() {
  local name=$1 need_ok=$2; shift 2
  local logf="${OUT_DIR}/${name}.log"
  local plogd="${OUT_DIR}/plog_${name}"
  total=$((total + 1))
  local remaining=$((DEADLINE - SECONDS))
  if [[ ${remaining} -le 5 ]]; then
    printf '%s\tSKIP\t-\t0\t0\t%s\t%s\n' "${name}" "${logf}" "${plogd}" >>"${SUMMARY}"
    failed=$((failed + 1)); return
  fi
  local tmo=${remaining}; [[ ${tmo} -gt 100 ]] && tmo=100
  export ASCEND_PROCESS_LOG_PATH="${plogd}"; mkdir -p "${plogd}"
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
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "${name}" "${result}" "${rc}" "${ok}" "${bad}" "${logf}" "${plogd}" >>"${SUMMARY}"
  log "DONE ${name}: ${result} rc=${rc} success=${ok} failed=${bad}"
}

# g1 exact reproduction: root=7, -m1, -c0 (no check), 64MB fp32 sum
run_case g1_root7_sym_c0 0 \
  -d fp32 -b 67108872 -e 67108872 -n 1 -w 0 -m 1 -f 2 -o sum -r 7 -c 0 -a aicpu_ts -p "${NP_PER_NODE}"
# g2 same + correctness check
run_case g2_root7_sym_c1 1 \
  -d fp32 -b 67108872 -e 67108872 -n 1 -w 0 -m 1 -f 2 -o sum -r 7 -c 1 -a aicpu_ts -p "${NP_PER_NODE}"
# g3 root=0 control (isolates root effect)
run_case g3_root0_sym_c1 1 \
  -d fp32 -b 67108872 -e 67108872 -n 1 -w 0 -m 1 -f 2 -o sum -r 0 -c 1 -a aicpu_ts -p "${NP_PER_NODE}"
# g4 symmetry off baseline
run_case g4_root7_nosym_c1 1 \
  -d fp32 -b 67108872 -e 67108872 -n 1 -w 0 -m 0 -f 2 -o sum -r 7 -c 1 -a aicpu_ts -p "${NP_PER_NODE}"
# g5 small-packet sanity
run_case g5_root7_sym_1m_c1 1 \
  -d fp32 -b 1048576 -e 1048576 -n 1 -w 0 -m 1 -f 2 -o sum -r 7 -c 1 -a aicpu_ts -p "${NP_PER_NODE}"

log "SUMMARY (${SUMMARY})"; cat "${SUMMARY}"

# per-case evidence digest
for d in "${OUT_DIR}"/plog_*; do
  [[ -d "$d" ]] || continue
  name=$(basename "$d" | sed 's/^plog_//')
  {
    echo "== case: ${name} =="
    echo "-- selected algo --"
    grep -rhE 'op\[Reduce\].*algName\[|selected algName=' "$d" 2>/dev/null | sed -E 's/^.*(algName\[[^]]+\]).*/\1/' | sort | uniq -c | sort -rn | head
    echo "-- symmetric memory enabled --"
    grep -rh 'symmetric memory enabled' "$d" 2>/dev/null | wc -l
    echo "-- gate/probe failures --"
    grep -rhE 'does not support symmetric memory|fallback to non-symmetric|LSA team does not cover' "$d" 2>/dev/null | sort | uniq -c | head
    echo "-- regression: probe ret histogram --"
    grep -rh 'does not support symmetric memory' "$d" 2>/dev/null | grep -oE 'ret\[[0-9]+\]' | sort | uniq -c
    echo "-- FillChannelSymWinPeerAddrs --"
    grep -rh 'FillChannelSymWinPeerAddrs' "$d" 2>/dev/null | wc -l
    echo "-- sym handles --"
    grep -rh 'PrepareChannelSymMemHandles done' "$d" 2>/dev/null | grep -oE 'hasSymmetricMemHandles\[[01]\]' | sort | uniq -c
    echo "-- root occurrences in selector --"
    grep -rh 'op\[Reduce\].*root\[' "$d" 2>/dev/null | grep -oE 'root\[[0-9]+\]' | sort | uniq -c
    echo "-- buffer vs window address --"
    grep -rhE 'ConstructHcclDfxOpInfo.*inputMemAddr|sym_win|SymmetricMemory.*addr|RegisterSymmetricMemoryResource' "$d" 2>/dev/null | head -8
    echo "-- symZeroCopy per alg --"
    grep -rhE 'CalcAlgCost].*algName=.*symZeroCopy=' "$d" 2>/dev/null | sed -E 's/.*algName=([^ ]+).*(symZeroCopy=[01]).*/\1 \2/' | sort | uniq -c
    echo "-- runtime sym evidence (FillChannel>0 => enabled) --"
    fc=$(grep -rh 'FillChannelSymWinPeerAddrs' "$d" 2>/dev/null | wc -l)
    if [[ "${fc}" -gt 0 ]]; then echo "sym_enabled_evidence=YES FillChannel=${fc}"; else echo "sym_enabled_evidence=NO"; fi
    echo "-- savedB / cost --"
    grep -rhE 'CalcAlgCost|savedB=' "$d" 2>/dev/null | grep -E 'AicpuReduceSoleNHR|savedB=' | head -6
    echo
  } > "${OUT_DIR}/analysis_${name}.txt" 2>&1
done
cat "${OUT_DIR}"/analysis_*.txt > "${OUT_DIR}/analysis.txt" 2>/dev/null
log "analysis: ${OUT_DIR}/analysis.txt"

# tell peer to exit cleanly (write marker on peer over SSH; then give it time to exit 0)
ssh -i "${PEER_KEY}" -o StrictHostKeyChecking=no -o ConnectTimeout=8 l00841484@"${PEER_HOST}" \
  "touch ${MARKER}" >/dev/null 2>&1 || true
log "marker written on peer: ${MARKER}; waiting for peer exit"
sleep 12

if [[ ${failed} -gt 0 ]]; then
  log "VALIDATION_RESULT=FAIL total=${total} failed=${failed}"; exit 1
fi
log "VALIDATION_RESULT=PASS total=${total} failed=0"
