#!/bin/bash
# Per-rank launcher for the CANN 9.2.0 root (used by run_reduce_root7_16p_920.sh).
set -u
CANN_ENV=${CANN_ENV:-/data/l00841484/Ascend920/cann/set_env.sh}
HCCL_TEST_BIN=${HCCL_TEST_BIN:-/data/l00841484/Ascend920/cann-9.2.0/tools/hccl_test/bin}
[[ -f "${CANN_ENV}" ]] || { echo "CANN_ENV missing: ${CANN_ENV}" >&2; exit 2; }
# shellcheck disable=SC1090
source "${CANN_ENV}"
export LD_LIBRARY_PATH="/data/l00841484/mpich/lib:${LD_LIBRARY_PATH:-}"
exec "${HCCL_TEST_BIN}/${1}" "${@:2}"
