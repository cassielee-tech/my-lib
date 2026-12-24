#!/bin/bash
# Per-rank launcher for hccl_test on multi-node real NPU machines.
# Sources CANN on every node and execs the requested hccl_test binary.
set -u

CANN_ENV=${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}
HCCL_TEST_BIN=${HCCL_TEST_BIN:-}
if [[ -z "${HCCL_TEST_BIN}" ]]; then
  if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
    HCCL_TEST_BIN="${ASCEND_HOME_PATH}/tools/hccl_test/bin"
  fi
fi
if [[ -f "${CANN_ENV}" ]]; then
  # shellcheck disable=SC1090
  source "${CANN_ENV}"
fi
if [[ -z "${HCCL_TEST_BIN}" && -n "${ASCEND_HOME_PATH:-}" ]]; then
  HCCL_TEST_BIN="${ASCEND_HOME_PATH}/tools/hccl_test/bin"
fi
if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/aarch64-linux/devlib:${LD_LIBRARY_PATH:-}"
fi
if [[ -n "${MPI_LIB_DIR:-}" ]]; then
  export LD_LIBRARY_PATH="${MPI_LIB_DIR}:${LD_LIBRARY_PATH:-}"
fi
if [[ -n "${ASCEND_PROCESS_LOG_PATH:-}" ]]; then
  mkdir -p "${ASCEND_PROCESS_LOG_PATH}"
fi
if [[ $# -lt 1 ]]; then
  echo "usage: $0 <hccl_test_bin> [args...]" >&2
  exit 2
fi
exec "${HCCL_TEST_BIN}/$1" "${@:2}"
