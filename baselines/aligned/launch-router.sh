#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# baselines/aligned/launch-router.sh — External vllm-router==0.1.14 Sidecar
#
# Restores B0's consistent_hash DP4 routing layer in front of vLLM's worker
# endpoint on project-isolated loopback ports.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

ROUTER_BIN="${RSI_ROUTER_BIN:-${REPO_ROOT}/.venv/vllm-router/bin/vllm-router}"
if [[ ! -x "${ROUTER_BIN}" ]]; then
  echo "vllm-router not found at ${ROUTER_BIN}; run bash baselines/aligned/install-router.sh first" >&2
  exit 2
fi

: "${RSI_ROUTER_HOST:=127.0.0.1}"
: "${RSI_ROUTER_PORT:=30000}"
: "${RSI_WORKER_URL:=http://127.0.0.1:30001}"
: "${RSI_DP_SIZE:=4}"
: "${RSI_ROUTER_PROM_HOST:=127.0.0.1}"
: "${RSI_ROUTER_PROM_PORT:=30090}"
: "${RSI_WORKER_STARTUP_TIMEOUT_SECS:=7200}"
: "${RSI_REQUEST_TIMEOUT_SECS:=14400}"
: "${RSI_ROUTER_LOG_DIR:=logs/m1.1/router}"
: "${RSI_ROUTER_LOG_LEVEL:=info}"
: "${RSI_ROUTER_PID_FILE:=runs/m1.1/vllm_router.pid}"
: "${RSI_ROUTER_FOREGROUND:=0}"

for p in "${RSI_ROUTER_PORT}" "${RSI_ROUTER_PROM_PORT}"; do
  if (( p < 30000 || p > 30100 )); then
    echo "Port ${p} outside approved project range 30000-30100" >&2
    exit 2
  fi
done

mkdir -p "${RSI_ROUTER_LOG_DIR}" "$(dirname "${RSI_ROUTER_PID_FILE}")"

cmd=(
  "${ROUTER_BIN}"
  --host "${RSI_ROUTER_HOST}"
  --port "${RSI_ROUTER_PORT}"
  --policy consistent_hash
  --intra-node-data-parallel-size "${RSI_DP_SIZE}"
  --worker-urls "${RSI_WORKER_URL}"
  --worker-startup-timeout-secs "${RSI_WORKER_STARTUP_TIMEOUT_SECS}"
  --request-timeout-secs "${RSI_REQUEST_TIMEOUT_SECS}"
  --disable-retries
  --prometheus-host "${RSI_ROUTER_PROM_HOST}"
  --prometheus-port "${RSI_ROUTER_PROM_PORT}"
  --log-dir "${RSI_ROUTER_LOG_DIR}"
  --log-level "${RSI_ROUTER_LOG_LEVEL}"
)

if [[ "${RSI_ROUTER_FOREGROUND}" == "1" ]]; then
  exec "${cmd[@]}"
fi

nohup "${cmd[@]}" >"${RSI_ROUTER_LOG_DIR}/stdout.log" 2>&1 &
RPID=$!
echo "${RPID}" > "${RSI_ROUTER_PID_FILE}"
echo "Started vllm-router PID=${RPID} at http://${RSI_ROUTER_HOST}:${RSI_ROUTER_PORT} -> ${RSI_WORKER_URL} (prom=${RSI_ROUTER_PROM_HOST}:${RSI_ROUTER_PROM_PORT})"
