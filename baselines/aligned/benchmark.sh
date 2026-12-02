#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# baselines/aligned/benchmark.sh — AgentX Benchmark Runner for Aligned B1A
#
# Targets the external vllm-router (default http://127.0.0.1:30000) while
# scraping Prometheus metrics directly from the vLLM worker endpoint
# (default http://127.0.0.1:30001/metrics).
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

: "${RSI_M1_1_APPROVED:=0}"
: "${RSI_M1_1_HARDWARE_WINDOW_CONFIRMED:=0}"
if [[ "${RSI_M1_1_APPROVED}" != "1" || "${RSI_M1_1_HARDWARE_WINDOW_CONFIRMED}" != "1" ]]; then
  echo "REFUSED: Set RSI_M1_1_APPROVED=1 and RSI_M1_1_HARDWARE_WINDOW_CONFIRMED=1." >&2
  exit 99
fi

: "${RSI_SERVER_URL:=http://127.0.0.1:30000}"
: "${RSI_METRICS_URL:=http://127.0.0.1:30001/metrics}"
: "${RSI_MODEL:=deepseek-ai/DeepSeek-V4.1-Flash}"
: "${RSI_CONC:=66}"
: "${RSI_DURATION:=3600}"
: "${RSI_DATASET:=semianalysis_cc_traces_weka_062126}"
: "${RSI_RESULTS_DIR:?Missing RSI_RESULTS_DIR}"
: "${RSI_FAILED_REQUEST_THRESHOLD:=0.10}"

TOKENIZER_PATH=$(python3 -c "import yaml; d=yaml.safe_load(open('configs/local/models.yaml')); print(d['models'][0]['local_path'])")
AGENTX_BIN="${REPO_ROOT}/.venv/agentx/bin/agentx"

mkdir -p "${RSI_RESULTS_DIR}"

export HF_HOME="${REPO_ROOT}/runs/m1/hf_cache"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE || true

args=(
  "${AGENTX_BIN}" profile
  --url "${RSI_SERVER_URL}"
  --model "${RSI_MODEL}"
  --tokenizer "${TOKENIZER_PATH}"
  --concurrency "${RSI_CONC}"
  --benchmark-duration "${RSI_DURATION}"
  --failed-request-threshold "${RSI_FAILED_REQUEST_THRESHOLD}"
  --tokenizer-trust-remote-code
  --server-metrics "${RSI_METRICS_URL}"
  --output-artifact-dir "${RSI_RESULTS_DIR}/aiperf_artifacts"
  --public-dataset "${RSI_DATASET}"
  --ui-type simple
)
if (( RSI_DURATION < 900 )); then
  args+=(--unsafe-override)
fi

echo "Running AgentX benchmark -> url=${RSI_SERVER_URL} metrics=${RSI_METRICS_URL} dir=${RSI_RESULTS_DIR}"
exec "${args[@]}"
