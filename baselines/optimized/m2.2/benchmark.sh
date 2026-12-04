#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# baselines/optimized/m2.2/benchmark.sh — B1A-RSI1 formal benchmark runner
#
# Runs AgentX C=66 for 3600 s through the frozen router (:30000) and scrapes the
# worker (:30001/metrics). The prefix-cache reset is fail-closed: a matched
# measurement is refused if the reset endpoint does not confirm success.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

: "${RSI_RESULTS_DIR:?Set RSI_RESULTS_DIR (gitignored runtime directory)}"
: "${RSI_DURATION:=3600}"
: "${RSI_SERVER_URL:=http://127.0.0.1:30000}"
: "${RSI_METRICS_URL:=http://127.0.0.1:30001/metrics}"
: "${RSI_MODEL:=deepseek-ai/DeepSeek-V4.1-Flash}"
: "${RSI_CONC:=66}"
: "${RSI_DATASET:=semianalysis_cc_traces_weka_062126}"

mkdir -p "${RSI_RESULTS_DIR}"

if ! curl -fsS "${RSI_SERVER_URL}/health" >/dev/null 2>&1; then
  echo "REFUSED: router ${RSI_SERVER_URL} is not healthy; launch the router sidecar first." >&2
  exit 3
fi
if ! curl -fsS -X POST "${RSI_METRICS_URL%/metrics}/reset_prefix_cache" >/dev/null 2>&1; then
  echo "REFUSED: prefix-cache reset failed; refusing a matched measurement." >&2
  exit 4
fi
sleep 2

curl -fsS "${RSI_METRICS_URL}" > "${RSI_RESULTS_DIR}/worker_metrics_pre.txt"

TOKENIZER_PATH=$(python3 -c "import yaml; d=yaml.safe_load(open('configs/local/models.yaml')); print(d['models'][0]['local_path'])")
AGENTX_BIN="${REPO_ROOT}/.venv/agentx/bin/agentx"
export HF_HOME="${REPO_ROOT}/runs/m1/hf_cache"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE || true

args=(
  "${AGENTX_BIN}" profile
  --url "${RSI_SERVER_URL}"
  --model "${RSI_MODEL}"
  --tokenizer "${TOKENIZER_PATH}"
  --concurrency "${RSI_CONC}"
  --benchmark-duration "${RSI_DURATION}"
  --failed-request-threshold 0.10
  --tokenizer-trust-remote-code
  --server-metrics "${RSI_METRICS_URL}"
  --output-artifact-dir "${RSI_RESULTS_DIR}/aiperf_artifacts"
  --public-dataset "${RSI_DATASET}"
  --ui-type simple
)
if (( RSI_DURATION < 900 )); then
  args+=(--unsafe-override)
fi

"${args[@]}" > "${RSI_RESULTS_DIR}/agentx_stdout.log" 2>&1
curl -fsS "${RSI_METRICS_URL}" > "${RSI_RESULTS_DIR}/worker_metrics_post.txt"

if [[ -f scripts/m2_2_analyze_bench.py ]]; then
  python3 scripts/m2_2_analyze_bench.py "${RSI_RESULTS_DIR}" --out "${RSI_RESULTS_DIR}/analysis.json"
  python3 - "${RSI_RESULTS_DIR}/analysis.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))["runs"][0]
infx = d.get("infx_request_metrics", {})
prof = d.get("error_breakdown", {}).get("profiling_error_count")
if prof != 0:
    raise SystemExit(f"REFUSED_RESULT: profiling_error_count={prof} != 0")
if infx.get("infx_output_tput_tps") is None:
    raise SystemExit("REFUSED_RESULT: missing InferenceX throughput")
print(f"BENCH_OK infx_tps={infx['infx_output_tput_tps']:.4f} "
      f"aiperf_tps={d['output_tput_tps']:.4f} prof_errors={prof}")
PY
fi
