#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/m2_2_bench.sh — Matched AgentX Benchmark Runner for RSI-001 M2.2
#
# Targets external vllm-router==0.1.14 (consistent_hash, 127.0.0.1:30000)
# forwarding to native vLLM worker (127.0.0.1:30001).
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_DIR="${1:?Usage: m2_2_bench.sh <run_dir> <duration_s> [container_name]}"
DURATION="${2:?Usage: m2_2_bench.sh <run_dir> <duration_s> [container_name]}"
CONTAINER_NAME="${3:-rsi-001-m22-vllm}"
RESET_CACHE="${RSI_RESET_CACHE:-1}"

mkdir -p "${RUN_DIR}" logs/m2.2 runs/m2.2

# Ensure vllm-router is up on :30000 -> :30001
if ! curl -fsS "http://127.0.0.1:30000/health" >/dev/null 2>&1; then
  RSI_ROUTER_LOG_DIR=logs/m2.2/router \
  RSI_ROUTER_PID_FILE=runs/m2.2/vllm_router.pid \
    bash baselines/aligned/launch-router.sh
  echo "Waiting for vllm-router :30000/health..."
  for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:30000/health" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  curl -fsS "http://127.0.0.1:30000/health" >/dev/null
fi

if [[ "${RESET_CACHE}" == "1" ]]; then
  if ! curl -fsS -X POST "http://127.0.0.1:30001/reset_prefix_cache" > "${RUN_DIR}/cache_reset.json"; then
    echo "ERROR: prefix-cache reset failed; refusing a matched measurement." >&2
    exit 3
  fi
  sleep 2
fi

TOKENIZER_PATH=$(python3 -c "import yaml; d=yaml.safe_load(open('configs/local/models.yaml')); print(d['models'][0]['local_path'])")
AGENTX_BIN="${REPO_ROOT}/.venv/agentx/bin/agentx"

export HF_HOME="${REPO_ROOT}/runs/m1/hf_cache"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE || true

# Start resource monitor
python3 scripts/m1_resource_monitor.py \
  --container "${CONTAINER_NAME}" \
  --out "${RUN_DIR}/monitor.csv" \
  --interval 15 >/dev/null 2>&1 &
MON_PID=$!
echo "${MON_PID}" > runs/m2.2/monitor.pid
trap 'kill "${MON_PID}" 2>/dev/null || true; rm -f runs/m2.2/monitor.pid' EXIT

# Pre-benchmark Prometheus snapshot
curl -fsS "http://127.0.0.1:30001/metrics" > "${RUN_DIR}/worker_metrics_pre.txt"

T0=$(date +%s)
args=(
  "${AGENTX_BIN}" profile
  --url "http://127.0.0.1:30000"
  --model "deepseek-ai/DeepSeek-V4.1-Flash"
  --tokenizer "${TOKENIZER_PATH}"
  --concurrency 66
  --benchmark-duration "${DURATION}"
  --failed-request-threshold 0.10
  --tokenizer-trust-remote-code
  --server-metrics "http://127.0.0.1:30001/metrics"
  --output-artifact-dir "${RUN_DIR}/aiperf_artifacts"
  --public-dataset "semianalysis_cc_traces_weka_062126"
  --ui-type simple
)
if (( DURATION < 900 )); then
  args+=(--unsafe-override)
fi

echo "Running AgentX duration=${DURATION}s dir=${RUN_DIR}"
"${args[@]}" > "${RUN_DIR}/agentx_stdout.log" 2>&1
T1=$(date +%s)

# Post-benchmark Prometheus snapshot
curl -fsS "http://127.0.0.1:30001/metrics" > "${RUN_DIR}/worker_metrics_post.txt"

kill "${MON_PID}" 2>/dev/null || true
rm -f runs/m2.2/monitor.pid
trap - EXIT

python3 scripts/m2_2_analyze_bench.py "${RUN_DIR}" --out "${RUN_DIR}/analysis.json"
python3 scripts/m2_2_ledger.py record-stage-time --stage benchmark --seconds "$(( T1 - T0 ))"

python3 - "${RUN_DIR}/analysis.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))["runs"][0]
infx = d.get("infx_request_metrics", {})
prom = d.get("prometheus_deltas", {})
prof = d.get("error_breakdown", {}).get("profiling_error_count")
if prof != 0:
    raise SystemExit(f"REFUSED_RESULT: profiling_error_count={prof} != 0")
if infx.get("infx_output_tput_tps") is None:
    raise SystemExit("REFUSED_RESULT: missing InferenceX throughput")
print(f"BENCH_SUMMARY dir={d['run_dir']} dur={d['duration_s']}s aiperf_tps={d['output_tput_tps']} infx_tps={infx.get('infx_output_tput_tps')} ttft_avg_ms={d['ttft_ms'].get('avg')} itl_avg_ms={d['itl_ms'].get('avg')} tpot_ms={d['tpot_approx_from_user_tput_ms'].get('mean_from_avg_tps')} cache_hit_pct={prom.get('observed_server_prefix_cache_hit_pct')} spec_al={prom.get('prometheus_spec_acceptance_length')} errs={d['request_error_count']}")
PY
