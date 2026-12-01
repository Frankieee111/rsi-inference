#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# benchmark-reference.sh — InferenceX AgentX / AIPerf reference benchmark
#
# Mirrors the argv built by:
#   inferencex-e2e/infx/bench/agentic/replay.py (replay_argv)
# for the primary target:
#   B200, 4 GPUs, DeepSeek V4.1 Flash, vLLM DP4/EP4/DP-attn, concurrency 66,
#   duration 3600 s, dataset semianalysis_cc_traces_weka_062126.
#
# M0 GUARD: refuses to run unless M1 is explicitly approved and the hardware
# window is confirmed. M0 has a zero-GPU budget.
# ---------------------------------------------------------------------------
set -euo pipefail

# M0_GUARD: no bypass path; both approval variables are mandatory.
if [[ "${RSI_M1_APPROVED:-0}" != "1" || "${RSI_M1_HARDWARE_WINDOW_CONFIRMED:-0}" != "1" ]]; then
    cat >&2 <<'EOF'
REFUSED: M0/M1 guard is active.
Set RSI_M1_APPROVED=1 and RSI_M1_HARDWARE_WINDOW_CONFIRMED=1 only after:
  - GPU 0-3 are free and reserved,
  - the baseline server is running on the approved UUIDs,
  - scripts/preflight-readonly.sh passes in enforcement mode.
M0 must not run any benchmark.
EOF
  exit 99
fi

require() { [[ -n "${!1:-}" ]] || { echo "Missing required env: $1" >&2; exit 2; }; }

require AGENTX_BIN          # aiperf/agentx executable from the audited harness
require RSI_SERVER_URL      # e.g. http://127.0.0.1:30001
require RSI_MODEL           # served model name
require RSI_TOKENIZER       # local tokenizer path or HF id (must match baseline)
require RSI_RESULTS_DIR
: "${RSI_CONC:=66}"
: "${RSI_DURATION:=3600}"
: "${RSI_DATASET:=semianalysis_cc_traces_weka_062126}"

mkdir -p "$RSI_RESULTS_DIR"
echo "Running AgentX reference benchmark"
echo "  server:      ${RSI_SERVER_URL}"
echo "  concurrency: ${RSI_CONC}"
echo "  duration:    ${RSI_DURATION}s"
echo "  dataset:     ${RSI_DATASET}"
echo "  artifacts:   ${RSI_RESULTS_DIR}"

# Optional: pre-download the public trace corpus (only in M1, on an approved node).
#   hf download --repo-type dataset semianalysisai/cc-traces-weka-062126

args=(
  "${AGENTX_BIN}" profile
  --url "${RSI_SERVER_URL}"
  --model "${RSI_MODEL}"
  --tokenizer "${RSI_TOKENIZER}"
  --concurrency "${RSI_CONC}"
  --benchmark-duration "${RSI_DURATION}"
  --tokenizer-trust-remote-code
  --output-artifact-dir "${RSI_RESULTS_DIR}"
  --public-dataset "${RSI_DATASET}"
)
[[ -n "${RSI_MAX_CONTEXT_LENGTH:-}" ]] && args+=(--max-context-length "${RSI_MAX_CONTEXT_LENGTH}")
[[ -n "${RSI_SERVER_METRICS_URLS:-}" ]] && args+=(--server-metrics ${RSI_SERVER_METRICS_URLS})
[[ -n "${RSI_FAILED_REQUEST_THRESHOLD:-}" ]] && args+=(--failed-request-threshold "${RSI_FAILED_REQUEST_THRESHOLD}")
[[ -n "${RSI_WARMUP_REQUESTS_PER_LANE:-}" ]] && args+=(--warmup-requests-per-lane "${RSI_WARMUP_REQUESTS_PER_LANE}")
[[ -n "${RSI_WARMUP_GRACE_PERIOD:-}" ]] && args+=(--warmup-grace-period "${RSI_WARMUP_GRACE_PERIOD}")
[[ "${RSI_APPLY_CHAT_TEMPLATE:-0}" == "1" ]] && args+=(--apply-chat-template)
[[ "${RSI_UNSAFE_OVERRIDE:-0}" == "1" ]] && args+=(--unsafe-override)

set -x
"${args[@]}"

# Expected raw artifacts: aiperf_artifacts/ with per-request records and server
# metrics. Do not summarize from terminal output only; keep the artifacts.
