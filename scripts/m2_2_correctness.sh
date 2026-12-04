#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/m2_2_correctness.sh — Fail-Closed Evaluator v2 Runner for M2.2
#
# Usage:
#   scripts/m2_2_correctness.sh <out_dir> [--gsm8k] [--suite-mode serial_deterministic]
# Requires a running block-rejection worker on :30001 (routes via :30000).
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OUT_DIR="${1:?Usage: m2_2_correctness.sh <out_dir> [--gsm8k] [--suite-mode MODE]}"
shift

RUN_GSM8K=0
SUITE_MODE="legacy_concurrent"
STRESS_MODE="concurrent_stress"
TOLERANCE="0.0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gsm8k) RUN_GSM8K=1; shift ;;
    --suite-mode) SUITE_MODE="$2"; shift 2 ;;
    --tolerance) TOLERANCE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "${OUT_DIR}" logs/m2.2 runs/m2.2

# Ensure vllm-router is up on :30000 -> :30001
if ! curl -fsS "http://127.0.0.1:30000/health" >/dev/null 2>&1; then
  RSI_ROUTER_LOG_DIR=logs/m2.2/router \
  RSI_ROUTER_PID_FILE=runs/m2.2/vllm_router.pid \
    bash baselines/aligned/launch-router.sh
  for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:30000/health" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  curl -fsS "http://127.0.0.1:30000/health" >/dev/null
fi

T0=$(date +%s)
PY_EVAL="${REPO_ROOT}/.venv/lmeval/bin/python"
if [[ ! -x "${PY_EVAL}" ]]; then
  PY_EVAL="python3"
fi

echo "1/5 Running functional checks (8/8)..."
"${PY_EVAL}" baselines/local/quality/run_functional_checks.py \
  --url http://127.0.0.1:30000 \
  --out "${OUT_DIR}/functional_results.json"

echo "2/5 Running Numerical Gate v2 (fail-closed repeatability + frozen B1A parity)..."
"${PY_EVAL}" scripts/m2_2_numerical_gate.py \
  --url http://127.0.0.1:30000 \
  --out "${OUT_DIR}/numerical_results.json" \
  --gate-out "${OUT_DIR}/numerical_gate_verdict.json" \
  --ref baselines/aligned/quality/numerical_reference.json \
  --tolerance "${TOLERANCE}"

echo "3/5 Running Local Suite v2 (${SUITE_MODE}, sandboxed python_test)..."
"${PY_EVAL}" scripts/m2_2_local_suite.py \
  --url http://127.0.0.1:30000 \
  --mode "${SUITE_MODE}" \
  --reps 1 \
  --out "${OUT_DIR}/local_suite_results.json"

echo "4/5 Running Concurrent Serving Stress Gate (${STRESS_MODE})..."
"${PY_EVAL}" scripts/m2_2_local_suite.py \
  --url http://127.0.0.1:30000 \
  --mode "${STRESS_MODE}" \
  --reps 1 \
  --out "${OUT_DIR}/concurrent_stress_results.json" || true

# Verify concurrent stress had 0 HTTP/timeout errors (semantic 17/17 sensitivity documented separately)
python3 - "${OUT_DIR}/concurrent_stress_results.json" <<'PY'
import json, pathlib, sys
d = json.loads(pathlib.Path(sys.argv[1]).read_text())
assert d.get("request_errors", 1) == 0, f"Concurrent stress had request errors: {d}"
assert d.get("total_cases") == 17, f"Incomplete stress run: {d}"
print(f"CONCURRENT_STRESS_OK: errs=0 passed={d.get('total_passed')}/17")
PY

if (( RUN_GSM8K == 1 )); then
  echo "5/5 Running GSM8K 5-shot (n=1319) + real DSpark AL..."
  mkdir -p "${OUT_DIR}/gsm8k_raw" "${OUT_DIR}/gsm8k_site"
  cp baselines/local/quality/tasks/lm_eval_sitecustomize.py "${OUT_DIR}/gsm8k_site/sitecustomize.py"

  curl -fsS "http://127.0.0.1:30001/metrics" > "${OUT_DIR}/gsm8k_worker_metrics_pre.txt"
  curl -fsS "http://127.0.0.1:30090/metrics" > "${OUT_DIR}/gsm8k_router_metrics_pre.txt" || true

  export HF_HOME="${REPO_ROOT}/runs/m1/hf_cache"
  export OPENAI_API_KEY="EMPTY"
  export PYTHONPATH="${OUT_DIR}/gsm8k_site:${PYTHONPATH:-}"
  "${REPO_ROOT}/.venv/lmeval/bin/lm_eval" run \
    --model local-chat-completions \
    --model_args "model=deepseek-ai/DeepSeek-V4.1-Flash,base_url=http://127.0.0.1:30000/v1/chat/completions,api_key=EMPTY,eos_string=</s>,max_retries=5,num_concurrent=48,timeout=1800,tokenized_requests=False,max_length=16384" \
    --gen_kwargs "max_tokens=12288,temperature=0,top_p=1" \
    --tasks gsm8k \
    --include_path baselines/local/quality/tasks \
    --num_fewshot 5 \
    --apply_chat_template \
    --log_samples \
    --output_path "${OUT_DIR}/gsm8k_raw" > "${OUT_DIR}/gsm8k_stdout.log" 2>&1

  curl -fsS "http://127.0.0.1:30001/metrics" > "${OUT_DIR}/gsm8k_worker_metrics_post.txt"
  curl -fsS "http://127.0.0.1:30090/metrics" > "${OUT_DIR}/gsm8k_router_metrics_post.txt" || true

  "${PY_EVAL}" scripts/m2_2_gsm8k_gate.py \
    --gsm8k-dir "${OUT_DIR}" \
    --out "${OUT_DIR}/gsm8k_gate_verdict.json"
fi

# Synthesize machine-readable aggregate correctness_gate.json
python3 - "${OUT_DIR}" "${RUN_GSM8K}" <<'PY'
import json, pathlib, sys

out_dir = pathlib.Path(sys.argv[1])
run_gsm8k = int(sys.argv[2]) == 1

func = json.loads((out_dir / "functional_results.json").read_text())
num = json.loads((out_dir / "numerical_gate_verdict.json").read_text())
suite = json.loads((out_dir / "local_suite_results.json").read_text())
stress = json.loads((out_dir / "concurrent_stress_results.json").read_text())

func_pass = func.get("passed_count") == 8 and func.get("total_count") == 8 and bool(func.get("all_passed"))
num_pass = num.get("status") == "PASS"
suite_pass = suite.get("status") == "PASS" and suite.get("total_passed") == 17
stress_reliability_pass = stress.get("request_errors", 1) == 0 and stress.get("total_cases") == 17
stress_content_pass = stress.get("total_passed") == stress.get("total_cases")

gsm_gate = {"status": "NOT_RUN"}
gsm_pass = False
if run_gsm8k:
    gsm = json.loads((out_dir / "gsm8k_gate_verdict.json").read_text())
    gsm_gate = gsm
    gsm_pass = gsm.get("status") == "PASS"

base_pass = func_pass and num_pass and suite_pass and stress_reliability_pass
overall = base_pass and gsm_pass
status = "PASS" if overall else ("PARTIAL" if base_pass and not run_gsm8k else "FAIL")
report = {
    "schema_version": 2,
    "overall_status": status,
    "functional_gate": {"status": "PASS" if func_pass else "FAIL", "passed": func.get("passed_count"), "total": func.get("total_count")},
    "numerical_gate": {"status": "PASS" if num_pass else "FAIL", "repeatability": num.get("repeatability_gate"), "reference_parity_status": num.get("reference_parity_gate", {}).get("status"), "max_lp_diff": num.get("reference_parity_gate", {}).get("max_logprob_abs_diff")},
    "local_suite_gate": {"status": "PASS" if suite_pass else "FAIL", "mode": suite.get("mode"), "passed": suite.get("total_passed"), "total": suite.get("total_cases")},
    "concurrent_stress_gate": {
        "status": "PASS" if stress_reliability_pass else "FAIL",
        "policy": "request_reliability_0_errors",
        "runner_status": stress.get("status"),
        "content_pass": stress_content_pass,
        "passed": stress.get("total_passed"),
        "total": stress.get("total_cases"),
        "request_errors": stress.get("request_errors"),
    },
    "gsm8k_gate": gsm_gate,
}
(out_dir / "correctness_gate.json").write_text(json.dumps(report, indent=2) + "\n")
print("CORRECTNESS_GATE_V2:", json.dumps(report, indent=2))
if status == "FAIL":
    sys.exit(1)
PY

T1=$(date +%s)
python3 scripts/m2_2_ledger.py record-stage-time --stage correctness --seconds "$(( T1 - T0 ))"
echo "M2.2 Evaluator v2 run complete in $(( T1 - T0 ))s -> ${OUT_DIR}"
