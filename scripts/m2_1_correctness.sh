#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/m2_1_correctness.sh — Frozen B1A Correctness Suite Runner for M2.1
#
# Usage:
#   scripts/m2_1_correctness.sh <out_dir> [--gsm8k]
# Requires a running block-rejection worker on :30001 (routes via :30000).
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OUT_DIR="${1:?Usage: m2_1_correctness.sh <out_dir> [--gsm8k]}"
RUN_GSM8K=0
if [[ "${2:-}" == "--gsm8k" ]]; then
  RUN_GSM8K=1
fi

mkdir -p "${OUT_DIR}" logs/m2.1 runs/m2.1

# Ensure vllm-router is up on :30000 -> :30001
if ! curl -fsS "http://127.0.0.1:30000/health" >/dev/null 2>&1; then
  RSI_ROUTER_LOG_DIR=logs/m2.1/router \
  RSI_ROUTER_PID_FILE=runs/m2.1/vllm_router.pid \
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

echo "1/3 Running functional checks (8/8)..."
"${PY_EVAL}" baselines/local/quality/run_functional_checks.py \
  --url http://127.0.0.1:30000 \
  --out "${OUT_DIR}/functional_results.json"

echo "2/3 Running numerical checks (8/8 + parity vs B1A)..."
"${PY_EVAL}" baselines/local/quality/run_numerical_checks.py \
  --url http://127.0.0.1:30000 \
  --out "${OUT_DIR}/numerical_results.json"

# Verify 0 NaN/Inf, 8/8 repeat, and compare against frozen B1A numerical reference
python3 - "${OUT_DIR}/numerical_results.json" "baselines/aligned/quality/numerical_reference.json" <<'PY'
import json, sys
cur = json.load(open(sys.argv[1]))
ref = json.load(open(sys.argv[2]))
assert not cur["any_nan_or_inf"], "FAIL: NaN/Inf detected!"
assert cur["exact_text_repeat_matches"] == 8, f"FAIL: repeat text {cur['exact_text_repeat_matches']}/8"
assert cur["exact_token_repeat_matches"] == 8, f"FAIL: repeat token {cur['exact_token_repeat_matches']}/8"
text_match = sum(1 for a, b in zip(cur["records"], ref["records"]) if a["run1"]["text"] == b["run1"]["text"])
tok_match = sum(1 for a, b in zip(cur["records"], ref["records"]) if a["run1"]["tokens"] == b["run1"]["tokens"])
max_lp = 0.0
for a, b in zip(cur["records"], ref["records"]):
    for x, y in zip(a["run1"]["token_logprobs"], b["run1"]["token_logprobs"]):
        if x is not None and y is not None:
            max_lp = max(max_lp, abs(x - y))
print(f"NUMERICAL_PARITY_VS_B1A: text={text_match}/8 tokens={tok_match}/8 max_lp_diff={max_lp:.6f}")
PY

echo "3/3 Running local multi-domain suite (17/17)..."
"${PY_EVAL}" baselines/local/quality/run_local_suite.py \
  --url http://127.0.0.1:30000 \
  --out "${OUT_DIR}/local_suite_results.json"

python3 - "${OUT_DIR}/functional_results.json" "${OUT_DIR}/local_suite_results.json" <<'PY'
import json, sys
f = json.load(open(sys.argv[1]))
l = json.load(open(sys.argv[2]))
assert f["passed_count"] == 8 and f["total_count"] == 8 and f.get("all_passed"), f"FAIL: functional {f.get('passed_count')}/{f.get('total_count')}"
assert l["total_passed"] == 17 and l["total_cases"] == 17, f"FAIL: local_suite {l['total_passed']}/{l['total_cases']}"
print("CORE_GATES_PASS: functional=8/8 numerical=8/8 local_suite=17/17")
PY

if (( RUN_GSM8K == 1 )); then
  echo "4/4 Running GSM8K 5-shot (n=1319) + real DSpark AL..."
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

  python3 - "${OUT_DIR}" "baselines/aligned/quality/gsm8k_summary.json" <<'PY'
import json, pathlib, re, sys

out_dir = pathlib.Path(sys.argv[1])
res_file = next(out_dir.glob("gsm8k_raw/**/results_*.json"))
raw = json.loads(res_file.read_text())
g = raw["results"]["gsm8k"]
strict = g["exact_match,strict-match"]
flex = g["exact_match,flexible-extract"]

# Spec acceptance delta
def sum_metric(txt, names):
    tot = 0.0
    for n in names:
        vals = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(n)}\{{[^}}]*\}}\s+([0-9eE.+\-]+)$", txt, re.M)]
        if vals:
            return sum(vals)
    return tot

pre = (out_dir / "gsm8k_worker_metrics_pre.txt").read_text()
post = (out_dir / "gsm8k_worker_metrics_post.txt").read_text()
d_drafts = sum_metric(post, ["vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"]) - sum_metric(pre, ["vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"])
d_acc = sum_metric(post, ["vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens"]) - sum_metric(pre, ["vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens"])
real_al = (1.0 + d_acc / d_drafts) if d_drafts > 0 else None

summary = {
    "source_file": str(res_file),
    "strict_match": strict,
    "flexible_extract": flex,
    "n_eff": raw.get("n-samples", {}).get("gsm8k", {}).get("effective"),
    "delta_drafts": int(d_drafts),
    "delta_accepted_tokens": int(d_acc),
    "real_dspark_al": round(real_al, 4) if real_al is not None else None,
    "total_evaluation_time_seconds": raw.get("total_evaluation_time_seconds"),
}
(out_dir / "gsm8k_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("GSM8K_SUMMARY:", json.dumps(summary))
assert strict >= 0.9600, f"FAIL: GSM8K strict {strict:.4f} < 0.9600"
PY
fi

T1=$(date +%s)
python3 scripts/m2_1_ledger.py record-stage-time --stage correctness --seconds "$(( T1 - T0 ))"
echo "Correctness run complete in $(( T1 - T0 ))s -> ${OUT_DIR}"
