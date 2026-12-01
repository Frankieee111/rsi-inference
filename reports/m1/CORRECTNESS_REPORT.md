# M1 Model Correctness and Accuracy Baseline Report — RSI-001

> Date: 2026-12-01 (M1 Phase 6).
> Evaluated Configuration: Local Baseline `B1` (`DeepSeek-V4.1-Flash-1017` @ `1bae0e1…`, DP4/EP4/DP-attn) under **real speculative verification (`rejection_sample_method=block`)**, NOT synthetic acceptance length.
> Machine-readable manifest: `baselines/local/quality/manifest.yaml`.

## 1. Executive Verdict

- **Correctness Status:** **`PASS`** across all four validation layers (Functional `8/8`, Numerical `8/8` deterministic with `0` NaN/Inf, InferenceX GSM8K `0.9742` strict / `0.9735` flexible on `n_eff=1319`, Local Multi-Domain Suite `17/17`).
- **M2 Regression Gate Frozen:** Any M2 candidate must be evaluated under `rejection_sample_method=block` using these identical frozen harnesses and pass all checks without relaxing thresholds.

## 2. Functional Correctness (`baselines/local/quality/functional_results.json`)

| Check | Result | Key Observation |
|---|---|---|
| Basic `/v1/completions` | **PASS** | Coherent completion, `finish_reason=stop` |
| Chat & Reasoning parser (`deepseek_v41`) | **PASS** | `content="391"`, `reasoning` field populated (`81` chars, `21` reasoning tokens). *Note:* `vllm-rs` returns reasoning in `message.reasoning` rather than `message.reasoning_content`. |
| Multi-turn dialogue | **PASS** | Exact recall of prior-turn state (`ALBATROSS-42`) |
| Long-context needle (`26,457` tokens) | **PASS** | Exact passkey retrieval (`EMERALD-9184`) across sparse MLA context |
| EOS / custom `stop` handling | **PASS** | Stopped cleanly on `"5"` (`finish_reason=stop`, `stop_reason="5"`) |
| AgentX streaming (`include_usage=true`) | **PASS** | 34 streamed chunks + trailing `usage` chunk |
| Mid-stream request cancellation | **PASS** | Aborted after 5 chunks; server remained healthy (`HTTP 200`) and served follow-up completions cleanly |
| 32-way concurrent batch | **PASS** | `32/32` succeeded in `1.21 s` |

## 3. Numerical Correctness (`baselines/local/quality/numerical_reference.json`)

- **Protocol:** 8 deterministic prompts (`temperature=0.0`, `seed=42`, `max_tokens=64`, `logprobs=5`), executed twice.
- **NaN / Inf detected:** `false` (0 across all tokens and top-5 logprobs).
- **Repeatability:** `8/8` exact text match, `8/8` exact token sequence match, `max_logprob_abs_diff = 0.0`.
- **Scope note:** OpenAI `/v1/completions` exposes top-5 logprobs and token strings, not full-vocabulary raw logit tensors; this limitation is recorded honestly and no full-logit equivalence is claimed.

## 4. Model Quality Evaluation

### 4.1 InferenceX-Aligned GSM8K (`n_eff = 1319`, 5-shot)
- **Harness:** Pinned `EleutherAI/lm-evaluation-harness` @ `b315ef3b05176acc9732bb7fdec116abe1ecc476`, task `baselines/local/quality/tasks/gsm8k.yaml`, patch `lm_eval_sitecustomize.py`, `num_concurrent=48`, `max_tokens=12288`, `max_length=16384`, `temperature=0`.
- **Local B1 (`1017`, DP4/EP4, `block`):**
  - **`exact_match, strict-match`:** **`0.9742 ± 0.0044`** (exceeds `0.90` threshold; InferenceX B0 base reference `0.9704`)
  - **`exact_match, flexible-extract`:** **`0.9735 ± 0.0044`** (InferenceX B0 base reference `0.9697`)

### 4.2 Frozen Local Multi-Domain Suite (`17/17 = 100%`)
Executed via `baselines/local/quality/run_local_suite.py` (`baselines/local/quality/local_suite.jsonl`):
- `math_reasoning`: **5/5**
- `coding` (Python unit-test execution verified): **4/4**
- `language_understanding` (comprehension, MCQ, strict JSON, logic): **4/4**
- `multi_turn` (state tracking across edits): **2/2**
- `long_context` (16K & 32K retrieval): **2/2**

## 5. Real Speculative Decoding Verification (`baselines/local/quality/spec_acceptance_real.json`)

Measured via `/metrics` Prometheus counter deltas across the full `n=1319` GSM8K evaluation (`rejection_sample_method=block`, 5 DSpark draft tokens):
- `delta_drafts`: `88,736` (`delta_draft_tokens = 443,680`)
- `delta_accepted_tokens`: `179,336`
- **Realized Acceptance Length (`AL = 1 + accepted/drafts`):** **`3.0210`**
- **Per-position acceptance rates:** pos0=`0.7581`, pos1=`0.5293`, pos2=`0.3521`, pos3=`0.2323`, pos4=`0.1493`
- **Comparison note:** InferenceX B0 throughput runs force `rejection_sample_method=synthetic` with `synthetic_acceptance_length=3.51` (calibrated to SPEED-Bench Qualitative coding). The GSM8K real `block`-verification AL (`3.0210`) reflects true DSpark verification on math reasoning and must never be conflated with synthetic `3.51` throughput runs.
