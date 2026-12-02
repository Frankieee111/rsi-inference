# M1.1 Model Correctness and Accuracy Requalification Report (Phase 6)

> **Date:** `2026-12-02` | **Milestone:** `M1.1 Phase 6`
> **Evaluated Configuration:** Aligned Local Baseline `B1A` (`DeepSeek-V4.1-Flash-1017` @ `1bae0e1…`, DP4/EP4/DP-attn) behind `vllm-router==0.1.14` (`127.0.0.1:30000`) under **real block speculative verification (`rejection_sample_method=block`)**.
> **Machine-Readable Manifest:** [`baselines/aligned/quality/manifest.yaml`](../../baselines/aligned/quality/manifest.yaml)

---

## 1. Executive Verdict

- **Correctness Requalification Verdict:** **`PASS`** across all four frozen M1 validation layers executed through the external `vllm-router` ingress (`http://127.0.0.1:30000`).
- **Regression vs Frozen B1:** **Zero regression (`Δ = 0.0000` on GSM8K strict & flexible match; `8/8` exact numerical text/token parity with `0.0` logprob diff; `8/8` functional checks; `17/17` local suite).**

| Validation Suite | Frozen B1 | Aligned B1A (via `vllm-router`) | Gate Threshold | Status |
|---|---:|---:|---:|---|
| Prompt Encoding & Tokenizer Suite | `7/7` exact match | `7/7` exact match (0-GPU pinned image) | `7/7` | **PASS** |
| Functional Serving Checks (`run_functional_checks.py`) | `8/8` | **`8/8`** | `8/8` | **PASS** |
| Numerical Determinism & NaN/Inf (`run_numerical_checks.py`) | `8/8` repeat, `0` NaN/Inf | **`8/8` repeat, `0` NaN/Inf, `8/8` vs B1 (`max diff = 0.0`)** | `8/8`, `0` NaN/Inf | **PASS** |
| Local Multi-Domain Suite (`run_local_suite.py`) | `17/17` (`100%`) | **`17/17` (`100%`)** | `17/17` | **PASS** |
| GSM8K 5-shot `strict-match` (`n_eff=1319`) | `0.9742 ± 0.0044` (`1,285/1,319`) | **`0.9742 ± 0.0044` (`1,285/1,319`)** | `>= 0.9600` (M0 floor `>= 0.90`) | **PASS** |
| GSM8K 5-shot `flexible-extract` (`n_eff=1319`) | `0.9735 ± 0.0044` (`1,284/1,319`) | **`0.9735 ± 0.0044` (`1,284/1,319`)** | Parity with B1 | **PASS** |
| Real DSpark Block AL (`GSM8K` Prometheus delta) | `3.0210` | **`3.0033`** (`89,788` drafts / `179,872` accepted) | Consistent real AL | **PASS** |

---

## 2. Detailed Results & Router Routing Observations

### 2.1 Functional & Numerical Determinism
- **`baselines/aligned/quality/functional_results.json` (`8/8 PASS`):** Basic completion, chat + `deepseek_v41` reasoning parser (`content="391"`, `reasoning` len `81`), multi-turn recall (`ALBATROSS-42`), 32K needle (`26,457` prompt tokens -> `EMERALD-9184`), stop string `"5"`, streaming `include_usage=true` (`35` chunks), mid-stream cancel + recovery (`HTTP 200`), and `32/32` concurrent batch (`1.70 s`).
- **`baselines/aligned/quality/numerical_reference.json` (`8/8 PASS`):** Across 8 deterministic prompts (`temperature=0.0`, `seed=42`, `logprobs=5`), repeated execution matched `8/8` on text and token IDs (`max_logprob_abs_diff = 0.0`), with `any_nan_or_inf = false`. Direct comparison against frozen B1 (`baselines/local/quality/numerical_reference.json`) also gave **`8/8` exact text and token parity (`max_logprob_abs_diff = 0.0`)**.

### 2.2 GSM8K 5-Shot (`n_eff = 1319`) & Sample-Level Diff vs B1
- **Scores:** `exact_match,strict-match = 0.9742229 ± 0.004365` (`1,285/1,319`); `exact_match,flexible-extract = 0.9734647 ± 0.004427` (`1,284/1,319`), identical to frozen B1 (`0.9742` / `0.9735`) and slightly above B0's published `0909` base reference (`0.9704` strict / `0.9697` flexible).
- **Sample-Level Diff (`baselines/aligned/quality/gsm8k_summary.json`):** `427/1,319` responses were character-identical to B1 and `10` items flipped (`5` gained in B1A, `5` gained in B1; symmetric net `0` delta).
- **Routing Note:** Because `lm_eval`'s `local-chat-completions` sends requests without `X-Correlation-ID` / `X-Session-ID`, `vllm-router`'s `consistent_hash` fell back to empty/headerless key and routed all `1,319` GSM8K requests to `@2` (`worker="http://127.0.0.1:30001@2": 1319`). Despite higher single-rank batch concurrency on `@2` slightly altering dynamic batching order (`10` flips, `AL = 3.0033` vs `3.0210`), aggregate accuracy remained identical (`1,285/1,319`) and wall-clock evaluation still finished rapidly (`~77 s` total CLI runtime).
- **Local Multi-Domain Suite (`baselines/aligned/quality/local_suite_results.json`):** `17/17` passed (`math_reasoning 5/5`, `coding 4/4`, `language_understanding 4/4`, `multi_turn 2/2`, `long_context 2/2`).

### 2.3 Real DSpark Speculative Acceptance Length (`baselines/aligned/quality/spec_acceptance_real.json`)
- Measured across the `n=1319` GSM8K run via worker `/metrics` counter deltas (`block` rejection sampling, 5 draft tokens):
  - `delta_drafts`: `89,788` (`delta_draft_tokens = 448,940`)
  - `delta_accepted_tokens`: `179,872`
  - **Realized Acceptance Length (`1 + accepted/drafts`):** **`3.0033`** (`pos 0..4`: `0.7539`, `0.5244`, `0.3495`, `0.2292`, `0.1463`).
