# M2.1 Retrospective Audit — Integrity, Lineage, Evaluator & Metric Audit

> **Campaign:** `RSI-001` | **Milestone:** `M2.2` (P0 Gate Repair)
> **Audited Commit:** `286cab178bf5278f9e1f0a6951a79e7e68110817` (M2.1 tag `m2.1-native-vllm-rsi-v0.1.0` -> peeled `5502887a`)
> **Base Provenance:** Upstream vLLM `40941f2c4ba96fba0a7e282a5355e89cd74d9ac5`, frozen image `vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0`, runtime `0.33.0rc1.dev573+g40941f2c4.d20261103.cu134`; M2.2 clean extracted `b1a-base` worktrees `vllm_worktree=fcaeb8d9`, `flashinfer_worktree=d60c9e67`.
> **Frozen Checksums Verified:** `B1` (`baselines/local/BASELINE_FREEZE.json`: `9/9` SHA256 OK), `B1A` (`baselines/aligned/BASELINE_FREEZE.json`: `15/15` SHA256 OK).

---

## 1. Local Raw Evidence Availability Audit

All primary M2.1 raw evidence directories under `runs/m2.1/` and `runs/m1.1/` are locally present and intact:
- **M1.1 Frozen `B1A` (3×3600s):** `runs/m1.1/bench_run_{1,2,3}/aiperf_artifacts/{profile_export.jsonl,profile_export_aiperf.json}`, `runs/m1.1/gsm8k_raw/` — present.
- **M2.1 Fresh Controls:** `runs/m2.1/control/{bench_300s,bench_900s,bench_3600s_1,correctness}`, `runs/m2.1/final_val/{ctrl_3600_r2,ctrl_3600_r3,b1a_correctness}` — present.
- **M2.1 Candidate Runs (`F01–F04`, `K01`, `K04`):** `runs/m2.1/candidates/*`, `runs/m2.1/final_val/{k01_3600_r1,k01_3600_r2,k01_3600_r3,k01_correctness,k01_autotune_summary.json}` — present.
- **M2.1 Profiling Traces:** `runs/m2.1/profiles/{profiles/torch_prof,profiles/shapes,nsys,baseline_kernel_bench.json,kbench_mxfp8_v2.json,kbench_bf16_v2.json,k01_f03_1gpu_matrix.json,k01_wsk_parity.json,k02_mhc_1gpu.json,k04_prep_gate_1gpu.json}` — present.

---

## 2. Numerical Gate Source-Level Defect Audit (§4.1)

Inspection of `scripts/m2_1_correctness.sh` (lines 52–68) and `baselines/local/quality/run_numerical_checks.py` confirms four concrete evaluator defects:

1. **Print-Only Reference Comparison (No Fail-Closed Gate):**
   `scripts/m2_1_correctness.sh:57-67` asserted `not any_nan_or_inf`, `exact_text_repeat_matches == 8`, and `exact_token_repeat_matches == 8`, then computed `text_match`, `tok_match`, and `max_lp`, and **only printed** `NUMERICAL_PARITY_VS_B1A: text=... tokens=... max_lp_diff=...` with exit code `0`.
   - **Verified Consequence on `K01_a1` (`runs/m2.1/final_val/k01_correctness/numerical_results.json`):**
     - `text_match = 5 / 8` (`num_00`, `num_03`, `num_07` diverged!)
     - `tok_match = 5 / 8`
     - `len_match = 7 / 8` (`num_00` generated `43` tokens vs frozen `B1A` `50` tokens!)
     - `max_lp_diff = 1.589179` (`num_03`: `1.5892`, `num_07`: `1.2651`, `num_00`: `0.6416`, `num_05`: `0.2845`, `num_06`: `0.2070`, `num_02`: `0.0672`, `num_01`: `0.0573`).
     - Yet `K01_a1` passed Phase 12 correctness and was provisionally promoted (`PROVISIONAL`) because within-candidate repeatability (`run1 == run2`) was `8/8`.
2. **Silent Array Truncation via `zip()`:**
   Both `scripts/m2_1_correctness.sh:63-64` and `run_numerical_checks.py:75` iterate `zip(a["run1"]["token_logprobs"], b["run1"]["token_logprobs"])` without verifying equal array lengths or non-empty arrays. On `num_00`, `K01_a1` (`43` tokens) vs `B1A` (`50` tokens) silently dropped tokens `43..49`. On empty arrays, `max_lp` would silently stay `0.0`.
3. **Missing `run2` NaN/Inf and Null-Schema Checks:**
   `run_numerical_checks.py:91` sets `any_nan_or_inf` solely from `r["run1"]["nan_or_inf"]`, ignoring `run2`, and skips `None` logprobs (`if x is not None and y is not None`) without enforcing which indices may legitimately be `None` (e.g., index `0` only if prompt token has no logprob, never generation tokens).
4. **Missing Case ID / Parameter / Token-ID Checks:**
   Reference comparisons indexed positional lists rather than validating exact expected ID sets (`num_00..num_07`), absence of duplicates, matching prompts/decoding parameters, `finish_reason`, or true token IDs (OpenAI `/v1/completions` `logprobs.tokens` returns token strings, not integer token IDs).

**M2.2 Remediation:** Implemented in `scripts/m2_2_numerical_gate.py` with fail-closed exit status, separate repeatability vs frozen-B1A reference gates, strict schema/length/ID/null/NaN checks, and negative unit tests in `tests/test_m2_2_gates.py`.

---

## 3. Local Multi-Domain Suite (`lang_03` Concurrency Sensitivity) Audit (§4.2)

- **Observed Failure:** In `baselines/local/quality/run_local_suite.py:94-95`, all 17 cases are dispatched concurrently (`ThreadPoolExecutor(max_workers=8)`) to `http://127.0.0.1:30000` (`vllm-router==0.1.14`, `--policy consistent_hash`) **without any session/request-id HTTP header**.
- **Raw Failures Verified:**
  - `runs/m2.1/control/correctness/local_suite_results.json`: `17/17` PASS.
  - `runs/m2.1/final_val/k01_correctness/local_suite_results.json`: `16/17` (`lang_03` returned `{"entity":"NVIDIA Blackwell B200 architecture","year":2024}`, expected `"NVIDIA"`).
  - `runs/m2.1/final_val/b1a_correctness/local_suite_results.json` (unmodified `B1A`): `16/17` (`lang_03` returned `"NVIDIA Blackwell B200 architecture"`).
  - `runs/m2.1/final_val/b1a_lang03_probe.json` (isolated `c=1` B1A): `2/2` PASS (`"NVIDIA"`).
- **Router Inspection (`.venv/vllm-router`):** Binary inspection of `vllm_router_rs.abi3.so` and `router.py` confirms `--policy consistent_hash` checks session/user/tenant/request headers (`x-session-id`, `x-user-id`, `x-tenant-id`, `x-request-id`, `x-correlation-id`) or falls back to request hashing. Without explicit per-case `X-Session-ID` headers, concurrent `max_workers=8` requests can hash/route onto rank `@2` together and undergo different FP accumulation/batching sizes (`M>1` vs `M=1`).
- **Host Execution Security Defect:** `baselines/local/quality/run_local_suite.py:56` calls `exec(code, ns)` directly on model-generated Python on the host.
- **M2.2 Remediation:** `scripts/m2_2_local_suite.py` keeps the frozen dataset/prompts/scorer (`entity == "NVIDIA"`, `17/17`) completely intact, runs `python_test` inside an isolated non-root `--network=none --read-only` Docker sandbox, and tests `legacy_concurrent`, `session_header_concurrent`, and `serial_deterministic` (3 fixed reps each) on clean `B1A` before locking the v2 protocol.

---

## 4. Candidate Lineage & Complete 12-Attempt Audit (§4.3)

In M2.1, `K01_a1` (`WarpSplitK._MAX_M=32` + DSpark M-buckets) was provisionally promoted after 2×900s diagnostic (`+0.67%`), and **three subsequent attempts (`F04_a1`, `K02_a1`, `K04_a1`) used `K01_a1` as their parent** before `K01_a1` failed Phase 14 (`-0.073%` formal 3×3600s, `5/8` numerical parity, `16/17` `local_suite`).

| Attempt # | ID | Category | M2.1 Recorded Parent | M2.2 Lineage Audit Classification | Scope | M2.1 Result Summary |
|---:|---|---|---|---|---|---|
| 1 | `F01_a1` | framework | `b1a-base` | `PARENT_VALID` / `REJECTED` | E2E 900s | `+2.18%` InfX, `-53.3%` TTFT, **`+17.9%` ITL** (`>5%` gate) |
| 2 | `F01_a2` | framework | `b1a-base` | `PARENT_VALID` / `REJECTED` | E2E 900s | `+2.28%` InfX, `-46.9%` TTFT, **`+7.89%` ITL** (`>5%` gate) |
| 3 | `F01_a3` | framework | `b1a-base` | `PARENT_VALID` / `REJECTED` | E2E 900s + blk | `+2.53%` InfX, `-37.2%` TTFT, `+5.36%` ITL, `16/17` local_suite |
| 4 | `F02_a1` | framework | `b1a-base` | `PARENT_VALID` / `REJECTED` | E2E 900s | `+0.34%` InfX / `-0.18%` AIPerf (noise) |
| 5 | `F02_a2` | framework | `b1a-base` | `PARENT_VALID` / `REJECTED` | E2E 900s | `-0.46%` InfX (noise/regression) |
| 6 | `F02_a3` | framework | `b1a-base` | `PARENT_VALID` / `REJECTED` | E2E 900s | `-0.26%` InfX (noise/regression) |
| 7 | `K03_a1` | kernel | `b1a-base` | `PARENT_VALID` / `REJECTED_1GPU_GATE` | 1-GPU isolated | BF16 `lm_head` cuBLAS `209–219us`; FlashInfer `1.8×–2.6×` slower at `M>=12` |
| 8 | `F03_a1` | framework | `b1a-base` | `PARENT_VALID` / `REJECTED` | E2E 900s | `-0.12%` InfX (DSpark buckets without `_MAX_M=32` didn't shift tactic) |
| 9 | `K01_a1` | kernel | `b1a-base` | `PARENT_VALID` / `REJECTED_FORMAL` | 1-GPU + E2E 3×3600s | 1-GPU `+15.32%`; 2×900s `+0.67%`; **3×3600s `-0.073%` InfX (`3425.93`), `5/8` num parity, `16/17` local** |
| 10 | `F04_a1` | framework | `K01_a1` | **`PARENT_UNQUALIFIED` (E2E)** | E2E 900s | `-0.59%` vs `K01_a1` (3046.14 vs 3064.26); conditional on rejected `K01_a1`, not independent `B1A` evidence |
| 11 | `K02_a1` | kernel | `K01_a1` | **`PARENT_UNQUALIFIED` (provenance)** / 1-GPU isolated unaffected | 1-GPU isolated | DeepGEMM `sm100_mega_mhc_impl` `11.40–12.03us` (sync-bound). Isolated 1-GPU kernel timing unaffected by vLLM parent, but ledger provenance marked `PARENT_UNQUALIFIED` |
| 12 | `K04_a1` | kernel | `K01_a1` | **`PARENT_UNQUALIFIED` (E2E)** | E2E 900s + 1-GPU | 1-GPU `_prepare_dflash_inputs` `15.6->3.07us`; E2E `-0.36%` vs `K01_a1` (`3053.23`), conditional on rejected `K01_a1` |

**M2.2 Remediation:** `scripts/m2_2_ledger.py` enforces fail-closed `validate_parent_eligibility()`: only `B1A` or a `VERIFIED_PROMOTED` candidate (with `3×3600s` formal pass + complete Evaluator v2 pass including GSM8K + matching `source_tree_sha256` and `binary_provenance_sha256`) can be registered as a parent. `PROVISIONAL` candidates are explicitly refused.

---

## 5. Metric, Error-Accounting & Duration-Dependence Audit (§4.4)

### 5.1 InferenceX vs AIPerf Metric Definitions & Analyzer Bug
Cross-checking `scripts/m1_1_analyze_bench.py` directly against raw `profile_export.jsonl` and `profile_export_aiperf.json`:
1. **`infx_output_tput_tps`:** Exact ratio `sum(output_sequence_length) / ((max_end_ns - min_start_ns) / 1e9)` over all requests with `benchmark_phase == "profiling"` and `not error`. Matches `out_sum / aiperf_dur` to 4 decimal places (`3428.2636` vs `3428.2634` in `m21_3600s_r2`).
2. **Why `output_tput_tps` (AIPerf) is ~0.3–0.6% lower than `infx_output_tput_tps` at 3600s (`3405..3423` vs `3428..3429`), while matching at 300s & 900s:**
   - Every 3600s run has a `16.0–25.4s` post-`3600s` request-drain tail (`last_start = 3599.7–3599.85s`, `last_end = 3615.7–3625.2s`). InferenceX divides total profiled output tokens by the full `(last_end - first_start)` span, whereas AIPerf aggregates chunk/request intervals with slightly higher variance across the drain boundary (`CV = 0.2746%` vs InfX `CV = 0.0157%` in M2.1, `0.2675%` vs `0.0921%` in M1.1).
3. **Why InfX CV (`0.0157%` M2.1, `0.0921%` M1.1) is extraordinarily tight across 3600s runs:**
   - `semianalysis_cc_traces_weka_062126` replays **deterministic multi-turn conversation traces** (`C=66` credit-gated sessions, identical `conversation_id`/`turn_index` sequence). Across the 3 M2.1 controls, `total_output_tokens_profiled` (`12.410M`, `12.396M`, `12.427M`) and `span_duration_s` (`3619.18s`, `3615.72s`, `3625.16s`) co-varied linearly (`±0.13%`), leaving their ratio `3429.05 / 3428.26 / 3428.02` within `0.03%`! That low CV is real deterministic closed-loop workload convergence, NOT an artifact of client rate-limiting (the client keeps `C=66` slots saturated).
4. **Analyzer Error-Count Bug Found (`m1_1_analyze_bench.py:197`):**
   `m1_1_analyze_bench.py` reads `error_request_count` from `profile_export_aiperf.json`, which does **not** contain that key (AIPerf emits `error_summary` and `request_error_rate` instead), so `request_error_count` silently reported `0` even when `profile_export.jsonl` contained `records_error_dropped` (`1–4` `InvalidInferenceResultError` records, e.g., `K01_a1/bench_900` had `4` errors and `F01_a3` had `3` errors!). M2.2 adds `scripts/m2_2_analyze_bench.py` to report **both** warmup errors and profiling errors explicitly from `profile_export.jsonl` AND `error_summary`, while keeping `m1_1_analyze_bench.py` untouched.

### 5.2 Quantitative Explanation of Duration Dependence (`300s -> 900s -> 1800s -> 3600s`)

Re-binning all **6 historical 3600s `B1A` runs** (`3× M1.1` + `3× M2.1`) from raw `profile_export.jsonl` by `(request_end_ns - min_start_ns)`:

| Window | Mean Output Tput across 6 B1A Runs (tok/s) | Min..Max (tok/s) | CV (%) | Mean Input Len (tok) | Mean Output Len (tok) | Observed Workload Phase |
|---|---:|---:|---:|---:|---:|---|
| Dedicated `300s` (`m21`) | `1375.91` | — | — | `83,428` | `734` | Early turns, cold/ramping cache (`86.89%` hit) |
| Sliced `[0–300s]` (6×3600s) | `1377.5` | `1352.3–1392.3` | `1.10%` | `83,338` | `728` | Matches dedicated `300s` closely |
| Dedicated `900s` (`m21`) | `3043.99` | — | — | `132,758` | `1,012` | Ramp + initial multi-turn (`93.18%` hit) |
| Sliced `[0–900s]` (6×3600s) | `3083.5` | `3067.1–3114.3` | `0.62%` | `132,639` | `1,001` | Moderate variance (`0.62%` CV) |
| **Sliced `[0–1800s]` (6×3600s)** | **`3184.4`** | **`3172.0–3200.2`** | **`0.33%`** | **`135,730`** | **`1,049`** | Includes `[300–900s]` (`3935 tok/s`) + heavy `[900–1800s]` (`3285 tok/s`) |
| Sliced `[1800–3600s]` (6×3600s) | `3687.2` | `3677.5–3702.5` | `0.25%` | `157,209` | `1,027` | High-hit multi-turn steady state |
| **Full `3600s` (6×3600s)** | **`3429.00`** | **`3426.54–3432.84`** | **`0.064%`** | **`147,388`** | **`1,038`** | Full benchmark operating point (`96.4%` hit) |

**Conclusion on 1800s L3 Intermediate Screen:**
- `0–1800s` (`~3,184 tok/s`) is **7.1% below** the `3600s` operating point (`3,429.57 tok/s`), so it must **NEVER** be compared against `3429.57`.
- However, across the 6 `B1A` runs, `[0–1800s]` cuts run-to-run CV nearly in half compared to `900s` (`0.33%` vs `0.62%`) and covers the heaviest `[900–1800s]` uncached/long-output region.
- Therefore, M2.2 adopts a dedicated matched **`1800s` B1A control** as the **L3 intermediate screen denominator** (paired strictly against `1800s` candidate runs), while retaining **`3× 3600s` paired controls** for **L4 formal qualification**.
