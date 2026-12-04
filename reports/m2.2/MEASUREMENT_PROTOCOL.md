# M2.2 Measurement, Experimental Ladder & Promotion Protocol

> **Campaign:** `RSI-001` | **Milestone:** `M2.2`
> **Effective Date:** `2026-12-03` (frozen prior to any M2.2 candidate evaluation)

---

## 1. Immutable Operating Point & Metric Definitions

- **Engine & Model:** Native vLLM `40941f2c` (`vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0`), DeepSeek V4.1 Flash-1017 (`1bae0e1088993b9b82de08f59de5be5a34e42170`), 4× B200 TP1/DP4/EP4, `vllm-router==0.1.14` (`consistent_hash`, retries disabled).
- **Primary Formal Metric:** InferenceX `infx_output_tput_tps = sum(output_sequence_length) / ((max(request_end_ns) - min(request_start_ns)) / 1e9)` over all error-free `benchmark_phase == "profiling"` requests in `profile_export.jsonl`.
- **Secondary Throughput Metric:** AIPerf `output_token_throughput.avg` reported separately (never mixed with InferenceX denominator).
- **Latency Definitions:** `inter_token_latency` (ITL) and `1000 / output_token_throughput_per_user` (request TPOT) are reported separately and never substituted for each other; `TTFT` and `E2E` reported with `avg`, `p50`, `p90`, `p99`.
- **Error Accounting (`scripts/m2_2_analyze_bench.py`):** Explicitly report `profiling_error_count` and `warmup_error_count` from `profile_export.jsonl` + AIPerf `error_summary` (fixing the missing `error_request_count` key in `m1_1_analyze_bench.py`). Any `profiling_error_count > 0` beyond threshold or new request failure invalidates a run or triggers investigation.
- **Denominators:**
  - **Cumulative gain vs Frozen B1A:** `100 * (candidate_formal_3x3600_mean_infx / 3429.5661 - 1)`.
  - **Matched gain:** `100 * (candidate_mean_infx / contemporaneous_matched_control_mean_infx - 1)` at the **exact same duration** (`900s`, `1800s`, or `3600s`).
  - Never compare `300s`, `900s`, or `1800s` throughput against `3429.57`.

---

## 2. Five-Tier Experimental Ladder (L0–L4)

| Tier | Scope & Duration | Repetitions | Purpose & Gate |
|---|---|---:|---|
| **L0** | Static build (`scripts/m2_2_build.sh`), source/binary SHA256 lock, scheduler replay / unit tests | 1 | Syntax, import provenance, zero-GPU logic/scheduler invariants |
| **L1** | 1-GPU isolated cold-L2 CUDA-Graph kernel microbench (local ops) OR 4-GPU distributed Mega-MoE replay; PLUS `block`-mode Core Evaluator v2 (`8/8` func, `8/8` num repeat & vs B1A, `17/17` Local Suite v2 + concurrent stress) | 1+ (fixed protocol) | Reject local-no-speedup kernels before 4-GPU spend; enforce fail-closed numerical & suite parity before any L3/L4 promotion |
| **L2** | `900s` AgentX `C=66` (`synthetic AL=3.51`), fresh cache reset, matched `900s` B1A control | 1 initial, max `2` repeats per unchanged variant | Rapid screening. Pre-declared noise floor (`[0–900s]` B1A `CV=0.62%`): gain `< +1.0%` requires strong causal critical-path evidence to advance; `< +0.5%` rejected |
| **L3** | `1800s` AgentX `C=66` (`synthetic AL=3.51`), matched `1800s` B1A control | Max `1` intermediate confirmation | Shortlist verification covering both `[300–900s]` ramp and `[900–1800s]` heavy-prefill/long-output window (`CV=0.33%`) before spending 3×3600s |
| **L4** | `3600s` AgentX `C=66` (`synthetic AL=3.51`) + full `block`-mode Evaluator v2 including `GSM8K 5-shot (n=1319)` & real DSpark AL | `3` valid `3600s` runs (max `5` formal attempts) vs matched `3600s` B1A controls | Sole gate for `VERIFIED_PROMOTED` status and parent eligibility |

*Note:* Short `120–300s` runs are allowed strictly for crash/dispatch/profiling smoke, NEVER for throughput ranking.

---

## 3. Noise Thresholds, Latency Guardrails & Acceptance Criteria

1. **Control Drift Gate:** Fresh `B1A` `3600s` control must remain within `±3.0%` throughput (`3326.7–3532.4 tok/s`) and `±5.0%` mean latencies vs Frozen `B1A`; otherwise halt and audit environment before testing candidates.
2. **Pre-Declared Screen & Promotion Thresholds:**
   - **Empirical B1A 3600s variance (6 historical runs):** `mean = 3429.00 tok/s`, `std = 2.19 tok/s`, `CV = 0.064%`, `max_deviation = ±0.11%`.
   - **L2 (`900s`) screening threshold:** `>= +1.0%` InfX throughput vs matched `900s` control (with latency guardrails met), OR `>= +0.5%` if backed by direct critical-path telemetry and promoted to L3 `1800s` confirmation. Any latency-Pareto candidate must show clear TTFT/ITL Pareto improvement with no throughput regression.
   - **L4 (`3600s`) promotion threshold:** Reproducible gain across `3` valid `3600s` runs exceeding measured paired control noise (`>= +0.5%` minimum if `3/3` runs strictly exceed all control runs and 95% t-CI lower bound `> +0.2%`, target practical significance `>= +1.0%`), with **both** InferenceX and AIPerf directional agreement (no denominator-only artifact).
3. **Latency & Reliability Guardrails (vs both Frozen B1A and Contemporaneous Matched Control):**
   - **Mean ITL & Mean Request TPOT:** Desired regression `<= +3.0%`; **hard rejection** if `> +5.0%`.
   - **Mean TTFT:** **Hard rejection** if `> +5.0%`.
   - **Tail Latencies (`p99` TTFT, `p99` ITL):** Investigate any regression `> +5.0%`; **reject** sustained material regression `> +10.0%` or any new SLA/timeout/error failure.
   - **Pareto Rule:** Throughput gains achieved by regressing ITL/TPOT beyond guardrails are `REJECTED_LATENCY_REGRESSION`; latency-only wins without throughput gain are recorded as `PARETO_LATENCY_ONLY` (not claimed toward `+10%` throughput).
4. **Correctness Gate:** Zero relaxation of Evaluator v2 (`8/8` functional, `8/8` numerical repeatability & frozen reference parity, `17/17` Local Suite v2 + concurrent stress, `GSM8K strict >= 0.9600` AND paired non-regression bounds predeclared in `EVALUATOR_V2_QUALIFICATION.md`).
5. **Lineage & Budget:** `PROVISIONAL` candidates must be rolled back before testing any unrelated hypothesis. Combinations require a registered candidate slot and full L4 qualification.
