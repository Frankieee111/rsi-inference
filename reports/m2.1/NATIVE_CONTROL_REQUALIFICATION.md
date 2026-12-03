# M2.1 Phase 3 — Matched Native B1A Control Requalification

- **Campaign / Milestone:** RSI-001 / M2.1 (`RETAIN_NATIVE_VLLM`)
- **Reference Baseline (Frozen Denominator):** `B1A-dsv41flash-1017-vllm-b200-4gpu-dp4-ep4-router-c66` (`baselines/aligned/BASELINE_FREEZE.json`)
- **Engine Image Digest:** `vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0` (`vllm 0.33.0rc1.dev573+g40941f2c4.d20261103`, `flashinfer 0.7.2.post1`)
- **Router:** `vllm-router==0.1.14` (`consistent_hash`, `:30000 -> :30001`)
- **Hardware Scope:** Approved physical GPU 0–3 (`nvidia-smi -L count=4` verified inside containers); protected GPU 4–7 untouched (`178043 / 178111 / 178107 / 177789 MiB` constant throughout).
- **Sessions:**
  - `m21-gpu-001-b1a_control_synth`: `RSI_SPEC_MODE=synthetic` (`AL=3.51`), `6.3089 GPUh` (`300s` + `900s` + `3,600s`).
  - `m21-gpu-002-b1a_control_block`: `RSI_SPEC_MODE=block`, `0.2522 GPUh` (`functional 8/8` + `numerical 8/8` + `local_suite 17/17`).

## 1. Runtime Configuration & Topology Verification

All B1A runtime invariants matched the frozen baseline:
- **Topology:** `DP=4, EP=4, TP=1` across physical GPUs 0–3.
- **Model & KV Cache:** `/models/dsv41flash` (DeepSeek V4.1 Flash-1017), `--kv-cache-dtype fp8`, `--max-model-len 1048576`, `--kv-cache-memory-bytes 12884901888`.
- **Execution Mode:** `FULL_AND_PIECEWISE` CUDA Graphs (`max_cudagraph_capture_size=8190`, `decoder_replay_cudagraph_capture_sizes` up to `4096`), DSpark speculative decoding (`num_speculative_tokens=5`), Engram (`cpu_offload=false, embedding_across_dp=true`), `deep_gemm_mega_moe`, `FLASHMLA_MEGA_ATTN_DSV41`.

## 2. Throughput & Latency Comparison (`synthetic`, `AL=3.51`)

| Metric | Frozen B1A (3-run mean) | Fresh M2.1 `control_3600s_1` | Drift vs Frozen B1A | Fresh M2.1 `bench_900s` | Fresh M2.1 `bench_300s` |
|---|---:|---:|---:|---:|---:|
| Profiled duration (s) | — | `3,619.18` | — | `925.18` | `302.59` |
| Profiled requests (ok / err) | — | `11,954 / 0` | `100.0%` | `2,784 / 0` | `— / 0` |
| **InferenceX output tput (tok/s)** | **`3,429.57`** | **`3,429.05`** | **`-0.015%`** | `3,043.99` | `1,375.91` |
| **AIPerf output tput (tok/s)** | **`3,411.44`** | **`3,418.83`** | **`+0.217%`** | `3,043.94` | `1,375.86` |
| Mean TTFT (ms) | `1,957.66` | `1,958.39` | `+0.037%` | `1,828.42` | `678.58` |
| Mean ITL (ms) | `3.6843` | `3.6805` | `-0.103%` | `3.5758` | `3.0877` |
| Mean TPOT (ms) | `3.6042` | `3.6055` | `+0.036%` | `3.4935` | `2.9194` |
| Observed Server Prefix Cache Hit | `96.4287%` | `95.9498%` | `-0.48 pp` | `93.1802%` | `86.8924%` |
| Theoretical Prefix Cache Hit | — | `97.3885%` | — | `97.0882%` | — |
| Prometheus DSpark AL | — | `3.5096` | — | `3.5091` | `3.5088` |

> **Screening Window Calibration:** `bench_300s` is still warming prefix cache (`86.89%` hit rate) and must be used only for smoke/early-prefill comparison against `1,375.91 tok/s`. `bench_900s` reaches steady-state regime (`3,043.99 tok/s`, matching M1.1 Exp B `3,049.19 tok/s` within `-0.17%`, `93.18%` cache hit) and serves as the fast candidate diagnostic screen.

## 3. Telemetry & Per-Rank Load Distribution (`control_3600s_1`)

- **Host DRAM:** Mean `27.658 GiB`, Peak `27.98 GiB`.
- **Per-GPU Peak HBM (MiB):** `[177246, 177310, 177278, 177296]`.
- **Per-GPU Mean Utilization (%):** `[95.01, 94.22, 94.54, 94.56]`.
- **Mean GPU Power (W):** `721.38 W`.
- **Per-Engine Request Distribution:**
  - `dp0`: cache hit `95.8045%`, prompt `424,920,066`, generation `2,535,646`
  - `dp1`: cache hit `96.5337%`, prompt `567,771,344`, generation `3,578,377`
  - `dp2`: cache hit `96.0416%`, prompt `504,875,893`, generation `3,108,155`
  - `dp3`: cache hit `95.1749%`, prompt `407,942,004`, generation `3,188,908`

## 4. Correctness Requalification (`block` Rejection Mode)

Executed on fresh unchanged `rsi-001-m21-ctrl-blk` via `:30000`:
- **Functional checks (`runs/m2.1/control/correctness/functional_results.json`):** **`8/8 PASS`** (`all_passed=true`, incl. 32K long-context needle, chat+reasoning, streaming usage, cancellation recovery, 32-way concurrency).
- **Numerical checks (`runs/m2.1/control/correctness/numerical_results.json`):** **`8/8 PASS`**, `any_nan_or_inf=false`, deterministic repeat `text=8/8`, `tokens=8/8`, parity vs frozen B1A reference **`text=8/8, tokens=8/8, max_logprob_abs_diff=0.000000`**.
- **Local multi-domain suite (`runs/m2.1/control/correctness/local_suite_results.json`):** **`17/17 PASS`** (`math_reasoning=5/5`, `coding=4/4`, `language_understanding=4/4`, `multi_turn=2/2`, `long_context=2/2`).

## 5. Drift Gate Verdict

- **Throughput Drift:** `-0.015%` (InfX) / `+0.217%` (AIPerf) — strictly inside `±3%` trigger.
- **Latency Drift:** TTFT `+0.037%`, ITL `-0.103%`, TPOT `+0.036%` — strictly inside `±5%` trigger.
- **Verdict:** **`PASS — MATCHED_NATIVE_CONTROL_VERIFIED`**. Frozen B1A remains the authoritative campaign denominator (`3,429.57 tok/s` InfX / `3,411.44 tok/s` AIPerf), with fresh matched controls recorded (`control_3600s_1 = 3,429.05 tok/s`, `bench_900s = 3,043.99 tok/s`).
