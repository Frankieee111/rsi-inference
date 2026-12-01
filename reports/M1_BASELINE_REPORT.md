# M1 Baseline Reproduction, Correctness & Profiling Report — RSI-001

> **Campaign:** `RSI-001` | **Milestone:** `M1 — InferenceX Baseline Reproduction, Correctness Validation and Profiling`
> **Date:** `2026-12-01` | **Authorization Window:** Approved GPUs `0–3` (`2026-12-01T13:49:31Z` to `2026-12-02T01:15:00Z`; mandatory 30-min cleanup cutoff `2026-12-02T00:45:00Z`)
> **Frozen Baseline ID:** `B1-dsv41flash-1017-vllm-b200-4gpu-dp4-ep4-c66`
> **Baseline Classification:** `LOCAL_BASELINE` | **Qualification Status:** `QUALIFIED` (`23/24` gates `PASS`, `1/24` `PARTIAL` [`M1-G20` due to `ncu` unavailable in frozen image/host])

---

## A. Executive Summary

M1 established, correctness-validated, profiled, and froze the **B1 Local Baseline** for `DeepSeek-V4.1-Flash-1017` (`rev 1bae0e1088993b9b82de08f59de5be5a34e42170`, 48 shards reused read-only) on **4× NVIDIA B200** (physical GPUs 0–3, strictly isolated via Docker device UUID allowlists, non-root `uid=1002`, `--cap-drop=ALL`, and a verified independent watchdog).

- **B1 Formal Throughput (3× 3,600 s AgentX `C=66`, `synthetic AL=3.51`):** Mean **`2,322.70` output tok/s** (`580.68` tok/s/GPU), median **`2,306.93` tok/s**, std **`30.58` tok/s**, **CV = `1.317%`** (`STABLE`), mean TTFT **`10.902 s`**, mean ITL **`4.594 ms`**, mean request-level TPOT **`4.000 ms`** (`P50 = 3.955 ms`).
- **B1 vs InferenceX B0 (`41894132869`, `3,419.10` tok/s, TTFT `1.989 s`):** `-32.07%` output throughput and `5.48×` higher mean TTFT. Per the M0/M1 classification protocol, B1 is classified **`LOCAL_BASELINE`** (not `STRICT_REPRODUCTION` or `APPROXIMATE_REPRODUCTION`) due to both differing model weights (`48/48` shards differ between `1017` and base `314113f8`) and the use of vLLM's internal Rust DP4 frontend instead of B0's external `vllm-router==0.1.14 consistent_hash` sidecar (lowering server prefix-cache hit rate from `96.55%` theoretical to **`76.26%`** measured).
- **Correctness (`block` rejection mode):** Functional checks **`8/8 PASS`**, numerical checks **`8/8` exact repeat matches with `0` NaN/Inf** (`max_logprob_abs_diff = 0.0`), **GSM8K 5-shot (`n=1319`) `exact_match,strict-match = 0.9742 ± 0.0044`** (`flexible-extract = 0.9735 ± 0.0044`, exceeding the `>= 0.90` floor and B0 reference `0.9704`), local multi-domain suite **`17/17` (`1.0`)**, and **real DSpark acceptance length = `3.0210`**.
- **Profiling (`PyTorch Kineto`, 2× 4 s windows across `dp0..dp3`):** Captured 8 traces (`157 MiB` raw, analyzed in `profiles/kineto_detailed_breakdown.json`). `nsys` and `ncu` are absent in both the frozen container image and host (unchanged per isolation constraints) and deferred to M2.
- **Resource & Safety Compliance:** Used **`15.5878` GPU-hours** (`14,029.0` GPU-seconds across 3 completed sessions) out of `28.0` preferred (`48.0` ceiling); **`0` model weight downloads**; **`>= 183 GiB` free on `/`** throughout; **`0` disturbances to protected GPUs 4–7** (`178041, 178103, 178105, 177787 MiB` unchanged). Did **not** enter M2 optimization.

---

## B. Baseline Comparison: InferenceX Reference (B0) vs Frozen Local Baseline (B1)

| Dimension / Metric | B0 — InferenceX Public Reference | B1 — Frozen Local Baseline (Mean `n=3`) | Delta / Note |
|---|---|---|---|
| **Run / Baseline ID** | `41894132869` (published `2026-11-05`) | `B1-dsv41flash-1017-vllm-b200-4gpu-dp4-ep4-c66` | Traceable B0 manifest in `baselines/inferencex/manifest.yaml` |
| **Classification** | `UPSTREAM_REFERENCE` | **`LOCAL_BASELINE`** (`QUALIFIED`) | 48/48 weights + DP routing differ |
| **Model Checkpoint** | `DeepSeek-V4.1-Flash` base @ `314113f8…` | `DeepSeek-V4.1-Flash-1017` @ `1bae0e10…` | Read-only reuse, 48 shards |
| **Container Image** | `vllm/vllm-openai@sha256:13e92fcd…` | Identical pinned digest (`vllm 0.33.0rc1.dev573+g40941f2c4`) | Identical engine binary & stack |
| **Parallelism / Concurrency** | 4× B200, DP4 / EP4 / DP-attn, `C=66` | 4× B200, DP4 / EP4 / DP-attn, `C=66` | Matched |
| **DP Frontend / Prefix Routing** | External `vllm-router==0.1.14` (`consistent_hash`) | Internal `vllm-rs` DP4 coordinator (`VLLM_USE_RUST_FRONTEND=1`) | Causes `76.26%` vs `96.55%` prefix hit gap |
| **Speculative Mode (Throughput)** | DSpark `synthetic`, `AL=3.51` | DSpark `synthetic`, `AL=3.51` (`3.5101` measured) | Matched |
| **Output Throughput (tok/s)** | **3,419.10** | **2,322.70** (CV `1.317%`) | **-1,096.40 tok/s (-32.07%)** |
| **Output Throughput / GPU (tok/s)** | 854.78 | 580.68 | -274.10 tok/s/GPU (-32.07%) |
| **Total Throughput (tok/s)** | 487,574.87 | 274,938.27 | -212,636.59 tok/s (-43.61%) |
| **Mean / P50 TTFT (s)** | 1.989 / 1.008 | 10.902 / 2.691 | 5.48× / 2.67× |
| **Mean ITL (ms)** | 3.70 | 4.594 (`P50=3.955`) | +24.16% |
| **Mean TPOT (ms)** | 3.70 | 4.000 (`1/user_tput`, `P50=3.955`) | +8.11% |
| **GSM8K 5-shot (`strict` / `flex`)** | 0.9704 / 0.9697 | **0.9742 / 0.9735** (`n=1319`) | +0.38 pp (evaluated in `block` mode) |
| **Mean Per-GPU Power (W)** | 762.94 W | 735.92 W | -3.54% |

---

## C. B1 Formal Benchmark Results (Phase 7)

All 3 formal 3,600 s AgentX replay runs (`agentx-harness==1.0.14`, `semianalysisai/cc-traces-weka-062126` @ `23f152f6`) ran back-to-back on `rsi-001-b1-synth` with `POST /reset_prefix_cache` (`HTTP 200`) and 15 s settle between runs (evidence in `baselines/local/summary.json` and `reports/m1/BASELINE_BENCHMARK_REPORT.md`):

| Run | Benchmark ID | Duration (s) | Output (tok/s) | /GPU (tok/s) | Total (tok/s) | Req OK / Err | Mean TTFT (s) | Mean ITL (ms) | Mean TPOT_approx (ms) | Server Prefix Hit (%) | Realized AL | Peak HBM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Run 1 | `c00fd5d4c4a2` | 3,621.12 | 2,357.95 | 589.49 | 279,683.44 | 8,797 / 1 | 10.681 | 4.880 | 4.064 | 76.579 | 3.5099 | 177,544 |
| Run 2 | `0f64bcef4112` | 3,628.99 | 2,303.23 | 575.81 | 274,702.86 | 8,610 / 2 | 11.055 | 4.774 | 4.046 | 76.311 | 3.5098 | 177,620 |
| Run 3 | `046bce7b8189` | 3,628.91 | 2,306.93 | 576.73 | 270,428.52 | 8,580 / 1 | 10.968 | 4.128 | 3.892 | 75.888 | 3.5105 | 177,624 |
| **Mean / CV** | `n=3` | 3,626.34 | **2,322.70** (`1.317%`) | 580.68 | 274,938.27 (`1.685%`) | 99.985% OK | **10.902** (`1.793%`) | **4.594** (`8.868%`) | **4.000** (`2.363%`) | **76.259** (`0.457%`) | 3.5101 | Max 177,624 |

---

## D. Correctness & Acceptance Validation (Phases 3, 5 & 6)

Evaluated on `rsi-001-b1-block` (`rejection_sample_method=block`, `enable_adaptive_verification=false`) with exact tokenization verified against `/models/dsv41flash/encoding/encoding.py` (`7/7` exact string & token-ID match; `baselines/local/tokenizer_manifest.yaml`):

| Check Suite | Method & Dataset | Result | Target / Gate | Report / Artifact |
|---|---|---|---|---|
| **Prompt Encoding Alignment** | 7-case regression (chat, multi-turn, DSML tools, 14k context) | **7/7 exact match** (`vllm` vs `encoding.py`) | Zero template drift | `reports/m1/PROMPT_ENCODING_AUDIT.md` |
| **Functional Smoke** | Multi-turn, thinking, DSML tool calls (`message.reasoning`), streaming | **8/8 PASS** | 8/8 required | `baselines/local/quality/functional_results.json` |
| **Numerical Stability** | 8 fixed greedy probes × repeat determinism + logprobs | **8/8 exact**, `0` NaN/Inf, `0.0` logprob diff | Zero NaN/Inf | `baselines/local/quality/numerical_reference.json` |
| **GSM8K 5-Shot** | `lm-eval@b315ef3b`, `n=1319`, `conc=48`, `max_tokens=12288` | **`0.9742 ± 0.0044`** strict / `0.9735` flex | `>= 0.90` (`>= 0.96` M2 gate) | `baselines/local/quality/gsm8k_summary.json` |
| **Local Multi-Domain Suite** | Math (5), Python-tested Code (4), Language (4), Multi-turn (2), 16K/32K Long-Ctx (2) | **17/17 (`1.0`)** | 17/17 | `baselines/local/quality/local_suite_results.json` |
| **Real DSpark Acceptance Length** | Prometheus delta during GSM8K (`88,736` drafts, `179,336` accepted) | **`3.0210`** (`pos0..4: 0.758..0.149`) | Reference vs `3.51` synthetic | `baselines/local/quality/spec_acceptance_real.json` |

---

## E. Profiling & Bottleneck Summary (Phase 8)

Full details in `reports/m1/PROFILING_REPORT.md` and `reports/m1/BOTTLENECK_SUMMARY.md`:

- **Measured Kineto Breakdown (`dp0..dp3`, 2× 4 s steady-state captures):**
  - Busy ranks (`dp0, dp1, dp3`): **`98.53%–98.78%` GPU busy**, `~1.12×` multi-stream overlap.
  - **`dp2` rank imbalance (`[MEASURED]`):** **`80.07%` busy (`820.5 ms` idle)** in Cap 1 and **`89.87%` busy (`407.2 ms` idle)** in Cap 2, driven by `deep_gemm::sm100_fp8_fp4_mega_moe_impl<34560u, 5120u, 2304u, 128u, ...>` taking **`55.7–56.3 ms` on `dp2`** vs **`810.8–816.9 ms`** (Cap 1) and **`410.3–413.9 ms`** (Cap 2) on `dp0/dp1/dp3`.
  - **Operator Shares (busy ranks `dp0/dp1/dp3`, 100% kernel attribution):** MoE Mega-GEMM **`46.8%–50.0%`**, Dense Linear GEMM/Gate **`20.2%–21.4%`**, mHC Hyper-Connection micro-kernels **`15.1%–15.4%`**, Sparse MLA Attention **`6.5%–8.4%`**, Norm/RoPE/Quant **`2.5%–2.6%`**, Indexer/Top-K **`2.0%–2.3%`**, Other/Prep **`1.7%–1.9%`**, PyTorch Elementwise **`0.8%–0.9%`**, Speculative/Sampling **`0.48%–0.55%`**, Engram **`0.23%–0.33%`**.
  - **Host Sync & Disabled Fusions:** CPU `cudaEventSynchronize` waits **`3,145–3,464 ms` per 4.1 s trace** (`273–291` calls), CUDA Graph launches take **`296–324 ms`**, and `CompilationMode.NONE` runs with `fuse_attn_quant`, `fuse_allreduce_rms`, `enable_qk_norm_rope_fusion`, and `fuse_rope_kvcache_cat_mla` all disabled (`False`).

---

## F. Resource, Budget, Retry & Isolation Accounting

Exact ledger from `runs/m1/budget_ledger.json`:

| Metric / Session | Details | Consumed / Limit |
|---|---|---|
| `gpu-001-phase5_6_block_correctness` (`rsi-001-b1-block`) | `15:03:53Z`–`15:20:08Z`, 4× B200 | `975.0 s` (`1.0833 GPUh`) |
| `gpu-002-phase7_synthetic_bench` (`rsi-001-b1-synth`) | `15:20:48Z`–`18:48:02Z`, 4× B200 | `12,434.0 s` (`13.8156 GPUh`) |
| `gpu-003-phase8_kineto_profiling` (`rsi-001-b1-prof`) | `18:48:16Z`–`18:58:36Z`, 4× B200 | `620.0 s` (`0.6889 GPUh`) |
| **Total GPU Usage** | **3 completed sessions (4× B200)** | **`15.5878 / 28.0` preferred GPUh** (`48.0` ceiling; `35.8%` remaining preferred buffer) |
| **Retry Counters** | `model_launch`: `3/3`; `formal_benchmark`: `4/5` (1 fast fail + 3 OK); `system_profiling`: `2/2`; `kernel_profiling`: `0/3`; all others `0` | Within all retry caps |
| **Model Downloads & Storage** | Read-only local bind mount | **`0` weight downloads**; `/` disk `223 GiB -> 183 GiB` (`>= 100 GiB` floor) |
| **Isolation & Protected GPUs 4–7** | Docker UUID allowlist + `uid=1002` + `--cap-drop=ALL` + watchdog (`deadline 00:45Z`) | `0` foreign disturbances (`178041/178103/178105/177787 MiB` unchanged) |

---

## G. M1 Gate Matrix (`M1-G01` through `M1-G24`)

| Gate | Requirement | Status | Primary Evidence |
|---|---|---|---|
| `M1-G01` | M0 integrity & skill symlink/script safety validation | `PASS` | `reports/m1/SKILL_RUNTIME_VALIDATION.md` |
| `M1-G02` | Explicit GPU 0–3 authorization & deadline window check | `PASS` | `runs/m1/budget_ledger.json`, `configs/local/m1_resources.local.yaml` |
| `M1-G03` | Docker UUID allowlist + non-root container GPU isolation verified | `PASS` | `reports/m1/RESOURCE_QUALIFICATION.md` |
| `M1-G04` | Protected GPUs 4–7 untouched throughout M1 | `PASS` | `baselines/local/summary.json`, `nvidia-smi` |
| `M1-G05` | Watchdog deadline enforcement script tested & active during GPU runs | `PASS` | `scripts/m1_watchdog.sh`, `reports/m1/RESOURCE_QUALIFICATION.md` |
| `M1-G06` | Pinned InferenceX vLLM image pulled by immutable digest | `PASS` | `baselines/local/environment-manifest.yaml` |
| `M1-G07` | Read-only local model mount verified (`0` weight downloads) | `PASS` | `reports/m1/RESOURCE_QUALIFICATION.md`, `runs/m1/budget_ledger.json` |
| `M1-G08` | Container runtime stack & CLI arg compatibility verified | `PASS` | `reports/m1/CONTAINER_ENVIRONMENT.md` |
| `M1-G09` | Offline benchmark (`agentx`) & eval (`lm-eval`) clients staged | `PASS` | `reports/m1/CONTAINER_ENVIRONMENT.md` |
| `M1-G10` | Prompt encoding & DSML tool template aligned (`vllm` vs `encoding.py`) | `PASS` | `baselines/local/tokenizer_manifest.yaml`, `reports/m1/PROMPT_ENCODING_AUDIT.md` |
| `M1-G11` | B1 recipe & B0 diff frozen prior to formal runs | `PASS` | `baselines/local/manifest.yaml`, `reports/m1/BASELINE_RECIPE_DIFF.md` |
| `M1-G12` | Inference serving container launches cleanly on isolated GPU 0–3 | `PASS` | `baselines/local/launch.sh`, `runs/m1/budget_ledger.json` |
| `M1-G13` | Functional smoke checks (`thinking`, DSML tools, multi-turn, stream) | `PASS` | `baselines/local/quality/functional_results.json` (`8/8`) |
| `M1-G14` | Numerical determinism & NaN/Inf zero-tolerance probe | `PASS` | `baselines/local/quality/numerical_reference.json` (`8/8`) |
| `M1-G15` | Frozen GSM8K 5-shot (`n=1319`) correctness baseline | `PASS` | `baselines/local/quality/gsm8k_summary.json` (`0.9742`) |
| `M1-G16` | Multi-domain local suite (math/code/lang/multi-turn/long-ctx) | `PASS` | `baselines/local/quality/local_suite_results.json` (`17/17`) |
| `M1-G17` | Real speculative DSpark acceptance length measured & logged | `PASS` | `baselines/local/quality/spec_acceptance_real.json` (`3.0210`) |
| `M1-G18` | `>= 3` valid formal 3,600 s AgentX runs with CV `<= 3%` & honest classification | `PASS` | `baselines/local/summary.json` (`CV=1.317%`, `LOCAL_BASELINE`) |
| `M1-G19` | System-level steady-state profiling captured & analyzed across all ranks | `PASS` | `profiles/kineto_detailed_breakdown.json`, `reports/m1/PROFILING_REPORT.md` |
| `M1-G20` | Hardware kernel roofline/stall profiling (`ncu`) | **`PARTIAL`** | `profiles/manifest.yaml` (`ncu` absent in frozen image & host; kernel time attribution via Kineto) |
| `M1-G21` | Evidence-backed bottleneck ranking completed without M2 drift | `PASS` | `reports/m1/BOTTLENECK_SUMMARY.md` |
| `M1-G22` | B1 baseline frozen with SHA256 digests (`BASELINE_FREEZE.json`) | `PASS` | `baselines/local/BASELINE_FREEZE.json` |
| `M1-G23` | Budget (`<= 28 GPUh`), retry limits, and `/` disk (`>= 100 GiB`) respected | `PASS` | `runs/m1/budget_ledger.json` (`15.5878 GPUh`, `183 GiB` free) |
| `M1-G24` | Clean GPU release, watchdog stop, preflight PASS, hygiene check & Git sync | `PASS` | `docs/m1/HANDOFF_M2.md`, `configs/campaigns/RSI-001.yaml` |

## H. Non-Goals, Limitations & M2 Boundary

- No M2 framework/kernel optimizations were applied in M1; SGLang Secondary Target (`C=256`, ~`858 GB` host DRAM) remained deferred per M0/M1 resource boundaries.
- M1 GPU authorization (`2026-12-02T01:15:00Z`) does **not** carry over to M2; M2 requires a fresh hardware reservation and owner approval of M2 budgets in `configs/campaigns/RSI-001.yaml`.
