# M2.2 DEP (DP4 + EP4) Critical-Path Attribution Report

**Campaign:** `RSI-001` — Milestone `M2.2` (`RETAIN_NATIVE_VLLM`)  
**Target Operating Point:** DeepSeek V4.1 Flash-1017 (`B1A`: `TP1 / DP4 / EP4`, `synthetic AL=3.51`, `C=66`, `vllm-router==0.1.14` `consistent_hash` `:30000 -> :30001`)  
**Status:** Stage 1 Complete (`0` model downloads, GPUs 4–7 untouched, GPU 0–3 idle at `0 MiB`)

---

## 1. Fresh Matched `B1A` Baseline Controls & Reproducibility

Before profiling or optimization, unmodified `B1A` (`rsi-001-m22-b1a-ctrl`, session `m22-gpu-002-b1a_control_synth`, `7.9511 GPUh`) was measured across `900s`, `1800s`, and `3600s` windows (`experiments/m2.2/formal_comparison.json`):

| Run | Duration (s) | InfX Out Tput (tok/s) | AIPerf Out Tput (tok/s) | TTFT Avg (ms) | ITL Avg (ms) | ITL P99 (ms) | TPOT Avg (ms) | Errors (Prof / Warmup) | Drift vs Frozen B1A (`3429.57`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen `B1A` (M1.1 3×3600s) | 3600 | **3429.5661** | 3411.4376 | 1957.66 | 3.6843 | — | 3.6042 | 0 / — | `0.000%` |
| `B1A_M22_900s` | 919.65 | **3050.1664** | 3050.1134 | 1861.11 | 3.6267 | 5.4696 | 3.5086 | `0 / 3` | — (duration-matched) |
| `B1A_M22_1800s` | 1822.33 | **3196.5554** | 3196.5307 | 2000.02 | 3.6144 | 5.1678 | 3.5372 | `0 / 1` | — (duration-matched) |
| `B1A_M22_3600s_r1` | 3609.79 | **3424.3590** | 3405.2926 | 1997.70 | 3.7112 | 5.4016 | 3.6283 | `0 / 0` | **`-0.1518%`** (`PASS`) |

Full drift on `B1A_M22_3600s_r1` vs Frozen `B1A`: `infx_output_tput_tps = -0.1518%`, `output_tput_tps = -0.1801%`, `ttft_avg_ms = +2.0455%`, `itl_avg_ms = +0.7301%`, `tpot_avg_ms = +0.6687%`, `e2e_avg_ms = +1.0906%` (`drift_gate_pass = True`, `<3%` throughput / `<5%` mean-latency).

Already visible in `B1A_M22_3600s_r1` Prometheus engine deltas (`dp0..dp3`):
- `engine 0`: `3,471,771` gen tokens (`22,940,462` approx uncached prefill)
- `engine 1`: `2,279,610` gen tokens (`-34.3%` vs `engine 0`; `15,745,256` approx uncached prefill)
- `engine 2`: `3,470,987` gen tokens (`19,443,749` approx uncached prefill)
- `engine 3`: `3,139,575` gen tokens (`19,058,778` approx uncached prefill)

---

## 2. Profiling Methodology, Clock Alignment & Perturbation Audit

1. **NCU Hardware-Counter Smoke (`m22-gpu-003-phase5_ncu_smoke`, `0.0044 GPUh`):**  
   Non-root 1-GPU container (`ISOLATION_GPU_COUNT=1`) running `/opt/nvidia-profiler/nsight-compute/2026.3.1/ncu` on a `512×512` `bfloat16` matmul returned `ERR_NVGPUCTRPERM` due to host kernel policy `RmProfilingAdminOnly=1` (`MATMUL_OK`). Host kernel/driver state was left untouched per safety rules; kernel analysis therefore relies on Kineto kernel timings, `CLOCK_MONOTONIC_RAW` step/MoE probes, `.cuh` static structure, and targeted CUDA-event microbenchmarking.
2. **4-Rank Multi-Modal Profiling Run (`m22-gpu-004-phase5_critpath`, `0.7356 GPUh`):**  
   `B1A` (`rsi-001-m22-prof`) ran `270s` AgentX (`runs/m2.2/profiles/agentx_270s`, `498` profiled requests, `0` errors) with `RSI_ENABLE_TORCH_PROFILER=1` and `RSI_ENABLE_STEP_PROBE=1` (`time.clock_gettime_ns(CLOCK_MONOTONIC_RAW)` across `DP0..DP3`), triggering two `4s` Kineto captures (`C0_ramp` at `t=150s` and `C1_steady` at `t=254s`).
3. **Common Clock Alignment Verification:**  
   All 4 rank Kineto traces in both `M2.2_C0_ramp` and `M2.2_C1_steady` (plus `M2.1_C2_reference`) share identical `baseTimeNanoseconds = 1790857026000000000` (`common_clock_verified = true`), yielding **`0` unpaired MoE calls** across all `7,052` paired events in `C0` and `15,007` paired events in `C1`. Residual cross-rank host clock offset is sub-microsecond (`< 1 us` monotonic kernel clock vs `~2.5 us` median MoE skew in decode).
4. **Matched-Duration Perturbation Check (`279.52s` Window):**  
   Re-binning `B1A_M22_900s` (`1431.88`), `B1A_M22_1800s` (`1437.74`), and `B1A_M22_3600s_r1` (`1442.33`) to `[0, 279.52s]` yields a matched control mean of **`1437.3135 tok/s`**. `agentx_270s` (`1296.1234 tok/s`) shows **`-9.82%`** total throughput delta — flagged explicitly (`>5%`, `<10%`), driven by the two live stop-the-world Kineto gzip flushes (~`132 MB` compressed JSON across 4 ranks) occurring inside the `279.5s` window (`sched` hook mean overhead was only `0.253 ms/step`, `p50=0.097 ms`, `p99=2.862 ms`). Relative ratios inside active non-flush steps remain valid.

---

## 3. Finding #1: Severe Cross-DP Load Imbalance & Dummy-Batch Waste (`59.6%` of Steps)

Source: [aligned_step_inventory.json](../../profiles/m2.2/aligned_step_inventory.json)

Across **`19,551` aligned 4-rank DP step cycles** (`392,042.0 ms` excluding `>5s` inter-wave idle):

| Active Ranks in Step | Steps | % of Steps | Wall-Clock (ms) | % of Wall-Clock | Meaning |
|---:|---:|---:|---:|---:|---|
| **4 active (0 dummy)** | 7,892 | **40.36%** | 158,954.4 | **40.55%** | All 4 B200s execute real requests |
| **3 active (1 dummy)** | 5,945 | **30.41%** | 128,397.2 | **32.75%** | 1 GPU runs dummy batch; EP4 waits anyway |
| **2 active (2 dummy)** | 4,728 | **24.18%** | 77,233.6 | **19.70%** | 2 GPUs spin idle in dummy batches |
| **1 active (3 dummy)** | 880 | **4.50%** | 24,746.6 | **6.31%** | 3 GPUs idle; 1 GPU dictates step time |
| **0 active (all dummy)** | 106 | 0.54% | 2,710.2 | 0.69% | Wave drain boundary |

Only **`40.36%`** of DP cycles have work on all 4 ranks; **`59.09%`** (`11,553` cycles) execute `1–3` dummy ranks simultaneously. Per-rank active vs dummy disparity:

| Rank | Executed Steps | Dummy Steps | Dummy % | Decode Toks (4-active) | Prefill Toks (4-active) | Mean `n_decode` | Mean `n_wait` | `p99` Oldest Wait (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dp0` | 10,998 | **8,553** | **43.75%** | 65,892 | 3,840,933 | 1.41 | 0.24 | 2,089.61 |
| `dp1` | 14,440 | 5,111 | 26.14% | 84,762 | 3,532,953 | 1.80 | 0.47 | **26,875.15** |
| `dp2` | 15,151 | 4,400 | 22.51% | 67,278 | 3,827,092 | 1.44 | 0.22 | 1,307.04 |
| `dp3` | **19,150** | 401 | 2.05% | **118,974** | **5,414,141** | **2.55** | **0.68** | **22,493.20** |

Chronological quintiles prove this occurs both **during active load** (Quintile 0: `[2714, 3381, 3311, 3742]`; Quintile 2: `[3373, 3752, 2584, 3910]`) and severely at **tail drain** (Quintile 3: `[1342, 2505, 2032, 3910]`; Quintile 4: `[0, 1175, 3542, 3911]`).

**Root Cause in Code (`v1/engine/core_client.py:1815-1848`):**  
`vllm-router` sends all traffic to the single vLLM frontend (`:30001`), where `DPLBAsyncMPClient.get_core_engine_for_request` scores engines solely by `max(client_count * inflight, waiting + running)` and only adds a KV waiting penalty when `waiting > 0` **and** `kv_cache_usage > 0.50` (whereas AgentX `kv_usage` averages `7.9–12.6%`). It has zero visibility into uncached prompt tokens, queued work depth, or remaining sequence decode duration, so heavy prefill/long-output sequences pin onto `dp1`/`dp3` (`22–27s` wait queues) while `dp0` spins dummy `43.75%` of the time.

---

## 4. Finding #2: Cross-DP Prefill/Decode Asymmetry (`26.63%` Ramp Skew) & Scheduler Bypass

Source: [critical_path_budget.json](../../profiles/m2.2/critical_path_budget.json), [aligned_step_inventory.json](../../profiles/m2.2/aligned_step_inventory.json)

Comparing Kineto windows (each `4.02s` common wall-clock window):

| Metric | `M2.2_C0_ramp` (`t~150s`) | `M2.2_C1_steady` (`t~254s`) | `M2.1_C2_reference` |
|---|---:|---:|---:|
| Common Window Wall (ms) | 4,023.454 | 4,023.829 | 4,226.647 |
| Paired MoE Calls (`0` unpaired) | 7,052 | 15,007 | 13,545 |
| `sum_max_arrival_skew_ms` (% Wall) | **1,071.344 (26.63%)** | **127.096 (3.16%)** | **629.396 (14.89%)** |
| `sum_post_arrival_moe_ms` (% Wall) | **1,512.195 (37.58%)** | **1,823.628 (45.32%)** | **1,823.954 (43.15%)** |
| Arrival Skew `mean / p95 / p99 / max` (us) | 151.9 / 812 / 1,647 / 17,029 | 8.5 / 24.5 / 67.3 / 3,894 | 46.5 / 25.0 / 277.5 / 22,151 |
| `skew > 500 us` Events -> Wall (ms) | **590** -> **918.025 (22.82%)** | 22 -> 23.437 (0.58%) | 76 -> 507.124 (12.00%) |
| `all_gpu_idle_ms` (% Wall) | 220.956 (**5.49%**) | 31.361 (**0.78%**) | 24.881 (0.59%) |
| `cudaGraphLaunch` Exposed GPU Idle (dp0) | 4.279 ms (`98.21%` overlapped) | 2.613 ms (`99.35%` overlapped) | 4.873 ms (`98.26%` overlapped) |

Even though `B1A` sets `--prefill-schedule-interval 96` and `--long-prefill-token-threshold 3072`:
- **`81.9%` of prefill chunks on 4-active steps (`1,509 / 1,843`) exceeded `3,072` tokens** (`530` chunks in `16,385..32,768`, `451` in `8,193..16,384`, `528` in `3,073..8,192`, vs `236` in `1,025..3,072` and `98` in `1..1,024`).
- In the `161` asymmetric steps (`>=1` rank prefilling while `>=1` peer rank runs pure decode), two explicit code bypasses defeat `B1A`'s flags:
  1. **`zero_local_decode_bypassed_throttle` (`97` events):** `scheduler.py:751` (`defer_prefills = (throttle_prefills and not prefill_capacity_bound) and any(not r.is_prefill_chunk for r in self.running)`) checks **only local** decoding requests. A rank with `0` local decodes prefills immediately during throttled steps, ignoring decoding peers on the other 3 GPUs!
  2. **`gt3072_single_eligible_req_bypassed_threshold` (`25` events) & async unthrottled bursts (`142` cadence-release events):** `scheduler.py:760` sets `long_prefill_token_threshold = 0` when local `num_eligible_reqs <= 1`, unleashing unchunked `32,768`-token prefills (`~350 ms` steps like `step 11704–11706`) that stall all 3 decoding peer GPUs inside `sm100_fp8_fp4_mega_moe_impl` NVLink barriers!

---

## 5. Finding #3: Steady-State Decode Kernel Critical Path (`C1_steady`)

Source: [critical_path_budget.json](../../profiles/m2.2/critical_path_budget.json), [expert_workload_inventory.json](../../profiles/m2.2/expert_workload_inventory.json)

In `M2.2_C1_steady` (`4,023.83 ms` common window wall-clock; note individual kernel sums slightly exceed busy time `3,965.9 ms` due to ~`180 ms` dual-stream / NVLink overlap on `dp0`):

| Category / Kernel Family | `C1_steady` dp0 Gross Time (ms) | % of `4,023.8 ms` Wall | Key Kernels & Counts |
|---|---:|---:|---|
| **1. Mega-MoE (`post-arrival` critical path)** | **1,823.63** (`1,899.72` gross incl. `84 ms` dp0 wait) | **45.32%** (post-arrival) | `E384_topk6_BM16` (`13,820` calls, `1,721.63 ms`, **`124.58 us/call`**); `E128_topk3_BM16` (`1,047` calls, `72.43 ms`, `69.18 us/call`); `BM192/240/32` (`140` calls, `105.65 ms`) |
| **2. Dense GEMM (QKV/O/Shared)** | **951.20** | **23.64%** | FlashInfer `Sm100BlockScaledPersistentDenseGemm` (`44,139` + `3,344` calls = `530.36 ms`), `sm100_fp8_fp4_gemm_1d1d` (`15,007` calls, `181.31 ms`), `nvjet_sm100` (`129.65 ms`) |
| **3. Mega-mHC & HC Prenorm** | **414.45** | **10.30%** | `sm100_mega_mhc_impl` (`26,387` calls, `326.81 ms`), `mhc_pre_big_fuse_with_norm_tilelang` (`27.22 ms`), `sm100_tf32_hc_prenorm_gemm` (`21.10 ms`) — rising to `483.62 ms` (**`12.02%`**) in `C0_ramp` |
| **4. Sparse MLA & Indexer** | **364.23** | **9.05%** | `sm100::prefill::...::core_attn::fwd_kernel` (`15,047` calls, `324.46 ms`), `topk_select` (`29.63 ms`) |
| **5. Norm / RoPE / Quant / Other** | **335.63** | **8.34%** | `fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel` (`55.97 ms`), `_q_kv_norm_quant` (`37.76 ms`), `MXFP8Quantize` (`35.17 ms`) |
| **6. MoE Gate & Routing Prep** | **181.37** | **4.51%** | `sm100_bf16_mega_gate_impl` (`110.23 ms`), `_prepare_megamoe_inputs_kernel` (`33.60 ms`), `_compute_global_topk_indices_and_lens_kernel` (`27.76 ms`) |
| **7. Exposed `cudaGraphLaunch` Gap** | **2.61** | **0.06%** | `866` calls, `99.35%` overlapped on GPU |

Key kernel insight: `sm100_fp8_fp4_mega_moe_impl` (`45.3%`), `sm100_mega_mhc_impl` (`8.1%` standalone / `10.3–12.0%` family), `sm100_bf16_mega_gate_impl` (`2.7%`), and `_prepare_megamoe_inputs` + `_compute_global_topk_indices_and_lens` (`1.5%`) together represent **`60.1%` of steady-state decode GPU time**, and all four have modifiable `.cuh` / Python JIT sources in `runs/m2.2/src/vllm_worktree/` without needing host NCU counter access. Conversely, `cudaGraphLaunch` is already `98.2–99.4%` hidden (`0.06–0.11%` exposed) and host `Scheduler.schedule()` averages only `0.253 ms`.
