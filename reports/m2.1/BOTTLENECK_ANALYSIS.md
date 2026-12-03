# M2.1 Phase 4 & 5 — Dense Profiling & Bottleneck Analysis

- **Campaign / Milestone:** RSI-001 / M2.1 (`RETAIN_NATIVE_VLLM`)
- **Sessions:**
  - `m21-gpu-003-phase4_kineto_shapes` (`0.8522 GPUh`, 4× B200, AgentX `C=66`, `RSI_ENABLE_TORCH_PROFILER=1`, `RSI_ENABLE_SHAPE_PROBE=1`, 2× 4s Kineto captures across `dp0..dp3` + runtime tensor shape probes).
  - `m21-gpu-006-phase5_nsys_ncu_kbench` (`0.0061 GPUh`, 1× B200, unprivileged `nsys 2026.3.2.476` `--trace=cuda-sw,nvtx`, isolated `scripts/m2_1_kernel_bench.py`, and unprivileged `ncu 2026.3.1` permission check).
- **Primary Evidence Files:**
  - `profiles/m2.1/hotspot_inventory.json`
  - `profiles/m2.1/runtime_shape_inventory.json`
  - `runs/m2.1/profiles/baseline_kernel_bench.json`
  - `runs/m2.1/profiles/nsys/m21_stats_cuda_gpu_kern_sum.csv`

---

## 1. Profiler Tooling & Hardware-Counter Status

- **Nsight Systems (`2026.3.2.476`):** Qualified inside unprivileged container (`--trace=cuda-sw,nvtx --sample=none --cpuctxsw=none --gpu-metrics-devices=none`). Trace `runs/m2.1/profiles/nsys/m21_kernels.nsys-rep` + SQLite & CSV summaries (`cuda_gpu_kern_sum`, `cuda_api_sum`) extracted cleanly.
- **Nsight Compute (`2026.3.1.0`):** Confirmed blocked by host `RmProfilingAdminOnly=1` (`ERR_NVGPUCTRPERM`, `NCU_RC=1` logged at `runs/m2.1/profiles/nsys/ncu_check.log`). Per policy, no escalation was attempted and zero SM/SOL/IPC hardware counters are fabricated. All conclusions below rest on Kineto kernel/stream/host timestamps, CUDA events, launch geometry (`grid`, `block`, `registers per thread`, `shared memory`), `nsys` software trace, source inspection, and isolated 1-GPU benchmarks.

---

## 2. Executive Summary of Measured Bottlenecks

Across active steady-state ranks (`capture_1` `dp0..dp2` and `capture_2` `dp1..dp3`):
- **Measured GPU Busy Fraction:** **`97.61%–98.75%`** (`52.8–96.7 ms` pure GPU idle gap per `~4.04–4.24 s` window, i.e., `1.25%–2.39%` idle). Note: one outlier async event inflated `window_ms` on `dp3` (`capture_1`) and `dp0` (`capture_2`), so per-rank percentages below focus on active steady-state windows.
- **Inter-Stream Overlap:** `overlap_ratio` = **`1.062`** (`capture_2`, decode `M=12/18`) vs **`1.197`** (`capture_1`, `M=6` where `mhc` runs overlapped).

### 10-Category GPU Activity Attribution (4-Rank Steady-State `capture_2`, `hotspot_inventory.json`)

| Category | 4-Rank Sum (ms) | Share (%) | Launch Count | Key Observed Kernels |
|---|---:|---:|---:|---|
| `moe_mega_gemm` | `8,934.92` | **`50.29%`** | `54,352` | `sm100_fp8_fp4_mega_moe_impl` (target 384E/topk6 & DFlash 128E/topk3) |
| `dense_linear_gemm_and_gate` | `4,105.36` | **`23.11%`** | `409,049` | `Sm100BlockScaledPersistentDenseGemmKernel`, `gemm_1d1d`, `nvjet_sm100_tst`, `sm100_bf16_mega_gate`, `WarpSplitK` |
| `mhc_hyper_connection` | `1,917.59` | **`10.79%`** | `182,796` | `sm100_mega_mhc_impl`, `mhc_pre_big_fuse_with_norm_tilelang_kernel`, `sm100_tf32_hc_prenorm_gemm_impl`, `mhc_post_tilelang_kernel` |
| `sparse_mla_attention` | `1,293.78` | **`7.28%`** | `54,752` | `fused_norm_rope_attn_rope_cast_fwd::core_attn::fwd_kernel` |
| `norm_rope_quant` | `407.36` | `2.29%` | `125,397` | `fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel`, `_q_kv_norm_quant_kernel` |
| `other` | `391.31` | `2.20%` | `119,444` | `_prepare_megamoe_inputs_kernel`, `_prepare_dflash_inputs_kernel`, `_apply_write_kernel` |
| `sparse_indexer_and_topk` | `374.47` | `2.11%` | `94,213` | `_compute_global_topk_indices_and_lens_kernel`, `topk_select_bf16_normal` |
| `pytorch_elementwise_mem_ops` | `240.56` | `1.35%` | `126,139` | `vectorized_elementwise`, `indexSelectSmallIndex`, memcpy/memset |
| `speculative_and_sampling` | `66.27` | `0.37%` | `11,187` | `_gumbel_sample_kernel`, rejection/resample |
| `engram_memory` | `36.16` | `0.20%` | `5,056` | Engram embedding lookup / reduction |

---

## 3. Deep Findings: Critical-Path vs Non-Critical GPU Time

### Finding 1 — Cross-DP EP4 Barrier Spin-Wait Inside `sm100_fp8_fp4_mega_moe_impl` (~20% of 4-Rank GPU Time Is Hidden Idle!)
Although Kineto shows `98.7%` GPU busy, cross-rank inspection of `capture_2` reveals a severe hidden wait:
- **`dp3`** executed large unchunked prefills (`execute_context_1(32768)` `count=16`, `avg=71.91 ms`; `execute_context_1(15998)` `count=8`, `avg=35.43 ms`). Its `sm100_fp8_fp4_mega_moe_impl` kernel had **`p50=103.4 us, avg=106.5 us, max=485.3 us`** (`1,329.4 ms`).
- Simultaneously, **`dp0`, `dp1`, `dp2`** were executing decode batches (`M=6, 12, 18`), yet their `sm100_fp8_fp4_mega_moe_impl` (`n=12,540`) had **`p50=104.0–107.2 us, p95=131.3–138.1 us`**, but **`avg=176.1–179.9 us`** and **`max = 31,584–31,641 us` (`31.6 ms`!)**, totaling `2,208–2,256 ms` per rank (~**`880–926 ms` of pure NVSHMEM barrier spin-wait** on each of the 3 decode GPUs!).
- **Root cause found in source (`vllm_worktree/v1/core/sched/scheduler.py:756-768`):** `adaptive_long_prefill_threshold` computes `max(3072, input_budget // num_eligible_reqs)` purely from **local** rank queue depth (`dp3` has 1–2 reqs -> threshold jumps from `3,072` to **`32,768`** tokens!), ignoring that all 4 DP ranks lock-step at every EP4 layer's MoE all-to-all!

### Finding 2 — mHC Overhead Regimes (`10.8%` at `M>=12`, `20.5%` at `M=6`)
- Source (`ops/mhc.py:38`, `ops/mega_mhc.py:41`) shows:
  1. `MHC_OVERLAP_MAX_TOKENS = 16` was calibrated for **GB200 TP4** (`AllReduceMHC` with MNNVL all-reduce overlap), **not B200 DP4/EP4 TP1**. When `0 < M <= 16` (`capture_1` `M=6`), it forces the multi-kernel overlap path (`mhc_pre_big_fuse_with_norm_tilelang_kernel` `6.0 us * 62,370 = 375.7 ms` + `sm100_tf32_hc_prenorm_gemm_impl` `10.9 us * 31,003 = 339.2 ms` + `mhc_post_tilelang_kernel` `6.2 us * 31,407 = 193.6 ms` -> **`20.44%`** of total GPU time, `overlap=1.198`).
  2. When `M > 16` or `stream is None`, `can_use_mega_mhc()` STILL returns `False` whenever `capture_aux=True` (decoder replay layers), forcing the slow 3-kernel TileLang + TF32 fallback (`1.73% + 1.68% + 0.90% = ~4.3%` in `capture_2`) even at `M >= 18`!
  3. On non-`capture_aux` `M=18+`, single-kernel `deep_gemm::sm100_mega_mhc_impl` (`grid=[148,1,1]`) takes **`12.5 us`** total (saving both `sm100_tf32_hc_prenorm_gemm` + TileLang `post` + `mhc_pre_big_fuse`!).

### Finding 3 — Under-Occupied Small-M Dense GEMMs (`23.11%` GPU Time) & Power-of-2 M-Bucket Mismatch
Real runtime shape distribution (`profiles/m2.1/runtime_shape_inventory.json`):
- **Decode step batch sizes (tokens across `generation_1/2/3`):** **`M=6` (`1,799`), `M=12` (`1,326`), `M=18` (`771`)**, plus `M=24, 30` seen in `F_linear` (`18,199` / `6,298` / `2,657` / `1,424` / `614`).
- **MXFP8 dense GEMMs (`(5120,1536), (5120,1792), (1280,4096), (1280,32768), (8192,5120), (15360,5120), (6144,25600)`):**
  - `Sm100BlockScaledPersistentDenseGemmKernel` consumes **`8.34%`** (`370.3 ms`, `35,499` calls, `avg=10.4 us`) in `dp1 capture_2` with **`grid: [2, 1, 14]` = only 28 CTAs on 148 B200 SMs (`0.189 blocks/SM`!)**.
  - Why? `flashinfer_autotune` uses power-of-2 buckets (`1, 8, 16, 32, ...`) with `round_up=True`: **`M=18` rounds up to `32`**, exceeding `CuteDSLMxfp8WarpSplitKRunner`'s `_MAX_M=16` cap (`dense_mxfp8_gemm_warp_splitk.py:67`), AND at `M=12` `Sm100BlockScaledPersistentDenseGemmKernel` still runs heavily (`8.34%`)! In our 1-GPU B200 `nsys` trace (`baseline_kernel_bench.json` + `m21_stats`), `CpAsyncMxFp8WarpSplitKKernel` ran in **`5.98 us` median** (`870 us / 142` calls) vs `10.1–14.5 us` for persistent CUTLASS/CuTeDSL!
- **BF16 dense linear (`lm_head`: `(M, 5120) @ (5120, 129280)`, `F_linear` top shape):**
  - Runs cuBLAS `nvjet_sm100_tst_128x16_64x12_2x1_2cta_v_bz_TNT` at **`194.7 us`** (`2.70%` of `dp1 capture_2`, `615` calls = `119.7 ms`). Note `1.324 GB` weights at B200 HBM3e bandwidth (`~7.5 TB/s`) has a physical SoL floor near `~176 us`, leaving moderate (`~10–25 us`, ~`0.2–0.4%` E2E) headroom via `splitK`.

### Finding 4 — Framework Host Gaps, Sync, & Micro-Kernel Launches (`1.25–2.39%` Idle + Launch Overhead)
- **CPU `cudaEventSynchronize` (`4.05 s / 4.24 s`):** Primarily `AsyncOutput.copy_event.synchronize()` blocking while GPU is active (`gpu_idle` only `53–58 ms` in `capture_2`), NOT wasted CPU sleep.
- **True GPU Idle Bubbles (`53–97 ms` per 4s):** Top pairs `>50 us` are `_apply_write_kernel` -> `FillFunctor` (`up to 3,999 us`), `_gather_lookback_kernel` (`_prepare_replay_batch` in `model_state.py`, `5.6 ms` across 316 steps), and `_ring_slot_mapping_kernel` (`0.7–0.94 ms` gaps).
- **`cudaGraphLaunch` CPU overhead:** `274–294 ms` across `902` graph launches in `capture_2` (`~304–326 us/launch`, ~3 graph launches per step) and `447–457 ms` across `1,104` graph launches in `capture_1`.
- **Small prep kernels:** `_prepare_megamoe_inputs_kernel` (`29.8 ms / 13,588 = 2.2 us`), `_prepare_dflash_inputs_kernel` (`18.1 ms / 948 = 19.1 us`), `_compute_global_topk_indices_and_lens_kernel` (`26.9 ms / 12,008 = 2.2 us`).
