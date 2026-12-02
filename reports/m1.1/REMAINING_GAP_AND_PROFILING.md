# M1.1 Profiling & Remaining Gap Analysis Report (Phases 7 & 8)

> **Date:** `2026-12-02` | **Milestone:** `M1.1 Phases 7 & 8`
> **Machine-Readable Breakdown:** [`profiles/m1.1/kineto_detailed_breakdown.json`](../../profiles/m1.1/kineto_detailed_breakdown.json), [`profiles/m1.1/manifest.yaml`](../../profiles/m1.1/manifest.yaml)
> **Raw Traces (gitignored):** `runs/m1.1/profiles/torch_prof/` (`8× .pt.trace.json.gz`, `170 MiB`), `runs/m1.1/profiles/nsys_smoke/`

---

## 1. Executive Summary

1. **Throughput Gap Fully Closed (and Slightly Exceeded on B0's Metric Formula):** Adding `vllm-router==0.1.14` (`consistent_hash`) recovered **`99.87%`** of the AIPerf throughput gap (`3,411.44` vs B0 `3,412.86` tok/s, `-0.04%`) and **`100.96%`** of the published InferenceX `request_metrics.py` throughput (`3,429.57` vs B0 `3,419.10` tok/s, `+0.31%`). Mean TTFT (`1,957.66 ms`) and mean ITL (`3.6843 ms`) also beat B0 (`1,989 ms` / `3.70 ms`).
2. **Severe M1 `dp2` GPU Idle Tail Completely Resolved:** In M1 B1, `dp2` stalled at `80.07%` busy (`820.5 ms` idle) in Cap 1 and `89.87%` busy (`407.2 ms` idle) in Cap 2. In M1.1 B1A under `consistent_hash` routing (`93.8%–94.2%` live prefix cache hit during captures), all four DP ranks (`dp0..dp3`) ran at **`98.26%–98.50%`** busy in Cap 1 and **`98.61%–98.65%`** busy in Cap 2 (`54–71 ms` idle across all ranks).
3. **Containerized `nsys` Qualified / `ncu` Counter Blocker Documented:** Unprivileged CUDA-SW `nsys` (`2026.3.2.476`) works cleanly inside the non-root, `--cap-drop=ALL`, UUID-allowlisted container via `:ro` bind-mount of `$NVIDIA_PROFILER_ROOT`; `ncu` (`2026.3.1.0`) remains blocked by `RmProfilingAdminOnly=1` (`ERR_NVGPUCTRPERM`) and is deferred to separately authorized privileged M2 profiling.

---

## 2. Phase 7 Kineto System & Kernel Comparison: B1 (M1) vs B1A (M1.1)

Both captures ran for `4 s` under active AgentX `C=66` load (`synthetic AL=3.51`). In M1 (no router), live prefix cache hit during captures was `67.6%–74.4%`; in M1.1 (with `vllm-router consistent_hash`), live prefix cache hit during captures was **`93.8%` (Cap 1) and `94.2%` (Cap 2)**.

| Capture | Rank | B1 GPU Busy (%) | B1A GPU Busy (%) | B1 Idle (ms) | B1A Idle (ms) | B1A Sum Kernel (ms) | B1A Overlap | B1A CG Launches |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cap 1 | `dp0` | 98.58% | **98.36%** | 58.5 | **66.5** | 4,212.8 | 1.056× | 988 |
| Cap 1 | `dp1` | 98.53% | **98.26%** | 60.5 | **70.6** | 4,208.4 | 1.056× | 988 |
| Cap 1 | **`dp2`** | **80.07%** | **98.46%** | **820.5** | **62.3** | 4,211.0 | 1.055× | 988 |
| Cap 1 | `dp3` | 98.57% | **98.50%** | 59.0 | **61.0** | 4,226.3 | 1.058× | 988 |
| Cap 2 | `dp0` | 98.71% | **98.65%** | 51.7 | **54.3** | 4,262.6 | 1.075× | 940 |
| Cap 2 | `dp1` | 98.67% | **98.61%** | 53.4 | **56.0** | 4,261.3 | 1.075× | 940 |
| Cap 2 | **`dp2`** | **89.87%** | **98.62%** | **407.2** | **55.4** | 4,247.9 | 1.072× | 940 |
| Cap 2 | `dp3` | 98.78% | **98.63%** | 49.2 | **54.9** | 4,270.8 | 1.077× | 940 |

### 2.1 Exact 100%-Attribution Kernel Breakdown (`dp0`, Cap 1 & Cap 2)

| Operator Category | B1 Cap1 `dp0` | **B1A Cap1 `dp0`** | **B1A Cap2 `dp0`** | Top Underlying Kernels in B1A |
|---|---:|---:|---:|---|
| `moe_mega_gemm` | 46.81% | **44.36%** (`1,868.7 ms`) | **40.62%** (`1,731.3 ms`) | `deep_gemm::sm100_fp8_fp4_mega_moe_impl<34560,5120,2304,384,...>` (`37.47%` Cap1) |
| `dense_linear_gemm_and_gate` | 21.06% | **27.07%** (`1,140.5 ms`) | **27.66%** (`1,179.2 ms`) | `flashinfer::Sm100BlockScaledPersistentDenseGemmKernel` (`11.01%`), `deep_gemm_1d1d` (`4.09%`), `mega_gate` (`2.46%`) |
| `mhc_hyper_connection` | 15.40% | **11.11%** (`467.9 ms`) | **12.61%** (`537.6 ms`) | `sm100_mega_mhc_impl` (`7.43%`), `mhc_pre_big_fuse_with_norm`, `sm100_tf32_hc_prenorm_gemm` |
| `sparse_mla_attention` | 8.40% | **8.02%** (`337.7 ms`) | **8.61%** (`366.9 ms`) | `sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::fwd_kernel` (`7.32%`) |
| `norm_rope_quant` | 2.58% | **2.70%** (`113.6 ms`) | **2.87%** (`122.5 ms`) | `fusedDeepseekV4QNormRopeKVRopeQuant`, `rms_norm_kernel`, `mxfp8_quantize` |
| `sparse_indexer_and_topk` | 2.31% | **2.08%** (`87.6 ms`) | **2.59%** (`110.5 ms`) | `_dsv4_topk`, `deep_select`, `_indexer_k_norm_rope_quant_store` |
| `other` | 1.77% | **2.43%** (`102.5 ms`) | **2.66%** (`113.5 ms`) | `_prepare_megamoe_inputs_kernel` (`278.8 ms` / 8 traces), `_prepare_dflash_inputs_kernel` (`166.6 ms` / 8 traces) |
| `pytorch_elementwise_mem_ops` | 0.86% | **1.57%** (`66.3 ms`) | **1.65%** (`70.3 ms`) | `at::native::*`, `indexSelectSmallIndex`, `vectorized_gather_kernel` |
| `speculative_and_sampling` | 0.49% | **0.46%** (`19.4 ms`) | **0.55%** (`23.4 ms`) | `_expand_candidates_kernel`, `_rejection_kernel`, `_gumbel_sample` |
| `engram_memory` | 0.33% | **0.21%** (`8.7 ms`) | **0.17%** (`7.4 ms`) | `_fused_engram_post_wkv_kernel`, `_engram_lookup_kernel` |

**Architectural Takeaway for Future M2:** Once sticky prefix caching eliminates `~74%` of redundant prefill tokens and eliminates the `dp2` tail, **~80%** of GPU kernel time sits cleanly in **MoE Mega-GEMM (`40.6%–49.3%` across ranks)**, **Dense Linear GEMM & Gate (`27.1%–27.7%`)**, and **mHC Hyper-Connection (`11.1%–12.6%`)**, followed by **Sparse MLA Attention (`8.0%–8.6%`)** and **Host `cudaEventSynchronize` (`3,805–3,896 ms` per 4 s on active ranks)**.

---

## 3. Comprehensive Audit of All 12 Remaining Gap & Variance Factors

| # | Factor | Observed Value / Impact in B1A vs B0 |
|---:|---|---|
| 1 | **Checkpoint Weights (`1017` vs `0909`)** | All 48 shards differ (`1017` slightly higher GSM8K `0.9742` vs `0.9704`); with `synthetic AL=3.51` enabled, output token rate matches B0 within `±0.3%`. |
| 2 | **DP-Rank Consistent-Hash Session Skew** | Per-rank prefix queries vary across runs (e.g., Run 1 DP0 `248M` vs DP1 `569M`; Run 3 DP2 `259M` vs DP3 `608M`) due to static session-ID hashing across 66 concurrent lanes; average cache hit is `96.43%` (`-0.42 pp` vs B0's `96.85%`). |
| 3 | **Warm-Cache Gap vs Theoretical Ceiling** | Measured `96.43%` vs theoretical `97.38%` (`-0.95 pp` from eviction / unaligned block boundaries / warmup turnover); accounts for ~68M uncached tokens/hr vs B0's 55.3M. |
| 4 | **`agentx-harness` `1.0.14` vs `1.0.13`** | Diffed PyPI wheels (`INFERENCEX_RECIPE_AUDIT.md`): replay timing, concurrency, and `X-Correlation-ID` headers are identical (`0` throughput impact). |
| 5 | **Shared B200 Node / NUMA / Thermal / Power** | Approved GPUs 0–3 (`NUMA 0`, `NV18` mesh) drew `724.5 W` mean across B1A formal runs (vs `762.9 W` in B0); protected GPUs 4–7 ran production traffic on `NUMA 1` (`0` measurable interference, `CV = 0.092%–0.268%`). |
| 6 | **Compilation & Breakable CUDA Graph** | **ZERO discrepancy** (`MATCHED`): both B0 and B1A auto-override `VLLM_COMPILE -> CompilationMode.NONE` + `use_breakable_cudagraph=True` due to `DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES`. |
| 7 | **Speculative Decoding (`synthetic` vs `block`)** | Formal throughput uses `synthetic AL=3.51` (exact match to B0); real DSpark `block` AL on GSM8K measured `3.0033` (B1A) / `3.0210` (B1). |
| 8 | **Metric Definition Sensitivity** | AIPerf `output_token_throughput.avg` = `3,411.44 tok/s` (`-0.04%` vs B0 AIPerf `3,412.86`); InferenceX `request_metrics.py` = `3,429.57 tok/s` (`+0.31%` vs B0 published `3,419.10`); request-level TPOT `3.604 ms` vs `ITL` `3.684 ms` (`-2.2%`). |
| 9 | **External Router Loopback Latency & Host Sync** | `vllm-router==0.1.14` over loopback adds sub-millisecond framing latency while saving ~`8,940 ms` average TTFT queueing; host worker `cudaEventSynchronize` remains `3.81–3.90 s` per `4 s`. |
| 10 | **MoE EP4 Mega-GEMM Dominance** | `40.6%–49.3%` of GPU kernel time (`sm100_fp8_fp4_mega_moe_impl`); insensitive to frontend routing changes once cache is warm. |
| 11 | **mHC + Disabled `pass_config` Fusions** | `mhc` takes `11.1%–12.6%`; `CompilationMode.NONE` leaves `fuse_attn_quant`, `fuse_allreduce_rms`, `enable_qk_norm_rope_fusion`, `fuse_rope_kvcache_cat_mla` = `False` in both B0 and B1A. |
| 12 | **System & Hardware Counter Profiler Readiness** | `nsys 2026.3.2.476` container CUDA-SW tracing is **QUALIFIED** (`NSYS_RC=0`); `ncu 2026.3.1.0` hardware counters remain **BLOCKED** by `RmProfilingAdminOnly=1` (`ERR_NVGPUCTRPERM`) and `kernel.perf_event_paranoid=4`. |

---

## 4. Phase 8 Containerized Profiler Readiness Verification (`nsys` & `ncu`)

Executed on a single approved GPU 0 UUID (`--user`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `0` model load, `0.0028 GPUh`, `-v "$NVIDIA_PROFILER_ROOT:/opt/nvidia-profiler:ro"`):

- **`nsys 2026.3.2.476` (PASS, `NSYS_RC=0`):**
  - Command: `/opt/nvidia-profiler/nsight-systems/2026.3.2/target-linux-x64/nsys profile --trace=cuda-sw,nvtx --sample=none --cpuctxsw=none --gpu-metrics-devices=none -o /results/profiles/nsys_smoke/smoke ...`
  - `nsys stats --report cuda_gpu_kern_sum` successfully extracted CUDA kernels (`distribution_elementwise_grid_stride_kernel` `5,696 ns`, `nvjet_sm100_tst_128x64_64x10_2x2_2cta_h_bz_NNT` `5,280 ns`).
- **`ncu 2026.3.1.0` (BLOCKED, `NCU_RC=1`):**
  - Command: `/opt/nvidia-profiler/nsight-compute/2026.3.1/ncu --launch-count 1 ...`
  - Empirical output: `==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.`
  - Root cause: Host kernel/driver `RmProfilingAdminOnly: 1` and `kernel.perf_event_paranoid: 4`. Per hardware/security policy, no host driver parameters or container capabilities were modified. Deferred to a separately approved privileged experiment outside M1.1.
