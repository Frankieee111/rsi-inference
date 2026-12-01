# M1 System & Kernel Profiling Report (Phase 8) — RSI-001

> Date: 2026-12-01 (M1 Phase 8).
> Baseline Configuration: `B1-dsv41flash-1017-vllm-b200-4gpu-dp4-ep4-c66` (`DeepSeek-V4.1-Flash-1017`, 4× NVIDIA B200, DP4/EP4/DP-attn, `synthetic AL=3.51`).
> Evidence Files: `profiles/manifest.yaml`, `profiles/kineto_summary.json`, `profiles/kineto_detailed_breakdown.json`. Raw traces (8× `.pt.trace.json.gz`, `157 MiB` total) retained gitignored in `runs/m1/profiles/torch_prof/`.

## 1. Executive Summary & Tool Availability

| Profiler / Tool | Availability & Status | Scope Captured |
|---|---|---|
| **PyTorch Kineto (`vLLM --profiler-config`)** | **CAPTURED & ANALYZED** | Two independent 4-second steady-state windows (`capture_1`, `capture_2`) across all 4 DP/EP ranks (`dp0..dp3`), totaling 8 traces (~308k–311k kernels per rank per capture). |
| **NVIDIA Nsight Systems (`nsys`)** | **NOT AVAILABLE** | Absent on host and inside frozen vLLM container (`vllm/vllm-openai:cu134-nightly-40941f2c...`). Not installed during M1 to avoid mutating frozen baseline image or host. Deferred to M2. |
| **NVIDIA Nsight Compute (`ncu`)** | **NOT AVAILABLE** | Absent on host and inside frozen vLLM container. Kernel SM/SOL roofline & stall metrics are deferred to M2 (`M1-G20` classified `PARTIAL`; kernel-time attribution obtained from Kineto). |

All captures ran on an isolated container (`rsi-001-b1-prof`, GPU session `gpu-003-phase8_kineto_profiling`, `620.0 s`, `0.6889 GPUh`) under steady-state AgentX `C=66` load (`PROFILING_DRIVER_NOT_BENCHMARK`, not included in Phase 7 benchmark throughput stats).

## 2. Workload Context During Captures

From `logs/m1/agentx_prof_driver.log`:
- **Capture 1 (`18:56:45Z`, ~45 s into profiling):** `tput_out ~508–839 tok/s` (realtime snapshots around `13:56:51–13:57:21` local), `isl p50 ~48,494`, `osl p50 ~214`, `kv_usage ~3.9%–4.5%`, `srv prefix_cache_hit = 67.6%` vs `96.8%` theoretical trace hit rate.
- **Capture 2 (`18:57:49Z`, ~110 s into profiling):** `tput_out ~730–796 tok/s` (realtime snapshots around `13:57:51–13:58:21` local), `isl p50 ~54,045–54,238`, `osl p50 ~256`, `kv_usage ~2.5%–4.3%`, `srv prefix_cache_hit = 73.9%–74.4%` vs `96.8%` theoretical trace hit rate.

## 3. System-Level Timeline & Inter-Rank Balance (Kineto)

| Capture | Rank | Window (ms) | GPU Busy (ms / %) | GPU Idle (ms) | Sum Kernel (ms) | Overlap Ratio (`sum/busy`) | Kernels | CUDA Graph Launches | Graph CPU Launch (ms) | `cudaEventSynchronize` CPU (ms / calls) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cap 1 | `dp0` | 4,117.4 | 4,058.9 (**98.58%**) | 58.5 | 4,562.0 | 1.124× | 311,345 | 1,136 | 324.3 | 3,144.8 / 273 |
| Cap 1 | `dp1` | 4,116.6 | 4,056.1 (**98.53%**) | 60.5 | 4,563.3 | 1.125× | 310,175 | 1,136 | 319.8 | 3,163.9 / 273 |
| Cap 1 | **`dp2`** | 4,117.2 | 3,296.7 (**80.07%**) | **820.5** | 3,796.0 | 1.151× | 309,557 | 1,136 | 299.2 | 3,148.3 / 274 |
| Cap 1 | `dp3` | 4,116.8 | 4,057.8 (**98.57%**) | 59.0 | 4,557.7 | 1.123× | 310,256 | 1,136 | 306.2 | 3,172.8 / 274 |
| Cap 2 | `dp0` | 4,021.1 | 3,969.4 (**98.71%**) | 51.7 | 4,446.3 | 1.120× | 308,394 | 1,020 | 309.1 | 3,463.6 / 291 |
| Cap 2 | `dp1` | 4,021.1 | 3,967.8 (**98.67%**) | 53.4 | 4,451.1 | 1.122× | 308,245 | 1,020 | 295.8 | 3,448.1 / 291 |
| Cap 2 | **`dp2`** | 4,021.1 | 3,614.0 (**89.87%**) | **407.2** | 4,096.0 | 1.133× | 308,249 | 1,020 | 302.7 | 3,389.4 / 291 |
| Cap 2 | `dp3` | 4,021.1 | 3,971.9 (**98.78%**) | 49.2 | 4,449.6 | 1.120× | 308,233 | 1,020 | 297.9 | 3,436.5 / 290 |

### Key System-Level Observations (`[OBSERVED]`)
1. **High Aggregate Utilization with ~12%–13% Multi-Stream Overlap:** Ranks `dp0`, `dp1`, `dp3` achieve `98.53%–98.78%` GPU busy time across both captures, with `sum_kernel_ms / gpu_busy_ms ≈ 1.12×–1.15×` indicating ~480–510 ms of concurrent multi-stream execution.
2. **Severe Inter-Rank `dp2` Idle Tail (`19.93%` in Cap 1, `10.13%` in Cap 2):** All 4 ranks issue identical CUDA-graph launch counts (`1,136` in Cap 1; `1,020` in Cap 2) and near-identical kernel counts (`~310k` in Cap 1; `~308k` in Cap 2). However, `dp2` finishes significantly earlier and sits GPU-idle for **`820.5 ms` (`19.93%`)** in Cap 1 and **`407.2 ms` (`10.13%`)** in Cap 2. Per-kernel rank comparisons show this gap is localized to `deep_gemm::sm100_fp8_fp4_mega_moe_impl<34560u, 5120u, 2304u, 128u, 1u, 3u, 16u, ...>`:
   - **Capture 1 (`n=822` calls/rank):** `dp0 = 810.8 ms` (`986 us/call`), `dp1 = 816.9 ms` (`994 us/call`), **`dp2 = 55.7 ms` (`68 us/call`)**, `dp3 = 812.5 ms` (`988 us/call`). Difference: **~755–761 ms**!
   - **Capture 2 (`n=873` calls/rank):** `dp0 = 413.9 ms` (`474 us/call`), `dp1 = 413.7 ms` (`474 us/call`), **`dp2 = 56.3 ms` (`65 us/call`)**, `dp3 = 410.3 ms` (`470 us/call`). Difference: **~354–358 ms**!
3. **Host-Thread Synchronization Dominance:** On the CPU worker thread, `cudaEventSynchronize` accounts for **`3,145–3,173 ms`** (`273–274` calls) in Cap 1 and **`3,389–3,464 ms`** (`290–291` calls) in Cap 2 (~76%–86% of window wall time), while CUDA Graph CPU launches (`cudaGraphLaunch` / graph replay) take **`296–324 ms`**. PyTorch ATen host ops (`aten::slice`, `aten::to`, `aten::_to_copy`, `aten::copy_`, `aten::fill_`, `aten::empty`, `aten::as_strided`) total **`448.2 ms`** on `dp0` in Cap 1 (dominated by eager/prep steps alongside `execute_context_2(6144)` prefills).
4. **Mix of Decode Graphs & Eager/Chunked Prefill Steps:** Kineto `gpu_user_annotation` shows `dp0..dp3` primarily executing `execute_context_0(0)_generation_1(6)` (`1` decode request × `6` tokens incl. spec tokens) and `execute_context_0(0)_generation_2(12)` across CUDA graphs, interleaved with mixed/prefill steps such as `execute_context_2(6144)_generation_0(0)`, `execute_context_2(6144)_generation_1(6)`, and `execute_context_1(3072)_generation_1(6)`. Different DP ranks simultaneously run different active request counts (`generation_1` vs `generation_2` vs `generation_3`).

## 4. Exact 100%-Coverage Kernel Category Breakdown

`profiles/kineto_detailed_breakdown.json` classifies 100% of `cat == "kernel"` events across all 8 traces (correcting the naive regex in `kineto_summary.json` that initially matched `norm` inside `fused_norm_rope_attn_rope_cast_fwd::core_attn::fwd_kernel`):

| Operator / Kernel Category | Cap 1 `dp0` (ms / %) | Cap 1 `dp2` (ms / %) | Cap 2 `dp0` (ms / %) | Cap 2 `dp2` (ms / %) | Typical Avg Calls / 4s |
|---|---:|---:|---:|---:|---:|
| **`moe_mega_gemm`** (`deep_gemm::sm100_fp8_fp4_mega_moe_impl`) | 2,135.5 (**46.81%**) | 1,554.2 (40.94%) | 2,144.6 (**48.23%**) | 1,699.2 (41.48%) | ~11,782–12,513 |
| **`dense_linear_gemm_and_gate`** (`flashinfer` blockscaled CUTLASS, `deep_gemm` 1d1d, `nvjet`, `cute_dsl`, `mega_gate`) | 960.8 (**21.06%**) | 915.6 (24.12%) | 948.5 (**21.33%**) | 1,001.5 (24.45%) | ~88,638–94,264 |
| **`mhc_hyper_connection`** (`mhc_pre_big_fuse_with_norm`, `sm100_tf32_hc_prenorm_gemm`, `mhc_post`, `sm100_mega_mhc`) | 702.6 (**15.40%**) | 690.6 (18.19%) | 671.4 (**15.10%**) | 698.7 (17.06%) | ~75,343–87,516 |
| **`sparse_mla_attention`** (`sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn`) | 383.1 (**8.40%**) | 279.1 (7.35%) | 322.2 (**7.25%**) | 331.3 (8.09%) | ~13,242–14,103 |
| **`norm_rope_quant`** (`fusedDeepseekV4QNormRopeKVRopeQuant`, `_q_kv_norm_quant`, `mxfp8_quantize`) | 117.9 (**2.58%**) | 113.1 (2.98%) | 113.6 (**2.55%**) | 115.0 (2.81%) | ~33,148–35,222 |
| **`sparse_indexer_and_topk`** (`_dsv4_topk`, `_compute_global_topk_indices_and_lens`, `deep_select::topk`, `_rope_quant_insert_nvfp4`, `_indexer_k_norm_rope_quant_store`, `sparse_mqa_logits`) | 105.2 (**2.31%**) | 97.8 (2.58%) | 92.6 (**2.08%**) | 92.1 (2.25%) | ~25,754–27,198 |
| **`other`** (`_prepare_megamoe_inputs_kernel`, `_prepare_dflash_inputs_kernel`, `indexSelectSmallIndex`, etc.) | 80.7 (**1.77%**) | 74.1 (1.95%) | 82.0 (**1.84%**) | 83.1 (2.03%) | ~22,504–24,139 |
| **`pytorch_elementwise_mem_ops`** (PyTorch elementwise/reduce/fill/copy) | 39.1 (**0.86%**) | 35.8 (0.94%) | 38.3 (**0.86%**) | 38.0 (0.93%) | ~19,341–20,514 |
| **`speculative_and_sampling`** (`_expand_candidates`, `_rejection_kernel`, `_gumbel_sample`, `_resample`) | 22.2 (**0.49%**) | 21.8 (0.57%) | 22.4 (**0.50%**) | 23.5 (0.57%) | ~5,080–5,376 |
| **`engram_memory`** (`_fused_engram_post_wkv_kernel`, `_engram_lookup_kernel`) | 14.9 (**0.33%**) | 13.8 (0.36%) | 10.9 (**0.24%**) | 13.6 (0.33%) | ~1,096–1,164 |

Note on non-busy ranks (`dp1`, `dp3`): Both track `dp0` closely (`moe_mega_gemm` = `50.02%` / `49.47%` in Cap 1 and `48.35%` / `48.23%` in Cap 2).

## 5. Top Individual Kernels (`dp0`, Representative Steady State)

1. `deep_gemm::sm100_fp8_fp4_mega_moe_impl<34560u, 5120u, 2304u, 384u, 1u, 6u, 16u, ...>`: **988.4 ms** (21.6%, `n=10,400`, `95 us` avg) in Cap 1; **1,473.7 ms** (33.1%, `n=11,280`, `131 us` avg) in Cap 2. Decode/small-batch SymBuffer fused EP4 MoE GEMM.
2. `deep_gemm::sm100_fp8_fp4_mega_moe_impl<34560u, 5120u, 2304u, 128u, 1u, 3u, 16u, ...>`: **810.8 ms** (17.7%, `n=822`, `986 us` avg) in Cap 1; **413.9 ms** (9.3%, `n=873`, `474 us` avg) in Cap 2. Exhibits the `14.5×` / `7.3×` disparity vs `dp2` (`55.7–56.3 ms`).
3. `sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::fwd_kernel`: **~239.8 ms + 113.3 ms** across variants in Cap 1 (~353 ms total + smaller configs) and **253.5 ms + 37.4 ms** in Cap 2 (`~23 us` small / `~187–292 us` prefill).
4. `mhc_pre_big_fuse_with_norm_tilelang_kernel`: **250.1 ms** (`n=41,958`, `6.0 us` avg) in Cap 1; **198.3 ms** (`n=32,837`, `6.0 us` avg) in Cap 2.
5. `deep_gemm::sm100_tf32_hc_prenorm_gemm_impl<24u, 20480u, 64u, ...>`: **210.5 ms** (`n=20,856`, `10.1 us` avg) in Cap 1; **214.9 ms** (`n=16,288`, `13.2 us` avg) in Cap 2.
6. `flashinfer::Sm100BlockScaledPersistentDenseGemmKernel` + `SplitKGemmKernel` + `nvjet_sm100_*` + `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl`: Combined ~550–650 ms across dense projections.
7. `mhc_post_tilelang_kernel` + `deep_gemm::sm100_mega_mhc_impl`: **131.2 ms + ~110 ms** in Cap 1; **106.8 ms + ~140 ms** in Cap 2.
8. Preparation / Indexer / Engram tails: `_prepare_megamoe_inputs_kernel` (`~29.4–29.9 ms/rank` per capture), `_dsv4_topk_kernel` (`~28.3–37.5 ms/rank`), `_prepare_dflash_inputs_kernel` (`~15.7 ms/rank`), `_engram_lookup_kernel` + `_fused_engram_post_wkv_kernel` (`~10.8–14.9 ms/rank`).

## 6. Observed Runtime Dispatch Configuration (`logs/m1/vllm_prof.log`)

- **Compilation & CUDA Graph Config:** `CompilationMode.NONE`, `cudagraph_mode = FULL_AND_PIECEWISE`, `cudagraph_decoder_replay = True`, `max_cudagraph_capture_size = 8190`.
- **Disabled Inductor / Pass Fusions (`pass_config`):** `fuse_norm_quant: True`, `fuse_act_quant: True`, while **`fuse_attn_quant: False`**, **`fuse_allreduce_rms: False`**, **`enable_qk_norm_rope_fusion: False`**, **`fuse_rope_kvcache_cat_mla: False`**, **`fuse_qk_norm_rope_kvcache: False`**.
- **Active Kernels & Backends:** Attention = `FLASHMLA_MEGA_ATTN_DSV41` (both target & DSpark drafter), KV cache = `nvfp4_ds_mla`, Indexer KV = `MXFP4`, MoE = `deep_gemm_mega_moe`, Top-K = `deep_select`, Collectives (`etp:0`, `dp:0`, `ep:0`) = `PYNCCL` (`VLLM_ALLREDUCE_USE_SYMM_MEM=0`).
