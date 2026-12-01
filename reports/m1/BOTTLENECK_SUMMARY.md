# M1 Evidence-Backed Bottleneck Summary — RSI-001

> Date: 2026-12-01 (M1 Phase 8).
> Basis: Phase 7 formal B1 benchmarks (`baselines/local/summary.json`) + Phase 6 real-AL evaluation (`baselines/local/quality/spec_acceptance_real.json`) + Phase 8 Kineto profiles across all 4 DP/EP ranks (`profiles/kineto_detailed_breakdown.json`, `reports/m1/PROFILING_REPORT.md`).
> Verification tags: `[MEASURED]` (instrumented count/metric), `[OBSERVED]` (log/config fact), `[HYPOTHESIZED]` (causal explanation awaiting M2 ablation/`ncu`), `[UNVERIFIED]` (needs external profiler).

## Ranked Bottlenecks & Hotspots (8 Identified)

### B-1 (Rank 1 — System / Framework): Prefix-Cache Misses from Un-Affined DP4 Routing
- **Evidence:** `[MEASURED]` AIPerf reports `96.550%` theoretical trace prefix-cache hit across Runs 1–3, while vLLM server Prometheus metrics recorded only **`76.259%`** server prefix-cache hit (`76.579%`, `76.311%`, `75.888%`) — a **`20.29 pp` miss gap** (~`6.9×` more uncached prefill tokens). `[MEASURED]` Mean TTFT is `10.902 s` (P95 `52.83 s`, P99 `147.14 s`) vs B0 `1.989 s` (`5.48×`), and aggregate output throughput is `2,322.70 tok/s` vs B0 `3,419.10 tok/s` (`-32.07%`).
- **Mechanism:** `[OBSERVED]` B1 uses vLLM's internal Rust DP4 coordinator (`VLLM_USE_RUST_FRONTEND=1`) instead of B0's external `vllm-router==0.1.14` with `consistent_hash` session affinity, scattering multi-turn AgentX requests across DP0–DP3.
- **M2 Candidate Direction:** **Framework (F1)** — Restore `consistent_hash` / prefix-aware DP routing in front of or inside vLLM DP4. `[HYPOTHESIZED]` Could recover a major fraction of the TTFT and B1-vs-B0 throughput gap while preserving identical model weights.

### B-2 (Rank 2 — Framework / Distributed): Severe `dp2` Rank Imbalance & Idle Tail
- **Evidence:** `[MEASURED]` Across both 4s steady-state Kineto captures, `dp2` spent **`820.5 ms` (`19.93%`)** GPU-idle in Capture 1 and **`407.2 ms` (`10.13%`)** GPU-idle in Capture 2, whereas `dp0/dp1/dp3` remained `98.53%–98.78%` busy (`49.2–60.5 ms` idle). `[MEASURED]` All ranks launched identical step/graph counts (`1,136` and `1,020`), and `93%–88%` of `dp2`'s kernel gap came from `deep_gemm::sm100_fp8_fp4_mega_moe_impl<34560u, 5120u, 2304u, 128u, 1u, 3u, 16u, ...>`: `55.7 ms` / `56.3 ms` on `dp2` vs `810.8–816.9 ms` / `410.3–413.9 ms` on `dp0/dp1/dp3`.
- **Mechanism:** `[HYPOTHESIZED]` Expert routing load skew or DP/EP dummy/uneven token distribution across `SymBuffer<4u>` stalls `dp2` at cross-rank synchronization barriers after it finishes early, wasting ~10%–20% of one GPU's duty cycle (up to ~2.5%–5% cluster capacity). `[UNVERIFIED]` Requires `nsys` + per-step DP batch & EP expert token-count telemetry in M2.
- **M2 Candidate Direction:** **Framework + Kernel (F2)** — Enable/tune EP load balancing, `dp_rank` token balancing / scheduler wave packing, and diagnose why `mega_moe_impl<...,128u,...>` takes `14.5×` longer on ranks 0, 1, 3 than rank 2.

### B-3 (Rank 3 — Kernel): Fused EP4 MoE Mega-GEMM Dominance (`46.8%–50.0%` on Busy Ranks)
- **Evidence:** `[MEASURED]` `deep_gemm::sm100_fp8_fp4_mega_moe_impl` consumes **`2,135.5–2,282.6 ms` per 4s trace (`46.8%–50.0%` of total GPU kernel time)** on busy ranks `dp0/dp1/dp3` across ~`11,782–12,513` launches. Single decode/small-batch variant (`384u, 1u, 6u, 16u`) takes `988–1,474 ms/rank`.
- **Mechanism:** `[OBSERVED]` Small-batch `M` decode & `128u` MoE variants execute inside `SymBuffer<4u>` NVSHMEM/symmetric-memory kernels. `[UNVERIFIED]` Warp-occupancy, TMEM/tcgen05 utilization, and all-to-all stall ratios require `ncu` on SM100 in M2.
- **M2 Candidate Direction:** **Kernel (K1)** — `ncu`-guided `deep_gemm` tile/schedule/split-K tuning, `_prepare_megamoe_inputs_kernel` fusion, and speculative-M padding alignment.

### B-4 (Rank 4 — Kernel): Dense Linear FP8×FP4 / Block-Scaled GEMMs (`20.2%–24.5%`)
- **Evidence:** `[MEASURED]` Dense linear GEMMs and gates (`flashinfer` CUTLASS `Sm100BlockScaledPersistentDenseGemmKernel`, `Sm100BlockScaledSplitKGemmKernel`, `dense_mxfp8_gemm_warp_split`, `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl`, `nvjet_sm100_*`, `cute_dsl_ll_bf16`) sum to **`915.6–1,001.5 ms/rank` (`20.24%–24.45%`)** across `88k–94k` launches per 4s window.
- **M2 Candidate Direction:** **Kernel (K3)** — Inspect linear backend (`linear_backend='auto'`), FlashInfer autotune cache coverage, and `splitK` thresholds under `ncu` for `C=66` decode token counts (`6`, `12`, `18`).

### B-5 (Rank 5 — Kernel): mHC Hyper-Connection Micro-Kernel Overhead (`15.1%–18.2%`)
- **Evidence:** `[MEASURED]` mHC kernels (`mhc_pre_big_fuse_with_norm_tilelang_kernel` ~`6.0 us` × `33k–42k` calls, `deep_gemm::sm100_tf32_hc_prenorm_gemm_impl` ~`10–13 us` × `16k–21k`, `mhc_post_tilelang_kernel` ~`6.2–6.7 us` × `16.6k–21.2k`, `deep_gemm::sm100_mega_mhc_impl`) total **`671.4–702.6 ms/rank` (`15.10%–18.19%`)** per 4s window across `~75k–87.5k` kernel launches.
- **Mechanism:** `[HYPOTHESIZED]` At `6–13 us` per kernel, hundreds of micro-launches per step may incur grid-launch latency, HBM residual traffic between `mhc_pre` / `prenorm_gemm` / `mhc_post`, and memory-bandwidth saturation. `[UNVERIFIED]` Pending `ncu` DRAM throughput and stall breakdown.
- **M2 Candidate Direction:** **Kernel (K2)** — Fuse `mhc_pre` + `tf32_hc_prenorm_gemm` or `mhc_post` + residual norm across adjacent layers.

### B-6 (Rank 6 — Kernel): Sparse MLA Attention & Lightning Indexer / Top-K (`9.2%–10.7%`)
- **Evidence:** `[MEASURED]` Sparse MLA (`sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn::fwd_kernel`) accounts for **`279.1–383.1 ms/rank` (`6.46%–8.40%`)** and Lightning Indexer + Top-K (`_dsv4_topk_kernel`, `deep_select::topk`, `_rope_quant_insert_nvfp4_kernel`, `sparse_mqa_logits`) accounts for **`88.0–105.2 ms/rank` (`1.98%–2.58%`)** (combined **`9.2%–10.7%`**).
- **Mechanism:** `[HYPOTHESIZED]` Because prefix-cache misses (B-1) inflate uncached prefill tokens by `~6.9×`, prefill Sparse MLA and Indexer time (`core_attn` avg `187–292 us` prefill launches) is directly amplified; reducing misses (F1) will shrink B-6 alongside kernel-level optimization (K4).

### B-7 (Rank 7 — Framework): Host Synchronization Overhead & Disabled Graph Fusions
- **Evidence:** `[MEASURED]` `cudaEventSynchronize` occupies **`3,145–3,464 ms` (`76%–86%` of wall window)** on the CPU worker stream, alongside **`296–324 ms`** in CUDA graph launches and **`448 ms`** in ATen eager host ops (`dp0` Cap 1). `[OBSERVED]` `logs/m1/vllm_prof.log` confirms `CompilationMode.NONE` and `pass_config` fusion passes disabled (`fuse_attn_quant=False`, `fuse_allreduce_rms=False`, `enable_qk_norm_rope_fusion=False`, `fuse_rope_kvcache_cat_mla=False`).
- **M2 Candidate Direction:** **Framework (F3)** — Test asynchronous scheduling / overlap reduction of `cudaEventSynchronize` and selectively benchmark `pass_config` fusions with correctness validation.

### B-8 (Rank 8 — Algorithm / Speculative): Real vs Synthetic DSpark Acceptance Gap (`3.021` vs `3.51`)
- **Evidence:** `[MEASURED]` Real DSpark (`rejection_sample_method=block`) measured **`3.0210`** acceptance length on GSM8K 5-shot (`baselines/local/quality/spec_acceptance_real.json`, pos 0..4 acceptance = `0.7581, 0.5293, 0.3521, 0.2323, 0.1493`), compared to the InferenceX benchmark convention **`3.51`** (`synthetic`) used in formal AgentX throughput runs.
- **Note:** `[OBSERVED]` Using `synthetic=3.51` keeps B1 comparable to B0's published throughput protocol, while improving real acceptance (`F4`, e.g., adaptive/draft tuning without violating correctness) matters for real serving deployment.
