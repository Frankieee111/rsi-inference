# M2.2 Optimization Opportunity Ranking (P1 Candidate Slate)

**Campaign:** `RSI-001` — Milestone `M2.2`  
**Evidence Basis:** [DEP_CRITICAL_PATH.md](DEP_CRITICAL_PATH.md), [aligned_step_inventory.json](../../profiles/m2.2/aligned_step_inventory.json), [expert_workload_inventory.json](../../profiles/m2.2/expert_workload_inventory.json), [critical_path_budget.json](../../profiles/m2.2/critical_path_budget.json)

---

## Cross-Check Against M2.1 Negative History (Zero Repeats)

In M2.1, all `8/8` candidates produced `NO_VERIFIED_IMPROVEMENT`: microbenchmark-only wins on minor `MXFP8` WarpSplitK wrappers (`K01_a1`, `_MAX_M=32`) failed 3×3600s validation (`-0.073%` vs fresh control) because they attacked `<1–2%` dense kernels while leaving DP scheduling imbalance (`59.6%` dummy-step cycles), cross-DP prefill stall (`26.6%` ramp skew), and Blackwell `sm100_fp8_fp4_mega_moe` / `sm100_mega_mhc` untouched.

M2.2 restricts every P1 candidate strictly to the **measured DEP critical path** (`B1A` soft target `+10%` = `>= 3772.53 tok/s`).

---

## Ranked Framework Candidates (`F21–F24`, max 4)

| Rank | ID | Hypothesis & Mechanism | Profile Evidence & Target Denominator | Theoretical Ceiling | Correctness Risk & Key Files |
|---:|---|---|---|---|---|
| **1** | **F21** | **Work-Weighted / Token-Aware Cross-DP Load Balancing:** Extend `DPLBAsyncMPClient` (`waiting + running` only) and `SchedulerStats` (`Coordinator`) to score engines by queued/active **uncached prompt tokens + active decode request pressure** (and apply queue penalty even when `kv_cache_usage < 0.50`, verifying whether `VLLM_USE_RUST_FRONTEND=1` routes via `DPLBAsyncMPClient` or `vllm-rs` first). | `59.64%` of `19,551` DP cycles (`233.1 s / 392.0 s`) run `1–3` dummy ranks (`dp0` `43.75%` dummy vs `dp3` `2.05%`); `p99` oldest wait `26.9 s` (`dp1`) & `22.5 s` (`dp3`) vs `2.1 s` (`dp0`). | **+4% to +10%** (largest framework upside) | Low (request routing only; tensor math unchanged). `v1/engine/{core_client.py,coordinator.py,core.py}` |
| **2** | **F22** | **Cross-DP Prefill/Decode Coordination & Global Threshold Enforcement:** Close the two `scheduler.py` bypasses using lightweight cross-DP decode presence (piggybacked on existing per-step DP CPU all-reduce in `dp_utils.py`): (a) do not bypass `throttle_prefills` when local `n_decode == 0` if **any** peer rank is decoding, and (b) do not zero out `long_prefill_token_threshold` (`3072`) when local `num_eligible_reqs == 1` while peers decode (`32,768`-token single-rank chunks stalling 3 peers for `~350 ms`). | `26.63%` of `C0_ramp` wall (`1,071.3 ms`) is MoE arrival skew (`590` events `>500 us` = `918 ms`); `81.9%` of prefill chunks exceeded `3072` tokens; `97` zero-local-decode + `25` single-req bypasses observed. | **+3% to +8%** (major TTFT/ITL p99 win + higher decode cadence) | Low-Medium (chunked-prefill batching order only). `v1/core/sched/scheduler.py`, `v1/worker/gpu/dp_utils.py`, `v1/engine/core.py` |
| **3** | **F23** | **Coordinated Prefill Cadence & Adaptive Threshold Tuning (`prefill_schedule_interval` / `long_prefill_token_threshold`):** Evaluate co-releasing prefills across DP ranks on shorter aligned cadence (`e.g. 16` or `32` vs `96`) coupled with `F22` so batched prefill chunks align across ranks instead of firing staggered single-rank `32k` stalls (`142` asymmetric cadence-release events). | `14.89%` (`M2.1_C2`) to `26.63%` (`M2.2_C0`) arrival skew; `engine 2/3` uncached prefill imbalance. | **+1% to +4%** (synergistic with `F22`) | Very Low (scheduler policy / CLI config). `v1/engine/core.py`, `v1/core/sched/scheduler.py` |
| **4** | **F24** | **DP Mixed-Step Host Gap & Sync Overhead Elimination (`all_gpu_idle_ms` in Mixed Ramp):** Reduce `C0_ramp` exposed GPU idle gaps (`220.96 ms`, `5.49%` of wall) via CPU all-reduce tensor pinning / async step overlap audits. | `5.49%` all-GPU idle in `C0_ramp` vs `0.78%` in `C1_steady`; `cudaGraphLaunch` already `98.2–99.4%` overlapped. | **+0.5% to +2%** | Low. `v1/worker/gpu/dp_utils.py`, `v1/engine/core.py` |

---

## Ranked Kernel Candidates (`K21–K24`, max 4)

| Rank | ID | Hypothesis & Mechanism | Profile Evidence & Target Denominator | Theoretical Ceiling | Correctness Risk & Key Files |
|---:|---|---|---|---|---|
| **1** | **K21** | **Blackwell `sm100_fp8_fp4_mega_moe` Decode (`E=384, BM=16`) Specialization & Micro-Architectural Tuning:** Profile and optimize `sm100_fp8_fp4_mega_moe_impl` (`BM=16` small-M decode regime, `124.58 us` mean) via standalone 1-GPU/4-GPU CUDA-event decomposition + NVRTC/DeepGEMM JIT `.cuh` tuning: NVLink barrier layout (`comm/barrier.cuh`), warp role split (`kNumDispatchThreads`, `kNumEpilogueThreads`), ring buffer staging (`kNumRingTokens`, `kNumStages`, `kNumBytesPerPull`), and scheduler locality hints (`scheduler/mega_moe.cuh`). | **`45.32%`** (`1,823.63 ms`) post-arrival critical path in `C1_steady`; `E384_topk6_BM16` alone is **`42.8%`** (`1,721.63 ms`, `13,820` calls). | **+4.5% to +11%** | High (NVLink barrier / TMA / TMEM invariants; requires strict standalone + Numerical Gate v2 + GSM8K proof). `third_party/deep_gemm/include/deep_gemm/{impls/sm100_fp8_fp4_mega_moe.cuh,scheduler/mega_moe.cuh,comm/barrier.cuh,mega/__init__.py}` |
| **2** | **K22** | **Fused MoE Gate & Pre-MegaMoE Metadata Preparation (`sm100_bf16_mega_gate` + `_compute_global_topk_indices_and_lens` + `_prepare_megamoe_inputs`):** Eliminate back-to-back kernel launch overhead (`~4.3–6.4 us` per layer × 2 kernels + gate) by fusing `_compute_global_topk_indices_and_lens_kernel` + `_prepare_megamoe_inputs_kernel` (or vectorizing/optimizing `sm100_bf16_mega_gate.cuh`) on every MoE layer. | **`181.37 ms`** (**`4.51%`** of `C1_steady` wall): `sm100_bf16_mega_gate_impl` (`110.23 ms`), `_prepare_megamoe_inputs` (`33.60 ms`, `15,007` calls), `_compute_global_topk_indices_and_lens` (`27.76 ms`). | **+1.5% to +3%** | Medium (routing indices exact integer equality check trivial to unit-test). `deep_gemm_mega_moe.py`, `third_party/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_gate.cuh` |
| **3** | **K23** | **Blackwell `sm100_mega_mhc` / `mhc_pre` / `mhc_post` Optimization:** Optimize `sm100_mega_mhc_impl` (`12.39 us/call`, `26,387` calls) and mixed-ramp `mhc_pre`/`post` TileLang & TF32 HC-prenorm kernels (TMA/vectorization/launch-overhead or residual fusion). | **`414.45 ms`** (**`10.30%`** of `C1_steady` wall) and **`483.62 ms`** (**`12.02%`** of `C0_ramp` wall) — larger than Sparse MLA (`9.05%`)! | **+1.5% to +4%** | Medium (FP/BF16 numerical accumulation sensitivity; verify `max_lp_diff <= 1e-3`). `third_party/deep_gemm/include/deep_gemm/impls/{sm100_mega_mhc.cuh,sm100_tf32_hc_prenorm_gemm.cuh}` |
| **4** | **K24** | **Sparse MLA QKV Norm-RoPE-Quant Fusion & Dense 1D1D Tune (`core_attn::fwd_kernel` / `sm100_fp8_fp4_gemm_1d1d`):** Target `fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel` + `_q_kv_norm_quant_kernel` + `MXFP8Quantize` (`128.9 ms`, `3.2%`) or `sm100_fp8_fp4_gemm_1d1d.cuh` (`181.3 ms`, `4.5%`), explicitly **excluding** M2.1's rejected `CuteDSLMxfp8WarpSplitKRunner` tweak. | `dense_gemm = 951.20 ms` (`23.64%`), `norm_rope_quant_other = 335.63 ms` (`8.34%`). | **+1% to +3%** | Medium. `third_party/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh`, `vllm/deepseek_v4_fused_ops` |

---

## Execution Order Recommendation for Stage 2

1. **P1 Framework First (`F21 -> F22 -> F23/F24`):** Framework DP load balancing (`59.6%` dummy steps) + cross-DP prefill coordination (`26.6%` ramp skew) require zero CUDA kernel risk, compile in `<1s`, and address the dominant idle/barrier bubbles across the 4-GPU cluster.
2. **P1 Kernel Second on Best-So-Far (`K21 -> K22 -> K23`):** Once DP utilization and prefill/decode coordination are improved (which also raises active batch size `M` per decode step, shifting `MegaMoE` slightly higher on the M-curve!), optimize `sm100_fp8_fp4_mega_moe.cuh` (`45.3%`), routing prep (`4.5%`), and `sm100_mega_mhc.cuh` (`10.3%`) cleanly in `vllm_worktree` with `scripts/m2_2_build.sh` JIT validation before 4-GPU serving.
3. **Budget Discipline:** Current Stage 1 cumulative spend = **`9.4533 GPUh`** (of `120.0` preferred / `160.0` hard, reserving `32.0 GPUh` for Phase 14 `3×3600s` validation + final `B1A`/`Best` GSM8K!).
