# M2.1 Phase 16 — RSI Research Efficiency and Attribution Analysis

> **Campaign:** `RSI-001` | **Milestone:** `M2.1` (`RETAIN_NATIVE_VLLM`)
> **Final Verdict:** `COMPLETED` / `NO_VERIFIED_IMPROVEMENT` / `final_baseline: B1A`
> **Window Used:** `2026-12-02T14:13:04Z` → `2026-12-03T02:56:10Z` (`12.72 h` elapsed out of `48 h` authorized; active GPU wall time `42,601 s` = `11.83 h`)

---

## 1. Experiment Efficiency Metrics (§16.1)

| Metric | Measured Value | Notes |
|---|---:|---|
| Total candidate hypotheses | `8 / 8` | `4` Framework (`F01–F04`) + `4` Kernel (`K01–K04`) |
| Total implementation attempts | `12 / 24` | `F01:3, F02:3, F03:1, F04:1, K01:1, K02:1, K03:1, K04:1` (`<= 3` per candidate) |
| Build / static check success rate | `12 / 12 (100.0%)` | All patches passed `scripts/m2_1_build.sh` (`217.0 s` cumulative) |
| Runtime launch success rate | `10 / 10 (100.0%)` | Every 4-GPU candidate deployed & passed `/health` without crash (`K02`, `K03` gated at 1-GPU) |
| 1-GPU kernel-gate early rejections | `2 / 4` kernel (`50.0%`) | `K03` (`cuBLAS lm_head` at HBM SoL) & `K02` (`sm100_mega_mhc_impl` sync-bound) rejected without 4-GPU spend |
| Provisional screening promotions (900s) | `1 / 12 (8.3%)` | `K01_a1` (`+0.6659%` 2×900s mean, `8/8` func, `8/8` num, `17/17` core `block`) |
| Final verified promotions (3,600s formal) | `0 / 12 (0.0%)` | `K01_a1` rejected at Phase 14 (`-0.073%` vs Fresh Control + `16/17` `local_suite`) |
| Clean rollbacks executed | `8 / 8` | Every non-promoted patch cleanly restored to verified parent (`b1a-base` final) |
| Total GPU sessions | `41` | `37 × 4-GPU` + `4 × 1-GPU`, `0` model weight downloads |
| Total GPU-hours consumed | `47.1135 GPUh` | `39.26%` of `120 GPUh` preferred (`29.45%` of `160 GPUh` hard ceiling) |
| Overall attempt cadence | `0.94 attempts/h` | `12` attempts across `12.72 h` campaign wall clock (`2.92 attempts/h` during Phases 7–13 search) |
| Mean turnaround per attempt (Phases 7–13) | `20.5 min` (`1,231 s`) | `14,771 s / 12` attempts (`24.6 min` per 4-GPU attempt; `< 2 min` per 1-GPU gated attempt) |
| Verified promotions per GPU-hour | `0.00` | Zero formal promotions |
| Cost per verified percentage point (§16.2) | `UNDEFINED` | Reported as undefined per §16.2 (no verified E2E gain; never divide by zero) |

---

## 2. Stage Cost Contribution (§16.1)

| Campaign Phase / Stage | GPU Wall Time (s) | GPU-Hours | Share of GPUh (%) | Primary Activity |
|---|---:|---:|---:|---|
| Phase 3 — Native `B1A` Control | `5,905 s` | `6.5611` | `13.93%` | 1×300s + 1×900s + 1×3,600s (`synthetic`) + 1×`block` correctness (`17/17`) |
| Phases 4–5 — Dense Profiling | `818 s` | `0.8664` | `1.84%` | 4-GPU Kineto + shape probes (`0.8522`), 1-GPU `nsys`/microbench (`0.0142`) |
| Phases 7–13 — Search (`F01–F04`, `K01–K04`) | `14,771 s` | `16.2337` | `34.46%` | `12` bounded attempts (10×900s runs, 3×1-GPU gates, `K01_a1` `block` core) |
| Phase 14 — Independent Final Validation | `21,107 s` | `23.4523` | `49.78%` | 3×3,600s `K01_a1` + 2×3,600s `B1A` control + `block` GSM8K/probes |
| **Total Campaign** | **`42,601 s`** | **`47.1135`** | **`100.00%`** | **`72.9 h` preferred / `112.9 h` hard budget unspent** |

Recorded sub-stage host/GPU counters (`experiments/m2.1/resource_ledger.json`):
- **Model startup / autotune / graph capture (`startup_s`):** `4,161.0 s` (`9.8%` of active GPU session time; ~`123–144 s` warm cache, `~365 s` fresh 4-rank autotune)
- **Measured AgentX benchmarks (`benchmark_s`):** `37,373.0 s` (`87.7%` of active GPU session time)
- **Incremental build/static checks (`build_s`, 0-GPU):** `217.0 s` across 12 builds (`~18.1 s/build`)
- **Correctness harnesses (`correctness_s`, recorded timed blocks):** `102.0 s` active `lm_eval` + harness checks (`~89.5 s` per full GSM8K `n=1319` pass at `conc=48`, plus Phase 3/12 checks included in session time)
- **Container teardown (`cleanup_s`):** `167.0 s` (`~4.1 s/stop`)

---

## 3. Attribution Breakdown (§15 & §16.2)

| Candidate / Result | Primary Attribution Label | Measured Effect vs Control | Interpretation |
|---|---|---|---|
| `F01_a1..a3` | `FRAMEWORK_IMPLEMENTATION_GAIN` (Pareto latency trade-off) | `+2.18%..+2.53%` 900s tput, `-37%..-53%` TTFT, **`+5.36%..+17.9%` ITL** | Eliminating 32K DP3 prefill stalls boosts prefill-drain throughput at the expense of decode ITL (`> 5%` gate) |
| `F02_a1..a3` | `MEASUREMENT_NOISE` | `-0.46%` to `+0.34%` 900s InfX | Native `MHC_OVERLAP_MAX_TOKENS=16` on B200 TP1 already balances async overlap vs `sm100_mega_mhc_impl` |
| `F03_a1` | `MEASUREMENT_NOISE` | `-0.12%` 900s InfX (`93.18%` cache) | Adding DSpark M-buckets alone does not shift MXFP8 GEMM kernels without `K01` `_MAX_M=32` |
| `F04_a1` | `MEASUREMENT_NOISE` | `-0.59%` vs `K01_a1` 900s InfX | Async CPU/GPU overlap hides H2D replay metadata staging in steady state |
| `K01_a1` | `KERNEL_IMPLEMENTATION_GAIN` (1-GPU) / `MEASUREMENT_NOISE` (3,600s E2E) | **+15.32%** 1-GPU `(18/24,5120,1536)`; `+0.67%` 2×900s; **`-0.073%` 3×3,600s** | Saving `~1.0 us` on small-N MXFP8 GEMMs at `M=18/24` is absorbed within EP4 MoE barriers and CUDA-graph run variance at 3,600s |
| `K02_a1` | `NO_LOCAL_SPEEDUP` | `11.40–12.03 us` across `M=6..30` | `sm100_mega_mhc_impl` saturates 148 SMs (40 K-splits); TMA/barrier latency bound |
| `K03_a1` | `NO_LOCAL_SPEEDUP` | `-1.1%` at `M=6`, `1.8×–2.6×` slower at `M>=12` | cuBLAS BF16 `lm_head` (`209–219 us`) operates near HBM3e SoL (`~176 us`) |
| `K04_a1` | `KERNEL_IMPLEMENTATION_GAIN` (1-GPU) / `MEASUREMENT_NOISE` (E2E) | **`+80%`** `_prepare_dflash_inputs` (`~25 us/step`); `-0.36%` vs `K01_a1` 900s | Local kernel gain `< 0.23%` theoretical E2E impact falls below measurement noise |

---

## 4. Agent Resource Consumption (§16.3)

- **LLM API Calls / Input-Output Tokens / USD Cost:** `UNAVAILABLE_FROM_HARNESS` (explicitly not fabricated per §16.3).
- **Tool-call & Engineering Cost Control Lessons:**
  1. Using 1-GPU isolated cold-L2 CUDA-Graph gating (`K02`, `K03`) saved `~3.0 GPUh` and `~50 min` wall clock by catching non-viable kernel paths before 4-GPU deployment.
  2. Running 3× 3,600s formal validation + 3× 3,600s matched fresh control caught a `+0.67%` 900s diagnostic noise fluctuation (`K01_a1`) that vanished (`-0.073%`, `CV 0.016%..0.152%`) at steady-state 3,600s.
  3. Maintaining `experiments/m2.1/` JSON/JSONL ledgers + `knowledge/optimization_history/m2.1.jsonl` guarantees M2.2 never re-tests saturated BF16 `lm_head`, `sm100_mega_mhc_impl`, or host H2D staging.
