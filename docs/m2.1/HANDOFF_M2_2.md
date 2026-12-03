# M2.1 → M2.2 Handoff Document

> **From:** M2.1 (`COMPLETED` / `RETAIN_NATIVE_VLLM` / `NO_VERIFIED_IMPROVEMENT`, tag `m2.1-native-vllm-rsi-v0.1.0`)
> **Authoritative Baseline:** `B1A` (`baselines/aligned/BASELINE_FREEZE.json`, `3,429.57 tok/s` InfX frozen / `3,428.44 tok/s` fresh control, GSM8K `97.42%`, Real AL `3.0164`)
> **Publication:** completed and remote-verified under the standing authorization (`AGENTS.md` §11.1): milestone-push `origin/main` = `97555d0` at `2026-12-03T06:12:26Z`, with both annotated tags pushed (see `reports/M2_GITHUB_DELIVERY.md`).
> **Do Not Begin M2.2 Automatically:** Stop after M2.1 and await explicit owner approval for M2.2.

---

## 1. Authoritative State & Preserved Artifacts

- **`final_baseline: B1A`** (`baselines/local/` `9/9` SHA256 intact; `baselines/aligned/` `15/15` SHA256 intact; no `baselines/optimized/m2.1/` created).
- **Primary M2.1 Report & Artifacts:**
  - `reports/M2.1_NATIVE_VLLM_RSI_REPORT.md` (Sections A–I + 40-Gate Matrix)
  - `reports/m2.1/RSI_EFFICIENCY_ANALYSIS.md`
  - `reports/m2.1/charts/` (10 PNG + 10 SVG + `chart_data.json`)
  - `experiments/m2.1/{formal_comparison.json,candidate_registry.json,attempt_ledger.jsonl,best_so_far.json,resource_ledger.json}`
  - `experiments/m2.1/patches/{F01_a1,F01_a2,F01_a3,F02_a1,F02_a2,F02_a3,F03_a1,F04_a1,K01_a1,K04_a1}.patch`
  - `knowledge/optimization_history/m2.1.jsonl` (14 structured entries: all 12 attempts + `lang_03` & `lm_eval` methodological findings)

## 2. Negative Evidence Not to Repeat in M2.2

1. **BF16 `lm_head` (`K03`):** `cuBLAS nvjet` (`209–219 us`) is already near B200 HBM3e bandwidth saturation (`~176 us` floor); FlashInfer Split-K degrades `1.8×–2.6×` at `M>=12`.
2. **DeepGEMM `sm100_mega_mhc_impl` (`K02`) & `MHC_OVERLAP_MAX_TOKENS` (`F02`):** Saturates 148 SMs (40 K-splits) at `11.4–12.0 us`; native `MHC_OVERLAP_MAX_TOKENS=16` on B200 TP1 already balances async stream overlap (`1.198`).
3. **Host H2D Replay Metadata Staging (`F04`):** Overlapped asynchronously behind CUDA Graph replay on B200; removing padding fills does not lift steady-state throughput (`-0.59%`).
4. **Isolated Sub-1%-E2E Micro-Kernels (`K04` dflash padding, standalone `K01` `WarpSplitK` `_MAX_M=32`):** Sub-25 us/step wins are absorbed in 3,600s EP4 barrier and cache-routing variance unless structural bottlenecks are removed first.
5. **Local-only Uncapped Chunk Cadence (`F01`):** `F01` lifts throughput `+2.2%..+2.5%` and cuts TTFT `-37%..-53%`, but regresses decode ITL `+5.4%..+17.9%` (`> 5%` gate).

## 3. Recommended Prioritized Next Directions for M2.2

1. **Unblock Hardware Counter Profiling (`ncu`):** Schedule M2.2 on a dedicated host/window with `RmProfilingAdminOnly=0` so `ncu` can inspect `sm100_fp8_fp4_mega_moe_impl` (`50.29%` GPU time) warp stalls, TMEM/TMA utilization, and NVSHMEM overlap directly.
2. **Cross-DP EP4 Prefill Coordination (Latency-Bounded `F01` Next-Gen):** Pair moderate chunk caps (`4096–6144`) with lightweight DP load/chunk-step coordination so `dp3` 32K prefill barriers (`~31.6 ms` tail) are bounded without exceeding `+3%` ITL regression.
3. **CUDA Graph Launch Consolidation (`274–457 ms` / 4s host overhead):** Coalesce the ~3 per-step `cudaGraphLaunch` boundaries across target/DSpark verification in `gpu/model_runner.py`.
4. **Evaluator Hygiene (`run_local_suite.py`):** Under explicit M2.2 owner sign-off, attach unique `X-Session-ID` headers per suite request so DP rank `@2` concurrent batching tie-breaks do not make `lang_03` non-deterministic.
