# M2 Handoff Document — RSI-001

> **From:** M1 Baseline Reproduction (`m1-baseline-v0.1.0`, `LOCAL_BASELINE`, `QUALIFIED`)
> **To:** M2 Autonomous Optimization Campaign (NOT STARTED; awaits explicit owner approval)
> **Campaign Spec:** `configs/campaigns/RSI-001.yaml` | **Baseline Freeze:** `baselines/local/BASELINE_FREEZE.json`

---

## 1. Entry Prerequisites Before Starting M2

M2 is **BLOCKED** until ALL of the following are explicitly approved by the project owner:
1. **Fresh Exclusive GPU Window:** Obtain explicit written authorization for physical GPUs 0–3 with a hard deadline and re-verify `nvidia-smi` + `scripts/preflight-readonly.sh` (`PASS=26 FAIL=0 BLOCKED=0`). M1 authorization expires `2026-12-02T01:15:00Z` and does NOT auto-inherit.
2. **Budget Approval:** `configs/campaigns/RSI-001.yaml` keeps `budgets.approval_status: NOT_APPROVED` and `attempt_policy.status: PROPOSED`. Owner must explicitly approve M2 GPU-hours and candidate/attempt limits before any M2 container starts.
3. **Profiling Sidecar Decision (`M1-G20` follow-up):** If kernel optimization (`K1`–`K4`) requires `nsys`/`ncu`, provision an isolated, non-host-mutating profiling container or user-space toolkit without altering the host driver or protected GPUs 4–7.
4. **Immutable B1 Rule:** All M2 speedups must be measured directly against frozen B1 (`2,322.70 tok/s`, CV `1.317%`) — never chain or compound relative gains across intermediate steps without re-verifying against B1, and never claim comparisons to B0 without acknowledging the 48-shard checkpoint difference.

---

## 2. Frozen B1 Reproduction & Gate Commands

- **Reference Recipe:** `baselines/local/manifest.yaml`
- **Launch B1 Throughput Server (`synthetic AL=3.51`):**
  ```bash
  RSI_M1_APPROVED=1 RSI_M1_HARDWARE_WINDOW_CONFIRMED=1 RSI_SPEC_MODE=synthetic \
    bash baselines/local/launch.sh
  ```
- **Launch B1 Correctness Server (`block` rejection):**
  ```bash
  RSI_M1_APPROVED=1 RSI_M1_HARDWARE_WINDOW_CONFIRMED=1 RSI_SPEC_MODE=block \
    bash baselines/local/launch.sh
  ```
- **Run 3,600 s C=66 AgentX Benchmark:**
  ```bash
  RSI_M1_APPROVED=1 RSI_M1_HARDWARE_WINDOW_CONFIRMED=1 \
    bash baselines/local/benchmark.sh
  ```
- **Mandatory Correctness Gates (Every Accepted Candidate Must Pass All 4):**
  1. Functional Checks (`baselines/local/quality/run_functional_checks.py`): **`8/8`** required (`note: message.reasoning` in `vllm-rs`).
  2. Numerical Checks (`baselines/local/quality/run_numerical_checks.py`): **`8/8`** exact deterministic repeats, **`0` NaN/Inf**, logprob diff within tolerance.
  3. GSM8K 5-shot (`n=1319`, `baselines/local/quality/tasks/gsm8k.yaml`): **`exact_match,strict-match >= 0.9600`** (B1 = `0.9742 ± 0.0044`, zero threshold relaxation).
  4. Local Multi-Domain Suite (`baselines/local/quality/run_local_suite.py`): **`17/17`** required.

---

## 3. Prioritized M2 Candidate Backlog (Evidence-Seeded from Phase 8)

Per `docs/RSI_PROTOCOL.md`, M2 allows at most **4 Framework candidates + 4 Kernel candidates** (max 3 attempts each). Every candidate must cite its M1 evidence path (`reports/m1/BOTTLENECK_SUMMARY.md`):

### Framework Candidates (Up to 4)
1. **F1 — Consistent-Hash Prefix-Affinity Routing (`B-1`):**
   - *Evidence:* Server prefix-cache hit **`76.26%` vs `96.55%`** theoretical (`-20.29 pp` gap, `5.48×` TTFT vs B0).
   - *Direction:* Deploy or emulate B0's `vllm-router==0.1.14 consistent_hash` routing in front of the 4 DP workers (or pin session/prefix hash affinity in `vllm-rs`) inside our approved container budget.
   - *Expected Impact:* Highest single throughput & TTFT lever in RSI-001 (direct path toward recovering the missing `~1,096 tok/s` vs B0).
2. **F2 — DP4/EP4 Balance & `dp2` Idle Tail Elimination (`B-2`):**
   - *Evidence:* `dp2` sits **`19.93%` idle (`820.5 ms`)** in Capture 1 and **`10.13%` idle (`407.2 ms`)** in Capture 2 while `mega_moe_impl<...,128u,...>` takes `55.7–56.3 ms` on `dp2` vs `810.8–816.9 ms` / `410.3–413.9 ms` on `dp0/1/3`.
   - *Direction:* Inspect DP request scheduler wave matching and EP load-balance / expert-placement config (`enable_ep_weight_filter` / EPLB) to verify whether dummy inputs or expert hot-spots cause cross-rank stalls.
3. **F3 — Host `cudaEventSynchronize` Overlap & Safe `pass_config` Graph Fusions (`B-7`):**
   - *Evidence:* `cudaEventSynchronize` spans **`3,145–3,464 ms` per 4.1 s trace**; `CompilationMode.NONE` disables `fuse_attn_quant`, `fuse_allreduce_rms`, `enable_qk_norm_rope_fusion`, and `fuse_rope_kvcache_cat_mla`.
   - *Direction:* Benchmark selectively enabling safe fusion passes and async scheduling overlap with strict GSM8K/numerical regression gates.
4. **F4 — Real DSpark Acceptance & Speculative Verification Overhead (`B-8`):**
   - *Evidence:* Real GSM8K acceptance = **`3.0210`** vs golden synthetic `3.51`; measure real AgentX `block`-mode throughput baseline at M2 start before evaluating any draft/speculative tuning.

### Kernel Candidates (Up to 4)
1. **K1 — `deep_gemm::sm100_fp8_fp4_mega_moe_impl` (`B-3`):**
   - *Evidence:* **`46.8%–50.0%`** of busy-rank GPU kernel time (`2,135–2,283 ms` per 4 s).
   - *Direction:* Acquire SM100 `ncu` metrics first, then evaluate tile/TMA/NVSHMEM epilogue tuning or `_prepare_megamoe_inputs_kernel` (`~238 ms` across 8 traces) optimization.
2. **K2 — mHC Hyper-Connection Kernel Fusion (`B-5`):**
   - *Evidence:* **`15.1%–15.4%`** of kernel time across `75k–87.5k` micro-launches (`6–13 us` each: `mhc_pre_big_fuse_with_norm`, `sm100_tf32_hc_prenorm_gemm`, `mhc_post`, `sm100_mega_mhc`).
   - *Direction:* Fuse pre/prenorm or post/residual TileLang/CUDA ops to cut HBM round-trips and grid-launch overhead.
3. **K3 — Block-Scaled / FP8×FP4 Dense Linear GEMMs (`B-4`):**
   - *Evidence:* **`20.2%–21.4%`** of kernel time across FlashInfer CUTLASS, `deep_gemm` 1d1d, `nvjet_sm100`, `cute_dsl_ll_bf16`.
   - *Direction:* Audit `linear_backend='auto'` vs `cutlass` / `deep_gemm` / `splitK` selection at decode batch tokens `6, 12, 18`.
4. **K4 — Sparse MLA (`core_attn`) & Lightning Indexer Top-K (`B-6`):**
   - *Evidence:* Combined **`9.2%–10.7%`** (`367–488 ms/rank` per 4 s). Only optimize kernel-side after **F1** cuts excess cold prefill.

---

## 4. Cleanup & State Summary at M1 Exit

- All M1 containers stopped/removed; GPUs 0–3 verified `0 MiB` free; protected GPUs 4–7 untouched (`178041/178103/178105/177787 MiB`).
- M1 watchdog stopped cleanly; `scripts/preflight-readonly.sh` verified clean.
- Raw Kineto traces (`runs/m1/profiles/torch_prof/`), Formal Run 1–3 AIPerf artifacts (`runs/m1/bench_formal/`), and offline HF/dataset caches (`runs/m1/hf_cache/`) remain locally on disk (`/` `183 GiB` free) and gitignored for M2 reuse.
