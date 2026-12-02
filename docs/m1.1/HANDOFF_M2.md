# M2 Handoff Document (Updated Post-M1.1) — RSI-001

> **From:** M1.1 Baseline Alignment (`m1.1-baseline-alignment-v0.1.0`, `B1A`, `APPROXIMATE_REPRODUCTION`, `QUALIFIED`)
> **To:** M2 Autonomous Optimization Campaign (NOT STARTED; awaits fresh owner GPU authorization & budget approval)
> **Frozen Baseline:** `baselines/aligned/BASELINE_FREEZE.json` (preserving M1 `baselines/local/BASELINE_FREEZE.json` as historical direct-frontend record)

---

## 1. Entry Prerequisites Before Starting M2

M2 remains **BLOCKED** until ALL of the following are explicitly approved by the project owner:
1. **Fresh Exclusive GPU Window:** M1.1 GPU authorization ends cleanly with safe release well before `2026-12-04T01:31:00Z` and does NOT auto-carry into M2. Obtain fresh authorization for GPUs 0–3 and re-run `scripts/preflight-readonly.sh` (`PASS=26 FAIL=0 BLOCKED=0`).
2. **Approved M2 Budget:** `configs/campaigns/RSI-001.yaml` keeps `budgets.approval_status: NOT_APPROVED` and `attempt_policy.status: PROPOSED`. Never self-approve.
3. **Mandatory Comparison Baseline = `B1A`:** All M2 throughput/latency candidates MUST compare directly against **B1A** (`3,411.44 tok/s` AIPerf / `3,429.57 tok/s` InferenceX, `CV 0.268% / 0.092%`, TTFT `1,957.66 ms`, ITL `3.6843 ms`, Request TPOT `3.6042 ms`, prefix cache hit `96.43%`) with `vllm-router==0.1.14 consistent_hash` active — NOT against unrouted `B1` (`2,322.70 tok/s`).

---

## 2. Reproducing B1A & Mandatory M2 Correctness Gates

- **Worker Launch (`127.0.0.1:30001`):** `RSI_SPEC_MODE=synthetic` (throughput) or `RSI_SPEC_MODE=block` (correctness) via `baselines/aligned/launch.sh` + `baselines/aligned/manifest.yaml`.
- **Router Sidecar (`127.0.0.1:30000`):** `baselines/aligned/launch-router.sh` (`vllm-router==0.1.14 --policy consistent_hash --intra-node-data-parallel-size 4 --disable-retries`).
- **Benchmark (`3,600 s`, `C=66`):** `baselines/aligned/benchmark.sh` (`agentx`, scraping worker `:30001/metrics`).
- **Four Mandatory Quality Gates Through `:30000` (`block` verification):**
  1. Functional (`baselines/local/quality/run_functional_checks.py`): **`8/8`**
  2. Numerical (`baselines/local/quality/run_numerical_checks.py`): **`8/8`** repeat match, **`0` NaN/Inf**
  3. GSM8K 5-shot (`n=1319`, `baselines/local/quality/tasks/gsm8k.yaml` + `lm_eval_sitecustomize.py`): **`exact_match,strict-match >= 0.9600`** (B1A = `0.9742 ± 0.0044`, `flexible = 0.9735`, real AL = `3.0033`)
  4. Local Suite (`baselines/local/quality/run_local_suite.py`): **`17/17`** (`100%`)

---

## 3. Profiler Readiness for M2

- **`PyTorch Kineto`:** Fully operational via `RSI_ENABLE_TORCH_PROFILER=1` + `POST /start_profile` / `/stop_profile`.
- **`nsys 2026.3.2.476` (`~/.config/nvidia-profiler/env.sh`):** **QUALIFIED** for unprivileged CUDA software + NVTX tracing inside the non-root `--cap-drop=ALL` container via `-v "$NVIDIA_PROFILER_ROOT:/opt/nvidia-profiler:ro"` and:
  `nsys profile --trace=cuda-sw,nvtx --sample=none --cpuctxsw=none --gpu-metrics-devices=none ...`
- **`ncu 2026.3.1.0`:** Empirically confirmed **BLOCKED** by host `RmProfilingAdminOnly=1` (`ERR_NVGPUCTRPERM`) and `kernel.perf_event_paranoid=4`. Privileged hardware-counter profiling requires separate owner/admin approval before K1–K4 kernel SOL optimization begins.

---

## 4. Updated Prioritized M2 Optimization Targets (Seeded by B1A Kineto Evidence)

Now that `F1` (`consistent_hash` routing) and M1's `dp2` tail (`F2`) are already resolved in `B1A`, M2 begins from **`98.3%–98.7%` balanced GPU utilization** where remaining bottlenecks in [`profiles/m1.1/kineto_detailed_breakdown.json`](../../profiles/m1.1/kineto_detailed_breakdown.json) are:

1. **Kernel — MoE Mega-GEMM (`40.6%–49.3%` across ranks):** `deep_gemm::sm100_fp8_fp4_mega_moe_impl<34560,5120,2304,384,1,6,16,...>` (`~37.5%` single kernel on `dp0`, `112 us/call`) + `_prepare_megamoe_inputs_kernel` (`278.8 ms` / 8 traces).
2. **Kernel — Dense BlockScaled & Mega-Gate GEMMs (`27.1%–27.7%`):** `flashinfer::Sm100BlockScaledPersistentDenseGemmKernel` (`11.0%`), `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` (`4.1%`), `sm100_bf16_mega_gate_impl` (`2.5%`).
3. **Kernel/Fusion — mHC Hyper-Connection (`11.1%–12.6%`) & Disabled `pass_config` Fusions:** `sm100_mega_mhc_impl` (`7.4%`), `mhc_pre_big_fuse_with_norm`, plus `CompilationMode.NONE` leaving `fuse_attn_quant`, `fuse_allreduce_rms`, `enable_qk_norm_rope_fusion`, `fuse_rope_kvcache_cat_mla` = `False`.
4. **Framework — Host `cudaEventSynchronize` Overhead (`3,805–3,896 ms` per `4 s`):** CPU thread spends `~95%` of capture wall time waiting on CUDA events (`359–387` calls / `4 s`) alongside `940–988` CUDA-graph launches (`300–334 ms`).
5. **Framework — Consistent-Hash Long-Session Skew & DSpark Block AL (`3.0033` vs `3.51`):** Dynamic load-aware session placement across DP ranks and improving real `block` DSpark acceptance rate without hurting GSM8K `0.9742`.
