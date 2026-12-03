# M2.1 Phase 2 — Skills and Tooling Qualification Report

> **Campaign:** `RSI-001` | **Milestone:** `M2.1` | **Date (UTC):** `2026-12-02`
> **Infrastructure:** `RETAIN_NATIVE_VLLM`

---

## 1. Skill Discovery and Qualification Inventory

All 16 skills in `skills/SOURCES.yaml` are discoverable via `.agents/skills/<name>/SKILL.md` symlinks. Below is the qualification status and intended M2.1 application for each relevant skill:

| Skill | Source / Revision | Status | Intended M2.1 Application | Outputs / Workflow |
|---|---|---|---|---|
| `agentx-serving-benchmark` | Project (`InferenceX 8cda79a1`) | **QUALIFIED** | Frozen AgentX `C=66` `semianalysis_cc_traces_weka_062126` benchmarking via `:30000` | `scripts/m2_1_bench.sh` + `m1_1_analyze_bench.py` |
| `torch-profiler-analysis` | Project | **QUALIFIED** | Steady-state Kineto capture & CPU/CUDA/graph breakdown | `POST /start_profile` + `profiles/m2.1/` |
| `perf-nsight-systems` | NVIDIA `TensorRT-LLM@83c55dd6` | **QUALIFIED (CUDA-SW)** | Unprivileged CUDA-SW + NVTX timeline tracing (`nsys 2026.3.2.476`) | `nsys stats` critical-path & overlap reports |
| `perf-workload-profiling` | NVIDIA `TensorRT-LLM@83c55dd6` | **QUALIFIED** | CUDA-event timing (warmup, pre-allocated tensors, no sync in loop) | `scripts/m2_1_kernel_bench.py` |
| `blackwell-kernel-optimization` | Project | **QUALIFIED** | SM100 (B200) kernel analysis, dispatch proof, tolerance gating | Kernel candidates `K01–K04` |
| `correctness-performance-validation` | Project | **QUALIFIED** | Strict order: dispatch proof → correctness → measurement → accept/rollback → ledger | `scripts/m2_1_correctness.sh` + `m2_1_ledger.py` |
| `inferencex-baseline-reproduction` | Project | **QUALIFIED** | Preserving frozen B1A (`3,429.57 tok/s`) as denominator | Phase 3 & Phase 14 matched control |
| `ncu-report-skill` | MIT `ncu-report-skill@c7980a43` | **BLOCKED (Host Param)** | `ncu 2026.3.1.0` present, blocked by `/proc/driver/nvidia/params:RmProfilingAdminOnly: 1` (`ERR_NVGPUCTRPERM`) | Non-privileged fallback: CUDA events, Kineto, `nsys`, static source/PTX inspection, real-shape replay |
| `optimize-kernels-with-aka` | RSInfer `fd37e721` | **NOT_PROVISIONED** | `third_party/aka` submodule and `aka` Python SDK absent (`ModuleNotFoundError: No module named 'aka'`) | Replaced by native isolated CUDA-event capture/replay harness (`scripts/m2_1_kernel_bench.py`) with bounded 3-attempt limit |
| `rsinfer`, `rsinfer-hot-patch`, `rsipod-livelab` | RSInfer / RSIPod | **NOT_APPLICABLE** | Excluded by owner decision `RETAIN_NATIVE_VLLM` | Not invoked in M2.1 |

## 2. Profiling Tool Verification

- **`nsys 2026.3.2.476-263238834031v0`:** Binary verified at `$NVIDIA_PROFILER_ROOT/nsight-systems/2026.3.2/target-linux-x64/nsys`. Qualified in M1.1 inside non-root `--cap-drop=ALL` containers with `--trace=cuda-sw,nvtx --sample=none --cpuctxsw=none --gpu-metrics-devices=none`.
- **`ncu 2026.3.1.0`:** Binary verified at `$NVIDIA_PROFILER_ROOT/nsight-compute/2026.3.1/ncu`. Confirmed `/proc/driver/nvidia/params` still has `RmProfilingAdminOnly: 1` (and M1.1 confirmed `kernel.perf_event_paranoid=4`). Per Phase 5.2, no host parameter or container privilege escalation is performed.
- **Native Worktrees:** Extracted exact frozen `vllm` (`bd3aaa6`, `5,984` files) and `flashinfer` (`870364e`, `10,211` files) into `runs/m2.1/src/` with `b1a-base` tags, smoke-tested `m2_1_candidate.sh` rollback and `m2_1_build.sh` (`19s`).
