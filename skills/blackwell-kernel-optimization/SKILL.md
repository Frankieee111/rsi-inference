---
name: blackwell-kernel-optimization
description: Evidence-driven Blackwell SM100 (B200) kernel optimization for DeepSeek V4.1 Flash serving workloads. Use when a profiled bottleneck is inside a specific kernel (sparse MLA/attention, indexer Top-K, grouped/MoE GEMM, engram gather, norm/RoPE), or when evaluating tcgen05/TMEM, TMA, warp specialization, 2-SM cooperative kernels, NVFP4/FP8 block scaling, PDL, and CUDA-graph constraints. Requires an ncu report or equivalent measured evidence before proposing a change.
---

# Blackwell Kernel Optimization (B200 / SM100)

## Preconditions

- A measured bottleneck exists in the baseline (profile evidence path recorded).
- The target kernel is identified by name and time share (ncu or torch trace).
- Correctness oracle and tolerance are defined before optimization.
- The change can be isolated in a microbenchmark and then integrated into the serving path.

## Knowledge sources

- `knowledge/blackwell.md` — B200/SM100 facts with source tags.
- `knowledge/kernel-optimization.md` — mechanism map (GEMM, MoE, attention, TMA, collectives).
- `skills/ncu-report-skill/` — Blackwell-first Nsight Compute analysis (MIT).
- `skills/perf-nsight-systems/` — system timeline; `skills/perf-workload-profiling/` — CUDA-event microbench harness.
- KernelWiki (MIT, external): `https://github.com/mit-han-lab/KernelWiki` @ `b6b4301f15e8ce6955a56776690643ce5db369e6`. Not vendored (35 MB, third-party artifacts). Fetch sparsely via `scripts/fetch-external.sh` if needed; cite the commit.
- Upstream records: `knowledge/upstream-optimization-index.yaml`.

## Optimization workflow

1. **Reproduce the kernel in isolation.** Build a microbenchmark with real model shapes (from `knowledge/deepseek-v41-flash.md`) and the exact dtypes/layouts. Measure latency with CUDA events, warmup, and repeats; report median + spread.
2. **Establish a roofline.** Use measured memory traffic and FLOPs, plus `ncu-report-skill` SOL metrics. Identify whether the kernel is compute, memory, latency, or synchronization bound.
3. **Inspect Blackwell-specific mechanisms** relevant to the bottleneck:
   - tcgen05 / Tensor Memory (TMEM) accumulators; 2-SM cooperative MMA; cluster launch;
   - TMA bulk copies and multi-stage pipelines;
   - warp specialization (producer/consumer) and async barriers;
   - FP8/FP4 (NVFP4/MXFP4) with block scaling and correct dequant layout;
   - PDL (programmatic dependent launch) and launch overhead;
   - CUDA graph capture constraints (fixed shapes, graph replay, no host sync).
4. **Implement one change at a time.** Keep a baseline binary and an A/B harness. Never combine unrelated transformations in one attempt.
5. **Validate correctness** against an independent reference (PyTorch or the model's reference implementation) with declared tolerances; include NaN/Inf and edge shapes. A speedup with failed correctness is discarded.
6. **Prove dispatch.** Confirm the serving engine actually calls the new kernel (log marker, profiler kernel name, counter). Dead-code speedups are invalid.
7. **Measure end-to-end.** Re-run the frozen AgentX point. Kernel-level gains may vanish or change DSpark verification economics; end-to-end decides promotion.
8. **Record** the patch path, microbench artifacts, ncu report, end-to-end runs, and rollback.

## B200-specific cautions

- Do not conflate B200 SXM with GB200/B300/GB300 specs; record the exact product and source.
- Marketing “sparse” tensor-core numbers are not achievable by dense kernels; use dense SOL unless sparsity is real and validated.
- ECC is enabled and MIG is disabled on the host; do not assume MIG partitioning or reset clocks.
- Shared NVLink/NVSwitch with co-tenants can perturb collectives; record the isolation state.
- FP4 KV/weights require exact scale/format handling; a numerically “close” dequant can still break model quality.

## Anti-patterns

- Optimizing a kernel that is <2 % of end-to-end time.
- Tuning tile sizes without a roofline.
- Benchmarking with different shapes/warmup than the real workload.
- Ignoring the serving dispatch path or CUDA graph capture.
- Treating a golden-AL throughput run as a real speculative-decoding measurement.
