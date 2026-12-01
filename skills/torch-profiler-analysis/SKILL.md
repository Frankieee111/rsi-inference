---
name: torch-profiler-analysis
description: Capture and analyze PyTorch/Kineto profiler traces from vLLM or SGLang serving to find framework-level bottlenecks (CPU launch gaps, synchronization, graph breaks, kernel tails, stream contention). Use when end-to-end latency/throughput is below expectation and the likely cause is scheduling, dispatch, Python/host overhead or graph capture, not an isolated kernel's SOL. For kernel-level SOL/roofline use ncu-report-skill; for system timelines use perf-nsight-systems.
---

# Torch Profiler Analysis

## When this is the right tool

- Decode throughput is lower than expected and the GPU timeline has gaps.
- CPU launch / Python overhead / synchronization is suspected.
- CUDA graph breaks or per-step host work is suspected.
- You need a per-layer or per-phase (prefill vs decode) breakdown before microbenchmarking a kernel.

Not the right tool for: single-kernel occupancy/SOL analysis (use Nsight Compute), NCCL timeline deep-dives (use Nsight Systems).

## Capture

### vLLM (verify flags against the installed version)
- Set a profiler directory (e.g. `VLLM_TORCH_PROFILER_DIR`) and use the `/start_profile` / `/stop_profile` endpoints, or the worker-level `torch.profiler` API.
- Profile a short, steady-state window after warmup; include both a prefill-heavy and a decode-heavy interval.
- Keep `record_shapes` off unless needed; enable only the activities you will analyze (CPU, CUDA).

### SGLang
- Use the server's profiling endpoint or `torch.profiler` around the scheduler/worker loop.
- Capture a steady-state window; avoid startup and weight-loading.
- Record the scheduler policy and concurrency alongside the trace.

### Standalone / offline
- For an isolated module, use `perf-workload-profiling` (CUDA events) or a small torch.profiler harness.
- Always compare against the same configuration without the change.

## Analyze (Chrome trace)

1. Open the trace in Chrome/Perfetto; identify the GPU kernel rows, CPU ops, and streams.
2. Compute per-phase time: prefill vs decode; if the trace doesn't label phases, use forward-step boundaries or NVTX ranges.
3. Look for:
   - GPU idle gaps between kernels (host launch bound);
   - `cudaStreamSynchronize` / `.item()` / D2H copies on the decode path;
   - graph capture boundaries and graph replays;
   - kernel tails / low occupancy at small batches;
   - stream serialization (attention vs MoE vs communication);
   - Python frames dominating CPU time.
4. Attribute top GPU time to kernels; join with launch counts to see per-call cost.
5. Produce a hypothesis ranked by expected end-to-end impact, with the exact trace evidence (file + time range + op names).

## Pitfalls

- Profiler overhead changes timing; use it for attribution, not final performance numbers.
- CUDA graph capture hides individual kernel launches; graph-mode traces under-report host overhead. Profile graphs disabled/alternative mode only for diagnosis, never for the measured baseline.
- Small-batch decode can be dominated by launch overhead; do not extrapolate to high concurrency.
- Warmup and compilation windows must be excluded.
- Never profile a production/foreign service. Only project-owned processes on approved GPUs.
- Keep raw traces and a reproducibility note (commit, image digest, config, concurrency, duration).

## Deliverable

A findings table: bottleneck → evidence (trace file, time range, kernel/op) → proposed mechanism → expected effect → risk. Do not propose a kernel rewrite from a framework trace alone.
