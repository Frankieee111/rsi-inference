# Provenance

- Upstream: https://github.com/NVIDIA/TensorRT-LLM
- Pinned commit: `83c55dd6b09115b7b22fa122f83818a7be7d7e4c`
- License: Apache-2.0 (full text in `UPSTREAM_LICENSE`)
- Original path: `.claude/skills/perf-workload-profiling`
- Local path: `skills/perf-workload-profiling`
- Fetched: 2026-12-01
- Modifications: upstream files copied unmodified; this file and `UPSTREAM_LICENSE` added locally.
- Required tools: PyTorch, CUDA events, optional NVTX/nsys
- Category: Workload Profiling
- Installation status: STATIC_VALIDATED (files, frontmatter and syntax inspected; no runtime execution in M0)
- Runtime validation: RUNTIME_UNVERIFIED (M0 forbids GPU/profiler execution)
- Claude Code compatibility: project skill discovered via `.claude/skills/perf-workload-profiling` symlink
- Antigravity compatibility: project skill discovered via `.agents/skills/perf-workload-profiling` symlink
- Known restrictions: Examples assume CUDA; do not run under M0.
