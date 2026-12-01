# Provenance

- Upstream: https://github.com/NVIDIA/TensorRT-LLM
- Pinned commit: `83c55dd6b09115b7b22fa122f83818a7be7d7e4c`
- License: Apache-2.0 (full text in `UPSTREAM_LICENSE`)
- Original path: `.claude/skills/perf-nsight-systems`
- Local path: `skills/perf-nsight-systems`
- Fetched: 2026-12-01
- Modifications: upstream files copied unmodified; this file and `UPSTREAM_LICENSE` added locally.
- Required tools: nsys from CUDA Toolkit, GPU; system-wide tracing may need privileges
- Category: Nsight Systems Analysis
- Installation status: STATIC_VALIDATED (files, frontmatter and syntax inspected; no runtime execution in M0)
- Runtime validation: RUNTIME_UNVERIFIED (M0 forbids GPU/profiler execution)
- Claude Code compatibility: project skill discovered via `.claude/skills/perf-nsight-systems` symlink
- Antigravity compatibility: project skill discovered via `.agents/skills/perf-nsight-systems` symlink
- Known restrictions: Generic and portable; sudo/privileged tracing is forbidden in this project without approval.
