# Provenance

- Upstream: https://github.com/vllm-project/vllm-skills
- Pinned commit: `c99623410c1531148ff9b39fe1dcb27efbf4bf23`
- License: Apache-2.0 (full text in `UPSTREAM_LICENSE`)
- Original path: `plugins/vllm-skills/skills/vllm-bench-serve`
- Local path: `skills/vllm-bench-serve`
- Fetched: 2026-12-01
- Modifications: upstream files copied unmodified; this file and `UPSTREAM_LICENSE` added locally.
- Required tools: vllm CLI or OpenAI-compatible server, datasets, GPU host
- Category: LLM Serving Benchmark
- Installation status: STATIC_VALIDATED (files, frontmatter and syntax inspected; no runtime execution in M0)
- Runtime validation: RUNTIME_UNVERIFIED (M0 forbids GPU/profiler execution)
- Claude Code compatibility: project skill discovered via `.claude/skills/vllm-bench-serve` symlink
- Antigravity compatibility: project skill discovered via `.agents/skills/vllm-bench-serve` symlink
- Known restrictions: Last upstream update 2026-04-03; verify CLI flags against the installed vLLM version.
