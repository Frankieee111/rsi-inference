# Provenance

- Upstream: https://github.com/vllm-project/vllm-skills
- Pinned commit: `c99623410c1531148ff9b39fe1dcb27efbf4bf23`
- License: Apache-2.0 (full text in `UPSTREAM_LICENSE`)
- Original path: `plugins/vllm-skills/skills/vllm-prefix-cache-bench`
- Local path: `skills/vllm-prefix-cache-bench`
- Fetched: 2026-12-01
- Modifications: upstream files copied unmodified; this file and `UPSTREAM_LICENSE` added locally.
- Required tools: vLLM benchmark script, GPU host
- Category: Prefix Cache Benchmark
- Installation status: STATIC_VALIDATED (files, frontmatter and syntax inspected; no runtime execution in M0)
- Runtime validation: RUNTIME_UNVERIFIED (M0 forbids GPU/profiler execution)
- Claude Code compatibility: project skill discovered via `.claude/skills/vllm-prefix-cache-bench` symlink
- Antigravity compatibility: project skill discovered via `.agents/skills/vllm-prefix-cache-bench` symlink
- Known restrictions: Same upstream age caveat; measures prefix caching, not AgentX end-to-end throughput.
