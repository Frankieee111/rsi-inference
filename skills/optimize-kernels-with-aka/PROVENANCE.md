# Provenance

- Upstream: https://github.com/open-agent-infra/RSInfer
- Pinned commit: `fd37e72101adf871a2f284c20a73c6be84e196ba`
- License: Apache-2.0 (full text in `UPSTREAM_LICENSE`)
- Original path: `.claude/skills/optimize-kernels-with-aka`
- Local path: `skills/optimize-kernels-with-aka`
- Fetched: 2026-12-01
- Modifications: a short local-copy note was added after the frontmatter so upstream-relative paths are not mistaken for project paths; all other upstream content is unmodified. This file and `UPSTREAM_LICENSE` were added locally.
- Required tools: RSInfer repo, AKA SDK submodule, GPU host, external Atrex-Bench
- Category: Blackwell Kernel Optimization (RSInfer/AKA route)
- Installation status: STATIC_VALIDATED (files, frontmatter and syntax inspected; no runtime execution in M0)
- Runtime validation: RUNTIME_UNVERIFIED (M0 forbids GPU/profiler execution)
- Claude Code compatibility: project skill discovered via `.claude/skills/optimize-kernels-with-aka` symlink
- Antigravity compatibility: project skill discovered via `.agents/skills/optimize-kernels-with-aka` symlink
- Known restrictions: Requires the third_party/aka submodule and a provisioned kernel-agent backend; RUNTIME_UNVERIFIED.
