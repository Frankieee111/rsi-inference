# Provenance

- Upstream: https://github.com/open-agent-infra/RSInfer
- Pinned commit: `fd37e72101adf871a2f284c20a73c6be84e196ba`
- License: Apache-2.0 (full text in `UPSTREAM_LICENSE`)
- Original path: `.claude/skills/rsinfer`
- Local path: `skills/rsinfer`
- Fetched: 2026-12-01
- Modifications: a short local-copy note was added after the frontmatter so upstream-relative paths are not mistaken for project paths; all other upstream content is unmodified. This file and `UPSTREAM_LICENSE` were added locally.
- Required tools: RSInfer repository, uv, a running engine on approved GPUs
- Category: RSInfer Hot Patch
- Installation status: STATIC_VALIDATED (files, frontmatter and syntax inspected; no runtime execution in M0)
- Runtime validation: RUNTIME_UNVERIFIED (M0 forbids GPU/profiler execution)
- Claude Code compatibility: project skill discovered via `.claude/skills/rsinfer` symlink
- Antigravity compatibility: project skill discovered via `.agents/skills/rsinfer` symlink
- Known restrictions: Covers RSInfer-specific paths and hot-apply workflow; must not be used to touch production services.
