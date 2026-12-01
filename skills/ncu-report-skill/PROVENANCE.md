# Provenance

- Upstream: https://github.com/mit-han-lab/ncu-report-skill
- Pinned commit: `c7980a43cb88a8734d113b22b57ff66746cf5719`
- License: MIT (full text in `UPSTREAM_LICENSE`)
- Original path: `repo root`
- Local path: `skills/ncu-report-skill`
- Fetched: 2026-12-01
- Modifications: upstream files copied unmodified; this file and `UPSTREAM_LICENSE` added locally.
- Required tools: ncu 2026.3.x, NVIDIA Blackwell (B200 sm_100 / B300 sm_103), Python 3
- Category: Nsight Compute Analysis
- Installation status: STATIC_VALIDATED (files, frontmatter and syntax inspected; no runtime execution in M0)
- Runtime validation: RUNTIME_UNVERIFIED (M0 forbids GPU/profiler execution)
- Claude Code compatibility: project skill discovered via `.claude/skills/ncu-report-skill` symlink
- Antigravity compatibility: project skill discovered via `.agents/skills/ncu-report-skill` symlink
- Known restrictions: Requires GPU counter permissions for real collection; static validation only in M0.
