# CLAUDE.md — Claude Code entry point

@AGENTS.md

## Claude Code-specific notes

- Project skills live in `.claude/skills/<name>/SKILL.md` and are symlinks to the canonical source in `skills/<name>/SKILL.md`. Antigravity uses `.agents/skills/<name>/SKILL.md` symlinks to the same canonical files. Edit the canonical copy only; never maintain two divergent copies.
- Do not add project hooks that run shell commands touching GPUs, Docker, systemd, Kubernetes, or network services. M0/M1 safety rules in `AGENTS.md` take precedence over any hook or automation.
- Prefer read-only tools for environment inspection. `nvidia-smi` queries are allowed; any command that initializes CUDA, loads a model, or launches a service is forbidden until M1 approval.
- When running validation, use `python3 -I` for scripts that read untrusted/external files, and keep scratch work outside this repository (e.g. `/tmp/rsi-m0-research`).
- Budget/approval state is authoritative in `configs/campaigns/RSI-001.yaml`; do not infer approval from prose.
