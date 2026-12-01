# M1 Skill Runtime Validation Report — RSI-001

> Date: 2026-12-01 (M1 Phase 0).
> Harness: Google Antigravity CLI (`agy`).

## 1. Path & Symlink Integrity Check

All 15 canonical skills under `skills/<name>/SKILL.md` and compatibility symlinks under `.agents/skills/<name>` were verified on `2026-12-01`:

| Skill ID | Canonical Path | `.agents/skills` Symlink | Discovery in Antigravity `<skills>` | Access / Validation Status |
|---|---|---|---|---|
| `inferencex-baseline-reproduction` | `skills/inferencex-baseline-reproduction` | Resolves cleanly | Yes | `MANUAL_SKILL_ACCESS_VERIFIED` (read & followed) |
| `agentx-serving-benchmark` | `skills/agentx-serving-benchmark` | Resolves cleanly | Yes | `MANUAL_SKILL_ACCESS_VERIFIED` (read & followed) |
| `correctness-performance-validation` | `skills/correctness-performance-validation` | Resolves cleanly | Yes | `MANUAL_SKILL_ACCESS_VERIFIED` (read & followed) |
| `torch-profiler-analysis` | `skills/torch-profiler-analysis` | Resolves cleanly | Yes | `MANUAL_SKILL_ACCESS_VERIFIED` (read & followed) |
| `perf-nsight-systems` | `skills/perf-nsight-systems` | Resolves cleanly | Yes | `MANUAL_SKILL_ACCESS_VERIFIED` (read & followed) |
| `ncu-report-skill` | `skills/ncu-report-skill` | Resolves cleanly | Yes | `MANUAL_SKILL_ACCESS_VERIFIED` (read & helpers syntax-checked) |
| `vllm-bench-serve` | `skills/vllm-bench-serve` | Resolves cleanly | Yes | `MANUAL_SKILL_ACCESS_VERIFIED` (read) |
| `blackwell-kernel-optimization` | `skills/blackwell-kernel-optimization` | Resolves cleanly | Yes | `MANUAL_SKILL_ACCESS_VERIFIED` (read) |
| `vllm-prefix-cache-bench` | `skills/vllm-prefix-cache-bench` | Resolves cleanly | Yes | `DISCOVERED_NOT_INVOKED_IN_M1` |
| `perf-workload-profiling` | `skills/perf-workload-profiling` | Resolves cleanly | Yes | `DISCOVERED_NOT_INVOKED_IN_M1` |
| `upstream-pr-research` | `skills/upstream-pr-research` | Resolves cleanly | Yes | `DISCOVERED_NOT_INVOKED_IN_M1` |
| `model-pr-history-research` | `skills/model-pr-history-research` | Resolves cleanly | Yes | `DISCOVERED_NOT_INVOKED_IN_M1` |
| `rsinfer` | `skills/rsinfer` | Resolves cleanly | Yes | `NOT_REQUIRED_IN_M1` |
| `rsinfer-hot-patch` | `skills/rsinfer-hot-patch` | Resolves cleanly | Yes | `NOT_REQUIRED_IN_M1` |
| `optimize-kernels-with-aka` | `skills/optimize-kernels-with-aka` | Resolves cleanly | Yes | `NOT_REQUIRED_IN_M1` |

## 2. Antigravity Discovery & Loading Behavior

- Antigravity populated its `<skills>` system prompt inventory with all 15 `.agents/skills/<name>/SKILL.md` descriptions and absolute paths at session start.
- Progressive disclosure requires reading the target `SKILL.md` via `read_file` before executing skill-governed workflows. Native slash/auto-activation of skills cannot be independently distinguished from explicit file reads by the agent runtime, so runtime access is conservatively classified as **`MANUAL_SKILL_ACCESS_VERIFIED`** rather than claiming opaque native plugin execution.
- `rsinfer`, `rsinfer-hot-patch`, and `optimize-kernels-with-aka` were intentionally NOT invoked in M1 per campaign scope.

## 3. External Skill Script & Dependency Safety Audit

- Only `skills/ncu-report-skill/helpers/` contains executable helper scripts (`analyze_reports.py`, `extract_stall_hotspots.py`, `list_flashinfer_workloads.py`, `ncu_utils.py`, `plot_timeline.py`, plus C++ template `harness_template.cu` and `safetensors_loader.h`).
- `python3 -m py_compile` succeeded on all 5 Python helpers.
- Static inspection confirmed no unguarded GPU mutations, host daemon modifications, network downloads, or recursive `chmod`/`rm` calls (`ncu_utils.py` invokes `subprocess.run` only for `cuobjdump`/`nvdisasm` disassembly when explicitly requested).
- Note on `perf-nsight-systems`: `SKILL.md` notes that system-wide `nsys` tracing may require `--privileged` or `--cap-add=SYS_ADMIN` in containers; per RSI-001 security constraints, privileged containers and capability escalation are forbidden, so Phase 8 will test only unprivileged `nsys` operation inside the non-root container and fall back cleanly if restricted.
- Note on `ncu-report-skill`: requires `ncu` binary (checked inside container in Phase 2) and GPU performance counter permissions (not modified on host if restricted).
