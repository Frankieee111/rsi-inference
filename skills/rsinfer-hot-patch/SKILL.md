---
name: rsinfer-hot-patch
description: Apply and validate changes on a running RSInfer engine for the RSI-001 target (DeepSeek V4.1 Flash, 4x B200), including what can be hot-applied versus what requires a restart, CUDA-graph invalidation, two-phase updates and rollback limits. Use only on a project-owned RSInfer instance during an approved campaign window; never on a production or foreign service.
---

# RSInfer Hot-Patch Workflow (RSI-001)

## What RSInfer is (audit fact)

RSInfer (`open-agent-infra/RSInfer`, Apache-2.0, audited @ `fd37e721…`) is a standalone OpenAI-compatible “RSI-native” serving engine with its own microkernel and hot-reloadable Unit runtime. It is **not** a vLLM/SGLang hot-update plugin or an installable library. It ships first-class DeepSeek-V4.1-Flash-1017 support (DP4+EP4 on 4× SM100/B200-class GPUs).

The upstream skill is vendored unchanged at `skills/rsinfer/SKILL.md` (Apache-2.0). Read it for the directory map and the exact `check / apply --dry-run / apply / --wait-empty / --force` workflow. Also read the relevant RSInfer specs in the upstream repo: `doc/specs/change.md`, `cuda-graph.md`, `unit-runtime.md`, `v1-distributed.md`, `v1-ds1017.md`, `prefix-cache.md`, `mtp.md`.

## Hot-update boundary (summary; verify against upstream at the pinned commit)

| Change | Boundary |
|---|---|
| Live-bound configuration keys | May apply without quiescing, subject to the engine's check/apply rules. |
| Non-framework unit/kernel code | Reload in place after drain/pause; weights retained. |
| CUDA decode graphs | Invalidated and re-recorded; not patched in place. |
| `engine/framework.toml` modules | Require process/engine restart. |
| Declared native `.so`/`.pyd` | Require restart. |
| Topology / placement / platform changes | Require restart. |
| EP rank-count changes | Require restart. |
| Unrecoverable failures | Restart; rollback may fail and leave stale units. |

Multi-process updates use an atomic two-phase commit. Known limitations: multi-rank rollback and no-online-recovery cases.

## Project-specific rules

1. Only patch a **project-owned** RSInfer instance on approved GPU 0–3. Never touch GPU 4–7 or any foreign process.
2. No patching during baseline capture or a benchmark window. Apply, wait for a clean state, then measure.
3. Record whether the candidate required a restart. A hot patch that silently restarts the engine is not a hot patch.
4. Prove the new unit/kernel is dispatched; stale units after a failed rollback invalidate the run.
5. Charge the attempt and keep the patch + rollback state.
6. Budget and correctness rules from `docs/RSI_PROTOCOL.md` apply unchanged.
7. M0: do not run RSInfer at all. This skill is preparation only.

## Validation checklist

- `status` shows the expected generation and no stale units.
- Engine logs show the new unit/kernel loaded.
- A small deterministic request produces the expected output difference (or identical output for a pure-performance change).
- CUDA graphs re-captured; capture time recorded.
- End-to-end AgentX measurement follows `correctness-performance-validation`.

## Kernel research route

For kernel-level work, RSInfer delegates to Atrex Kernel Agent (AKA) through the vendored `skills/optimize-kernels-with-aka/SKILL.md` (requires the `third_party/aka` submodule and an AKA backend). That path is `RUNTIME_UNVERIFIED` and must not be used until provisioned and approved.
