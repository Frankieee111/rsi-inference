# AGENTS.md — RSI Inference Project Entry Point

> This is the primary project entry point for every agent (Google Antigravity / Gemini Neon, Claude Code, or any future harness). Read it first, then follow the navigation table. It is written to be self-contained: a fresh session must not depend on any prior chat history.

## 1. Project objective

Build a **budget-bounded, hardware-grounded, correctness-preserving autonomous LLM inference optimization workflow**. The first campaign, **RSI-001**, targets DeepSeek V4.1 Flash serving on **4× NVIDIA B200**, starting from a reproducible InferenceX baseline and pursuing framework-level and kernel-level optimizations toward a **soft +10 % throughput target**. The target may be missed; stopping within budget with a correct report is a valid outcome.

## 2. Project navigation

| Path | What it is |
|---|---|
| `docs/m0/HANDOFF_M1.md` | **Read this second.** Exact M1 starting conditions, blockers, and first steps. |
| `baselines/inferencex/manifest.yaml` | Frozen reference recipe, image digests, run evidence. |
| `baselines/inferencex/README.md` | How to interpret the baseline manifest. |
| `docs/RSI_PROTOCOL.md` | Candidate/Attempt rules, measurement, correctness, rollback, stop conditions. |
| `docs/OPTIMIZATION_BUDGET_POLICY.md` | Budget categories and accounting; all numbers are PROPOSED until approved. |
| `configs/campaigns/RSI-001.yaml` | Machine-readable campaign definition. |
| `docs/m0/ENVIRONMENT_INVENTORY.md` | Host, toolchain and GPU state as of M0. |
| `docs/m0/MODEL_INVENTORY.md` | Local DeepSeek V4.1 Flash checkpoint facts and revision status. |
| `docs/m0/INFERENCEX_BASELINE_AUDIT.md` | Baseline audit: results, recipes, checkpoint comparison, comparability. |
| `docs/m0/RESOURCE_ISOLATION_PLAN.md` | Hardware governance design and M1 isolation gate. |
| `knowledge/README.md` | Evidence-backed optimization knowledge base and upstream index. |
| `skills/SOURCES.yaml` | Skill provenance, commits, licenses, compatibility. |
| `reports/M0_PREPARATION_REPORT.md` | M0 status, gate matrix, blockers. |
| `scripts/preflight-readonly.sh` | Read-only resource preflight (never changes state). |

## 3. Hardware constraints (non-negotiable)

- The server is **shared**. It has 8× B200; the project may use only physical **GPU 0–3**, and only after those GPUs are explicitly released by their current owner and reserved for the project.
- Physical **GPU 4–7** host a production service. Never stop, restart, reconfigure, attach to, or profile it. Never touch foreign processes or containers.
- At M0 audit time **all eight GPUs were occupied** (GPU 0–3 by another user's SGLang service, GPU 4–7 by production). M1 is therefore **BLOCKED on hardware availability** until coordination happens.
- Never modify the driver, CUDA install, Docker daemon, systemd, Kubernetes objects, clocks, power limits, MIG, or network configuration.
- No privileged containers, no Docker socket mounts, no host PID/IPC namespaces.
- `CUDA_VISIBLE_DEVICES` is **not** accepted as isolation. Use device allowlists by UUID plus non-root, capability-dropped containers, and verify with `nvidia-smi -L` inside the container.

### 3.1 Standing GPU authorization policy (owner-approved, permanent)

> **Source:** the project owner's M2.0B task specification §3 (committed at `prompts/M2.0B_RSIPod_Qualification.md`, commit `0942f40`). This section restates it so every agent sees it without reopening the prompt.

Physical **GPU 0–3** are exclusively allocated to RSI-001 on a long-term basis. Unless the owner explicitly specifies otherwise:

- Each newly requested experiment or milestone receives a **fresh 48-hour wall-clock GPU authorization window**.
- The window begins when execution of the newly authorized experiment starts; record exact UTC start, expiration, and cleanup deadline.
- Reserve the **final 30 minutes** for safe cleanup.
- **No additional GPU-window confirmation is required.**
- Retries, process restarts, and agent-session restarts do **not** reset the authorization window.
- Only physical GPU **0, 1, 2, 3** are authorized. Physical GPU **4–7 remain strictly protected**.
- The 48-hour allocation window is distinct from the GPU-hour experiment budget; both are tracked separately.
- The live authorization record is `configs/local/m2_0b_resources.local.yaml` (gitignored) and the campaign ledger.

## 4. Baseline first

No optimization work may begin before a baseline is reproduced and **frozen** with:
- model revision, image digest, framework commit, driver, launch command, benchmark command;
- raw metrics artifacts (throughput, TTFT, TPOT/ITL percentiles) and run IDs;
- a correctness evaluation result;
- a classification: `STRICT_REPRODUCTION`, `APPROXIMATE_REPRODUCTION`, or `LOCAL_BASELINE`.

The M0 audit does **not** declare baseline PASS. It prepares the recipe and evidence so M1 can.

## 5. Correctness first

Every candidate must pass the campaign's correctness method against the frozen baseline before it can be promoted. No accuracy-threshold relaxation, no skipped evaluation, no “looks fine”. A speedup with failing or missing correctness evidence is invalid and must be rolled back.

## 6. Budget-bounded optimization

- Read `docs/OPTIMIZATION_BUDGET_POLICY.md` and `configs/campaigns/RSI-001.yaml` before planning any run.
- All GPU/attempt budgets are **PROPOSED and NOT APPROVED** until the campaign owner approves them. Never self-approve.
- M0 budget is **0 GPU-hours**. M0 must not launch GPU work.
- When attempts, wall-clock, or GPU-hours are exhausted: stop, roll back to the best verified state, and report. Never extend budget to chase the +10 % target.
- No model downloads: the checkpoint exists locally and must be reused read-only. Never re-download, copy, move, chmod/chown recursively, or run full-weight hash sweeps.

## 7. Real profiling evidence required

Candidates must come from measured bottlenecks in the **actual baseline** (Profiler traces, Nsight Systems/Compute, framework metrics, kernel timings), not from generic intuition or unattributed blog posts. Record the evidence path for every candidate. A candidate without profiling evidence is `UNVERIFIED` and cannot be ranked.

## 8. Candidate and Attempt policy

- Maximum 4 Framework candidates + 4 Kernel candidates (8 total).
- Maximum 3 Attempts per candidate, 24 total (all PROPOSED until approved).
- An Attempt is charged for: compile/build failure, implementation failure, correctness failure, no improvement, regression, execution failure/timeout, or a new implementation variant of the same hypothesis.
- Pre-declared repeated measurement of an unchanged configuration is not an Attempt, but has its own finite run budget.
- Forbidden: renaming candidates, spawning new sessions/agents to reset budget, restarting servers to reset budget, splitting one hypothesis into pseudo-candidates, unbounded reruns.

## 9. Best-so-far and rollback

- Always start from the frozen baseline or the current best **verified** version.
- Save a recoverable state (patch/commit + config + image digest) before every change.
- Accept only with: correctness pass + proven dispatch path + reproducible gain.
- Otherwise roll back and record the failure. Never add independent percentage gains together; final gain = best verified vs frozen baseline.

## 10. Report always

Every campaign ends with a report containing baseline, candidate/attempt ledger, correctness evidence, best-so-far patch, negative results, resource usage, incidents, and unresolved questions. `Campaign Status` and `Target Status` are independent: e.g. `COMPLETED` / `NOT_ACHIEVED` is a valid delivery. Missing the +10 % target is not a failure; skipping the report or correctness is.

## 11. Git hygiene

- Never commit model weights, container images, large logs/traces, caches, secrets, SSH/API keys, internal IPs/hostnames, GPU UUIDs, or real local paths.
- Real host paths/UUIDs live in gitignored `configs/local/*.yaml`.
- Keep third-party code out of Git history; use manifests/commits and fetch scripts under `external/`.
- Protect user changes; no force push; no destructive history rewriting.
- Preserve upstream provenance and licenses (`THIRD_PARTY_NOTICES.md`, `skills/SOURCES.yaml`).

## 12. Current milestone

**M2.0B — RSIPod Integration, Compatibility and Overhead Qualification: COMPLETE.** Result: **serving `PARTIAL`**, **distributed hot patch `UNSUPPORTED`**, **kernel hot patch `NOT_TESTED`**, **performance `INCONCLUSIVE`** (900 s diagnostic only), **correctness `UNQUALIFIED`** (`NOT_TESTED`; no threshold relaxed), **recommendation `RETAIN_NATIVE_VLLM`**; owner selection `PENDING_OWNER_DECISION`. The pinned RSIPod revision `bd7ac16d481190080b712659d080427b2d3476f0` preserves the frozen B1A engine, DSpark, DP4/EP4, router, prefix cache and CUDA graphs at serving, but its kernel commits inside one engine-core gap and refuses every DP4 all-rank transaction (`participant_missing` for `dp1,dp2,dp3`). A one-file DP-loop registration patch is required for the control plane to start at all; it does not add DP coordination. No L1–L4 live patch was reached, no formal 3,600 s benchmark was run, and no B1P correctness claim is made. Records: `reports/M2.0B_RSIPOD_QUALIFICATION_REPORT.md`, `reports/m2.0b/`, `baselines/rsipod/`, `experiments/m2.0b/ledger.json`, `docs/m2.0b/HANDOFF_M2_1.md`. Authorization window used: `2026-12-02T10:26:10Z` → `2026-12-04T10:26:10Z` (cleanup `09:56:10Z`), GPUs 0–3 only; GPU hours and cleanup are recorded in the ledger and `reports/m2.0b/CLEANUP_AND_GITHUB.md`.

Previous milestone: **M1.1 — InferenceX Baseline Alignment: COMPLETE (`QUALIFIED`, `ACHIEVED`, `APPROXIMATE_REPRODUCTION`, tagged `m1.1-baseline-alignment-v0.1.0`).** Frozen aligned B1A baseline (`B1A-dsv41flash-1017-vllm-b200-4gpu-dp4-ep4-router-c66`, restoring external `vllm-router==0.1.14 consistent_hash`) achieved mean **`3,411.44` tok/s** AIPerf (`CV 0.268%`, `+46.87%` vs B1 `2,322.70`, `-0.04%` vs B0 AIPerf `3,412.86`) and **`3,429.57` tok/s** InferenceX formula (`CV 0.092%`, `+0.31%` vs B0 published `3,419.10`), mean TTFT `1.958 s`, mean ITL `3.684 ms`, prefix cache hit `96.43%`, GSM8K 5-shot `0.9742 ± 0.0044`, local suite `17/17`, real DSpark AL `3.0033`, M1 `dp2` idle tail resolved (`98.26%–98.65%` GPU busy), containerized `nsys 2026.3.2` CUDA-SW qualified (`ncu` blocked by host `RmProfilingAdminOnly=1`), `16.9483` GPUh used, `0` weight downloads. Recorded in `baselines/aligned/BASELINE_FREEZE.json`, `reports/M1.1_BASELINE_ALIGNMENT_REPORT.md`, and `docs/m1.1/HANDOFF_M2.md`. Frozen M1 B1 (`m1-baseline-v0.1.0`, `baselines/local/`) remains preserved unmodified.

The previous RSInfer M2.0 campaign is **`SUSPENDED_BY_OWNER`**; its evidence is preserved and must not be resumed or scored (`reports/m2.0/RSINFER_SUSPENSION_HANDOFF.md`).

## 13. Prohibitions (current phase)

M2.0B is complete. Until the owner selects the infrastructure and explicitly approves M2.1:
- Do **not** resume RSInfer optimization or implement DSpark/MTP support in RSInfer.
- Do **not** adopt RSIPod for DP4 all-rank live edits; the pinned revision is `UNSUPPORTED` for that capability.
- Do **not** treat the 900 s B1P diagnostic as a formal performance or correctness qualification.
- Do **not** replace the original vLLM engine, change the frozen vLLM revision for convenience, disable speculative decoding in the primary B1P configuration, reduce the benchmark context length, change AgentX concurrency, or disable CUDA Graphs to claim compatibility.
- Do **not** modify model weights, introduce new inference algorithms, or optimize CUDA/Triton/CuTe/CUTLASS kernels.
- Do **not** start AKA or another autonomous kernel-optimization campaign.
- Do **not** enable multi-agent GPU sharing, unnecessary shadow inference replicas, or global NVIDIA checkpoint/snapshot configuration.
- Do **not** access, profile, or expose protected GPUs 4–7 through any launcher, worker, standby, snapshot, or child container.
- Do **not** modify anything on the host, in Kubernetes, or on protected GPUs 4–7; do not alter driver, clocks, power limits, Docker daemon, kernel settings, or network configuration.
- Do **not** bypass patch validation, distributed transaction checks, or state-consistency checks.
- Do **not** automatically begin M2.1; wait for the owner's infrastructure selection decision.
