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

## 11. Git hygiene and standing publication policy

- Never commit model weights, container images, large logs/traces, caches, secrets, SSH/API keys, internal IPs/hostnames, GPU UUIDs, or real local paths.
- Real host paths/UUIDs live in gitignored `configs/local/*.yaml`.
- Keep third-party code out of Git history; use manifests/commits and fetch scripts under `external/`.
- Protect user changes; no force push; no destructive history rewriting.
- Preserve upstream provenance and licenses (`THIRD_PARTY_NOTICES.md`, `skills/SOURCES.yaml`).

### 11.1 Standing publication authorization (owner-approved, 2026-12-03)

The project owner grants a standing authorization for routine publication of sanitized project deliverables to the public GitHub repository `https://github.com/Frankieee111/rsi-inference`. Unless the owner explicitly says otherwise:

- After every completed milestone, commit the milestone deliverables (reports, ledgers, source patches, sanitized artifacts, handoffs) to `main`, create an annotated milestone tag, and push `main` and the new tag(s) to `origin`.
- No further per-push or per-milestone publication confirmation is required for routine sanitized deliverables.
- Do **not** create GitHub Releases for ordinary milestones. A release requires explicit owner direction.
- The mandatory pre-publication gates still apply before every push:
  1. sensitive-data scan: no credentials/tokens/private keys, internal IPs or hostnames, GPU UUIDs/serials, real local paths, container IDs, model weights, or unsanitized logs/traces;
  2. large-file and license/provenance check;
  3. campaign correctness/gates complete; the delivery gate is set to PASS only after remote verification.
- Preserve history: no force push, no tag overwrite, no history rewriting. If a sanitization defect is found after a commit, fix forward in a new commit and disclose the residual historical exposure in the delivery record.
- Stage explicit files; never `git add -A`/`git add .` over runtime directories. Raw traces, logs, and checkouts remain gitignored.
- Remote verification is mandatory: confirm the pushed branch head and tag object SHAs with `git ls-remote` (or `gh api`), then record them in the campaign configuration and the delivery record.

## 12. Current milestone

**M2.1 — Native vLLM RSI Optimization Campaign: COMPLETE (`COMPLETED`, `RETAIN_NATIVE_VLLM`, `NO_VERIFIED_IMPROVEMENT`, `final_baseline: B1A`, tagged `m2.1-native-vllm-rsi-v0.1.0`).** All `8/8` candidate slots (`F01–F04`, `K01–K04`) and `12/24` attempts were evaluated within budget (`47.1135 / 120.0 GPUh`, `0` model downloads) on GPUs 0–3 only (`2026-12-02T14:13:04Z` → `2026-12-03T02:56:10Z` within the `48 h` window ending `2026-12-04T14:13:04Z`). Fresh matched Native `B1A` control (3× 3,600s) reproduced **`3,428.44 tok/s`** InferenceX (`CV 0.016%`, `-0.033%` vs Frozen `B1A` `3,429.57`) and `3,415.89 tok/s` AIPerf. Candidate `K01_a1` (`CuteDSLMxfp8WarpSplitKRunner._MAX_M=32` + DSpark Phase-1 M-buckets `{6,12,18,24,30}`) gained `+15.32%` on 1-GPU microbenchmarks and `+0.67%` on 2×900s diagnostics (`8/8`, `8/8`, `17/17` core), but failed Phase 14 independent final validation at **`3,425.93 tok/s`** across 3× 3,600s (`-0.073%` vs Fresh Control, `-0.106%` vs Frozen `B1A`, `16/17` `local_suite` `lang_03`), so both worktrees were rolled back to `b1a-base`, **`B1A`** remains the authoritative verified baseline (no false `B1A-RSI1` created), and restored `B1A` passed `GSM8K 5-shot n=1319` at **`97.42%`** (`1,285/1,319`, `Δ=0.0`, Real AL **`3.0164`**), `8/8` functional, `8/8` bitwise numerical parity (`max_lp_diff=0.0`), and `2/2` `lang_03 c=1` probe (diagnosing `run_local_suite.py`'s `@2` concurrent batching flake). Records: `reports/M2.1_NATIVE_VLLM_RSI_REPORT.md`, `reports/m2.1/`, `experiments/m2.1/`, `knowledge/optimization_history/m2.1.jsonl`, `docs/m2.1/HANDOFF_M2_2.md`.

**Publication:** the M2.0B and M2.1 commits and annotated tags are published to public `origin` (milestone-push `origin/main` verified at `97555d0` on `2026-12-03T06:12:26Z`; tag objects `c17ba0c` → `cc25f75` and `8519483` → `5502887`). Delivery record: `reports/M2_GITHUB_DELIVERY.md`. Standing policy: §11.1.

Previous milestone: **M2.0B — RSIPod Integration, Compatibility and Overhead Qualification: COMPLETE.** (`RETAIN_NATIVE_VLLM`, DP4 hot patch `UNSUPPORTED`, pinned RSIPod `bd7ac16d`). **M1.1 — InferenceX Baseline Alignment: COMPLETE (`m1.1-baseline-alignment-v0.1.0`, Frozen `B1A` `3,429.57 tok/s` InfX / `3,411.44` AIPerf).** **RSInfer M2.0** remains **`SUSPENDED_BY_OWNER`**.

## 13. Prohibitions (current phase)

M2.1 is complete. Stop before M2.2 until explicit owner direction:
- Do **not** resume RSInfer optimization or RSIPod DP4 live-patching development.
- Do **not** claim `K01_a1` or any unverified candidate as promoted; `B1A` remains the sole authoritative verified baseline.
- Do **not** begin M2.2 automatically or launch new GPU workloads without an authorized M2.2 milestone.
- Public pushes of routine sanitized milestone deliverables are standing-authorized by §11.1; still never publish credentials, private infrastructure identifiers, model weights, or unsanitized artifacts, and do not create GitHub Releases for ordinary milestones.
- Do **not** replace the original vLLM engine, modify model weights, access protected GPUs 4–7, alter host/Docker/Kubernetes/clocks/power, or relax correctness gates.
