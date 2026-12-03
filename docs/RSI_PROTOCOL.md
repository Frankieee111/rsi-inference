# RSI Protocol — Autonomous LLM Inference Optimization

> Version: 0.2.0 (2026-12-03). Applies to every RSI campaign in this repository.
> This document defines *how* optimization campaigns run. Machine-readable budgets live in `configs/campaigns/<id>.yaml` and are governed by `docs/OPTIMIZATION_BUDGET_POLICY.md`.

## 1. Scope and principles

The project goal is a **budget-bounded, hardware-grounded, correctness-preserving** optimization workflow for real LLM inference serving. Every campaign follows six rules, in priority order:

1. **Baseline first.** No optimization exists until the reference baseline has been reproduced and frozen with a manifest and evidence.
2. **Correctness first.** Any change that degrades model output quality beyond the agreed threshold is rejected, regardless of speed.
3. **Hardware isolation.** Only explicitly approved GPU devices may be used. Protection of co-tenant services is non-negotiable.
4. **Evidence-driven.** Every performance claim needs a run ID/artifact, a command, a commit, and a measurement window. Profiling evidence — not intuition — selects candidates.
5. **Budget-bounded.** Candidates, attempts, GPU-hours, wall-clock, and benchmark runs are finite. Exhaustion ends exploration; it does not justify cutting corners.
6. **Report always.** A campaign ends with a report, including negative results and rolled-back candidates.

## 2. Roles

| Role | Responsibility |
|---|---|
| Campaign owner (human) | Approves GPU budgets, candidate set, promotions and any deviation. |
| Optimization agent | Plans candidates from profiling evidence, implements one hypothesis at a time, runs the measurement protocol, records results. |
| Verification agent | Independently checks correctness evidence, dispatch path, resource isolation, and that reported numbers come from raw artifacts. |
| Protocol owner | Maintains this document, the campaign schema and the gate matrix. |

An agent may not approve its own budget, mark a failed run as a success, or redefine a gate.

## 3. Campaign lifecycle

```
M0 Preparation → M1 Baseline Reproduction → M2 Optimization Loop → M3 Final Validation & Report
                 (gate: baseline frozen)      (gate: budget)        (gate: correctness + evidence)
```

### M1 — Baseline reproduction
1. Read the frozen InferenceX manifest (`baselines/inferencex/manifest.yaml`) and the handoff (`docs/m0/HANDOFF_M1.md`).
2. Resolve and record the exact model revision, container image **digest**, framework commit, driver, and launch parameters.
3. Verify GPU ownership and the isolation dry-run before launching anything.
4. Launch the reference recipe and run the benchmark command with the documented warmup and duration.
5. Record raw metrics (throughput, TTFT, TPOT/ITL percentiles), logs, server args, image digest, and commit.
6. Compare against the published InferenceX point. Classify the result:
   - `STRICT_REPRODUCTION` — same checkpoint revision, image digest, framework, hardware slice and recipe.
   - `APPROXIMATE_REPRODUCTION` — material but documented differences (e.g. checkpoint revision, node topology).
   - `LOCAL_BASELINE` — no matching public point; a new local baseline is frozen.
7. Freeze the baseline (manifest + raw artifacts + git tag). M0 does **not** declare baseline PASS.

### M2 — Optimization loop
1. Profile the frozen baseline with the approved profiler(s); store traces/artifacts.
2. Rank bottlenecks with evidence; define at most the allowed number of Framework and Kernel candidates.
3. For each candidate, iterate Attempts (§4) in order of expected value.
4. After each Attempt: correctness check → dispatch-path check → measurement → accept/rollback.
5. Keep a best-so-far state and the recovery patch/commit for every change.

### M3 — Final validation and report
1. Use the reserved final-validation budget only.
2. Re-run the frozen baseline and the best verified candidate under identical conditions.
3. Report absolute and relative performance; do not add up independent candidate percentages.
4. Report correctness evidence, hardware isolation evidence, negative results, and all rollbacks.
5. Set campaign status and target status independently (§8).

## 4. Candidate and Attempt

**Candidate** — one independent technical optimization hypothesis (e.g. “reduce decode CUDA-graph dispatch overhead by …”, “replace kernel X with a fused variant for shape Y”). A candidate has an ID, a hypothesis, a mechanism, expected effect, evidence source, risk, and a verification plan.

**Attempt** — one concrete implementation/modification/test cycle for a candidate. A new Attempt is charged when any of the following occurs:

- build/compile failure;
- implementation failure;
- correctness failure;
- no measurable performance improvement;
- performance regression;
- execution failure or timeout;
- any new implementation variant of the same hypothesis (even if only parameters change).

Charged attempts must be recorded with: hypothesis, diff/patch reference, commands, raw artifacts, outcome, and reason.

### 4.1 Repetition vs new attempt
Pre-declared repeated measurement of an *unchanged* binary/configuration is **not** a new optimization attempt, but it consumes a separate, finite **repeated-measurement run budget**. Re-running because a result was inconvenient, or until a lucky sample appears, is forbidden. A changed configuration is a new Attempt.

### 4.2 Anti-gaming rules
The attempt budget may not be evaded by:
- renaming a candidate or changing its ID;
- spawning a new agent/subagent/session;
- restarting the server to obtain a fresh budget;
- sharding one hypothesis into many pseudo-candidates;
- unbounded benchmark repetition;
- hiding failed attempts from the ledger.

An auditor must be able to reconstruct the full attempt ledger from artifacts.

## 5. Measurement protocol

Before any comparison:
1. **Freeze the environment:** same model revision, image digest, driver, launch flags, dataset, warmup, duration, concurrency, and GPU slice.
2. **Verify dispatch:** prove the modified code path is actually executed (log markers, counters, profiler kernel names, or a deliberate negative control). A speedup from dead code is invalid.
3. **Warm up** as documented; discard startup and graph-capture effects.
4. **Measure** the pre-declared duration and repeats. Use the same harness as the baseline. Record percentiles, not only means.
5. **Quantify noise:** with repeated runs, report spread. Accept a candidate only if the improvement exceeds the pre-agreed noise threshold and is reproducible in the reserved final validation.
6. **Keep raw artifacts** (JSON/CSV, logs, profiler traces) and link them from the ledger. Summaries are not evidence.

The primary campaign metric is defined per campaign (e.g. output tokens/s at a fixed concurrency/curve), with TTFT and TPOT as secondary guardrails. Accuracy/quality checks are mandatory and use the campaign's declared method.

## 6. Correctness validation

The exact method is campaign-specific, but must include at least:
- a deterministic, versioned evaluation set (e.g. GSM8K subset, GPQA-Diamond, or fixed prompts with reference outputs);
- comparison against the frozen baseline with a pre-declared threshold;
- no change to tokenizer, prompt encoding, sampling, or evaluation harness between baseline and candidate;
- rejection on any NaN/Inf, crash, shape error, or silent fallback to a different kernel that changes numerics.

“Looks fine” is not evidence. A candidate with no correctness evidence is `NOT_VALIDATED` and cannot be promoted.

## 7. Best-so-far and rollback

- Every candidate starts from the **frozen baseline** or the **current best verified version**, never from an unverified intermediate.
- Before applying a change, save a recoverable state (patch/commit + config + image digest).
- Accept a candidate only when: correctness passes, dispatch is proven, and the performance gain is reproducible.
- Otherwise roll back, preserve the failure record, and charge the Attempt.
- Final performance = best verified version vs frozen baseline. Never sum independent percentage gains.

## 8. Result status

Campaign Status: `COMPLETED` | `BLOCKED` | `ABORTED`.
Target Status: `ACHIEVED` | `NOT_ACHIEVED` | `NOT_EVALUATED`.

Examples:
- +4.8 % with all budgets exhausted and correctness passing → `COMPLETED` / `NOT_ACHIEVED` (valid delivery).
- Hardware isolation violation → `ABORTED` / `NOT_EVALUATED` with an incident report.
- Unresolved environment blocker → `BLOCKED` / `NOT_EVALUATED`.

The +10 % target is a **soft** target (`mandatory: false`) and is never a reason to relax correctness or isolation.

## 9. Stop conditions

Stop exploration immediately when any of the following holds:
- +10 % target achieved and final validation passed;
- all Framework/Kernel candidates exhausted;
- optimization attempts exhausted;
- wall-clock budget exhausted;
- GPU-hours budget exhausted;
- hardware isolation violation;
- correctness cannot be maintained;
- baseline or environment blocker cannot be resolved.

Then spend only the reserved final-validation budget to close out and write the report.

## 10. Reporting requirements

Every campaign report includes:
- baseline manifest and reproduced metrics (with classification);
- candidate/attempt ledger with outcomes and costs;
- correctness evidence per accepted candidate;
- best-so-far patch and reproducibility commands;
- negative results and rolled-back candidates;
- resource usage: GPU-hours, wall-clock, benchmark runs, downloads;
- incidents, blockers, and open questions.

## 11. Change control and hot updates

- Prefer changes that can be applied and reverted without ambiguity.
- A “hot patch” is acceptable only if the serving process actually loads the new code **and** the dispatch path is verified. Otherwise a restart is required and must be counted.
- CUDA-graph capture constraints: changes affecting captured shapes/kernels may require re-capture or restart. Each candidate must state whether it requires a restart.
- Multiple GPU ranks must run the same code and configuration; partial-rollout states are invalid for measurement.

## 12. M0-specific rules

M0 is preparation only: zero GPU-hours, no model downloads, no inference service launch, no kernel execution, no profiling capture, and no production-service changes. Any M0 document that claims runtime validation is invalid.

## 13. Publication and GitHub delivery

The project owner grants a standing authorization for routine publication of sanitized deliverables to the public repository `https://github.com/Frankieee111/rsi-inference` (see `AGENTS.md` §11.1). No per-push confirmation is required for routine sanitized project deliverables.

After a milestone completes:

1. Confirm every campaign gate is complete and correctness evidence is recorded. A publication never substitutes for a failed gate.
2. Run the pre-publication checks:
   - **Sensitive data:** no credentials/tokens/private keys, internal IPs or hostnames, GPU UUIDs/serials, real local paths, foreign container IDs, model weights, or unsanitized logs/traces.
   - **Large files:** no tracked file above the campaign limit; raw traces/logs/checkouts remain gitignored.
   - **Licenses and provenance:** third-party-derived patches and staged files are attributed in `THIRD_PARTY_NOTICES.md`; vendored skills keep their upstream license and `PROVENANCE.md`.
3. Commit the sanitized deliverables to `main`. Stage explicit paths; never `git add -A` over runtime directories.
4. Create an annotated milestone tag `<milestone>-<slug>-v<version>` with a message stating the verified outcome.
5. Push `main` and the new tag(s) to `origin`. Never force-push, delete, or overwrite a tag, and never rewrite published history.
6. Verify the remote branch head and tag object SHAs (`git ls-remote`, optionally `gh api`) and record them in the campaign configuration and the delivery record.
7. Set the GitHub delivery gate to `PASS` only after step 6 succeeds.

Ordinary milestones do **not** create GitHub Releases. Credentials, private keys, private infrastructure identifiers, model weights, container images, and unsanitized artifacts are never published, even under the standing authorization. If a sanitization defect is discovered after a commit, fix forward in a new commit and disclose the residual historical exposure; do not rewrite history.

The authoritative live record is the `publication` block in `configs/campaigns/<id>.yaml` plus the per-delivery record under `reports/`.
