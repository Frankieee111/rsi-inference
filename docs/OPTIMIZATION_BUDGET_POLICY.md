# Optimization Budget Policy

> Version: 0.1.0 (M0). Status of all numeric budgets: **PROPOSED — NOT APPROVED**.
> No GPU budget is approved by this document. M0 has a hard budget of **0 GPU-hours**.

## 1. Purpose

Budget is a first-class experiment constraint. It exists so that exploration terminates deterministically, failed directions are recorded instead of retried forever, and a final report is always produced. Budget is a ceiling, not a spending target; leaving budget unused is normal.

## 2. Budget categories

Every campaign defines, separately:

| Category | Unit | Meaning |
|---|---|---|
| `gpu_hours_total` | GPU-hour | Sum over GPUs of wall-clock time during which a project process occupies an approved GPU (includes model load, graph capture, warmup, benchmark, profiling, and failed starts). |
| `wall_clock_total` | hours/days | Elapsed campaign time, including agent reasoning and waiting. |
| `optimization_attempts` | count | See `docs/RSI_PROTOCOL.md` §4. Charged for every implementation/test cycle, including failures. |
| `baseline_runs` | count | Benchmark runs used to reproduce and freeze the baseline. |
| `benchmark_runs_per_attempt` | count | Pre-declared runs per attempt. |
| `repeated_measurement_runs` | count | Extra runs of an unchanged configuration (noise estimation). |
| `final_validation_runs` | count | Reserve used only in M3. |
| `resource_fetch_retries` | count | Retries for a failed upstream fetch/clone. |
| `tool_install_retries` | count | Retries for an approved CPU-only tool install. |
| `static_validation_fix_attempts` | count | Fix iterations for a failing static check. |
| `download_concurrency` | count | Parallel downloads/installs (default ≤ 2). |

## 3. RSI-001 proposed budgets (NOT APPROVED)

| Item | Proposed value | Status |
|---|---|---|
| Total GPU-hours | 240 | PROPOSED |
| — Baseline reproduction | 28 | PROPOSED |
| — Optimization attempts | 120 | PROPOSED |
| — Final validation (reserved) | 40 | PROPOSED |
| — Contingency reserve | 52 | PROPOSED |
| Wall-clock | 21 days | PROPOSED |
| Framework candidates | ≤ 4 | PROPOSED |
| Kernel candidates | ≤ 4 | PROPOSED |
| Attempts per candidate | ≤ 3 | PROPOSED |
| Total optimization attempts | ≤ 24 | PROPOSED |
| Baseline runs | ≤ 8 | PROPOSED |
| Benchmark runs per attempt | ≤ 2 (default 1) | PROPOSED |
| Repeated-measurement runs per candidate | ≤ 4 | PROPOSED |
| Final validation runs | ≤ 8 | PROPOSED |
| Per-attempt wall-clock cap | 6 h | PROPOSED |
| Per-candidate wall-clock cap | 18 h | PROPOSED |
| Resource-fetch retries | 2 | PROPOSED |
| Tool-install retries | 2 | PROPOSED |
| Static-validation fix attempts | 3 | PROPOSED |
| Download concurrency | 2 | PROPOSED |

These numbers are a starting proposal for the campaign owner. They become binding only after explicit approval and a version bump in `configs/campaigns/RSI-001.yaml`.

### 3.1 Why these orders of magnitude
A 4×B200 node consumes 4 GPU-hours per wall-clock hour. InferenceX AgentX points in the audited reference run for ~3 600 s of measured steady state, plus model load and CUDA-graph capture; a single 4-GPU point therefore costs roughly **4.7 GPU-hours** end-to-end. The proposed envelope covers:
- baseline and final-validation runs at full 3 600 s duration (6 + 8 runs ≈ 66 GPU-hours);
- 24 attempts at one full measurement each (≈113 GPU-hours upper bound);
- extra repeats for a small number of promising candidates;
- a contingency reserve.
If screening at the 1 200 s “fast” duration is used, it must be pre-declared, applied identically to compared configurations, and re-validated at full duration before promotion. The attempt cap (24) is the dominant constraint: once it is exhausted, the campaign stops even if wall-clock and GPU-hours remain.

## 4. Accounting rules

1. **Charge by occupancy, not success.** A crashed run that occupied GPUs counts.
2. **One owner.** Only the campaign ledger may debit budget; ad-hoc runs outside the ledger are violations.
3. **Artifacts before summary.** Each debit references raw artifacts (run JSON/CSV, logs, profiler traces).
4. **No borrowing from the reserve.** Final-validation and contingency reserves are released only by the campaign owner.
5. **No budget laundering.** Renaming candidates, forking sessions, restarting services, or splitting a hypothesis to gain attempts is prohibited (see protocol §4.2).
6. **Retries are separate.** A retry of a failed benchmark is charged to the relevant run budget; a new implementation is charged to attempts.

## 5. Approval and change control

- M0: **0 GPU-hours, 0 model downloads, 0 benchmark runs.** No exception.
- Before M1: owner approves baseline GPU-hours and the hardware window after GPU 0–3 are confirmed free and isolated.
- Before M2: owner approves the candidate set (≤ 4 + 4) and the optimization GPU-hours.
- Any budget increase requires a written reason, a new version of this policy and the campaign YAML, and an explicit owner approval record. An agent cannot self-approve.
- Any reduction below the correctness/validation minimum triggers `BLOCKED`, not a shortcut.

## 6. Stop and closeout

When any limit is reached, the agent stops launching new attempts and spends only the reserved final-validation budget (if any) to:
1. roll back to the best verified state or the frozen baseline;
2. rerun the baseline and best candidate under identical conditions;
3. produce the final report with campaign status and target status.

If the final-validation reserve is also exhausted, report the last verified measurements and mark `NOT_ACHIEVED` or `NOT_EVALUATED` honestly.

## 7. Non-negotiable floors

Budget pressure never justifies:
- relaxing correctness thresholds or skipping accuracy evaluation;
- touching protected GPUs or foreign processes;
- omitting the report;
- deleting failed-run evidence;
- downloading the model again or copying it to save time.
