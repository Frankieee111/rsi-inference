# M2.2 — RSI Research Efficiency and Attribution Analysis

> **Campaign:** `RSI-001` | **Milestone:** `M2.2` (`RETAIN_NATIVE_VLLM`)
> **Verdict:** `COMPLETED` / `VERIFIED_IMPROVEMENT` / final baseline `B1A-RSI1`
> **Window:** `2026-12-03T06:32:58Z` → `2026-12-04T02:28:28Z` (`19.95 h` elapsed of the 48 h authorization)
> **Execution:** started by Gemini; completed by Claude Code after the `2026-12-03T16:55Z` quota interruption (§4).

---

## 1. Experiment efficiency metrics

| Metric | Measured | Notes |
|---|---:|---|
| Registered candidates | `5 / 8` | 2 framework (`F22`, `F23`) + 3 kernel (`K21`, `K22`, `K23`) |
| Charged implementation attempts | `8 / 24` | `F22:3`, `F23:1`, `K21:1`, `K22:1`, `K23:2`; ≤3 per candidate |
| Build/static-check success | `8 / 8` | Python/JIT build checks; `K22` is a measurement-only attempt with no patch |
| 4-GPU candidate deployment success | `5 / 5` | `F22_a1`, `F22_a2`, `F22_a3`, `F23_a1` synthetic + `F23_a1` block; all reached `/health` |
| Kernel hypotheses rejected at L1 before serving | `3 / 3` | `K21` 4-GPU replay, `K22`/`K23` 1-GPU replay; zero 4-GPU serving burn on rejected kernels |
| Provisional framework accepts | `3 / 8` | `F22_a1`, `F22_a2` (Pareto trade-off; later rejected), `F23_a1` |
| Final verified promotions | `1 / 8` | `F23_a1` → `B1A-RSI1` |
| Clean rollbacks | all non-promoted | `F22` family and kernel patches reverted; final tree is the promoted two-file patch |
| Total GPU sessions | `29` | `19 × 4-GPU` + `10 × 1-GPU`; 0 model downloads |
| Total GPU-hours | `74.7216` | `62.27 %` of 120 preferred; `46.70 %` of 160 hard |
| GPU wall time | `18.72 h` | sum of session wall times; device-seconds `268,998` |
| Formal runs | `6 × 3,600 s` | 3 matched controls + 3 candidate; 0 invalid reruns |
| Overall attempt cadence | `0.40 attempts/h` | campaign wall clock; search-phase cadence is higher |
| Verified promotions per 100 GPUh | `1.34` | one promotion at `74.7216` GPUh |
| Cost per verified percentage point | `46.6 GPUh / +1 %` | includes the 29.40 GPUh handoff idle charge |
| Idle allocation during agent handoff | `29.40 GPUh` | `39.35 %` of total GPU-hours; separately identified, not hidden |

## 2. Stage cost contribution

| Phase | Device-seconds | GPU-hours | Share | Primary activity |
|---|---:|---:|---:|---|
| Phase 3 — controls & evaluator v2 | `31,368` | 8.7133 | `11.66 %` | B1A block evaluator, 900/1,800/3,600 s controls |
| Phases 4–5 — profiling | `2,999` | 0.8331 | `1.11 %` | NCU smoke, 4-rank Kineto/step probe, kernel replays |
| Phases 7–13 — search | `47,678` | 13.2440 | `17.72 %` | 8 attempts, 7 patches, microbench gates |
| Phase 14 — final validation | `186,952` | `51.9312` | `69.50 %` | 3× candidate + 3× control 3,600 s, GSM8K/real AL |
| **Total** | **`268,998`** | **`74.7216`** | **100 %** | of 120 preferred / 160 hard |

Recorded sub-stages (`experiments/m2.2/resource_ledger.json`):

| Stage | Seconds | Note |
|---|---:|---|
| Startup / graph capture | `2,391` | warm-cache service startup; dominated by 4-rank engine init |
| Benchmark | `37,090` | six formal 3,600 s runs plus 900/1,800 s diagnostics |
| Correctness | `110` | Evaluator v2 + full GSM8K + real AL |
| Build / static checks | `72` | CPU-only; no GPU build workers |
| Cleanup | `98` | container/router teardown and GPU release checks |
| Unclassified / inter-session / idle | remainder | includes the 26,464 s handoff idle window, which is not a measurement stage |

## 3. Attribution breakdown

| Result | Attribution label | Measured effect | Interpretation |
|---|---|---|---|
| `F22_a1` | `FRAMEWORK_IMPLEMENTATION_GAIN` (Pareto trade-off) | +4.34 % at 1,800 s; TTFT −78.9 %; **mean ITL +15.25 %** | The bypass-closing mechanism is real, but per-step co-release costs decode latency beyond the hard guardrail |
| `F22_a2` | `FRAMEWORK_IMPLEMENTATION_GAIN` (Pareto trade-off) | +4.45 % at 1,800 s; TTFT −87.7 %; **mean ITL +16.15 %, p99 +58 %** | Best short-window throughput; rejected on latency, rolled back |
| `F22_a3` | `MEASUREMENT_NOISE` / below sibling | +3.77 % at 900 s; 3,165.29 tok/s | Dropping fresh per-step state reduced throughput without a latency payoff |
| `F23_a1` (diagnostic) | `FRAMEWORK_IMPLEMENTATION_GAIN` | +2.01 % at 900 s; +3.78 % at 1,800 s; ITL +3.37 %, p99 −6.12 % | 3× longer aligned cadence keeps the coordination benefit while restoring latency compliance |
| `F23_a1` (formal) | `FRAMEWORK_IMPLEMENTATION_GAIN` (verified) | `+1.605 %` at 3,600 s; TTFT `-52.42 %`; ITL `+2.81 %` | The only formally qualified improvement; diluted versus 1,800 s by the long steady phase |
| `K21_a1` | `NO_LOCAL_SPEEDUP` | −0.43 % to −1.06 % isolated time | Dispatch/barrier savings are below the 2 % serving gate; the kernel is HBM-weight-read bound |
| `K22_a1` | `NO_LOCAL_SPEEDUP` | `< 0.8 %` projected E2E | Metadata kernels are too small to matter once the graph quantum is removed |
| `K23_a1` | `SLOWER_THAN_BASELINE` | −0.43 % at M=6 to −133 % at M=64 | Cooperative barrier + scalar projection loses to the persistent UMMA kernel |
| `K23_a2` | `NO_LOCAL_SPEEDUP` | `0.0 %` in graph | TMA store wait is already hidden |

## 4. Handoff interruption cost

The campaign was executed by Gemini until `2026-12-03T16:55:23Z`, when an agent-quota exhaustion stopped the harness immediately after launching the B1A R3 control service. Claude Code resumed at `2026-12-04T00:14:14Z` and restarted the benchmark at `00:16:21Z`.

- **Idle allocation:** 26,464 s × 4 GPUs = `29.40 GPUh`, charged in full via session `m22-gpu-028`.
- **Reused evidence:** B1A R1/R2, F23_a1 R1/R2 and the entire formal-revision correctness suite; no run was duplicated.
- **Invalid runs:** none.
- **Watchdog:** dead at recovery; restarted before the first new benchmark.
- **Efficiency impact:** the interruption alone cost more GPU-hours than the whole profiling phase (0.83 GPUh) and the entire kernel program (0.13 GPUh). It is the dominant non-research cost of the campaign.

This cost is reported as an execution event (`EV-M22-01`), not attributed to any optimization hypothesis.

## 5. Agent resource consumption

LLM API calls, input/output tokens and USD cost are not exposed by either harness and are therefore reported as `UNAVAILABLE_FROM_HARNESS`; no value is fabricated.

## 6. Lessons for M2.3

1. **Verify the mechanism at two durations before spending formal budget.** F22's 1,800 s gains (+4.3–4.5 %) collapsed to +1.3–1.6 % at 3,600 s, and its ITL cost was only visible in the longer window. The formal protocol must stay duration-matched and guardrail-aware.
2. **Latency compliance can be engineered without giving up the gain.** Moving from per-step co-release (F22) to a 48-step cadence on the existing 16-step sync (F23) cut mean ITL regression from ≈+16 % to ≈+2.7 % while retaining a verified formal gain.
3. **Cheap L1 gates work.** All three kernel hypotheses were rejected with exact numerical parity on 1-GPU or 4-GPU replay for a combined 0.13 GPUh, avoiding three 4-GPU serving burns.
4. **The residual opportunity is load balance, not more prefill tuning.** 59.09 % of DP cycles still carry dummy ranks; `F21` is the highest-value next hypothesis and needs a dedicated, carefully bounded attempt.
5. **Execution continuity is a first-class resource.** A 7 h handoff gap cost 29.4 GPUh — far more than any measurement noise the campaign fought. Future milestones should have an external watchdog and a documented resume procedure that does not depend on the coding agent's session.

## 7. Reproducibility

All numbers trace to `experiments/m2.2/{formal_comparison,budget_ledger,resource_ledger,candidate_registry,best_so_far}.json`, `experiments/m2.2/attempt_ledger.jsonl`, raw runs under gitignored `runs/m2.2/`, and the sanitized quality verdicts in `experiments/m2.2/quality/F23_a1/`. Charts and `chart_data.json` are regenerated by `scripts/m2_2_make_charts.py`; the formal matrix is regenerated by `scripts/m2_2_formal_matrix.py`; promotion is applied by `scripts/m2_2_promote.py` only when every gate passes.
