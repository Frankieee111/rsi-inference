# M2.2 → M2.3 Handoff Document

> **From:** M2.2 (`COMPLETED` / `RETAIN_NATIVE_VLLM` / `VERIFIED_IMPROVEMENT`, tag `m2.2-dep-critical-path-rsi-v0.1.0`)
> **Authoritative baseline:** `B1A-RSI1` — `B1A` `3,429.5661 tok/s` frozen denominator; `B1A-RSI1` `3,482.2771 tok/s` formal 3×3,600 s mean (`+1.605 %` vs matched fresh control)
> **Publication:** commit and annotated tag delivered under `AGENTS.md` §11.1; branch head, tag object and peeled commit are recorded and remote-verified in `reports/M2_GITHUB_DELIVERY.md` and `reports/m2.2/CLEANUP_AND_GITHUB.md`
> **Do not begin M2.3 automatically.** Stop after M2.2 and await explicit owner direction.

---

## 1. Authoritative state & preserved artifacts

- **`final_baseline: B1A-RSI1`**
  - `B1A` frozen record preserved untouched: `baselines/aligned/` `15/15` SHA-256 verified; `baselines/local/` `9/9`.
  - `baselines/optimized/m2.2/` contains the immutable `B1A-RSI1` freeze (manifest, summary, source/environment locks, patch series, launch/benchmark/build/rollback scripts, sanitized quality evidence and `BASELINE_FREEZE.json`).
- **Primary M2.2 report:** `reports/M2.2_DEP_CRITICAL_PATH_RSI_REPORT.md` (executive summary, prior audit, protocol repairs, critical-path attribution, framework/kernel matrices, formal/quality tables, resources, uncertainty, gate matrix, upstream references, next opportunities).
- **Supporting reports:** `reports/m2.2/{M2_1_RETROSPECTIVE_AUDIT,EVALUATOR_V2_QUALIFICATION,MEASUREMENT_PROTOCOL,DEP_CRITICAL_PATH,OPTIMIZATION_OPPORTUNITY_RANKING,RSI_EFFICIENCY_ANALYSIS,CLEANUP_AND_GITHUB}.md`, plus `reports/m2.2/charts/`.
- **Machine-readable records:** `experiments/m2.2/{campaign,budget_ledger,candidate_registry,formal_comparison,best_so_far,resource_ledger,promotion_decision,execution_events,negative_results}.json`, `attempt_ledger.jsonl`, `quality/F23_a1/`, `patches/`.
- **Profiling inventories:** `profiles/m2.2/{aligned_step_inventory,expert_workload_inventory,critical_path_budget}.json`.
- **Knowledge:** `knowledge/optimization_history/m2.2.jsonl` (all 8 attempts + formal outcome).
- **Scripts:** `scripts/m2_2_{launch,bench,build,correctness,stop,watchdog,ledger,numerical_gate,gsm8k_gate,local_suite,analyze_bench,analyze_critical_path,step_probe,microbench_1gpu,microbench_megamoe,formal_matrix,promote,make_charts}.{sh,py}`; tests in `tests/test_m2_2_gates.py`.

## 2. What M2.2 established

- **Verified mechanism:** `F23_a1` — global cross-DP prefill/decode coordination on the existing CPU all-reduce, 48-step aligned cadence, 4,092-token bucket fit, both local-only bypasses closed. Two framework files, framework-only, no kernel change.
- **Formal result:** `3,482.2771 tok/s` InferenceX (`+1.605 %` matched, `+1.537 %` vs frozen), `3,463.2270 tok/s` AIPerf (`+1.415 %` matched), mean TTFT `-52.42 %`, mean ITL `+2.81 %`, request TPOT `+2.83 %`, p99 ITL `-6.09 %`, 0 profiling errors.
- **Correctness:** functional `8/8`, numerical v2 repeatability and reference parity `8/8` with `max_lp_diff = 0.0`, local suite `17/17` session-header, concurrent stress 0 request errors, GSM8K strict `0.9727066` (`n_eff=1319`, Δ `−0.001516`, net flips +2, empty 0), real DSpark AL `2.998`.
- **Target:** `+10 %` soft target `NOT_ACHIEVED`; the verified gain is `+1.605 %`.

## 3. Negative evidence not to repeat

1. **`F22_a1/a2` (per-step co-release):** +4.34–4.45 % at 1,800 s but mean ITL +15–16 % and p99 ITL +58 %; above the hard guardrail, rolled back.
2. **`F22_a3`:** below its sibling; no formal spend.
3. **`K21_a1` (Mega-MoE dispatch/barrier):** 4-GPU parity exact, but only −0.43 % to −1.06 % isolated time; decode is bounded by 84–148 µs of local FP4 expert weight reads.
4. **`K22_a1` (gate/metadata fusion):** projected E2E < 0.8 %; the kernels are too small.
5. **`K23_a1/a2` (mHC cooperative/pipelined):** slower or 0 % in graph; the tcgen05 TF32 UMMA kernel is flat at 10.8–12.3 µs.
6. **M2.1 repeats remain forbidden:** `K01_a1` MXFP8 bucket patch, `K02` mHC threshold, `K03` `lm_head`, `K04` DFlash padding.
7. **Do not re-tune 3,072/8,192 thresholds or 16/32 cadence as a new candidate without the global mechanism;** those variants are exhausted.

## 4. Repaired gates and how to use them

- **Numerical gate:** `python3 scripts/m2_2_numerical_gate.py --cur ... --ref ... --out ...` — strict `8/8`, tolerance 0.0, fail-closed verdict; hardened against array-level nulls after the audit.
- **GSM8K gate:** `python3 scripts/m2_2_gsm8k_gate.py --gsm8k-dir ... --out ...` — now asserts a full 1,319-doc paired intersection, rejects duplicate doc IDs, and requires real-DSpark pre/post metrics (fails closed if missing).
- **Local suite:** `python3 scripts/m2_2_local_suite.py --mode session_header_concurrent` plus a separate `concurrent_stress` run; `deterministic_local_suite` remains `PARTIAL` on clean `B1A` (`lang_04` batch sensitivity).
- **Formal matrix:** `python3 scripts/m2_2_formal_matrix.py` — consumes six run directories, writes `formal_comparison.json#l4_formal_3600s`, loads the correctness verdicts and includes them in the promotion conjunction.
- **Promotion:** `python3 scripts/m2_2_promote.py --dry-run` then `python3 scripts/m2_2_promote.py` — refuses unless every gate passes; writes `promotion_decision.json`, `best_so_far.json`, registry and attempt-ledger status.
- **Tests:** `python3 -m unittest -v tests.test_m2_2_gates` — `25` tests, all passing at close-out. Run after any gate change; do not run while a serving benchmark is active (the sandbox tests use Docker).

## 5. Authorization, budget and execution state

- M2.2 used `74.7216` GPU-hours of the 120 preferred / 160 hard ceiling; `74.67` four-card-hours; 0 model downloads; root free space stayed above the 100 GiB floor.
- The original 48 h window was **not** reset across the Gemini → Claude Code handoff. The handoff event is recorded in `experiments/m2.2/execution_events.json` (`EV-M22-01`), including the 29.40 GPUh idle allocation; the watchdog continuity gap is `EV-M22-02`.
- All M2.2 containers, benchmark clients, routers, profilers and the watchdog are stopped; GPUs 0–3 are released; GPUs 4–7 were never touched.

## 6. Recommended next directions

1. **`F21` — work-weighted cross-DP load balancing.** 59.09 % of DP cycles still run 1–3 dummy ranks; `dp1`/`dp3` p99 oldest-wait ages are 22–27 s versus 2.1 s on `dp0`. The frozen DP load balancer sees only `waiting + running` and penalizes KV pressure only above 50 % usage; it cannot see uncached prompt tokens or remaining decode duration. This is the largest measured structural opportunity and should be the first framework candidate of a future milestone. It requires fairness/starvation tests and a bounded attempt design.
2. **NCU on a dedicated host/window.** The host policy `RmProfilingAdminOnly=1` blocks counters. With counters, convert the inferred NVSHMEM readiness wait in the 45 %-of-decode Mega-MoE path into measured stall reasons before attempting another kernel rewrite.
3. **Re-test cadence interactions only with F21 present.** The 48-step alignment may interact with a work-weighted router; treat any combination as a new registered candidate, not a silent stack.
4. **Keep the formal protocol.** Duration-matched 3,600 s runs, alternating control/candidate, fresh cache reset, fail-closed gates, 3 valid repetitions. The F22 1,800 s → 3,600 s dilution is the cautionary example.

## 7. Open blockers and limitations

- **NCU:** `BLOCKED` by host policy; do not change global driver settings or escalate privileges.
- **Deterministic local suite:** `PARTIAL`; clean `B1A` is batch-size sensitive on `lang_04`. Do not relax the scorer; keep the concurrent stress + numerical + GSM8K hard gates.
- **Binary provenance:** source/image identity is proven; compiled-kernel identity is not (no `.so/.cubin` in the recorded cache). Record JIT artifacts explicitly in a future milestone if kernel work resumes.
- **Disk:** root free space ended at `112 GiB` (floor 100, planning warning 150). A future milestone should budget cleanup/space before adding new raw traces.
- **Publication:** routine sanitized milestone deliverables are standing-authorized (`AGENTS.md` §11.1). No GitHub Release was created.

---

**Stop here.** M2.3 must not begin without explicit owner direction and a fresh authorized GPU window.
