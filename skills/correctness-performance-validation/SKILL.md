---
name: correctness-performance-validation
description: Validate an optimization candidate before promotion: prove the serving dispatch path, run the frozen correctness evaluation, measure with the pre-declared protocol, quantify noise, decide accept/rollback, and write a reproducible ledger entry. Use whenever a candidate claims a speedup, a kernel is integrated, or a benchmark result is about to be reported.
---

# Correctness and Performance Validation

## Non-negotiable order

1. **Dispatch proof** → 2. **Correctness** → 3. **Measurement** → 4. **Accept/rollback** → 5. **Ledger**.

A candidate that fails an earlier step is not measured and not promoted.

## 1. Prove the dispatch path

- Show that the modified code is actually executed: log marker, counter, profiler kernel name, or a deliberate negative control (disable the path and observe the expected regression).
- Confirm every GPU rank uses the same code/config; partial rollout is invalid.
- For CUDA-graph changes, confirm the graph was re-captured and the new kernel appears in the captured graph.

## 2. Correctness

- Use the campaign's frozen evaluation method (same dataset, prompt encoding, sampling, harness commit as the baseline).
- Compare against the frozen baseline with a pre-declared threshold. Record raw outputs/metrics, not only a pass/fail.
- Include NaN/Inf checks and edge shapes for kernel changes.
- If the candidate changes tokenization or serving semantics, treat it as a different model configuration and re-baseline.
- No evaluation evidence → status `NOT_VALIDATED`; cannot be promoted.

## 3. Measurement protocol

- Same image/framework/launch flags/dataset/concurrency/duration as the frozen baseline; only the candidate changes.
- Pre-declare repeat count and acceptance noise floor (default proposal: improvement must exceed 2 % and reproduce).
- Warm up, discard transients, and record the measured window.
- Report mean and percentiles (p50/p90/p95; p99 if available), throughput, and resource usage.
- Keep raw artifacts (AIPerf/benchmark JSON, logs, profiler traces) and the exact commands.

## 4. Accept or roll back

Accept only if all are true:
- correctness passes;
- dispatch is proven;
- improvement exceeds the noise floor and reproduces;
- hardware isolation held;
- artifacts are stored and linked.

Otherwise roll back to the last verified state, keep the failure record, and charge the attempt. Never merge a partial change or leave the system in an unverified state.

## 5. Ledger entry

```yaml
candidate:
  id: "F-01 | K-01"
  hypothesis: ""
  mechanism: ""
  evidence_source: ""         # profile/PR/doc path
  baseline_version: ""        # frozen baseline or best-so-far
  change: ""                  # patch/commit, image digest, config diff
  attempt: 1
  dispatch_proof: ""          # marker/kernel/profile evidence
  correctness:
    method: ""
    n: 0
    metric: ""
    baseline_value: 0
    candidate_value: 0
    threshold: ""
    verdict: PASS | FAIL | NOT_VALIDATED
  performance:
    harness: ""
    concurrency: 0
    duration_s: 0
    baseline: {output_tput_tps: 0, ttft_p50: 0, tpot_p50: 0}
    candidate: {output_tput_tps: 0, ttft_p50: 0, tpot_p50: 0}
    delta_pct: 0
    repeats: 0
    noise_floor_pct: 0
  artifacts: []
  restart_required: true | false
  decision: ACCEPT | ROLLBACK | RETRY_BUDGETED
  cost: {gpu_hours: 0, wall_clock_min: 0, benchmark_runs: 0}
```

## Rules

- One hypothesis per candidate; one change per attempt.
- No summing independent percentage gains; final = best verified vs frozen baseline.
- No rerunning until a favorable sample appears; repeats are pre-declared and budgeted.
- Budget exhaustion ends exploration, not correctness.
- Report negative results and rollbacks in the final report.
