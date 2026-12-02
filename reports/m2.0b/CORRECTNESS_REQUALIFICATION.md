# M2.0B Phase 8 — Correctness Requalification

> **B1P correctness status:** `NOT_TESTED` | **B1A frozen reference remains authoritative**
> **Reason:** the Phase 3.3 early-stop gate failed on DP4 all-rank patch reachability before formal correctness requalification.
> **No accuracy threshold was relaxed, skipped, or redefined.**

---

## 1. Decision

The specification requires the complete frozen M1.1 correctness suite only when the campaign proceeds past the compatibility/early-patch gates into formal qualification. B1P failed the early gate: its adapter cannot reach `dp1, dp2, dp3` and refuses every all-rank transaction. Running the full GSM8K/functional/numerical suite on B1P would consume GPU hours without producing a decision-relevant result, and it would not change the infrastructure verdict. The campaign therefore stopped before Phase 8 and records `correctness_qualification: NOT_TESTED`.

This is an explicit limitation, not a PASS.

---

## 2. Frozen B1A reference (unchanged)

| Test | B1A reference |
|---|---|
| Prompt encoding | `7/7` exact match |
| Functional correctness | `8/8` PASS |
| Numerical probes | `8/8` repeat match, `0` NaN/Inf, max logprob diff `0.0` |
| Multi-domain local suite | `17/17` (1.0) |
| GSM8K 5-shot | `1,319` samples |
| GSM8K strict accuracy | `0.9742 ± 0.0044` |
| GSM8K flexible accuracy | `0.9735 ± 0.0044` |
| Real DSpark acceptance length | `3.0033` |
| Request success rate | `100%` |

Evidence: `baselines/aligned/BASELINE_FREEZE.json`, `baselines/aligned/quality/`, `reports/M1.1_BASELINE_ALIGNMENT_REPORT.md`.

---

## 3. What B1P actually ran

| Check | Result |
|---|---|
| Serving smoke completions through the router and directly | PASS (valid JSON, usage counters) |
| DSpark synthetic counters | Active (drafts/draft tokens/accepted tokens; mean AL 3.29 sample) |
| Numerical parity vs B1A | **Not run** |
| GSM8K | **Not run** |
| Functional/numerical 8/8 | **Not run** |
| Prompt encoding 7/7 | Not re-run in B1P (the frozen encoding evidence remains) |
| Real block-mode DSpark AL | **Not run** |

No B1P correctness claim is made.

---

## 4. What a future B1P correctness run would require

1. Launch B1P in `block` DSpark mode with the same model/tokenizer/prompt encoding.
2. Route the full suite through `:30000` (`vllm-router`) exactly as B1A.
3. Run the frozen functional (`8/8`), numerical (`8/8`), local suite (`17/17`), and GSM8K (`n=1319`, 5-shot) with the frozen scoring code.
4. Compare sample-level outputs, token IDs, logprobs, NaN/Inf, repeatability, and real acceptance length.
5. Reject any patch that changes inference semantics.
6. Use the same frozen evaluation policy; do not invent or relax tolerances after observing results.

None of these steps was reached. The `baselines/rsipod/quality/` directory records the not-tested state and points to the B1A reference.

---

## 5. Conclusion

`correctness_qualification: NOT_TESTED`. The campaign's correctness evidence remains the frozen B1A suite. The infrastructure recommendation does not depend on a B1P correctness result: even a perfect B1P could not perform the required DP4 live edits.
