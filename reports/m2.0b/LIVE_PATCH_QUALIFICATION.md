# M2.0B Phase 4/9 — Live-Patch Qualification

> **Result:** `UNSUPPORTED` at the earliest gate | **No inference code was modified**
> **Runtime:** B1P launch 3, DSpark synthetic, DP4/EP4, host active on `EngineCore_DP0`

---

## 1. Early all-rank hot-patch feasibility gate (Phase 4)

### Procedure and outcome

| Step | Required action | Outcome |
|---:|---|---|
| 1 | Record original code and configuration identity | Done: frozen B1A commit `cdfaa15`, vLLM `40941f2c`, image `sha256:13e92fcd...`, model `1bae0e10...`; 15/15 artifact hashes verified |
| 2 | Identify all processes executing the target | Done: `EngineCore_DP0..DP3` + `Worker_DP0_EP0..Worker_DP3_EP3` (8 required participants) |
| 3 | Record expected patch participants | Done: `reports/m2.0b/DP4_PARTICIPANT_MANIFEST.json` |
| 4 | Stage the change without committing | **Not reached**: transaction refused in phase 1 |
| 5 | Run upstream dry-run/validation | **Not reached** (refusal precedes plan validation) |
| 6 | Drain in-flight requests if required | **Not reached** |
| 7 | Apply at a safe execution boundary | **Not reached** |
| 8 | Collect acknowledgements from all expected participants | **FAIL**: only worker rank 0 + engine core DP0 replied; `dp1,dp2,dp3` missing |
| 9 | Execute representative requests | Not reached for the edit; serving requests continued independently |
| 10 | Collect per-participant execution witnesses | No edit applied; no witnesses |
| 11 | Verify output correctness | Not applicable |
| 12 | Roll back the change | Nothing to roll back; `journal_len = 0` on both reachable participants |
| 13 | Verify original code executes again | Original code never stopped executing; serving continued |

### Runtime refusal

`adapter.client <ctl> '{"op":"txn","plan":{...}}'` returned:

```json
{"ok": false, "outcome": "aborted",
 "findings": [{"check": "participant_missing",
   "observed": "prepare_start: no reply from dp1, dp2, dp3 (replies from 0)",
   "expected": "a reply from every expected rank: 0, dp1, dp2, dp3",
   "overridable": false}]}
```

- The refusal is **fail-closed**: it occurs before any staging is committed, and both reachable participants report `journal_len: 0`.
- The host session then reports `recovery_required: true` because it cannot prove `at_base` across the unreachable groups. The inference engine is unaffected.
- A completion request after the refusal returned normally (12 tokens), and the vLLM spec counters continued to increment.

### Measured control-plane latencies

| Op | Host time | Client round trip | Note |
|---|---:|---:|---|
| `ping` | 0.03 ms | **5.22 ms** | Includes file-channel poll (5 ms) |
| `fingerprint` | 0.59 ms | 10.3 ms | One reachable worker + core; missing dp1–3 reported |
| `txn` (refused) | 1.38 ms | 10.3 ms | Aborted in phase 1; no commit |
| `status` | 0.47 ms | 10.2 ms | Host state `poisoned` after the failed `at_base` |
| `recovered` | 0.02 ms | 10.4 ms | Cleared host poison (incarnation 2) |

These are control-plane numbers only; they are **not** edit-to-result times. No edit was applied.

---

## 2. L1–L4 experiment classes

| Class | Description | Result | Reason |
|---|---|---|---|
| **L1** | Framework Python hot patch (scheduler) | **NOT_REACHED** | Transaction refused at prepare; DP1–3 unreachable |
| **L2** | Graph-captured model/kernel launch path | **NOT_REACHED** | Same; additionally, drafter-only DSpark graphs are excluded from R1 |
| **L3** | Kernel hot patch (Triton / native side library) | **NOT_REACHED** | Same; no kernel was selected or compiled |
| **L4** | DSpark state and rollback safety | **NOT_REACHED** | Same; no speculative state was mutated |

The campaign did **not** attempt to force a DP0-only patch. A DP0-only commit would leave dp1–3 running old code inside the EP4 collective group, which is exactly the mixed-version hazard the adapter refuses. The spec forbids permitting mixed old/new code in incompatible collectives.

---

## 3. Safe failure and transaction qualification (Phase 9.5)

The refused transaction itself is a valid safe-failure test:

- **Rejects safely:** yes, `outcome: aborted`, no state mutation.
- **No partially applied distributed update:** yes, `journal_len = 0` on the worker and core; no commit.
- **Preserves prior valid code:** yes, serving continued with unchanged outputs.
- **Preserves ability to serve:** yes, a completion after the refusal succeeded.
- **No destructive testing:** no GPU failures, EP rank kills, memory corruption, or collective hangs were injected.

The only side effect is the host session's `recovery_required` state, cleared by `recovered`; it does not affect inference.

---

## 4. Why this is architectural, not a configuration error

The kernel's phase 2 runs in **one gap between two steps of one busy loop** so that participants stepping together never run mixed versions (`core/livelab/kernel/coordinator.py:8-11`). The frozen engine has four independent `EngineCore_DPx` loops and an EP group spanning all four workers. A safe DP4 transaction would need either:

- a global cross-engine-core two-phase barrier with a shared commit decision, or
- integration with vLLM's existing DP two-phase pause protocol (`DPEngineCoreProc._pause_complete`, `pending_pause`, all-reduce consensus).

Neither is a bounded adapter repair; both are distributed transaction work that the M2.0B specification and `AGENTS.md` prohibit.

---

## 5. Conclusion

`distributed_hot_patch: UNSUPPORTED`. No L1–L4 live-patch experiment was reached, and no kernel or framework optimization was implemented. The failure is deterministic, fail-closed, and reproduced at runtime on the exact frozen engine.
