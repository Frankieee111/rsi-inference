# M2.0B Phase 12 — Future RSI Iteration Cost Analysis

> **Measured items are labelled `[M]`; modeled items are labelled `[E]`.**
> The live-patch transition could not be measured because DP4 transactions are refused.

---

## 1. Measured startup costs on the frozen engine

| Scenario | Measurement | Value |
|---|---|---:|
| B1P launch 1 (synthetic) | `docker run` → `/health` 200 | ~6 min (11:04:20 → 11:10:18 UTC) |
| B1P launch 2 (synthetic, warm cache) | `/health` 200 | **200 s** |
| B1P launch 3 (synthetic, warm cache, host active) | `/health` 200 | **200 s** |
| M1.1 B1A block launch (reference) | startup log | ~3 min 44 s (07:12:24 → 07:16:08) |
| Upstream DeepSeek-V4.1-Flash TP4, warm | published upstream cost | 1,012 s (~16.9 min) |
| Weight load / profile / graph capture | B1P log | included in the 200 s warm startup; no separate reload measured |

The warm startup is dominated by FlashInfer autotune/cache, weight load, profile run, and CUDA graph capture. RSIPod does not change these phases; it adds ~0.1 s of Python import/registration.

**Native restart for one edit** `[M/E]`: stop container + relaunch + 200 s measured startup + one request ≈ **4–5 min** in the best warm-cache case (startup measured; stop/request overhead modeled); a cold-cache or full correctness restart is longer (upstream 1,012 s).

---

## 2. Measured control-plane costs (no edit committed)

| Op | Host time `[M]` | Client round trip `[M]` |
|---|---:|---:|
| `ping` | 0.03 ms | 5.22 ms |
| `fingerprint` | 0.59 ms | 10.3 ms |
| `txn` (refused) | 1.38 ms | 10.3 ms |
| `status` | 0.47 ms | 10.2 ms |
| `recovered` | 0.02 ms | 10.4 ms |

These are **not** edit-to-result times. The file-channel poll is 5 ms, visible in the round trip.

---

## 3. What a working live patch would have cost (upstream reference, not measured here)

| Class | Upstream measured | Applicability to B1A |
|---|---:|---|
| Python body swap install | 22 ms median / 44 ms max undo 4 ms median | Would apply to a reachable engine core + worker group, not DP4 |
| Triton `@jit` rebuild | 0.07 s, undo ~0.005 s | If a Triton target exists |
| Selective target CUDA graph recapture (`R1`) | 0.50–3.69 s for sizes [1,2,4]; 10.52 s to recapture all 166 graphs | Target graphs only; DSpark drafter graphs excluded |
| Full CUDA graph recapture | 14.4 s (Qwen3-8B TP1) | Not tested on this engine |
| Edit-to-first-run (Python) | 1.07–1.19 s including check | Only in a single engine core |
| Rollback (R0) | 4–15 ms | Journal replay |

For B1A the comparable transition would be **at least** the 5 ms file-channel poll + patch staging + one drained gap + a check, i.e. hundreds of milliseconds to a few seconds `[E]`, versus a 200–360 s restart `[M]`. But none of this was reachable at DP4.

---

## 4. Campaign-level iteration cost model

Assumptions `[E]`:

- Each experiment includes one diagnostic run of 900 s and one startup/transition.
- Native restart per experiment: 300 s transition + 900 s run = 1,200 s.
- Hypothetical RSIPod live patch per experiment: 5 s transition + 900 s run = 905 s (ignoring correctness verification, which both paths need).
- 4 GPUs per experiment; GPU-hours = wall-clock seconds × 4 / 3600.

| Experiments | Native wall-clock `[E]` | Native GPUh `[E]` | Live-patch wall-clock `[E]` | Live-patch GPUh `[E]` | Wall-clock saving `[E]` | GPUh saving `[E]` |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 3.3 h | 13.3 | 2.5 h | 10.1 | 0.8 h (25%) | 3.3 |
| 24 | 8.0 h | 32.0 | 6.0 h | 24.1 | 2.0 h (25%) | 8.0 |
| 50 | 16.7 h | 66.7 | 12.6 h | 50.3 | 4.1 h (25%) | 16.7 |
| 100 | 33.3 h | 133.3 | 25.1 h | 100.6 | 8.2 h (25%) | 33.3 |

**Reading:** because the benchmark run dominates, even a perfect live patch saves only ~25% of wall-clock for 900 s diagnostics. For formal 3,600 s runs the saving falls to ~7.7% (300 s / 3,900 s). The upstream claim of 95× faster *edit-to-commit* is real but does not translate into 95× faster *campaigns* when measurement dominates.

### Break-even model `[E]`

- Integration/setup cost actually observed: ~0.7 GPUh of launches/probes plus engineering time; a full production integration would add adapter maintenance.
- At 0.33 GPUh saved per 900 s experiment (300 s × 4 GPUs / 3600), break-even is ~2–3 experiments on pure GPU-hours; on engineering cost, likely 10–20 experiments.
- None of this is realized at DP4 because the live patch cannot be applied.

---

## 5. Measured vs modeled summary

| Item | Status |
|---|---|
| Native warm startup 200 s | **Measured** |
| Native restart for one edit ~4–5 min | **Measured startup + modeled stop/request** |
| Control-plane ping/fingerprint/status latencies | **Measured** |
| Live-patch edit-to-run / rollback | **Not measured — unreachable** |
| CUDA graph recapture cost on B1A | **Not measured** |
| Campaign savings table | **Modeled** |
| Break-even | **Modeled** |

---

## 6. Conclusion

If RSIPod could perform DP4 all-rank live edits, the most plausible benefit on this project would be a **modest ~25% wall-clock reduction for short diagnostic experiments** and **~8% for formal 3,600 s runs**, not the order-of-magnitude edit-to-commit speedup quoted upstream. The measured control plane is fast, but the capability is absent at this revision, so the projected savings are not realizable without upstream distributed-transaction work.
