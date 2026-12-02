# M2.0B Phase 10 — Model Residency and State Preservation Evidence

> **Primary classification:** `UNSUPPORTED` for the intended live-patch capability
> **Refused-transaction state:** model weights, KV cache, CUDA graphs, and worker processes were **retained**; no reload occurred
> **Important:** no code edit was applied, so this is **not** evidence of a successful in-place patch

---

## 1. What was and was not demonstrated

A code edit never reached the commit boundary: the DP4 transaction was refused with `participant_missing` before phase 1 completed. Therefore:

- **Not demonstrated:** `TRUE_IN_PLACE_PATCH`, `IN_PLACE_PATCH_WITH_GRAPH_RECAPTURE`, `PARTIAL_STATE_REBUILD`, `WARM_RECOVERY`.
- **Demonstrated:** the refused transaction itself did not restart, reload, recapture, or invalidate any inference state. The engine kept serving on the original weights, KV cache, and graphs.
- The bounded adapter-registration patch required an engine restart to take effect; that is a deployment-time `COMPONENT_RESTART` of the adapter, not a live patch of the inference engine.

---

## 2. Evidence sources (multiple, independent)

### 2.1 Engine-core and worker identities

| Process | PID before refusal | PID after refusal | Restarted? |
|---|---:|---:|---|
| `EngineCore_DP0` | 316 | 316 | No |
| `EngineCore_DP1` | 317 | 317 | No |
| `EngineCore_DP2` | 318 | 318 | No |
| `EngineCore_DP3` | 319 | 319 | No |
| `Worker_DP0_EP0` | 832 | 832 | No |
| `Worker_DP1_EP1` | 831 | 831 | No |
| `Worker_DP2_EP2` | 834 | 834 | No |
| `Worker_DP3_EP3` | 833 | 833 | No |

Unchanged PIDs alone are not proof of weight preservation, so the following independent evidence was collected.

### 2.2 Weight-loading events

- Startup log contains the weight-load / DSpark draft-load / graph-capture sequence once.
- After the refused transaction, the log contains **no** new weight-load, safetensors-read, model-init, or graph-capture events.
- The checkpoint is mounted read-only and no `read` activity from the model files is triggered by the control-plane probe.

### 2.3 HBM allocation

| Time | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---:|---:|---:|---:|
| After startup | 167,434 MiB | 167,434 MiB | 167,446 MiB | 167,438 MiB |
| During 900 s load | 177,214 MiB | 176,940 MiB | 177,284 MiB | 176,908 MiB |
| After refused transaction | unchanged (same serving process) | unchanged | unchanged | unchanged |

The increase from ~167 GiB to ~177 GiB is expected runtime workspace/graph-pool growth under load (the KV budget itself is fixed at 12 GiB by `kv_cache_memory_bytes`), not a reload. There is no drop-to-zero or re-allocation signature.

### 2.4 KV cache and prefix cache

- The engine's KV cache and prefix-cache counters remained live across the refused transaction.
- Prefix cache was explicitly reset **before** the diagnostic (`{"success":true}`), not by the refusal.
- No KV-cache eviction or reinitialization was triggered by the control operation.

### 2.5 CUDA graphs and speculative state

- The 18 DSpark FULL graphs per worker and the target `FULL_AND_PIECEWISE` graphs remained captured; no recapture log line appeared after the refusal.
- vLLM spec counters continued to increment on subsequent completions, proving the draft graph/state path remained live.
- No `zero_witness`, no mixed-version version-log entry, and no graph-invalidation event was reported.

### 2.6 Distributed communicators

- EP4/NCCL communicators were established once at startup; no communicator reinitialization or rank restart occurred.
- No collective hang, timeout, or rank failure was observed.

### 2.7 Serving readiness

- A `/v1/completions` request after the refusal returned HTTP 200 with 12 completion tokens.
- The router health endpoint stayed 200.
- No service-readiness transition occurred.

---

## 3. Classification table

| Dimension | Retained? | Evidence |
|---|---|---|
| Model weights | **Yes** (no reload) | no weight-load events; same PIDs; HBM stable |
| KV cache | **Yes** (no invalidation) | counters live; no reinit; serving continues |
| CUDA graphs | **Yes** (no recapture) | no capture logs; spec counters increment |
| Worker processes | **Yes** | same PIDs |
| Distributed communicators | **Yes** | no reinit/hang |
| Speculative state | **Yes** | draft/accept counters continue |
| Applied code edit | **No** | transaction refused before commit |
| Rollback needed | **No** | `journal_len = 0` |

**Overall:** `STATE_PRESERVATION_UNVERIFIED` for a live patch; the refusal is state-preserving but not a patch.

---

## 4. Why no stronger claim is possible at this revision

A `TRUE_IN_PLACE_PATCH` classification requires a committed edit with per-rank witnesses and a verified undo. The adapter cannot commit a DP4 transaction, so the campaign cannot produce that evidence. Any claim of "live editing works" based on the successful `ping` or the passive retention above would be false. The final report records the limitation explicitly.
