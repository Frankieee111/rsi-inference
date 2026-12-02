# M2.0B Phase 3 — B1P Serving Compatibility

> **B1P deployment:** `rsi-001-b1p-synth3` (launch attempt 3) | **Mode:** DSpark synthetic AL=3.51
> **Frozen engine:** vLLM `0.33.0rc1.dev573+g40941f2c4` | **Image:** `sha256:13e92fcd...` unchanged
> **Status:** `SERVING_COMPATIBILITY_QUALIFIED_WITH_PATCH` — serving preserved; all-rank patch reachability **UNSUPPORTED**

---

## 1. Deployment summary

The complete B1A configuration was launched with two additions only:

1. RSIPod pinned source mounted read-only at `/opt/rsipod`, plus a generated `sitecustomize.py` at `/opt/rsipod-site`.
2. `--worker-extension-cls adapter.worker_ext.KernelWorkerExtension` appended to the vLLM argv.

One bounded upstream patch (DP loop registration) was required; see `COMPATIBILITY_CHANGES.md`. No vLLM flags, model, router, KV, context, speculation, or CUDA-graph settings were changed.

- Startup: health 200 after **200 s** (warm caches), versus the frozen B1A's ~4 min startup; no adapter-induced startup failure.
- Container: non-root UID, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--restart=no`, cpuset 0–31, 256 GiB memory, 64 GiB shm, pids 8192.
- GPU isolation: container sees only `/dev/nvidia0`–`/dev/nvidia3`; `/dev/nvidia4`–`/dev/nvidia7` absent. Protected GPUs 4–7 unchanged.
- No shadow/standby replicas, no multi-agent pool, no snapshot services, no Docker socket.

---

## 2. Required verification checklist (Phase 3)

| # | Check | Result | Evidence |
|---:|---|---|---|
| 1 | Correct model revision | **PASS** | `/models/dsv41flash` read-only; revision `1bae0e10...`; `0` downloads |
| 2 | Correct vLLM revision | **PASS** | `0.33.0rc1.dev573+g40941f2c4.d20261103` in startup banner |
| 3 | Original GPU UUID isolation | **PASS** | `--gpus "device=<4 UUIDs>"`; only `/dev/nvidia0..3` visible |
| 4 | Four DP engine cores | **PASS** | `EngineCore_DP0..DP3` PIDs 316–319 |
| 5 | Four GPU workers | **PASS** | `Worker_DP0_EP0..Worker_DP3_EP3` PIDs 832/831/834/833 |
| 6 | EP4 collective communication | **PASS** | Workers labeled EP0–EP3; engine startup completed; serving across ranks |
| 7 | Original Rust frontend configuration | **PASS** | `VLLM_USE_RUST_FRONTEND=1`; `vllm-rs frontend --engine-count 4` |
| 8 | External `consistent_hash` router | **PASS** | `vllm-router 0.1.14` on `:30000`; health 200; 12-request probe distributed across engines 0–3 |
| 9 | Original KV cache configuration | **PASS** | `--kv-cache-dtype fp8 --kv-cache-memory-bytes 12884901888`; HBM ~167 GiB/GPU |
| 10 | Original maximum context | **PASS** | `--max-model-len 1048576` |
| 11 | Original DSpark execution path | **PASS** | Draft model loaded (99 params); 18 DSpark FULL graphs/worker; spec counters active |
| 12 | Original CUDA Graph configuration | **PASS** | `FULL_AND_PIECEWISE`, capture sizes unchanged; graph capture completed |
| 13 | OpenAI-compatible API | **PASS** | `/v1/completions` through router returned valid JSON and usage |
| 14 | Multi-turn generation | **PASS** (smoke) | Router session affinity inherited from B1A; correlation-ID probes |
| 15 | Streaming behaviour | **NOT_EXERCISED** in M2.0B | Same engine path as B1A; formal streaming test skipped after the early-stop gate |
| 16 | RSIPod control-plane health | **PARTIAL** | Host starts on DP0 after the bounded patch; `ping` OK; host becomes `recovery_required` after the refused all-rank transaction |
| 17 | Adapter reachability | **FAIL (DP>1)** | `participant_missing` for `dp1,dp2,dp3` on `fingerprint`, `at_base`, and `txn` |
| 18 | Absence of unapproved replicas | **PASS** | One vLLM container + one router; no shadow or standby processes |

---

## 3. Runtime evidence

### 3.1 Process topology

```
EngineCore_DP0 (316) -- Worker_DP0_EP0 (832)
EngineCore_DP1 (317) -- Worker_DP1_EP1 (831)
EngineCore_DP2 (318) -- Worker_DP2_EP2 (834)
EngineCore_DP3 (319) -- Worker_DP3_EP3 (833)
VLLM::DPCoordinator (239)
vllm-rs frontend (320)
vllm-router 0.1.14 (host process, :30000)
```

### 3.2 Adapter registration

- All four workers logged:
  `Injected <class 'adapter.worker_ext.KernelWorkerExtension'> into <class 'vllm.v1.worker.gpu_worker.Worker'> for extended collective_rpc calls ['rsipod_check_graph_replay', 'rsipod_graph_guard', 'rsipod_kernel', 'rsipod_kernel_endpoint']`.
- The host started on `EngineCore_DP0` (PID 316). DP1–3 logged:
  `RSIPOD_KERNEL: DP rank N: no host (DP rank 0 serves the channel)`.
- `ping` reply: `ok:true`, `world:1`, `dp:4`, `dp_rank:0`, `expected:[0,"dp1","dp2","dp3"]`, with the upstream note that DP>1 transactions are refused.

### 3.3 All-rank transaction refusal

Command: `adapter.client <ctl> '{"op":"txn","plan":{...}}'`

```json
{
  "ok": false,
  "outcome": "aborted",
  "findings": [{
    "check": "participant_missing",
    "observed": "prepare_start: no reply from dp1, dp2, dp3 (replies from 0)",
    "expected": "a reply from every expected rank: 0, dp1, dp2, dp3",
    "overridable": false
  }],
  "participants": {
    "workers": {"ranks": [{"rank": 0, "ok": true, "journal_len": 0, "poisoned": false}]},
    "core":    {"ok": true, "journal_len": 0, "poisoned": false}
  }
}
```

- No code was staged, committed, or journaled; `journal_len` is 0 on both reachable participants.
- The host session then reports `recovery_required: true` because it cannot prove `at_base` across the unreachable groups. Serving is unaffected.
- A completion request after the refused transaction returned normally (12 tokens).

### 3.4 DSpark and routing

- vLLM spec counters after 12 router requests: drafts on engines 0/1/2/3 = 12/4/6/10 (all four ranks served).
- Rust frontend log: `SpecDecoding metrics: Mean acceptance length: 3.29, Accepted: 16, Drafted: 35, Per-position acceptance rate: 1.000, 1.000, 0.286, 0.000, 0.000`.
- During the 900 s diagnostic: per-rank drafts `129,275 / 240,802 / 217,726 / 214,702`; accepted per draft **2.51 on every rank**; draft tokens per draft **5.0**; final Rust frontend mean acceptance length **3.45–3.54**. The 2.51 accepted drafts plus one target bonus token equals the configured synthetic AL of **3.51**, confirming the protocol is the frozen one.
- Synthetic acceptance length is the frozen throughput protocol (`3.51` configured); the observed per-request value varies with the synthetic sampler. Real block-mode AL (`3.0033` frozen B1A) was not re-run in B1P because the campaign stopped before formal correctness requalification (see `DSPARK_QUALIFICATION.md`).
- Prefix cache: counters exposed on `/metrics`; cache reset before the diagnostic; hit rate measured during the 900 s run (see `DIAGNOSTIC_BENCHMARK.md`).

---

## 4. Early stop gate (Phase 3.3)

| Gate condition | Result |
|---|---|
| Exact frozen vLLM revision preserved | PASS |
| DSpark operates correctly | PASS (synthetic path active; real path not re-run) |
| DP4/EP4 operates correctly | PASS for serving |
| Full AgentX workload can be served without truncation | PASS (900 s diagnostic completed; see benchmark report) |
| RSIPod successfully initialized | PARTIAL (host starts only after bounded DP patch) |
| Credible path to reaching every required patch participant | **FAIL** — DP1–3 unreachable by design |

Per the specification: *"If all-rank patch reachability is fundamentally unsupported, limit further work to inexpensive diagnostics and report the limitation."* The campaign therefore did **not** run formal 3,600 s benchmarks, full GSM8K requalification, or the L1–L4 live-patch classes. It ran one matched 900 s diagnostic pair to quantify the passive adapter overhead and document that the frozen engine still serves at baseline.

---

## 5. Conclusion

**B1P serving compatibility:** `QUALIFIED_WITH_BOUNDED_PATCH`. The frozen engine, model, DSpark, DP4/EP4, router, KV cache, and CUDA graphs all operate with the adapter injected. The adapter's control plane is reachable only after a one-file DP-loop registration patch, and it refuses every DP4 all-rank transaction.

**B1P as a patchable RSI infrastructure:** `UNQUALIFIED` at this revision, for the reasons in `RSIPOD_UPSTREAM_AUDIT.md`.
