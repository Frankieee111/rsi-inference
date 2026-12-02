# M2.0B Phase 3.1 — DSpark Speculative Decoding Qualification

> **Engine:** frozen vLLM `0.33.0rc1.dev573+g40941f2c4` | **Model:** DeepSeek V4.1 Flash-1017
> **Protocol:** synthetic AL=3.51 for throughput; block rejection for correctness
> **B1P synthetic status:** `VERIFIED_ACTIVE` | **B1P block correctness:** `NOT_TESTED` (early stop)

---

## 1. Frozen DSpark configuration

From `baselines/aligned/manifest.yaml` and the B1P startup log:

| Parameter | Value |
|---|---|
| Method | `dspark` |
| Target + draft model | same local checkpoint `/models/dsv41flash` |
| `num_speculative_tokens` | `5` |
| `draft_sample_method` | `probabilistic` |
| `rejection_sample_method` | `synthetic` (throughput) / `block` (correctness) |
| `synthetic_acceptance_length` | `3.51` |
| `enable_adaptive_verification` | `false` |
| Draft attention backend | target model's `FLASHMLA_MEGA_ATTN_DSV41` |
| Draft CUDA graphs | `18` FULL graphs per worker |
| Real acceptance length (frozen B1A, GSM8K) | `3.0033` |

The B1P launch preserved every value. The startup log's `non-default args` shows the exact `speculative_config` and `worker_extension_cls`; no speculative setting was changed by the adapter.

---

## 2. Evidence that DSpark genuinely activated

The campaign did not rely on CLI configuration alone. The following independent evidence was collected:

| Evidence | Observed |
|---|---|
| Draft model load | `(Worker_DP0_EP0) Using the target model's FLASHMLA_MEGA_ATTN_DSV41 attention backend for the DeepSeek-V4 DSpark drafter.` |
| Draft parameters | `(Worker_DP0_EP0) DSpark draft model loaded: 99 params` |
| Draft CUDA graph capture | `Capturing dspark CUDA graphs (FULL): 18` per worker |
| Spec counters after 12 router requests | `vllm:spec_decode_num_drafts_total` = engine 0: 12, engine 1: 4, engine 2: 6, engine 3: 10 |
| Draft tokens | `vllm:spec_decode_num_draft_tokens_total` = 35 on engine 0 (the only engine with the single smoke request; the 12-request probe increased counters on all ranks) |
| Accepted tokens | `vllm:spec_decode_num_accepted_tokens_total` = 16 on engine 0 |
| Per-position acceptance | vLLM metric `vllm:spec_decode_num_accepted_tokens_per_pos_total` exposed |
| Rust frontend metrics | `SpecDecoding metrics: Mean acceptance length: 3.29, Accepted: 16, Drafted: 35, Per-position acceptance rate: 1.000, 1.000, 0.286, 0.000, 0.000, Avg Draft acceptance rate: 45.7%` |
| Serving behavior | Completion output is generated through the speculative path; the engine reports spec metrics every second |

**Synthetic AL statement:** the throughput protocol uses `rejection_sample_method: synthetic` with `synthetic_acceptance_length: 3.51`. The observed mean acceptance length of 3.29 for a 24-token completion is a per-request sample of that synthetic protocol, not a measured real-model acceptance rate. The frozen B1A real block-mode AL is `3.0033`. No synthetic token counters were fabricated; all numbers above come from vLLM's own counters and the Rust frontend logs.

---

## 3. State map (who owns speculative state)

| State | Owner | Hot-patch implication |
|---|---|---|
| Scheduler bookkeeping / persistent batches | each `EngineCore_DPx` | A patch must reach all four engine cores |
| Target model runner | each `Worker_DPx_EPx` | A worker-body patch must reach all four workers (EP group) |
| Draft model runner (99 params) | each `Worker_DPx_EPx` | Same; no DSpark-specific adapter support |
| Draft token ids / hidden-state plumbing | target+draft runners in the same worker | Python body swaps may be safe but require runtime validation |
| KV cache (target and draft) | each worker's KV pools | Patch must not change KV layout before a drained boundary |
| Target CUDA graphs | each worker (`FULL_AND_PIECEWISE`) | R1 target-graph recapture is supported by RSIPod |
| DSpark draft CUDA graphs (18 FULL) | each worker | **R1 explicitly excludes drafter-only modes** |
| Spec metrics | Rust frontend | Read-only; not patchable via Python |

---

## 4. RSIPod compatibility assessment for DSpark

| Scenario | Status | Reason |
|---|---|---|
| Inject the adapter while DSpark runs | **VERIFIED_SUPPORTED** | B1P healthy; DSpark counters active; no speculative disablement |
| Python body swap in a DSpark-adjacent path (single engine core) | **REQUIRES_RUNTIME_VALIDATION** | No DSpark-specific test upstream; the adapter's `execute_model`/`sample_tokens` wrapping is generic |
| Selective recapture of DSpark draft graphs | **VERIFIED_UNSUPPORTED** | `recapture.py`: *"Not here: ... drafter-only modes"* |
| All-rank DSpark patch on DP4 | **VERIFIED_UNSUPPORTED** | DP>1 transaction refusal; EP4 collectives span all four workers |
| Safe rollback with DSpark state | **UNVERIFIED** | No transaction reached commit; rollback across DP4 cannot be demonstrated |
| Numerical equivalence after a patch | **NOT_TESTED** | Early stop before the L1–L4 patch classes |

The adapter's README also states: *"Calls made while the stream captures a graph ... count apart from live calls"* and *"a zero_witness on model code ... is routed"* to a captured-target finding. Those mechanisms were not exercised against DSpark.

---

## 5. Correctness status

The campaign did **not** run the full B1P block-mode correctness suite (GSM8K 1319, functional 8/8, numerical 8/8, local suite 17/17) because the early stop gate failed on all-rank patch reachability before formal correctness requalification. What is known:

- The frozen B1A reference remains: GSM8K strict `0.9742 ± 0.0044`, flexible `0.9735`, real AL `3.0033`, 0 NaN/Inf, max logprob diff `0.0`.
- B1P synthetic serving produced valid completions and active DSpark metrics; no numerical comparison was made.
- No claim of B1P correctness is made. Status: `NOT_TESTED`.

This limitation is explicit in the final report. It does not affect the infrastructure verdict: even if B1P correctness were perfect, it could not perform the required DP4 all-rank live edits.

---

## 6. Conclusion

DSpark is genuinely active under B1P and was not disabled by the adapter. The adapter preserves the speculative serving path but cannot patch across all DP ranks or recapture drafter-only graphs. For any future RSI campaign requiring DSpark-safe live edits, the native restart workflow remains the only verified path at this RSIPod revision.
