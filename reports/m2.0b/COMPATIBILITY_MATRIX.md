# M2.0B Compatibility Matrix — RSIPod against frozen B1A

> **Pinned RSIPod:** `bd7ac16d481190080b712659d080427b2d3476f0` | **Frozen vLLM:** `0.33.0rc1.dev573+g40941f2c4`
> **Statuses:** `VERIFIED_SUPPORTED`, `VERIFIED_UNSUPPORTED`, `DOCUMENTATION_ONLY`, `REQUIRES_RUNTIME_VALIDATION`, `REQUIRES_BOUNDED_ADAPTER_FIX`, `NOT_TESTED`, `NOT_APPLICABLE`

| # | Compatibility dimension | Status | Evidence |
|---:|---|---|---|
| 1 | Frozen vLLM revision imported unmodified | **VERIFIED_SUPPORTED** | 10/10 adapter modules import in the frozen image; no image rebuild; `00-GPU` container probe |
| 2 | Frozen image digest unchanged | **VERIFIED_SUPPORTED** | `docker image inspect` digest matches `sha256:13e92fcd...`; no layer added |
| 3 | Model checkpoint read-only, no downloads | **VERIFIED_SUPPORTED** | B1P launch mounts the same checkpoint `:ro`; `0` weight downloads |
| 4 | `--worker-extension-cls` injection into all 4 workers | **VERIFIED_SUPPORTED** | B1P log: `Injected <class 'adapter.worker_ext.KernelWorkerExtension'> into ... Worker` ×4 |
| 5 | Rust frontend + DP4 engine-core process model | **REQUIRES_BOUNDED_ADAPTER_FIX** | Upstream hook patches only `EngineCoreProc.run_busy_loop`; frozen `DPEngineCoreProc` overrides it. Local patch `0001-dp-engine-core-loop-hook.patch` starts the host |
| 6 | Adapter control plane reachable at DP4 | **REQUIRES_BOUNDED_ADAPTER_FIX** | After the patch: `ping` returns `ok:true`, `world:1, dp:4, dp_rank:0`; DP1–3 log `no host` |
| 7 | DP4 all-rank transaction | **VERIFIED_UNSUPPORTED** | `txn` → `outcome:aborted`, finding `participant_missing` for `dp1,dp2,dp3`; no journal changes; host requires recovery |
| 8 | EP4 collective safety for mixed versions | **VERIFIED_UNSUPPORTED** | EP group spans all 4 workers; adapter reaches only worker rank 0, so it cannot guarantee all-rank commit |
| 9 | DSpark serving path preserved | **VERIFIED_SUPPORTED** | B1P synthetic smoke: 7 drafts / 35 tokens / 16 accepted; 900 s diagnostic: 2.51 accepted/draft + 1 bonus = **3.51** configured AL, final mean AL 3.45–3.54, 18 DSpark FULL graphs/worker |
| 10 | DSpark hot patch (Python body) | **REQUIRES_RUNTIME_VALIDATION** | Adapter wraps `execute_model`/`sample_tokens`; DSpark executes within them; no DSpark-specific test exists |
| 11 | DSpark drafter-only CUDA graph recapture | **VERIFIED_UNSUPPORTED** | `recapture.py`: *"Not here: ... drafter-only modes, DP > 1"* |
| 12 | Target-model CUDA graph recapture (`R1`) | **REQUIRES_RUNTIME_VALIDATION** | Supported for V1/V2 target graphs; not exercised because DP4 transaction is refused before commit |
| 13 | CUDA Graph capture mode `FULL_AND_PIECEWISE` served unchanged | **VERIFIED_SUPPORTED** | B1P log: graph capture finished, DSpark graphs captured; serving healthy |
| 14 | Prefix caching | **VERIFIED_SUPPORTED** | B1P metrics endpoint exposes prefix-cache counters; engine config unchanged |
| 15 | External `vllm-router 0.1.14 consistent_hash` | **VERIFIED_SUPPORTED** | B1P smoke + 12-request probe distributed across engines 0–3 through `:30000` |
| 16 | OpenAI-compatible API / streaming / multi-turn | **PARTIAL** (API + multi-turn smoke; streaming not exercised) | Completions through router; router health; multi-turn session affinity inherited from B1A |
| 17 | Scheduler/KV consistency across DP4 | **VERIFIED_UNSUPPORTED** | One scheduler + KV manager per `EngineCore_DPx`; adapter's 2PC spans one loop owner |
| 18 | Python body swap on a single engine core | **VERIFIED_SUPPORTED** (upstream tests); **NOT_TESTED** on live B1P | Kernel 205 tests, conformance c0–c10 11/11; adapter golden 121 tests (2 env failures) |
| 19 | Triton `@jit` rebuild | **DOCUMENTATION_ONLY** for B1A | Upstream code exists; no B1A kernel path selected or tested |
| 20 | Native C++/CUDA side-library reload | **DOCUMENTATION_ONLY** for B1A | Upstream code exists; not tested with DeepGEMM/FlashMLA/FlashInfer binaries |
| 21 | Component restart / warm zygote | **VERIFIED_UNSUPPORTED** as built | Upstream architecture doc: component restart not built; zygote exists for vLLM but not validated with DSpark/DP4 |
| 22 | Rollback across all ranks | **VERIFIED_UNSUPPORTED** at DP4 | A transaction is refused before commit; no distributed rollback to verify |
| 23 | Multi-agent GPU pool / shadow replicas / snapshots | **NOT_APPLICABLE** | Explicitly disabled for M2.0B (safety policy) |
| 24 | Protected GPU 4–7 isolation | **VERIFIED_SUPPORTED** | Container sees only `/dev/nvidia0..3`; pre/post `nvidia-smi` untouched on 4–7 |
| 25 | Frozen B1A artifact integrity | **VERIFIED_SUPPORTED** | 15/15 SHA256 match before launch |

## Decision-relevant summary

- **Serving compatibility:** the frozen engine, model, DSpark, DP4/EP4, router and CUDA graphs all run with the adapter injected. The adapter's passive presence did not change the serving configuration.
- **Hot-patch compatibility:** the adapter cannot reach DP1–DP3. This is not a configuration mistake; it is the kernel's single-loop-owner design. The required fix is a cross-engine-core transaction coordinator, which is explicitly outside the approved bounded-adapter scope.
- **Recommended status:** `distributed_hot_patch: UNSUPPORTED`, `kernel_hot_patch: NOT_TESTED/UNSUPPORTED`, `infrastructure_recommendation: RETAIN_NATIVE_VLLM` (or `CONDITIONAL_RSIPOD` only if the owner accepts native restart for all DP4 edits).
