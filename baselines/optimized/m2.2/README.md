# B1A-RSI1 — Verified Optimized Native vLLM Baseline (M2.2)

`B1A-RSI1` is the first **verified** optimized native-vLLM implementation for RSI-001. It is the frozen `B1A` image and model with one framework-only scheduler patch (`F23_a1`) applied to two files. The original `B1A` record in [`baselines/aligned/`](../../aligned/) is preserved unchanged and remains the cumulative-gain denominator (`3,429.5661 tok/s`).

## Verified result

| Metric | `B1A` control mean | `B1A-RSI1` mean | Change |
|---|---:|---:|---:|
| InferenceX output throughput (3×3,600 s) | `3,427.2789 tok/s` | `3,482.2771 tok/s` | **`+1.605 %`** |
| AIPerf output throughput | `3,414.9098 tok/s` | `3,463.2270 tok/s` | `+1.415 %` |
| Mean TTFT | `1988.17 ms` | `945.92 ms` | `-52.42 %` |
| Mean ITL | `3.6880 ms` | `3.7916 ms` | `+2.81 %` |
| Mean request TPOT | `3.6105 ms` | `3.7128 ms` | `+2.83 %` |
| p99 ITL | `5.1716 ms` | `4.8567 ms` | `-6.09 %` |

- Formal mean vs frozen `B1A`: `+1.537 %`. The `+10 %` soft target is **not** achieved.
- Correctness: functional `8/8`, numerical v2 repeatability/reference parity `8/8` at `max_lp_diff=0.0`, local suite (session-header) `17/17`, GSM8K strict `0.9727066` (`n=1319`), real DSpark AL `2.998`. The concurrent-stress answer content is `16/17` with 0 request errors and the deterministic suite is `PARTIAL`; see `quality/gate_interpretation.json` for the exact pre-declared interpretation.
- No model, image, router, DSpark, workload, KV or graph setting was changed.

## Mechanism

`F23_a1` makes DP prefill/decode coordination global without adding a collective:

1. a rank defers prefill while **any peer** DP rank is decoding, not only while it has local decode;
2. a lone eligible request no longer disables `long_prefill_token_threshold`; the chunk is fitted to `max(512, 4092 − decode_tokens)` in the 4,092-token CUDA-graph bucket;
3. the local prefill cadence is capped at **48 = 3 × `dp_sync_interval` (16)**;
4. global decode/prefill presence rides on the **existing** CPU all-reduce; no extra synchronization.

Files: `v1/core/sched/scheduler.py`, `v1/engine/core.py` (50 insertions, 28 deletions). Patch: [`patches/F23_a1.patch`](patches/F23_a1.patch), SHA-256 `47a2a536fa25c2b0437443bde69ea0204426155db1e943d568bf0e5c2e3ce38c`.

## Source and environment lock

- Frozen image: `vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0`
- Upstream vLLM: `40941f2c4ba96fba0a7e282a5355e89cd74d9ac5`
- Formal deployment commit: `f23-a1-formal` (`67a1117bfde11414bd303de35dddf773226d1df3`) on `b1a-base` (`fcaeb8d907263fd0e5110d1182d64082cc5573ff`)
- vLLM tree SHA-256: `2dcba7a29c4c7cadb259bce6b0c562966f60d76a38e0db905a17a62b4b6dd9fc`
- Combined source tree SHA-256 (vLLM + frozen FlashInfer): `68e00f000f7535bf9857eca1a4c4b5193580c01668191e6185bc7fdabd3efd0b`
- Binary provenance SHA-256: `02292fbb8c0f776c403b73c5c79cb4b3c205683e9ae44fe66f2c9673b7745f89`
- Model: DeepSeek V4.1 Flash-1017, revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, mounted read-only; 0 downloads.

## Files

- `manifest.yaml`, `summary.json`, `source-lock.json`, `environment-lock.json` — frozen metadata and results.
- `build.sh` — CPU-only source-lock verification (`py_compile`; no extension build).
- `launch.sh` — isolation-preserving worker launcher; refuses without `RSI_OPTIMIZED_BASELINE_APPROVED=1`, a future `RSI_CUTOFF_EPOCH`, the four authorized GPU UUIDs (`RSI_GPU_UUIDS`) and the exact worktree hash.
- `benchmark.sh` — AgentX `C=66`, 3,600 s, fail-closed prefix-cache reset and profiling-error assertion.
- `rollback.sh` — stop the container and restore `b1a-base`.
- `quality/` — sanitized machine-readable correctness verdicts and gate interpretation.
- `BASELINE_FREEZE.json` — SHA-256 for every file in this directory.

## Limitations

- The latency result is a bounded trade-off, not a pure win: mean ITL/TPOT rise `+2.81 %` / `+2.83 %` (inside the pre-declared guardrails) while TTFT halves and p99 ITL improves. Operators that weight mean ITL above throughput may prefer frozen `B1A`.
- NCU counters remain unavailable on this host (`ERR_NVGPUCTRPERM`); kernel-level attribution is from Kineto/CUDA events, not hardware counters.
- Compiled-kernel identity is not attested by `binary_provenance_sha256`; source and image identity are.

See `reports/M2.2_DEP_CRITICAL_PATH_RSI_REPORT.md` and `docs/m2.2/HANDOFF_M2_3.md`.
