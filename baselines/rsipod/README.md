# B1P — Native vLLM B1A with RSIPod Infrastructure Enabled

> **Status:** `SERVING_PARTIAL_HOT_PATCH_UNSUPPORTED`
> **Parent:** B1A (`baselines/aligned/`, tag `m1.1-baseline-alignment-v0.1.0`)
> **Pinned RSIPod:** `bd7ac16d481190080b712659d080427b2d3476f0` (Apache-2.0)
> **Frozen engine:** vLLM `0.33.0rc1.dev573+g40941f2c4`, image `sha256:13e92fcd...` unchanged

B1P is **not** an optimized inference engine. It is the frozen B1A engine with the RSIPod vLLM adapter injected to test whether live hot-reload can accelerate future RSI experiments without sacrificing the serving baseline.

## What was preserved

- DeepSeek V4.1 Flash-1017 checkpoint, read-only, `0` downloads.
- Exact vLLM revision and container image, unmodified.
- TP1 / DP4 / EP4 / DP-attention, Rust frontend, V2 model runner.
- DSpark speculative decoding (synthetic AL 3.51 for throughput, block for correctness).
- Prefix caching, `vllm-router 0.1.14 consistent_hash`, CUDA `FULL_AND_PIECEWISE` graphs.
- Max context `1,048,576`, `max_num_seqs 128`, `max_num_batched_tokens 32768`, KV `12 GiB` fp8.

## What was added

- Pinned RSIPod source mounted read-only at `/opt/rsipod`.
- A generated `sitecustomize.py` at `/opt/rsipod-site`.
- A writable file control channel at `/rsipod-ctl`.
- `--worker-extension-cls adapter.worker_ext.KernelWorkerExtension` on the vLLM argv.
- One bounded upstream patch: `compat/0001-dp-engine-core-loop-hook.patch` (DP engine-core loop registration).

## Result

- **Serving:** qualified with the bounded patch. All 4 DP engine cores and workers started; DSpark counters active; router and 4-rank distribution verified; a 900 s diagnostic completed.
- **Hot patching:** **unsupported**. The adapter reaches only DP rank 0 and its own worker. Every DP4 transaction is refused with `participant_missing` for `dp1, dp2, dp3` before any state mutation.
- **Formal performance / full correctness:** not run, per the Phase 3.3 early-stop gate.

## Reproduce

```bash
# 1. Verify the pinned source
python3 -I scripts/verify_rsipod_source.py --root runs/m2.0b/upstream/rsipod --allow-patch

# 2. Apply the one compatibility patch (if not already applied)
(cd runs/m2.0b/upstream/rsipod && git apply ../../../../baselines/rsipod/compat/0001-dp-engine-core-loop-hook.patch)

# 3. Install the isolated overlay
RSI_M2_0B_APPROVED=1 RSI_M2_0B_WINDOW_CONFIRMED=1 bash baselines/rsipod/install.sh

# 4. Launch B1P (synthetic DSpark) and the router
RSI_M2_0B_APPROVED=1 RSI_M2_0B_WINDOW_CONFIRMED=1 RSI_RSIPOD_ENABLE=1 \
  RSI_SPEC_MODE=synthetic bash baselines/rsipod/launch.sh
bash baselines/aligned/launch-router.sh

# 5. Probe the control plane (the transaction is expected to be refused at DP4)
cd runs/m2.0b/upstream/rsipod
PYTHONPATH=core/livelab:repos/vllm/livelab ../../.venv/rsipod/bin/python \
  -m adapter.client <ctl-dir> '{"op":"ping"}'

# 6. Diagnostic (900 s, not comparable to a formal 3,600 s run)
RSI_M2_0B_APPROVED=1 RSI_M2_0B_WINDOW_CONFIRMED=1 RSI_DURATION=900 \
  RSI_RESULTS_DIR=runs/m2.0b/b1p_synthetic/bench900 bash baselines/rsipod/benchmark.sh
```

## Evidence

- `reports/M2.0B_RSIPOD_QUALIFICATION_REPORT.md` — final qualification report.
- `reports/m2.0b/RSIPOD_UPSTREAM_AUDIT.md` — upstream pin and architecture audit.
- `reports/m2.0b/COMPATIBILITY_MATRIX.md` — status by dimension.
- `reports/m2.0b/SERVING_COMPATIBILITY.md` — runtime serving verification.
- `reports/m2.0b/LIVE_PATCH_QUALIFICATION.md` — the refused all-rank transaction.
- `reports/m2.0b/STATE_PRESERVATION_EVIDENCE.md` — no-reload evidence.
- `reports/m2.0b/DIAGNOSTIC_BENCHMARK.md` — matched 900 s diagnostic.
- `reports/m2.0b/COMPATIBILITY_CHANGES.md` — the one source patch and generated hook.
- `baselines/rsipod/BASELINE_FREEZE.json` — artifact hashes.
