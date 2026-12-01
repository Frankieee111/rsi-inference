---
name: inferencex-baseline-reproduction
description: Reproduce and freeze an InferenceX serving baseline for RSI-001 (4x B200, DeepSeek V4.1 Flash). Use when starting M1, verifying a baseline recipe, launching the reference server, comparing local measurements to published InferenceX rows, or classifying a reproduction as strict/approximate/local. Enforces the frozen manifest, checkpoint-revision caveats, and hardware-isolation gate.
---

# InferenceX Baseline Reproduction (RSI-001)

## Read first (in this order)

1. `baselines/inferencex/manifest.yaml` — frozen reference targets, image digests, run evidence.
2. `docs/m0/INFERENCEX_BASELINE_AUDIT.md` — recipe details, checkpoint mismatch, comparability.
3. `baselines/inferencex/README.md` — primary/secondary target rationale.
4. `docs/m0/RESOURCE_ISOLATION_PLAN.md` — isolation gate.
5. `docs/RSI_PROTOCOL.md` and `configs/campaigns/RSI-001.yaml` — rules and approval state.

## Preconditions (all mandatory)

- `RSI_M1_APPROVED=1` and a recorded hardware window; GPU budget approved by the campaign owner.
- Physical GPU 0–3 are free, reserved, and verified by `scripts/preflight-readonly.sh` in enforcement mode.
- Never touch GPU 4–7 or any foreign container/process.
- Model is the local checkpoint (`model://deepseek-v4.1-flash-1017`); never download the base checkpoint.
- Image digest resolves on the host; pulling a large image requires explicit approval and disk-headroom check.
- No production service is restarted or reconfigured.

## Reproduction steps

1. **Pin the environment.** Record model revision (`1bae0e1…`), tokenizer path/mode, image digest (not just tag), InferenceX recipe commit, driver, CUDA runtime, launch args, benchmark args.
2. **Verify the image.** Prefer `docker manifest inspect` (read-only). If the digest does not resolve, stop; do not substitute a floating tag.
3. **Launch** using `baselines/inferencex/launch-reference.sh` after exporting its required env vars. Use an explicit GPU device allowlist by UUID, non-root, capability-dropped container.
4. **Prove visibility.** Inside the container, `nvidia-smi -L` must list only the four approved UUIDs.
5. **Health check.** Wait for the OpenAI-compatible health endpoint; graph capture and model load can take many minutes. Record startup time.
6. **Benchmark** with `baselines/inferencex/benchmark-reference.sh`, using the frozen concurrency, duration (3600 s default), dataset loader `semianalysis_cc_traces_weka_062126`, and the same tokenizer/chat-template settings as the reference.
7. **Keep raw artifacts.** AIPerf artifacts, server logs, launch command, image digest, GPU UUIDs, timestamps. Terminal summaries are not evidence.
8. **Evaluate correctness.** Run the campaign's frozen evaluation method (e.g. GSM8K as in the published evidence) against the local baseline; record n, metric, and harness commit.
9. **Compare** output throughput, total throughput, TTFT/TPOT/ITL (mean and percentiles), and accuracy. Record deltas vs the published rows in the manifest.
10. **Classify** the reproduction:
    - `STRICT_REPRODUCTION` — same checkpoint revision, image digest, framework, hardware slice, recipe.
    - `APPROXIMATE_REPRODUCTION` — material documented differences (expected here: base checkpoint vs local 1017).
    - `LOCAL_BASELINE` — no stable comparison; freeze local measurements as the reference.
11. **Freeze** the baseline: update the local manifest, store raw artifact paths, tag the repository, and set `baseline.frozen: true` in the campaign only after the owner approves.

## Hard rules

- Never label a 1017 run as strict reproduction of the base-checkpoint published number.
- Golden synthetic acceptance length (3.51) is a throughput device, not real speculative behaviour; evals use real verification.
- Do not tune anything during baseline capture. One frozen configuration only.
- A failed run is recorded, not silently retried. Retries are budgeted.
- If any isolation check fails, stop and report; do not “work around” an occupied GPU.

## Output record

```yaml
baseline_run:
  campaign: RSI-001
  classification: STRICT_REPRODUCTION | APPROXIMATE_REPRODUCTION | LOCAL_BASELINE
  model: {repo, revision, tokenizer_mode}
  image: {ref, digest}
  inferencex: {commit, run_id, recipe_path}
  hardware: {gpu_model, gpu_uuids_hash, gpu_count, driver, cuda}
  launch: {command_path, args, env}
  benchmark: {harness, concurrency, duration_s, dataset, tokenizer, apply_chat_template}
  metrics: {output_tput_tps, total_tput_tps, ttft_mean/p50/p90, tpot_mean/p50/p90, itl}
  accuracy: {task, n_eff, metric, value, harness}
  artifacts: [paths]
  deviations: [list]
  decision: FROZEN | REJECTED | RETRY_BUDGETED
```
