---
name: agentx-serving-benchmark
description: Run an InferenceX AgentX/AIPerf serving benchmark correctly (trace replay, concurrency, duration, tokenizer, metrics, artifacts). Use when benchmarking a vLLM or SGLang server on the project hardware, reproducing a published AgentX point, or collecting throughput/latency evidence for a candidate. Complements vllm-bench-serve and vllm-prefix-cache-bench with the InferenceX-specific harness and pitfalls.
---

# AgentX Serving Benchmark

## When to use

- Reproducing an InferenceX AgentX point (trace replay) on the project's 4× B200.
- Measuring a candidate against the frozen baseline with the same workload.
- Not for synthetic fixed-sequence sweeps; use the fixed-sequence recipe for that.

## Frozen reference

Read `baselines/inferencex/manifest.yaml`. Primary point: vLLM DP4/EP4/DP-attn, concurrency 66, duration 3600 s. Secondary: SGLang DP4/EP4/DP-attn + HiCache, concurrency 256.

## Harness mechanics (InferenceX)

The harness is `agentx profile` (an AIPerf-compatible CLI), invoked with:

```text
agentx profile
  --url <server>
  --model <served model name>
  --tokenizer <checkpoint path or HF id>
  --concurrency <CONC>
  --benchmark-duration <DURATION>
  --tokenizer-trust-remote-code
  --server-metrics <endpoint...>
  --output-artifact-dir <dir>
  --public-dataset semianalysis_cc_traces_weka_062126
  [--max-context-length N] [--apply-chat-template]
  [--warmup-requests-per-lane N] [--warmup-grace-period N]
  [--failed-request-threshold N] [--unsafe-override]
```

`baselines/inferencex/benchmark-reference.sh` wraps this with project guards.

## Dataset

- Loader `semianalysis_cc_traces_weka_062126` maps to HF dataset `semianalysisai/cc-traces-weka-062126` (uncapped 1M+ context).
- `dsv41flash` is not in the capped-family list; do not silently switch to the 256k capped corpus.
- Downloading the dataset is allowed only in M1 with network/disk approval; record its revision.

## Pitfalls that invalidate comparisons

1. **Duration.** Published points use 3600 s. `--benchmark-duration` below 900 s requires the harness's unsafe override and is not comparable. If you use the 1200 s “fast” mode for screening, pre-declare it and re-validate at 3600 s before promotion.
2. **Tokenizer.** Use the same tokenizer path/mode as the server and baseline. The local 1017 revision has no Jinja template; do not let a harness apply a different template silently.
3. **Golden acceptance length.** Throughput runs rewrite the DSpark config to `rejection_sample_method=synthetic` with `synthetic_acceptance_length=3.51`; eval-only runs use `block` rejection and real verification. Never mix the two metrics.
4. **Server metrics.** Collect the Prometheus endpoint with the correct prefix (`vllm:` or `sglang:`); missing metrics fail validation in InferenceX.
5. **Warmup.** Respect graph capture and warmup grace; discard startup transients.
6. **Router.** The 4-GPU EP4/DP-attn recipes use a framework-specific router. A simplified single-frontend launch is not equivalent unless verified.
7. **Concurrency semantics.** Use request concurrency as defined by AIPerf, not a locally invented definition.

## Data to record per point

- concurrency, duration, dataset and revision, tokenizer/apply_chat_template, server URL/config.
- output_tput_tps, total_tput_tps, input_tput_tps, tput_per_gpu.
- TTFT/TPOT/ITL: mean, median, p90, p95 (and p99 if captured).
- end-to-end latency, average power, joules/output token if available.
- raw artifact paths and a hash of the launch configuration.

## Validation before accepting a number

- Request failure threshold is respected; no retries hide failures.
- Server metrics present for the full window.
- GPU set matches the approved UUIDs; no foreign process on protected GPUs.
- The same launch config was used for baseline and candidate.

## Related skills

- `vllm-bench-serve` for `vllm bench serve` on OpenAI-compatible endpoints.
- `vllm-prefix-cache-bench` for prefix-cache hit-rate experiments.
- `perf-workload-profiling` for CUDA-event timing of isolated kernels.
