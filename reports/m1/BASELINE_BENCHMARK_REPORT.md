# M1 Baseline Benchmark Report (Phase 7) — RSI-001

> Date: 2026-12-01 (M1 Phase 7).
> Target: `B1-dsv41flash-1017-vllm-b200-4gpu-dp4-ep4-c66` (`DeepSeek-V4.1-Flash-1017` @ `1bae0e1…`, 4× B200, DP4/EP4/DP-attn, Concurrency 66, 3600 s AgentX replay, `rejection_sample_method=synthetic`, `synthetic_acceptance_length=3.51`).
> Summary JSON: `baselines/local/summary.json` | Per-run summaries: `baselines/local/results/run_{1,2,3}_summary.json`.

## 1. Executive Verdict

- **Formal Benchmark Runs Completed:** `3 / 3` valid `3600 s` AgentX runs (`agentx-harness==1.0.14`, dataset `semianalysisai/cc-traces-weka-062126` @ `23f152f6…`).
- **Stability Verdict:** **`STABLE`** — Output throughput CV = **`1.317%`** (`<= 3%` project stability target) around mean **`2,322.70` output tok/s** (`580.68` tok/s/GPU).
- **Reproduction Classification:** **`LOCAL_BASELINE`** (not `STRICT_REPRODUCTION` and classified as `LOCAL_BASELINE` rather than `APPROXIMATE_REPRODUCTION` because: [1] 48/48 weight shards differ from InferenceX base `314113f8…`, AND [2] B1 uses vLLM's internal Rust DP4 coordinator instead of B0's `vllm-router==0.1.14 consistent_hash` sidecar, which reduces observed server prefix-cache hit rate from `~96.5%` theoretical to `~76.3%` and accounts for the higher TTFT and `-32.1%` lower output throughput vs B0).

## 2. Individual Formal Run Results

All runs executed sequentially on `rsi-001-b1-synth` with `POST /reset_prefix_cache` (`HTTP 200`) + 15 s idle settle between runs:

| Metric | Run 1 | Run 2 | Run 3 | Mean | Median | Std | CV (%) | Min / Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark ID | `c00fd5d4c4a2` | `0f64bcef4112` | `046bce7b8189` | — | — | — | — | — |
| Measured Duration (s) | 3,621.12 | 3,628.99 | 3,628.91 | 3,626.34 | 3,628.91 | 4.52 | 0.125 | 3,621.12 / 3,628.99 |
| **Output Throughput (tok/s)** | **2,357.95** | **2,303.23** | **2,306.93** | **2,322.70** | **2,306.93** | **30.58** | **1.317** | **2,303.23 / 2,357.95** |
| Output Throughput / GPU (tok/s) | 589.49 | 575.81 | 576.73 | 580.68 | 576.73 | 7.65 | 1.317 | 575.81 / 589.49 |
| Input Throughput (tok/s) | 277,325.49 | 272,399.64 | 268,121.59 | 272,615.57 | 272,399.64 | 4,605.75 | 1.689 | 268,121.59 / 277,325.49 |
| Total Throughput (tok/s) | 279,683.44 | 274,702.86 | 270,428.52 | 274,938.27 | 274,702.86 | 4,631.95 | 1.685 | 270,428.52 / 279,683.44 |
| Request Throughput (req/s) | 2.4168 | 2.3654 | 2.3571 | 2.3798 | 2.3654 | 0.0323 | 1.359 | 2.3571 / 2.4168 |
| Completed Requests (OK / Err) | 8,797 / 1 | 8,610 / 2 | 8,580 / 1 | 8,662.3 / 1.3 | 8,610 / 1 | — | — | — |
| Request Success Rate (%) | 99.9886 | 99.9768 | 99.9883 | 99.9846 | 99.9883 | 0.0067 | 0.007 | 99.9768 / 99.9886 |
| Mean TTFT (s) | 10.681 | 11.055 | 10.968 | 10.902 | 10.968 | 0.196 | 1.793 | 10.681 / 11.055 |
| P50 / P90 / P99 TTFT (s) | 2.74 / 22.97 / 141.40 | 2.72 / 23.50 / 148.69 | 2.62 / 22.60 / 151.32 | 2.69 / 23.02 / 147.14 | — | — | — | — |
| Mean ITL (ms) [AIPerf `inter_token_latency`] | 4.880 | 4.774 | 4.128 | 4.594 | 4.774 | 0.407 | 8.868 | 4.128 / 4.880 |
| P50 / P90 / P99 ITL (ms) | 3.96 / 6.45 / 15.60 | 3.97 / 6.06 / 14.80 | 3.93 / 5.04 / 9.15 | 3.96 / 5.85 / 13.19 | — | — | — | — |
| Mean Request-Level TPOT (ms) [1 / `output_token_throughput_per_user`] | 4.064 | 4.046 | 3.892 | 4.000 | 4.046 | 0.095 | 2.363 | 3.892 / 4.064 |
| P50 Request-Level TPOT (ms) | 3.964 | 3.968 | 3.935 | 3.955 | 3.964 | 0.018 | 0.453 | 3.935 / 3.968 |
| Mean E2E Latency (s) | 15.149 | 15.510 | 15.180 | 15.279 | 15.180 | 0.200 | 1.310 | 15.149 / 15.510 |
| Total Input Tokens (M) | 1,009.47 | 991.53 | 975.96 | 992.32 | 991.53 | 16.76 | 1.689 | 975.96 / 1,009.47 |
| Total Output Tokens (M) | 8.583 | 8.384 | 8.397 | 8.455 | 8.397 | 0.111 | 1.317 | 8.384 / 8.583 |
| Prometheus Speculative AL (`1 + acc/drafts`) | 3.5099 | 3.5098 | 3.5105 | 3.5101 | 3.5099 | — | — | 3.5098 / 3.5105 |
| Server Prefix-Cache Hit (%) | 76.579 | 76.311 | 75.888 | 76.259 | 76.311 | 0.348 | 0.457 | 75.888 / 76.579 |
| Theoretical Trace Prefix Hit (%) | 96.584 | 96.542 | 96.525 | 96.550 | 96.542 | — | — | 96.525 / 96.584 |
| Peak Per-GPU HBM (MiB) | 177,544 | 177,620 | 177,624 | — | — | — | — | Max 177,624 |
| Peak Host DRAM RSS (GiB) | 32.02 | 32.54 | 32.87 | — | — | — | — | Max 32.87 |
| Mean GPU Util (0–3, %) | 94.20 | 96.71 | 96.19 | 95.70 | — | — | — | — |
| Mean GPU Power (0–3, W) | 727.76 | 742.25 | 737.76 | 735.92 | — | — | — | — |

### Metric Definitions & TPOT vs ITL Distinction
- **`inter_token_latency` (ITL):** AIPerf's token-level inter-token latency across decoding chunks (`mean = 4.594 ms`, `P50 = 3.955 ms`, `P99 = 13.185 ms`). Higher CV (`8.87%` on mean, `26.7%` on P99) reflects occasional long-prefill stall spikes across the 66-concurrency queue.
- **Request-level TPOT (`tpot_approx_from_user_tput`):** Derived from AIPerf's `output_token_throughput_per_user` (`1000 / tok_per_s_per_user`): `mean = 4.000 ms`, `P50 = 3.955 ms` (CV `2.36%`). Note that AIPerf 1.0.14 does not emit a separate field literally named `time_to_output_token` in this export (`NOT_AVAILABLE` as raw key), so both `inter_token_latency` and `1 / output_token_throughput_per_user` are reported separately without conflation.

## 3. InferenceX B0 vs Local B1 Reference Comparison

| Metric | InferenceX B0 (`41894132869`, base) | Local B1 Mean (`1017`, `n=3`) | Difference (B1 vs B0) |
|---|---:|---:|---:|
| Aggregate Output Throughput | 3,419.10 tok/s | 2,322.70 tok/s | -1,096.40 tok/s (-32.07%) |
| Output Throughput / GPU | 854.78 tok/s/GPU | 580.68 tok/s/GPU | -274.10 tok/s/GPU (-32.07%) |
| Total Token Throughput | 487,574.87 tok/s | 274,938.27 tok/s | -212,636.59 tok/s (-43.61%) |
| Mean TTFT | 1.989 s | 10.902 s | +8.913 s (5.48×) |
| P50 TTFT | 1.008 s | 2.691 s | +1.683 s (2.67×) |
| P90 / P95 TTFT | 3.154 s / 5.502 s | 23.023 s / 52.826 s | +19.869 s / +47.324 s |
| Mean ITL | 3.70 ms | 4.594 ms | +0.894 ms (+24.16%) |
| Mean TPOT | 3.70 ms | 4.000 ms (derived from user tput) | +0.300 ms (+8.11%) |
| Mean Power (per GPU) | 762.94 W | 735.92 W | -27.02 W (-3.54%) |

### Root Cause Evidence for the B0 vs B1 Gap (Observed in Phase 7)
1. **Prefix-Cache Misses from Frontend DP Routing (~18–20 pp gap):** AIPerf reports `96.55%` theoretical prefix-cache hit across the AgentX traces, whereas the vLLM server Prometheus counters (`vllm:prefix_cache_hits_total / prefix_cache_queries_total`) measured only **`76.26%`** mean hit rate (`~23.7%` miss rate vs `~3.4%` theoretical = ~6.9× more uncached prefill tokens per turn!). Because B1 uses vLLM's built-in Rust DP4 frontend instead of B0's `vllm-router` (`consistent_hash`), multi-turn turns from the same conversation scatter across DP ranks 0–3, causing repeated cold prefills (`unique_in_srv` ~240M tokens/hour) and severe TTFT tail inflation (`P95=52.8s`, `P99=147.1s`).
2. **Checkpoint Differences:** `DeepSeek-V4.1-Flash-1017` differs on all 48/48 weight shards from base `314113f8…`, though `synthetic_acceptance_length=3.51` held constant (`3.5101` verified via Prometheus).
3. **Attempt Accounting:** Attempt `1/5` failed fast at `dataset_manager` (`HF_HUB_OFFLINE=1` blocked client `datasets` Arrow generation); fixed client offline env in `baselines/local/benchmark.sh`; Attempts `2/5`, `3/5`, `4/5` all succeeded cleanly.
