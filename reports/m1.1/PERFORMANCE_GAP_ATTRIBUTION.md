# M1.1 Controlled Performance Gap Attribution Report (Phase 3)

> **Date:** `2026-12-02` | **Milestone:** `M1.1 Phase 3`
> **Experiment Ledger:** [`experiments/m1.1/ledger.json`](../../experiments/m1.1/ledger.json)
> **Live Container:** `rsi-001-b1a-synth` (identical engine/image/weights held constant across Exp A and Exp B)

---

## 1. Controlled Experiment Design

To isolate and experimentally quantify the B0 (`3,419.10` tok/s) vs B1 (`2,322.70` tok/s) performance gap without confounding engine restarts, KV-cache residue, or hardware drift, **Experiment A** and **Experiment B** were executed sequentially against the **exact same running vLLM DP4/EP4 worker container** (`rsi-001-b1a-synth`, `900 s` profiling window each, preceded by `POST /reset_prefix_cache` + `15 s` settle):

| Experiment | Target Endpoint | Routing Policy | What Changed vs B1 | Purpose |
|---|---|---|---|---|
| **Exp A** (Direct Control) | `http://127.0.0.1:30001` | Internal vLLM Rust DP4 frontend | None (`900 s` matched control) | Establish exact `900 s` direct-frontend baseline on the same container instance |
| **Exp B** (`vllm-router` Aligned) | `http://127.0.0.1:30000` | `vllm-router==0.1.14` (`consistent_hash`, DP4, `--disable-retries`) | Added external sticky router only | Isolate the causal impact of `consistent_hash` DP affinity |
| **Exp C** (Compilation Mode) | `N/A` | `N/A` | **Not Required (`MATCHED`)** | Verified from B0 log (`im-b200-c003_agg_w0.out`) & `vllm/config/vllm.py:827-851` that B0 itself ran `CompilationMode.NONE` + `use_breakable_cudagraph=True` |

---

## 2. Controlled Results: Experiment A vs Experiment B

| Metric | Exp A (Direct `:30001`) | Exp B (`vllm-router` `:30000`) | Delta (B vs A) |
|---|---:|---:|---:|
| Actual Profiling Duration | `929.26 s` | `923.40 s` | `-5.86 s` |
| Completed Profiled Requests | `2,102` (`0` err) | `2,770` (`0` err) | **`+31.8%`** |
| **AIPerf Output Throughput** | **`2,180.96 tok/s`** | **`3,049.19 tok/s`** | **`+868.23 tok/s (+39.81%)`** |
| **InferenceX Formula Output Throughput** | **`2,187.48 tok/s`** | **`3,049.26 tok/s`** | **`+861.78 tok/s (+39.40%)`** |
| Output Throughput / GPU | `545.24 tok/s` | `762.30 tok/s` | **`+217.06 tok/s`** |
| **Mean TTFT** | **`9,539.83 ms`** | **`1,867.12 ms`** | **`-7,672.71 ms (-80.43%)`** |
| p50 / p90 / p99 TTFT | `2,359 / 20,592 / 120,643 ms` | `954 / 3,279 / 20,244 ms` | **`-59.6% / -84.1% / -83.2%`** |
| **Mean ITL (InferenceX TPOT def.)** | **`4.0991 ms`** | **`3.6083 ms`** | **`-0.4908 ms (-11.97%)`** |
| Mean Request-Level TPOT (AIPerf) | `3.7660 ms` | `3.5161 ms` | `-0.2499 ms (-6.64%)` |
| **Server Prefix Cache Hit Rate** | **`74.0227%`** | **`94.9328%`** | **`+20.91 pp`** |
| Total Prefix Cache Queries | `362,975,802` | `502,294,196` | `+38.4%` more volume |
| **Uncached Prefill Tokens Computed** | **`94,291,386`** | **`25,452,212`** | **`-68.84M (-73.01%, 3.70× fewer)`** |
| Realized Speculative AL | `3.5107` | `3.5102` | Matched (`3.51` target) |
| Mean GPU Power (4× B200) | `747.10 W` | `703.49 W` | `-43.61 W (-5.84%)` |

### Per-Engine Prefix Cache Hit Rate Breakdown

| DP Rank | Exp A Hit Rate (Uncached Tokens) | Exp B Hit Rate (Uncached Tokens) |
|---|---:|---:|
| Engine `0` | `73.7208%` (`24.65M`) | `95.4207%` (`3.42M`) |
| Engine `1` | `74.2031%` (`22.75M`) | `94.1437%` (`7.05M`) |
| Engine `2` | `69.9226%` (`25.08M`) | `95.3067%` (`6.55M`) |
| Engine `3` | `77.6539%` (`21.81M`) | `94.9704%` (`8.43M`) |

---

## 3. Root-Cause Proof & Attribution Conclusion

1. **Missing External `vllm-router==0.1.14` (`consistent_hash`) Is Confirmed as the Dominant Primary Root Cause:**
   - Holding image, model weights, GPUs, flags, and concurrency strictly constant, adding `vllm-router==0.1.14` (`consistent_hash`) alone raised server prefix cache hit rate by **`+20.91 pp`** (`74.02% -> 94.93%` even within a short `900 s` window), slashed redundant prefill tokens by **`3.70×`** (`94.29M -> 25.45M`), cut mean TTFT by **`80.43%`** (`9.54 s -> 1.87 s`), cut mean ITL by **`11.97%`** (`4.099 ms -> 3.608 ms`), and increased output throughput by **`+39.81%`** (`2,180.96 -> 3,049.19 tok/s`).
2. **Short-Window Effect in 900 s Exp B:**
   - In a `900 s` run (`~70–90` distinct sessions), per-rank consistent-hash assignment still exhibits noticeable session-count skew (Engine `0` processed `76.8M` prompt tokens vs Engine `3`'s `170.3M`) and a shorter cache residency fraction, yielding `94.93%` hit rate vs B0's `3,600 s` `96.85%`. The formal `3× 3,600 s` runs in Phase 5 measure the steady-state `1-hour` throughput and cache hit rate.
3. **Decision Gate Result:**
   - Exp B cleared both criteria (`94.93% >= 90%` prefix cache hit rate; `3,049.19 tok/s >= 2,900 tok/s`). Proceed directly to freezing B1A and running the `3× 3,600 s` formal benchmarks on `rsi-001-b1a-synth`.
