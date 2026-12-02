# M2.0B Phase 6 — Matched Diagnostic Benchmark

> **Status:** `DIAGNOSTIC_NOT_FORMAL` | **Duration:** 900 s | **Concurrency:** 66
> **Workload:** frozen AgentX `semianalysis_cc_traces_weka_062126` | **Synthetic DSpark AL=3.51**
> **B1P:** host active, control plane poisoned→recovered, no patch applied
> **B1A-CONTROL:** fresh native vLLM, same engine/container/cache/load

---

## 1. Purpose and scope

This is the Phase 6 diagnostic required before formal qualification. It answers two limited questions:

1. Does the frozen engine still serve the full AgentX workload at baseline throughput with the RSIPod adapter injected?
2. What passive steady-state overhead (throughput, latency, memory, CPU) does the adapter add when no patch is applied?

It is **not** a formal 3,600 s performance qualification. A single 900 s run per condition cannot establish the B1A-level CV or be compared row-for-row with the frozen 3,600 s B1A means. All numbers below are labelled diagnostic.

---

## 2. Run conditions

| Condition | Container | RSIPod | DSpark | Router | Cache |
|---|---|---|---|---|---|
| B1P | `rsi-001-b1p-synth3` | injected; host active on DP0; no patch | synthetic AL 3.51 | `:30000` consistent_hash | `runs/m1/cache` warm |
| B1A-CONTROL | `rsi-001-b1a-control` | none | synthetic AL 3.51 | `:30000` consistent_hash | `runs/m1/cache` warm |

Sequential only: B1P was stopped before B1A-CONTROL was launched. No full native and RSIPod-enabled models ran simultaneously.

---

## 3. Results

| Metric | Frozen B1A (3,600 s ×3) | Fresh native control (900 s) | B1P RSIPod (900 s) | B1P vs control | B1P vs frozen |
|---|---:|---:|---:|---:|---:|
| InferenceX output throughput (tok/s) | 3,429.57 | 3,048.84 | 3,089.74 | +1.34% | -9.91% |
| AIPerf output throughput (tok/s) | 3,411.44 | 3,048.80 | 3,089.71 | +1.34% | -9.43% |
| Output throughput per GPU (tok/s) | 852.86 | 762.20 | 772.43 | +1.34% | -9.43% |
| Mean TTFT (ms) | 1,957.66 | 1,851.38 | 1,801.16 | -2.71% | -7.99% |
| P99 TTFT (ms) | N/A | 19,096.56 | 19,510.83 | +2.17% | N/A |
| Mean ITL (ms) | 3.6843 | 3.6126 | 3.5989 | -0.38% | -2.32% |
| P99 ITL (ms) | N/A | 5.8728 | 5.1404 | -12.47% | N/A |
| Request-level TPOT (ms) | 3.6042 | 3.5059 | 3.5016 | -0.12% | -2.85% |
| Observed prefix-cache hit (%) | 96.43 | 96.70 | 96.70 | +0.00% | +0.28% |
| Request success rate (%) | 100.0 | 100.00 | 100.00 | — | — |
| Requests / errors | 11,936 / 0 | 2804 / 0 | 2783 / 0 | — | — |

**Label:** `DIAGNOSTIC_NOT_FORMAL`. The frozen column is the M1.1 formal mean over three 3,600 s runs; the control and B1P columns are single 900 s runs. Do not compare their CVs or treat the delta as a formal qualification. Positive throughput delta = B1P higher; positive latency delta = B1P slower.

## 4. Resource telemetry

| Item | B1A control | B1P | Delta / note |
|---|---:|---:|---|
| Host DRAM peak (GiB) | 27.08 | 34.15 | 7.07 GiB |
| GPU power mean (W, 4 GPUs) | 683.28 | 686.43 | 3.15 W |
| Peak HBM per GPU (MiB) | [176948, 177216, 177558, 177620] | [177214, 176970, 177286, 176910] | same KV budget |
| GPU utilization mean (%) | [89.32, 88.14, 88.83, 89.65] | [90.32, 91.28, 89.89, 91.06] | — |
| Total output tokens | 2,832,193 | 2,814,963 | — |

Additional control-plane process: **0** (host thread inside `EngineCore_DP0`). Additional HBM: **0** (same 12,884,901,888-byte KV budget; peaks within run variance). Additional disk: **7.75 MiB** (source + venv). No shadow/standby replica. The matched control isolates the adapter's passive overhead from environmental drift.

## 5. Interpretation

B1P and the fresh native control are compared under matched conditions. The adapter's passive overhead is the B1P-vs-control delta; any B1P-vs-frozen delta also includes the 900 s diagnostic window and environmental drift. The run is not a formal qualification.

**Key result:** B1P **+1.34%** throughput, **-2.71%** mean TTFT, **+2.17%** P99 TTFT (within the 5% guideline), **-0.38%** mean ITL, **-0.12%** request TPOT versus the matched control; both conditions had **100%** success, **0** errors, and **96.7%** observed prefix-cache hit. The only material resource delta is host DRAM peak **+7.07 GiB** (34.15 vs 27.08 GiB), measured by cgroup `memory.current` and not attributed to a specific component; HBM peaks and the 12 GiB KV budget are unchanged. This supports "no measurable performance regression" but is a single 900 s diagnostic, not a formal qualification.

## 6. Limitations

- Single 900 s diagnostic per condition; no CV, no formal repetition.
- The B1P host was active but its session was `recovery_required` after the refused all-rank probe; no hot-update ran during measurement.
- The B1A-CONTROL is a fresh run in the current environment, not the frozen 3,600 s B1A mean; environmental drift is reported, not attributed.
- Prefix-cache hit definitions: AIPerf/AgentX server metric and the vLLM `/metrics` counter are reported separately where available.
- No profiler was attached.
