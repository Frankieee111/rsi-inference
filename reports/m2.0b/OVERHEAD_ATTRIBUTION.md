# M2.0B Phase 11 — Overhead Attribution

> **Profiling captures:** `0 / 2` — not used (early-stop gate; no formal throughput qualification)
> **B1P-IDLE host:** active on `EngineCore_DP0`; control channel polling; no shadow processes
> **Measurement window:** 900 s diagnostic, C=66, synthetic DSpark AL=3.51

---

## 1. Why no profiler capture was taken

The specification allows at most two representative captures and says not to attach profilers during formal throughput runs. Because the all-rank patch gate failed, the campaign did not enter formal performance qualification. A profiler capture would consume budget without answering a decision-relevant question. The existing M1.1 Kineto/nsys evidence remains the authoritative kernel/latency profile of B1A.

`nsys 2026.3.2` and `ncu 2026.3.1` availability is unchanged: `nsys` CUDA-SW tracing is qualified; `ncu` hardware counters remain blocked by host `RmProfilingAdminOnly=1`.

---

## 2. Control-plane resource footprint

The RSIPod control plane is **not** a separate process or container. It is:

- one Python thread (`rsipod-vllm-core-ctl`) inside `EngineCore_DP0`,
- one file-channel polling loop at a 5 ms period,
- one per-step timing deque (`maxlen=100000`) in the host,
- one worker-extension base class in each of the four workers (passive until an RPC).

There is no control-plane daemon, no router replacement, no shadow replica, and no extra GPU context.

### 2.1 Engine-core CPU during the 900 s load

`ps -o pcpu` samples while all four GPUs were at 100%:

| Sample | DP0 (host) | DP1 | DP2 | DP3 | DP0 − mean(DP1–3) |
|---|---:|---:|---:|---:|---:|
| 1 | 40.9% | 40.9% | 40.6% | 40.6% | +0.1 pp |
| 2 | 42.6% | 42.5% | 42.3% | 42.3% | +0.2 pp |
| 3 | 44.2% | 44.1% | 43.9% | 43.8% | +0.3 pp |

The host's polling and step recording are **below the resolution of this sample** against the engine core's normal busy-loop CPU. No multi-percent overhead is visible.

### 2.2 Engine-core RSS

| PID | Role | VmRSS |
|---|---|---:|
| 316 | EngineCore_DP0 + host thread | 1,461,156 KiB |
| 317 | EngineCore_DP1 | 1,533,752 KiB |
| 318 | EngineCore_DP2 | 1,466,988 KiB |
| 319 | EngineCore_DP3 | 1,480,256 KiB |

DP0 is **not** the largest RSS; the host adds no detectable process-level memory above inter-rank variance.

### 2.3 Container totals

| Metric | Observed |
|---|---|
| Container CPU (all processes) | 662–784% (varies with load) |
| Container memory | 33.87–33.89 GiB / 256 GiB |
| Additional control-plane process | 0 |
| Additional disk | 8.7 MiB source + 60 KiB venv; no image layer |

The frozen B1A peak host DRAM was 28.37 GiB. In the matched 900 s diagnostic, the fresh native control peaked at **27.08 GiB** and B1P at **34.15 GiB** (**+7.07 GiB**). This is a measured host-side delta. `docker stats` reads cgroup `memory.current`, which includes page cache and allocator arenas; the adapter source is 8.7 MiB and the host thread/state is small. The delta is reported as measured and is **not** attributed to a specific component without deeper instrumentation. It does not affect HBM or KV capacity: the KV budget is identical (12 GiB) and HBM peaks differ by less than 0.7 GiB per GPU.

### 2.4 HBM and KV capacity

| Item | B1A frozen | B1P |
|---|---:|---:|
| `--kv-cache-memory-bytes` | 12,884,901,888 | identical |
| Peak HBM per GPU | 177,754 MiB | ~177,214 MiB (GPU 0), ~176,940–177,284 MiB |
| Effective KV capacity | fixed by flag | identical |
| Extra shadow/standby allocation | none | none |

The engine reserves the same KV budget. No extra HBM was allocated for the adapter; the host thread and Python objects are host-side and small.

### 2.5 GPU power

During the load samples, GPUs 0–3 drew roughly 600–780 W each (varies by rank and moment). Protected GPUs 4–7 drew ~420–450 W; they are not part of this campaign.

Energy per output token is computed in `DIAGNOSTIC_BENCHMARK.md` from the measured throughput and sampled power; it is not inferred from the instantaneous samples alone.

---

## 3. Attribution summary

| Category | Finding |
|---|---|
| Additional CPU synchronization in the execution path | No measurable engine-core CPU delta; per-step plugin hooks are O(1) and mostly no-op when no host/transaction |
| Adapter hooks in the execution path | Worker extension class loaded; endpoint created lazily only on first RPC, which DP>1 refuses |
| Control-plane CPU overhead | 5 ms file-channel poll on DP0; below sample resolution |
| Kernel launch gaps | Not measured (no profiler capture); no evidence of change |
| Graph execution differences | None: same graphs, same capture mode; spec counters active |
| Distributed synchronization overhead | None added: EP4/NCCL path unchanged |
| Memory allocation differences | No HBM increase; host RSS within inter-rank variance |

---

## 4. Conclusion

At this revision and with the host active, the passive RSIPod adapter imposes **no measurable steady-state engine-core CPU, HBM, or process overhead** beyond run-to-run noise. The one measured host-side delta is **+7.07 GiB host DRAM peak**, reported without component attribution. The controlling limitation is capability, not overhead: the adapter cannot commit the DP4 all-rank transactions that would make the overhead question relevant.
