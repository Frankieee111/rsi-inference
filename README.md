# RSI Inference — Autonomous LLM Inference Optimization

A **budget-bounded, hardware-grounded, correctness-preserving** workflow for optimizing real LLM inference serving. The first campaign, **RSI-001**, targets **DeepSeek V4.1 Flash on 4× NVIDIA B200**, starting from a traceable InferenceX baseline and pursuing framework- and kernel-level optimizations toward a **soft +10 % throughput target**.

> Current milestone: **M1.1 — InferenceX Baseline Alignment Complete & Frozen (`B1A`)** (`2026-12-02`, `APPROXIMATE_REPRODUCTION`, `QUALIFIED`, `ACHIEVED`, tagged `m1.1-baseline-alignment-v0.1.0`). M1.1 GPU hours consumed: **16.9483** (`28.0` preferred / `48.0` ceiling). Model weight downloads: **0**. M2 optimization awaits fresh owner GPU authorization & budget approval.

## What M1.1 established (Aligned B1A vs B1 & B0)

| Area | Result |
|---|---|
| Root Cause & Controlled Attribution (`Exp A -> Exp B`) | Restoring external `vllm-router==0.1.14` (`consistent_hash`, DP4, `--disable-retries`) lifted prefix-cache hit `+20.91 pp` (`74.02% -> 94.93%` in 900 s), cut TTFT `-80.43%` (`9.54 s -> 1.87 s`), and boosted throughput `+39.81%` (`2,180.96 -> 3,049.19 tok/s`). Both B0 and B1/B1A match on `CompilationMode.NONE` + `use_breakable_cudagraph=True` (`Exp C = NOT_REQUIRED`). |
| Aligned Baseline B1A (`3× 3,600 s`, `vllm-router :30000 -> vLLM :30001`) | Mean **`3,411.44` AIPerf tok/s** (`CV = 0.268%`, **`+46.87%` vs B1**, **`99.87%`** of B0 AIPerf `3,412.86`) and **`3,429.57` InferenceX-formula tok/s** (`CV = 0.092%`, **`+0.31%`** vs B0 published `3,419.10`); mean TTFT **`1.958 s`**, ITL **`3.684 ms`**, request TPOT **`3.604 ms`**, prefix-cache hit **`96.43%`** (`baselines/aligned/summary.json`) |
| Correctness Requalification (`block` rejection via `:30000`) | Functional `8/8`, Numerical `8/8` (`0` NaN/Inf, `8/8` exact parity vs B1 `diff=0.0`), **GSM8K 5-shot (`n=1319`) `0.9742 ± 0.0044`** (`flex 0.9735`, `Δ=0.0` vs B1), Local suite `17/17`, real DSpark AL `3.0033` |
| Profiling (`Kineto` + `nsys`/`ncu` readiness) | M1's `dp2` idle tail eliminated (`dp0..dp3` uniformly `98.26%–98.65%` GPU busy); MoE Mega-GEMM `40.6%–49.3%`, Dense GEMM `27.1%–27.7%`, mHC `11.1%–12.6%`, Sparse MLA `8.0%–8.6%`. Unprivileged containerized `nsys 2026.3.2` CUDA-SW trace **QUALIFIED**; `ncu 2026.3.1` blocked by host `RmProfilingAdminOnly=1` (`ERR_NVGPUCTRPERM`) |
| Preservation & Isolation | Frozen `B1` (`baselines/local/`) preserved untouched (`9/9` SHA256 verified); Docker UUID allowlist + `uid=1002` + `--cap-drop=ALL` + watchdog; GPUs 0–3 released (`0 MiB`), protected GPUs 4–7 untouched, `/` free `162 GiB`, `preflight-readonly.sh` `PASS=26 FAIL=0` |

## M2 entry blockers & handoff

1. **Fresh GPU authorization required:** M1.1 GPU window expires at safe release and does not auto-carry to M2.
2. **M2 budgets pending approval:** `configs/campaigns/RSI-001.yaml` keeps `budgets.approval_status: NOT_APPROVED`.
3. **Kernel counter profiler (`ncu`):** Blocked by host `RmProfilingAdminOnly=1` / `kernel.perf_event_paranoid=4`; requires separate privileged approval for SM roofline collection (`nsys` SW tracing is already qualified).
4. **Top M2 optimization levers (from B1A Kineto profile):** MoE Mega-GEMM (`40.6%–49.3%`), Dense BlockScaled GEMMs (`27.1%–27.7%`), mHC & disabled `pass_config` fusions (`11.1%–12.6%`), and host `cudaEventSynchronize` (`3.81–3.90 s` / `4 s`).

See `reports/M1.1_BASELINE_ALIGNMENT_REPORT.md`, `baselines/aligned/BASELINE_FREEZE.json`, `docs/m1.1/HANDOFF_M2.md`, `reports/M1_BASELINE_REPORT.md`, and `baselines/local/BASELINE_FREEZE.json`.

## Repository map

| Path | Contents |
|---|---|
| `AGENTS.md` | Primary entry point for any agent (Antigravity, Claude Code, future harnesses) |
| `CLAUDE.md` | Claude Code entry point (imports AGENTS.md) |
| `docs/RSI_PROTOCOL.md` | Baseline-first, correctness-first, candidate/attempt, measurement and rollback rules |
| `docs/OPTIMIZATION_BUDGET_POLICY.md` | Budget categories and proposed RSI-001 budgets (all PROPOSED; M0 = 0 GPU-hours) |
| `configs/campaigns/RSI-001.yaml` | Machine-readable campaign definition (NOT_STARTED) |
| `docs/m0/` | Environment, model, baseline audit, skill audit, isolation plan, M1 handoff |
| `baselines/inferencex/` | Frozen reference recipe, manifest, guarded launch/benchmark scripts |
| `knowledge/` | Evidence-tagged Blackwell, model, framework, kernel notes and upstream index |
| `skills/` | Canonical skills; `.claude/skills` and `.agents/skills` are symlinked compatibility layers |
| `scripts/` | Read-only preflight, M0 validator, pinned external fetcher |
| `reports/M0_PREPARATION_REPORT.md` | M0 status, gate matrix, blockers |
| `external/` | Policy for pinned upstream checkouts (not vendored) |

## Baseline at a glance

**Primary (vLLM, 4× B200, c66)** — published 2026-11-05 (run created 2026-11-04):
- image `vllm/vllm-openai:cu134-nightly-40941f2c…@sha256:13e92fcd…` (CUDA 13.4.1)
- 3 419.10 output tok/s, mean TTFT 1.989 s, mean TPOT 3.70 ms
- AgentX trace replay, 3600 s, 66 requests, no KV offload

**Secondary (SGLang, 4× B200, c256)** — published 2026-11-09 (run created 2026-11-07):
- image `lmsysorg/sglang:nightly-dev-cu13-20261107-e45e1d0c@sha256:81eb456a…` (CUDA 13.0.3; tag now 404 — pin the digest)
- 10 210.90 output tok/s, mean TTFT 1.517 s, mean TPOT 7.91 ms
- AgentX trace replay, 3600 s, DRAM HiCache

Full evidence: `baselines/inferencex/manifest.yaml` and `docs/m0/INFERENCEX_BASELINE_AUDIT.md`.

## Validation

CPU-only static validation:

```bash
python3 -I scripts/validate_m0.py
bash scripts/preflight-readonly.sh --report-only   # read-only; expects BLOCKED on GPU 0-3 today
```

The reference launch/benchmark scripts are guarded and refuse to run without explicit M1 approval.

## Ground rules

- **Baseline first.** No optimization before a frozen baseline.
- **Correctness first.** A speedup with failed/missing correctness evidence is invalid.
- **Budget-bounded.** 4 framework + 4 kernel candidates, 3 attempts each, 24 total (PROPOSED). Stop and report when exhausted.
- **Evidence-driven.** Candidates come from real profiling, with raw artifacts; not from blog posts.
- **Hardware isolation.** Only approved GPU UUIDs; protected GPUs and foreign services remain untouched.
- **Report always.** Missing the +10 % target is a valid outcome; skipping correctness or the report is not.
- **Reuse first.** The local model is reused read-only; third-party skills are audited, pinned and licensed.

## License and provenance

Third-party skills retain their upstream licenses and commits; see `THIRD_PARTY_NOTICES.md` and `skills/SOURCES.yaml`. No model weights, container images or full upstream repositories are tracked in Git.
