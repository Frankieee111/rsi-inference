# RSI Inference — Autonomous LLM Inference Optimization

A **budget-bounded, hardware-grounded, correctness-preserving** workflow for optimizing real LLM inference serving. The first campaign, **RSI-001**, targets **DeepSeek V4.1 Flash on 4× NVIDIA B200**, starting from a traceable InferenceX baseline and pursuing framework- and kernel-level optimizations toward a **soft +10 % throughput target**.

> Current milestone: **M1 — Baseline Complete & Frozen** (`2026-12-01`, `LOCAL_BASELINE`, `QUALIFIED`, tagged `m1-baseline-v0.1.0`). M1 GPU hours consumed: **15.5878** (`28.0` preferred / `48.0` ceiling). Model weight downloads: **0**. M2 optimization awaits explicit owner GPU & budget approval.

## What M1 established

| Area | Result |
|---|---|
| Baseline B1 (`vLLM`, 4× B200, DP4/EP4, `C=66`, `synthetic AL=3.51`) | Mean **`2,322.70` output tok/s** (`580.68`/GPU), CV **`1.317%`** (`STABLE`), mean TTFT `10.902 s`, ITL `4.594 ms`, request TPOT `4.000 ms` across 3× 3,600 s AgentX runs (`baselines/local/summary.json`) |
| Classification (`B1` vs `B0`) | **`LOCAL_BASELINE`** (`-32.07%` vs B0 `3,419.10` tok/s): `48/48` weights differ (`1017` vs `314113f8`) + internal Rust DP4 coordinator lowers server prefix-cache hit (`76.26%` vs `96.55%` theoretical) |
| Correctness (`block` rejection) | Functional `8/8`, Numerical `8/8` (`0` NaN/Inf), **GSM8K 5-shot (`n=1319`) `0.9742 ± 0.0044`** (`flex 0.9735`), Local suite `17/17`, real DSpark AL `3.0210` |
| Profiling (PyTorch Kineto) | `dp0/1/3` `98.5%–98.8%` GPU busy vs `dp2` `80.1%–89.9%` busy (`mega_moe_impl<128u>` imbalance); MoE Mega-GEMM `~47%–50%`, Dense GEMM `~20%–21%`, mHC `~15%`, Sparse MLA `~6.5%–8.4%`; `nsys`/`ncu` absent in frozen image (deferred to M2) |
| Isolation & Cleanup | Docker UUID allowlist + `uid=1002` + `--cap-drop=ALL` + watchdog; GPUs 0–3 released (`0 MiB`), protected GPUs 4–7 untouched, `/` free `183 GiB`, `preflight-readonly.sh` `PASS=26 FAIL=0` |

## M2 entry blockers & handoff

1. **Fresh GPU authorization required:** M1 GPU window expires `2026-12-02T01:15:00Z` and does not auto-carry to M2.
2. **M2 budgets pending approval:** `configs/campaigns/RSI-001.yaml` keeps `budgets.approval_status: NOT_APPROVED`.
3. **Kernel profiler (`ncu`/`nsys`):** Deferred to an isolated M2 profiling sidecar without altering the host driver.
4. **Top M2 optimization levers:** Consistent-hash prefix routing (`F1`), DP/EP balance (`F2`), MoE/mHC/GEMM kernel optimization (`K1`–`K3`).

See `reports/M1_BASELINE_REPORT.md`, `baselines/local/BASELINE_FREEZE.json`, `docs/m1/HANDOFF_M2.md`, and `docs/m0/HANDOFF_M1.md`.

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
