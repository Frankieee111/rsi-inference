# RSI Inference — Autonomous LLM Inference Optimization

A **budget-bounded, hardware-grounded, correctness-preserving** workflow for optimizing real LLM inference serving. The first campaign, **RSI-001**, targets **DeepSeek V4.1 Flash on 4× NVIDIA B200**, starting from a traceable InferenceX baseline and pursuing framework- and kernel-level optimizations toward a **soft +10 % throughput target**.

> Current milestone: **M2.2 — DEP Critical-Path Driven Native vLLM RSI: COMPLETED** (`2026-12-04`). Verdict: **`RETAIN_NATIVE_VLLM`**, **`VERIFIED_IMPROVEMENT`**, **`+10%` soft target `NOT_ACHIEVED`**, **`correctness_qualification: QUALIFIED`**, **`performance_qualification: QUALIFIED`**, final baseline **`B1A-RSI1`** (parent `B1A` preserved). `F23_a1` — a two-file framework scheduler patch for global cross-DP prefill/decode coordination — was promoted after 3×3,600 s formal runs: **`3,482.2771 tok/s` InferenceX** (`+1.605%` vs matched fresh control, `+1.537%` vs frozen `B1A`), **`+1.415%` AIPerf**, mean TTFT **`-52.42%`**, mean ITL `+2.81%`, request TPOT `+2.83%`, p99 ITL `-6.09%`; GSM8K **`97.27%`** (`n=1319`), real DSpark AL **`2.998`**. Evaluated `5/8` candidate slots and `8/24` attempts (`74.7216 GPUh`, `0` weight downloads, GPUs 0–3 only). Reports: `reports/M2.2_DEP_CRITICAL_PATH_RSI_REPORT.md`; handoff: `docs/m2.2/HANDOFF_M2_3.md`.

## What M2.2 established (DEP critical-path RSI vs frozen B1A)

| Area | Result |
|---|---|
| Integrity repairs | Fail-closed Numerical Gate v2 (`8/8`, `max_lp_diff=0.0`, tolerance 0), sandboxed Local Suite v2, lineage/parent enforcement, corrected InfX/AIPerf error accounting, duration-dependence audit |
| Critical-path attribution | 19,551 aligned DP steps: `59.09%` with 1–3 dummy ranks; ramp MoE arrival skew `26.63%`; steady-state Mega-MoE `45.32%`, dense GEMM `23.64%`, mHC `10.30%`, Sparse MLA `9.05%`; `cudaGraphLaunch` `99.35%` overlapped; NCU `BLOCKED` (`ERR_NVGPUCTRPERM`) |
| Framework candidates | `F22` (3 attempts): +3.65–4.57% short-window but mean ITL +15–16% → rejected/rolled back. `F23_a1`: formal `3,482.2771 tok/s` (`+1.605%`), TTFT halved, p99 ITL improved → **promoted `B1A-RSI1`** |
| Kernel candidates | `K21` 4-GPU replay parity exact but <1.1% timing gain; `K22` <0.8% projected E2E; `K23` slower/0% → all rejected before 4-GPU serving |
| Correctness | Functional `8/8`, numerical repeatability/reference parity `8/8` (`0.0`), local suite `17/17` session-header, GSM8K `0.9727066`, real AL `2.998`; concurrent-stress content `16/17` with `0` request errors (known clean-B1A batch flake), deterministic suite `PARTIAL` |
| Execution continuity | Gemini → Claude Code handoff after quota exhaustion; no budget/counter reset; F23 R2 reused; `29.40 GPUh` idle allocation charged; watchdog restarted; 0 invalid runs |
| Resources & delivery | `74.7216 GPUh` of 120 preferred / 160 hard; GPUs 0–3 released; GPUs 4–7 untouched; milestone commit and annotated tag `m2.2-dep-critical-path-rsi-v0.1.0` delivered under the standing policy; remote verification recorded in `reports/M2_GITHUB_DELIVERY.md` |

## What M2.1 established (Native vLLM RSI Campaign vs frozen B1A)

| Area | Result |
|---|---|
| Infrastructure & Base Revision | Native vLLM (`v0.33.0rc1.dev573+g40941f2c4`, image `sha256:13e92fcd...`) + `vllm-router==0.1.14 consistent_hash` (`RETAIN_NATIVE_VLLM`; RSInfer & RSIPod discontinued) |
| Matched Formal Control (`3× 3,600 s`, `C=66`) | InferenceX **`3,428.44 tok/s`** (`CV 0.016%`, `-0.033%` vs Frozen B1A `3,429.57`), AIPerf **`3,415.89 tok/s`**, TTFT `1.940 s`, ITL `3.682 ms`, `0` errs |
| Candidate Search (`8/8` slots, `12/24` attempts) | `F01`: Pareto `+2.18%..+2.53%` tput / `-37%..-53%` TTFT but `+5.36%..+17.9%` ITL; `F02`/`F03`/`F04`: within noise (`-0.59%..+0.34%`); `K02`/`K03`: gated cleanly at 1-GPU; `K04`: `+80.6%` local / `-0.36%` E2E; `K01_a1`: `+15.32%` local, `+0.67%` 2×900s provisional -> **`-0.073%` (`3,425.93 tok/s`) on 3×3,600s** (rejected, rolled back to `B1A`) |
| Authoritative Restored `B1A` Correctness (`block`) | `GSM8K 5-shot (n=1,319)`: **`97.42%`** strict (`1,285/1,319`, `Δ = 0.0`), **`97.35%`** flex, Real DSpark AL **`3.0164`**; `8/8` functional, `8/8` numerical parity (`max_lp_diff = 0.0`), `7/7` encoding + live `/tokenize`, `2/2` `lang_03 c=1` probe PASS |
| Resources, Cleanup & Delivery | **`47.1135 GPUh`** across 41 sessions (`12.72 h` wall clock), GPUs 0–3 released (`0 MiB`), GPUs 4–7 untouched, `/` free `136+ GiB`; annotated tags `m2.0b-rsipod-qualification-v0.1.0` and `m2.1-native-vllm-rsi-v0.1.0` pushed and remote-verified (milestone-push `origin/main` = `97555d0`, `2026-12-03T06:12:26Z`; `reports/M2_GITHUB_DELIVERY.md`) |

## What M2.0B established (RSIPod vs frozen B1A)

| Area | Result |
|---|---|
| RSIPod upstream pin | `hao-ai-lab/rsipod` `bd7ac16d...` (Apache-2.0, `main` HEAD; no Git tag or GitHub release exists for the README's "v0.0.2" claim) |
| Frozen engine preservation | vLLM `0.33.0rc1.dev573+g40941f2c4` and image `sha256:13e92fcd...` unchanged; adapter is a read-only Python overlay; 211/211 source files match the pinned Git blobs |
| Serving compatibility | B1P launched with DSpark, DP4/EP4, Rust frontend, router, prefix cache, and CUDA graphs intact; all four DP ranks served through `:30000`; a 900 s AgentX diagnostic completed |
| Adapter registration | Worker extension injected into 4/4 workers; the engine-core host required a one-file DP-loop registration patch (`baselines/rsipod/compat/0001-dp-engine-core-loop-hook.patch`) to start at all |
| DP4 all-rank hot patch | **UNSUPPORTED** — the adapter reaches only DP rank 0 and its own worker; every transaction is refused with `participant_missing` for `dp1, dp2, dp3`; `journal_len = 0`; serving continues |
| DSpark | Preserved at serving; draft model loaded, 18 draft CUDA graphs/worker, spec counters active; drafter-only graph recapture explicitly unsupported |
| Matched 900 s diagnostic | B1P vs fresh native control: **+1.34%** throughput, **-2.71%** mean TTFT, **-0.38%** mean ITL, **-0.12%** request TPOT; both **100%** success, **96.7%** prefix-cache hit; **+7.07 GiB** host DRAM peak (measured; not attributed), 0 extra HBM/processes |
| Correctness | B1P full suite **not run** (Phase 3.3 early stop); B1A's `0.9742` GSM8K / `3.0033` real AL remain the only qualified correctness evidence |
| Isolation | GPUs 0–3 only; container sees only `/dev/nvidia0..3`; GPUs 4–7 untouched; no image, driver, Docker daemon, Kubernetes, clock, or power changes |
| Reports | `reports/M2.0B_RSIPOD_QUALIFICATION_REPORT.md`, `reports/m2.0b/`, `baselines/rsipod/`, `docs/m2.0b/HANDOFF_M2_1.md` |

## What M1.1 established (Aligned B1A vs B1 & B0)

| Area | Result |
|---|---|
| Root Cause & Controlled Attribution (`Exp A -> Exp B`) | Restoring external `vllm-router==0.1.14` (`consistent_hash`, DP4, `--disable-retries`) lifted prefix-cache hit `+20.91 pp` (`74.02% -> 94.93%` in 900 s), cut TTFT `-80.43%` (`9.54 s -> 1.87 s`), and boosted throughput `+39.81%` (`2,180.96 -> 3,049.19 tok/s`). Both B0 and B1/B1A match on `CompilationMode.NONE` + `use_breakable_cudagraph=True` (`Exp C = NOT_REQUIRED`). |
| Aligned Baseline B1A (`3× 3,600 s`, `vllm-router :30000 -> vLLM :30001`) | Mean **`3,411.44` AIPerf tok/s** (`CV = 0.268%`, **`+46.87%` vs B1**, **`99.87%`** of B0 AIPerf `3,412.86`) and **`3,429.57` InferenceX-formula tok/s** (`CV = 0.092%`, **`+0.31%`** vs B0 published `3,419.10`); mean TTFT **`1.958 s`**, ITL **`3.684 ms`**, request TPOT **`3.604 ms`**, prefix-cache hit **`96.43%`** (`baselines/aligned/summary.json`) |
| Correctness Requalification (`block` rejection via `:30000`) | Functional `8/8`, Numerical `8/8` (`0` NaN/Inf, `8/8` exact parity vs B1 `diff=0.0`), **GSM8K 5-shot (`n=1319`) `0.9742 ± 0.0044`** (`flex 0.9735`, `Δ=0.0` vs B1), Local suite `17/17`, real DSpark AL `3.0033` |
| Profiling (`Kineto` + `nsys`/`ncu` readiness) | M1's `dp2` idle tail eliminated (`dp0..dp3` uniformly `98.26%–98.65%` GPU busy); MoE Mega-GEMM `40.6%–49.3%`, Dense GEMM `27.1%–27.7%`, mHC `11.1%–12.6%`, Sparse MLA `8.0%–8.6%`. Unprivileged containerized `nsys 2026.3.2` CUDA-SW trace **QUALIFIED**; `ncu 2026.3.1` blocked by host `RmProfilingAdminOnly=1` (`ERR_NVGPUCTRPERM`) |
| Preservation & Isolation | Frozen `B1` (`baselines/local/`) preserved untouched (`9/9` SHA256 verified); Docker UUID allowlist + `uid=1002` + `--cap-drop=ALL` + watchdog; GPUs 0–3 released (`0 MiB`), protected GPUs 4–7 untouched, `/` free `162 GiB`, `preflight-readonly.sh` `PASS=26 FAIL=0` |

## M2.0B blockers & handoff

1. **DP4 all-rank hot patching is unsupported at the pinned RSIPod revision.** The kernel's two-phase commit runs in one engine-core gap; the frozen engine has four independent DP engine cores. A safe fix requires a cross-engine-core transaction coordinator (or integration with vLLM's DP pause protocol), which is outside the approved bounded-adapter scope.
2. **The control plane requires a bounded registration patch.** The frozen `DPEngineCoreProc` overrides the loop the upstream hook patches; the one-file patch starts the host but does not add DP coordination.
3. **Formal performance and full correctness were not run.** The Phase 3.3 early-stop gate failed before formal qualification; the 900 s diagnostic is `DIAGNOSTIC_NOT_FORMAL`.
4. **Owner decisions pending:** infrastructure selection (`RETAIN_NATIVE_VLLM` recommended), whether to fund upstream DP coordination, and the M2.1 scope/budget.
5. **M1.1 remains the performance/correctness reference:** B1A `3,411.44` AIPerf tok/s / `3,429.57` InferenceX tok/s, TTFT `1.958 s`, ITL `3.684 ms`, GSM8K `0.9742 ± 0.0044`, real AL `3.0033`, `16.9483` GPUh.

See `reports/M2.0B_RSIPOD_QUALIFICATION_REPORT.md`, `reports/m2.0b/RSIPOD_UPSTREAM_AUDIT.md`, `docs/m2.0b/HANDOFF_M2_1.md`, `reports/M1.1_BASELINE_ALIGNMENT_REPORT.md`, and `baselines/aligned/BASELINE_FREEZE.json`.

## Repository map

| Path | Contents |
|---|---|
| `AGENTS.md` | Primary entry point for any agent (Antigravity, Claude Code, future harnesses) |
| `CLAUDE.md` | Claude Code entry point (imports AGENTS.md) |
| `docs/RSI_PROTOCOL.md` | Baseline-first, correctness-first, candidate/attempt, measurement and rollback rules |
| `docs/OPTIMIZATION_BUDGET_POLICY.md` | Budget categories and proposed RSI-001 budgets (all PROPOSED; M0 = 0 GPU-hours) |
| `configs/campaigns/RSI-001.yaml` | Machine-readable campaign definition (M2.1 complete; standing publication policy) |
| `docs/m0/` | Environment, model, baseline audit, skill audit, isolation plan, M1 handoff |
| `baselines/inferencex/` | Frozen reference recipe, manifest, guarded launch/benchmark scripts |
| `baselines/aligned/` | Frozen B1A baseline (authoritative performance/correctness reference) |
| `baselines/rsipod/` | B1P namespace: RSIPod pin, environment lock, launch/benchmark scripts, compatibility patch |
| `reports/m2.0b/` | M2.0B per-phase evidence (upstream audit, compatibility, serving, DSpark, live patch, state, overhead, cost) |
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

Third-party skills retain their upstream licenses and commits; see `THIRD_PARTY_NOTICES.md` and `skills/SOURCES.yaml`. No model weights, container images or full upstream repositories are tracked in Git. Third-party-derived patches and staged evaluation files are attributed in `THIRD_PARTY_NOTICES.md` (Apache-2.0; license text at `LICENSES/Apache-2.0.txt`).

Project-authored content is © the repository owner. No outbound project-wide license has been selected yet; the owner should add a repo-root `LICENSE` before external reuse.
