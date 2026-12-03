# M2.1 Phase 0 — Campaign Initialization and Preflight Report

> **Campaign:** `RSI-001` | **Milestone:** `M2.1 — Native vLLM Autonomous Framework and Kernel Optimization`
> **Date (UTC):** `2026-12-02T14:13:04Z`
> **Infrastructure Selection:** `RETAIN_NATIVE_VLLM` (`rsinfer`: `SUSPENDED_BY_OWNER`; `rsipod`: `NOT_SELECTED`)

---

## 1. Standing 48-Hour GPU Authorization & Isolation

- **Policy:** `STANDING_FRESH_48H_GPU_WINDOW` (approved GPUs `0, 1, 2, 3`; protected GPUs `4, 5, 6, 7`).
- **Start (UTC):** `2026-12-02T14:13:04Z`
- **Expiration (UTC):** `2026-12-04T14:13:04Z`
- **Mandatory Cleanup Cutoff (UTC, 30-min reserve):** `2026-12-04T13:43:04Z` (`epoch=1796391784`)
- **Live Local Config:** `configs/local/m2_1_resources.local.yaml` (gitignored)
- **Independent Watchdog:** `scripts/m1_watchdog.sh` running with `--deadline-epoch 1796391784 --disk-floor-gib 100 --label-filter org.rsi-inference.milestone=M2.1` (`runs/m2.1/watchdog.pid`, `logs/m2.1/watchdog.log`).

## 2. Preflight & Safety Verification

| # | Check | Observed Result | Status |
|---|---|---|---|
| 1 | Physical GPU 0–3 availability | `0 MiB`, `0%` utilization across GPUs 0–3 | **PASS** |
| 2 | Physical GPU 4–7 protection | Observed read-only (`177,789–178,111 MiB`, `100%` prod k8s SGLang); untouched | **PASS** |
| 3 | Previous RSInfer/RSIPod services | `0` project containers, `0` RSInfer/RSIPod processes | **PASS** |
| 4 | Project detached processes / ports | `0` stale project procs; ports `30000–30100` free | **PASS** |
| 5 | Frozen B1 & B1A baseline hashes | B1 `9/9` SHA256 verified; B1A `15/15` SHA256 verified | **PASS** |
| 6 | Model checkpoint (`1017` @ `1bae0e10...`) | Directory readable, `48` safetensors shards, metadata intact (`0` downloads) | **PASS** |
| 7 | Frozen vLLM image | `vllm/vllm-openai@sha256:13e92fcd...` present (`vllm 0.33.0rc1.dev573+g40941f2c4`, `nvcc 13.4`, `ninja`) | **PASS** |
| 8 | Router dependencies | `.venv/vllm-router/bin/vllm-router` (`0.1.14`) ready | **PASS** |
| 9 | Benchmark & evaluator dependencies | `.venv/agentx/bin/agentx` and `.venv/lmeval/bin/lm_eval` ready | **PASS** |
| 10 | Host memory | `1,417 GiB` available >= `256 GiB` limit | **PASS** |
| 11 | Storage safety & discrepancy reconciliation | `139 GiB` free on `/` (see §3 below) | **PASS (>= 100 GiB floor)** |
| 12 | GPU-hour accounting | `experiments/m2.1/budget_ledger.json` & `resource_ledger.json` initialized (`0.0 / 120.0 pref / 160.0 hard`, `32.0` reserved) | **PASS** |
| 13 | Independent deadline protection | Watchdog active at `--disk-floor-gib 100` and cutoff `2026-12-04T13:43:04Z` | **PASS** |
| 14 | Git provenance | Branch `main` at `cc25f75` (ahead 2 of `origin/main`, tag `m2.0b-rsipod-qualification-v0.1.0` preserved) | **PASS** |
| 15 | Profiling tools & skills | `nsys 2026.3.2` / `ncu 2026.3.1` at `$NVIDIA_PROFILER_ROOT`; 16 skills indexed in `skills/SOURCES.yaml` | **PASS** |

## 3. Storage Discrepancy Reconciliation (`139 GiB` vs `150 GiB` vs `100 GiB`)

- Legacy `scripts/preflight-readonly.sh` reads `configs/local/resources.yaml` (`disk_budget_gib_proposed: 150` from M0/M1) and therefore logs `[FAIL] disk free 139 GiB < budget 150 GiB` (`PASS=24 FAIL=1`).
- Per `AGENTS.md` and `M2.1_Native_vLLM_RSI.md §5.1 / Phase 0`: `150 GiB` is treated as a **planning warning threshold** and **`100 GiB`** is the **mandatory absolute minimum** root filesystem free space for M2.1.
- Observed free space is **`139 GiB`** (`39 GiB` margin above the `100 GiB` hard floor).
- **Storage budget estimate for M2.1:**
  - Editable vLLM + FlashInfer/kernel source worktrees: `~0.6–1.0 GiB`
  - Incremental build artifacts & isolated JIT caches: `~1.5–4.0 GiB`
  - Targeted Kineto / `nsys` traces (compact captures): `~1.0–2.5 GiB`
  - Benchmark artifacts & quality outputs: `~2.0–4.0 GiB`
  - **Total expected M2.1 transient + retained footprint:** `~5–11 GiB`, keeping `/` well above `125 GiB` free throughout the campaign (and `runs/m2.1` temp scratch can be pruned after retaining required evidence).
