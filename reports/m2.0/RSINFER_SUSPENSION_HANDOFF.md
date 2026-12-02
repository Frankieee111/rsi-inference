# RSInfer Campaign Suspension Handoff — RSI-001

> **Campaign:** `RSI-001` | **Suspended milestone:** `M2.0 — RSInfer Baseline Qualification and Framework Selection`
> **Campaign status:** `SUSPENDED_BY_OWNER`
> **Superseding milestone:** `M2.0B — RSIPod Integration, Compatibility and Overhead Qualification`
> **Date:** `2026-12-02` (UTC) | **M2.0B authorization start:** `2026-12-02T10:26:10Z`

---

## 1. Decision

The project owner has approved a change in experimental direction. The RSInfer qualification campaign is **suspended by owner decision**, not by an experimental failure.

The project direction changed because **RSIPod may preserve the existing optimized vLLM capabilities more faithfully**. RSInfer's audited DeepSeek V4.1 Flash-1017 implementation lacks DSpark speculative decoding support and differs substantially in inference architecture, benchmark compatibility, and model execution. RSIPod instead adds live-editing, hot-reload, execution verification, and rollback infrastructure around our already-qualified native vLLM engine.

No statement in this document should be read as a measured claim that RSInfer is slower. The M2.0 campaign never obtained GPU authorization, so it produced **no inference performance measurements** (`0.0 GPU-hours`).

**Prohibited after suspension:** do not resume RSInfer optimization, do not implement DSpark/MTP/long-context/API work in RSInfer, and do not resume RSInfer experiments automatically.

---

## 2. Pre-suspension state audit (2026-12-02T10:11Z–10:26Z)

| Check | Result | Evidence |
|---|---|---|
| RSInfer dependency installation active | **None** | No project-owned install process (`ps aux` marker scan) |
| Wheel builds / kernel compilation | **None** | No build processes; no project containers |
| Model-loading processes | **None** | GPUs 0–3 at `0 MiB`, `0%` utilization |
| RSInfer inference containers | **None** | `docker ps` shows only foreign k8s/production containers; `preflight-readonly.sh`: `no project-labelled containers running` |
| Benchmark clients / routers | **None** | No `agentx`, `aiperf`, `vllm-router`, or `rsinfer` processes |
| Project-owned watchdogs / detached children | **None** | `preflight-readonly.sh`: `no project-marked processes running` |
| GPU 0–3 availability | **Free** | `nvidia-smi`: `0 MiB`, `0%` on GPUs 0–3 |
| Protected GPUs 4–7 | **Untouched** | Production k8s KServe SGLang service observed read-only |
| Frozen B1A artifact integrity | **15/15 SHA256 verified** | `baselines/aligned/BASELINE_FREEZE.json::frozen_artifacts_sha256` |
| Read-only preflight | **PASS=26 FAIL=0 BLOCKED=0** | `scripts/preflight-readonly.sh` |

No graceful shutdown was required because no project-owned workload was running. Nothing belonging to another user, container, or production service was stopped, restarted, or reconfigured.

---

## 3. Preserved artifacts (do not delete)

| Path | What it preserves |
|---|---|
| `baselines/rsinfer/upstream-lock.yaml` | RSInfer upstream repository/commit/revision pin |
| `baselines/rsinfer/environment-lock.yaml` | Audited dependency and environment lock |
| `baselines/rsinfer/install.sh` | Audited CPU-only installation recipe (gated, never executed on GPU) |
| `reports/m2.0/RSINFER_UPSTREAM_AUDIT.md` | Full upstream source audit |
| `reports/m2.0/ENVIRONMENT_QUALIFICATION.md` | Dependency/image compatibility audit |
| `reports/m2.0/BENCHMARK_EQUIVALENCE_AUDIT.md` | Benchmark-compatibility findings |
| `reports/m2.0/framework-config-diff.yaml` | B1A vs RSInfer configuration diff |
| `experiments/m2.0/ledger.json` | Complete attempt/phase/budget ledger (status now `SUSPENDED_BY_OWNER`) |
| `runs/m2.0/upstream/RSInfer/` | Local read-only upstream checkout used by the audit (gitignored; not committed) |

The M2.0 ledger's `campaign_status` has been updated from `BLOCKED` to `SUSPENDED_BY_OWNER` with a pointer to this handoff. Its phase statuses and critical static findings are retained unchanged as historical evidence.

---

## 4. Reusable findings carried into M2.0B

These M2.0 CPU-only findings remain useful when auditing RSIPod and are not being discarded:

1. The frozen vLLM image is `vllm/vllm-openai@sha256:13e92fcd...` (vLLM `0.33.0rc1.dev573+g40941f2c4`, Python `3.12.3`, Torch `2.16.0.dev20261009+cu134`, CUDA `13.4`, NCCL `2.30.7`).
2. The frozen DS1017 checkpoint has `tokenizer_config.json` with `chat_template=False` and no `chat_template.jinja`; any integration requiring chat templates must use a read-only overlay, never modify the checkpoint.
3. The frozen B1A path is `AgentX → vllm-router==0.1.14 consistent_hash → vLLM DP4/EP4 worker` with Rust frontend (`VLLM_USE_RUST_FRONTEND=1`), V2 model runner, DSpark speculative decoding (`block` for correctness, `synthetic AL=3.51` for throughput), `max_model_len=1048576`, and `FULL_AND_PIECEWISE` CUDA graphs.
4. `ncu` hardware counters are blocked by host `RmProfilingAdminOnly=1`; `nsys` unprivileged CUDA-SW tracing is qualified.
5. The root filesystem had `161 GiB` free at M2.0B start; the `100 GiB` floor applies.

---

## 5. Handoff to M2.0B

M2.0B starts from the frozen B1A baseline (`cdfaa15`, tag `m1.1-baseline-alignment-v0.1.0`). The RSInfer campaign must not be resumed or scored. Its audit evidence is retained as a negative/neutral framework-selection data point: a candidate framework that could not preserve DSpark, benchmark semantics, or the frozen serving path within its approved scope.

The M2.0B campaign is recorded in:

- `experiments/m2.0b/ledger.json`
- `configs/local/m2_0b_resources.local.yaml` (gitignored; real UUIDs/paths)
- `reports/M2.0B_RSIPOD_QUALIFICATION_REPORT.md` (final)
