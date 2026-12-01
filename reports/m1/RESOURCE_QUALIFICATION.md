# M1 Resource Preflight and Isolation Qualification — RSI-001

> Date: 2026-12-01 (M1 Phase 1).
> Status: **QUALIFIED** (`PASS=26 FAIL=0 BLOCKED=0`, device-level isolation & deadline watchdog runtime-verified).

## 1. Authorization Window & Budget Envelope

| Item | Value |
|---|---|
| Approved Physical GPUs | `0, 1, 2, 3` (4× NVIDIA B200 SXM, NUMA Node 0, NV18 NVLink mesh) |
| Protected Physical GPUs | `4, 5, 6, 7` (4× NVIDIA B200 SXM, NUMA Node 1, production KServe predictor) |
| Hard Authorization Deadline | `2026-12-02T01:15:00Z` (`2026-12-02T09:15:00+08:00`) |
| Mandatory 30-Min Cleanup Cutoff | `2026-12-02T00:45:00Z` (`2026-12-02T08:45:00+08:00`, epoch `1796172300`) |
| Preferred GPU Budget | 28.0 GPU-hours (7.0 wall-clock hours on 4 GPUs) |
| Absolute Authorization Ceiling | 48.0 GPU-hours (subject to remaining window before cutoff) |
| Persistent Budget Ledger | `runs/m1/budget_ledger.json` (gitignored) |
| Local Resource Manifest | `configs/local/m1_resources.local.yaml` & `configs/local/resources.yaml` (gitignored) |

## 2. Host Preflight & Topology

Executed `bash scripts/preflight-readonly.sh` on `2026-12-01`:
- **Result:** `PASS=26 FAIL=0 BLOCKED=0 (report_only=0)`.
- **Approved GPUs (0–3):** All 4 verified free (`0 MiB` used, `0%` utilization, `0` compute apps).
- **Protected GPUs (4–7):** Observed read-only (`177,787–178,105 MiB` used per GPU by production workload); never touched or signaled.
- **CPU / NUMA:** 2× AMD EPYC 9755 (512 logical CPUs total); NUMA 0 affinity `0-127,256-383` hosts physical GPUs 0–3; project container `--cpuset-cpus=0-31`.
- **Host DRAM:** 1.5 TiB total, ~1,420 GiB available; project container limit `--memory=256g --memory-swap=256g --shm-size=64g`.
- **Storage (`/` and Docker root):** `3.4 TB` NVMe ext4 (`/dev/nvme2n1p3`), `223 GiB` free before image pull, `195 GiB` free after pulling pinned vLLM image (`>= 100 GiB` safety floor satisfied).
- **Project Port Range:** `30000–30100` free; M1 service bound to loopback `127.0.0.1:30001`.
- **Existing Model (`model://deepseek-v4.1-flash-1017`):** Verified read-only access to 48 safetensors shards, `config.json`, `model.safetensors.index.json`, `tokenizer.json`, `tokenizer_config.json`, and `encoding/`.

## 3. Device-Level GPU Isolation Verification

Executed non-root, capability-dropped container `rsi-001-iso-env-check` against pinned image `vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0`:
- **Flags:** `--gpus "\"device=<4 approved UUIDs>\""`, `--user $(id -u):$(id -g)`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--restart=no`, `--cpuset-cpus=0-31`, `--memory=256g`, `-v ${RSI_MODEL_PATH}:/models/dsv41flash:ro`, labels `org.rsi-inference.campaign=RSI-001` & `org.rsi-inference.owner=<user>`.
  - *Implementation note:* Docker CLI requires inner escaped quotes around multi-UUID `--gpus` (`"\"device=UUID0,UUID1,UUID2,UUID3\""`); unquoted `device=UUID0,UUID1,...` fails Docker's CSV parser (`launch-reference.sh` had unquoted syntax; `baselines/local/launch.sh` uses the verified quoted form).
- **Observed `id` inside container:** non-root (`uid=1002 gid=1002`).
- **Observed `nvidia-smi -L` inside container:** Exactly 4 `NVIDIA B200` devices (container indices `0–3`), matching the 4 approved UUIDs stored in `configs/local/m1_resources.local.yaml`; **zero protected UUIDs visible**.
- **Observed `/dev/nvidia*` inside container:** `/dev/nvidia0`–`/dev/nvidia3`, `/dev/nvidiactl`, `/dev/nvidia-modeset`, `/dev/nvidia-uvm`, `/dev/nvidia-uvm-tools`. **`/dev/nvidia4`–`/dev/nvidia7` absent**.
- **Model mount enforcement:** `touch /models/dsv41flash/.rw_test` failed with `Read-only file system` (`RO_ENFORCED`).

## 4. Deadline Watchdog & Safe Cleanup Verification

- **Script:** `scripts/m1_watchdog.sh` — monitors UTC epoch against `--deadline-epoch` and root `/` free GiB against `--disk-floor-gib 95`; stops/removes **only** containers matching `--filter label=org.rsi-inference.campaign=RSI-001` (never `killall` or `pkill python`).
- **Live Test (`rsi-001-wd-test`):** Launched detached container labeled `org.rsi-inference.campaign=RSI-001` and `org.rsi-inference.test=watchdog-verify` with `--restart=no`. Watchdog triggered at `DEADLINE_REACHED` (+6 s), executed `docker stop -t 30` + `docker rm -f` on `rsi-001-wd-test` only, logged removal to `runs/m1/watchdog_test.log`, and exited cleanly (`0` matching test containers remaining).
- **Protected GPUs 4–7 post-test check:** Memory usage (`177,787–178,105 MiB`) and utilization (`98%`) unchanged.
- **Persistent M1 Watchdog:** Started detached with `--deadline-epoch 1796172300` (`2026-12-02T00:45:00Z`), `--interval 30`, logging to `logs/m1/watchdog.log`.

## 5. Qualification Verdict

All Phase 1 safety gates (`M1-G02`, `M1-G03`, `M1-G04`, `M1-G05`, `M1-G06`, `M1-G07`, `M1-G08`) are **PASS**. Proceeding to Phase 2/3 environment & prompt-encoding alignment.
