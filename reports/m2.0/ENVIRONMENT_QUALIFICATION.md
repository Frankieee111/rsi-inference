# M2.0 Phase 1 — RSInfer Environment Qualification & Script Safety Audit

> **Campaign:** `RSI-001` | **Milestone:** `M2.0` | **Date:** `2026-12-02`
> **Phase Status:** `CPU_ONLY_AUDITED` (`runtime GPU build/launch BLOCKED pending M2.0 GPU authorization & budget approval`)
> **Install Script:** [`baselines/rsinfer/install.sh`](../../baselines/rsinfer/install.sh) | **Lock File:** [`baselines/rsinfer/environment-lock.yaml`](../../baselines/rsinfer/environment-lock.yaml)

---

## 1. Environment Strategy: Frozen Base Reuse + Isolated Python Overlay

To avoid pulling or building a redundant 27–39 GiB container image (host `/` currently has `162 GiB` free, with a `100 GiB` safety floor) and to keep the frozen B1A `vllm/vllm-openai` image (`sha256:13e92fcd...`) completely immutable, RSInfer uses an **isolated `--system-site-packages` venv overlay** (`runs/m2.0/rsinfer-venv`, bind-mounted at `/opt/rsinfer-venv` inside RSInfer containers).

### Why a `--system-site-packages` venv (instead of `pip install --target` + `PYTHONPATH`)?
Source inspection of `engine/core/nodeagent/agent.py:82-97` (`child_env()`) revealed that RSInfer's `NodeAgent` **explicitly strips `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP`, and `PYTHONUSERBASE`** before spawning `frontend`, `sched`, and `worker` child processes (resetting `PYTHONPATH` solely to the materialized unit snapshot directory). Therefore, packages installed via `pip install --target` + `PYTHONPATH` are **invisible to engine workers** (also documented in `deploy/README.md`). Spawning RSInfer via `/opt/rsinfer-venv/bin/python` causes `NodeAgent` (`self.python = sys.executable`) to launch all child processes with the venv interpreter, preserving `pyvenv.cfg` overlay imports cleanly while keeping B1A containers untouched.

---

## 2. Dependency Audit (0-GPU `runc` Container Inspection)

Both existing local images were inspected strictly with `--runtime=runc -e NVIDIA_VISIBLE_DEVICES=void --cap-drop=ALL --security-opt=no-new-privileges` (no `--gpus` flag, verified `/dev/nvidia*` and `libcuda.so.1` absent):

| Component | RSInfer Requirement (`master` @ `fd37e721` + DS1017) | Frozen vLLM Image (`sha256:13e92fcd...`) | Local `<internal-registry>/llm/sglang-admin:v0.5.23` | Planned Action in `install.sh` |
|---|---|---|---|---|
| **Python** | `>=3.12` | `3.12.3` (`venv` & `uv` present) | `3.12.16` | Reuse `3.12.3` |
| **PyTorch** | `2.11+` (`2.13.0+cu132` in DeepInfer doc) | `2.16.0.dev20261009+cu134` | `2.14.1+cu130` | Reuse base Torch `2.16` |
| **CUDA / nvcc** | `>=13.1` for FlashMLA (`13.2` in doc) | `13.4.1` (`nvcc 13.4.92`) | `13.0` (`nvcc 13.0.88`) | Reuse CUDA `13.4` (`sm_100a`) |
| **NCCL** | `2.32.3` (`nvidia-nccl-cu13`) | `2.32.3` (`nvidia-nccl-cu13`) | `2.30.7` | **EXACT MATCH** in base |
| **msgspec / pyzmq** | `>=0.19` (`0.22.0`) / `>=26` (`27.3.0`) | `0.22.0` / `27.2.0` | `0.22.0` / `27.2.0` | Reuse base |
| **transformers / safetensors** | `5.22.1` / `0.8.0` | `5.22.1` / `0.8.0` | `5.19.0` / `0.8.0` | **EXACT MATCH** in base |
| **fastapi / uvicorn / jinja2** | `>=0.115` / `>=0.30` / `>=3.1` | `0.136.3` / `0.54.0` / `3.1.6` | `0.162.0` / `0.54.0` / `3.0.4` | Reuse base |
| **triton** | `3.6.0+` | `3.8.0+git3f6e4113` | `3.8.0` | Reuse base |
| **deep_ep** | Optional (`ds.engram_fetch@1` fallback) | `2.0.0+local` | `sgl-deep-ep 0.1.2.post1` | Reuse base |
| **tilelang** | `0.1.15` (DeepInfer doc; base has `0.1.12`) | `0.1.12` | `0.1.12` | Install `0.1.15` in overlay (`--no-deps`) |
| **tile-kernels** | `2.1.0` (`tile_kernels`) | **MISSING** | **MISSING** | Install `tile-kernels==2.1.0` in overlay |
| **deep_gemm** | DeepInfer `1fc9c669` (`mega_mhc`, `fp8_fp4_mega_moe`, `SymmBuffer`) | **MISSING** | `sgl-deep-gemm 0.2.3.post2` (Torch 2.14 ABI) | Build `DeepGEMM@1fc9c669` against base Torch 2.16 in 0-GPU container |
| **flash_mla** | DeepInfer `2e5429fc` (`fused_norm_rope_attn_rope_cast`) | **MISSING** | `sgl-flash-mla 1.0.0` (Torch 2.14 ABI) | Build `FlashMLA@2e5429fc` against base Torch 2.16 in 0-GPU container |
| **deep_select** | DeepInfer `bfa4507d` | **MISSING** | **MISSING** | Build `DeepSelect@bfa4507d` against base Torch 2.16 in 0-GPU container |

> **Why not reuse `sglang-admin` directly?** `sglang-admin` uses `CUDA 13.0` (`nvcc` below FlashMLA's `>=13.1` requirement), `Torch 2.14.1` (ABI mismatch with our `2.16` base), and still lacks `tile_kernels` and `deep_select`. Building `DeepGEMM`, `FlashMLA`, and `DeepSelect` from DeepInfer `a679bb8`'s pinned commits inside the 0-GPU `vllm-openai` base image guarantees ABI alignment with `Torch 2.16` + `CUDA 13.4` + `NCCL 2.32.3`.

---

## 3. Upstream Launch & Management Script Safety Audit

Audited `deploy/serve_ds1017.sh`, `deploy/rsinfer.py`, `deploy/models/ds1017.py`, `engine/core/nodeagent/agent.py`, and `engine/core/supervisor/supervisor.py` against all 7 project isolation rules:

| Safety Requirement | Upstream Behaviour Audited | Compliance / Wrapper Control Required |
|---|---|---|
| **1. Never touch protected GPUs 4–7** | `deploy/serve_ds1017.sh` defaults `--gpus 0,1,2,3`, and `NodeAgent.child_env()` sets `CUDA_VISIBLE_DEVICES` per rank (`0..3`). | **MUST run inside project Docker UUID allowlist container** (`--gpus "device=<4 approved UUIDs>"`, `--user`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`). Inside that container, physical GPUs 0–3 map to container indices `0,1,2,3`, and `/dev/nvidia4..7` do not exist. |
| **2. Never kill unrelated processes** | `deploy/rsinfer.py:132-160,388-415` (`engine_processes` & `cmd_stop`) scans `/proc/<pid>/cmdline` and matches **only** `core.control serve --state-dir <run>/control` or `core.nodeagent`/`unit.runtime.host` with args under `<run>/host-a/`. Foreground mode sets `PR_SET_PDEATHSIG=SIGTERM`; `NodeAgent` sets `PR_SET_PDEATHSIG=SIGKILL`. | **SAFE** when scoped to an isolated `--run` directory inside container PID namespace. Note: `cmd_stop` can take up to `--timeout` (`60 s`) before `SIGKILL`. |
| **3. Never stop existing production services** | No `docker`, `kubectl`, `systemctl`, or `pkill` calls exist anywhere in `deploy/` or `engine/`. | **SAFE**. |
| **4. Never bind production ports** | `serve_ds1017.sh` defaults `HOST=127.0.0.1`, `PORT=8000`; `rsinfer.py` binds `control_host=127.0.0.1` (ephemeral ZMQ port unless fixed). | **WRAPPER REQUIRED:** Project launch wrapper must enforce `--host 127.0.0.1 --port 30001` (or `30000..30100` approved range) and container `-p 127.0.0.1:<port>:<port>`. |
| **5. Never write to original model directory** | `models.ds1017` opens safetensors read-only; `layers.ds1017/unit.py:1616-1631` checks for `engram_token_map.json` and, if absent, calls `compressed_token_map()` **in memory** without writing to disk. | **SAFE** (plus enforced by Docker `-v <MODEL_DIR>:/models/dsv41flash:ro`). |
| **6. Never auto-download model weights** | `AutoTokenizer.from_pretrained(..., local_files_only=True)` in `engine/frontend/tokenizer/unit.py:49`; `models.ds1017` reads local `config.json` and `*.safetensors` only. | **SAFE** (plus enforced by `-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1`). |
| **7. Never bypass project watchdog** | RSInfer has no built-in deadline watchdog. | **WRAPPER REQUIRED:** Reuse `scripts/m1_1_watchdog.sh`-style independent deadline watchdog checking cutoff epoch before launch and terminating container at `T-30 min`. |

---

## 4. Current Qualification Status

- **CPU-only audit & install recipe (`baselines/rsinfer/install.sh`):** `COMPLETE` (`bash -n` verified, `RSI_M2_0_APPROVED=1` gated).
- **Installation wall-clock / disk measurement & `serve_ds1017.sh --dry-run` runtime check:** **`BLOCKED`** — awaiting explicit M2.0 GPU authorization window and budget approval (`0.0 GPUh` spent).
