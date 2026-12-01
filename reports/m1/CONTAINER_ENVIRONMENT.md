# M1 Container & Client Environment Report — RSI-001

> Date: 2026-12-01 (M1 Phase 2).
> Machine-readable manifest: `baselines/local/environment-manifest.yaml`.

## 1. Frozen InferenceX Container Verification

- **Reference Image:** `vllm/vllm-openai:cu134-nightly-40941f2c4ba96fba0a7e282a5355e89cd74d9ac5`
- **Index Digest:** `sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0`
- **Pulled `RepoDigests`:** Verified exact digest match; local Image ID `sha256:96d7782a16811b8f0b3ad1ca1c8f022b9798244c4c5a03db890d4553f80877ea`.
- **Platform:** `linux/amd64` (27.19 GB unpacked; root `/` has 195 GiB free post-pull).
- **Driver Compatibility:** Host NVIDIA Driver `580.159.03` matches the InferenceX run `41894132869` driver and initializes CUDA `13.4` inside the container on all 4 approved B200 GPUs.

## 2. Container Software Stack (Measured Inside Container)

| Component | Observed Version | InferenceX Run `41894132869` Reference | Match |
|---|---|---|---|
| Python | `3.12.3` | `3.12.3` | EXACT |
| vLLM | `0.33.0rc1.dev573+g40941f2c4.d20261103.cu134` | `0.33.0rc1.dev573+g40941f2c4` | EXACT |
| PyTorch | `2.16.0.dev20261009+cu134` | `2.16.0.dev20261009+cu134` | EXACT |
| CUDA / `nvcc` | `13.4` / `V13.4.92` | `13.4.1` / `13.4.92` | EXACT |
| NCCL | `2.30.7` (torch) / `2.32.3` (`nvidia-nccl-cu13`) | `2.30.7` | EXACT |
| Triton | `3.8.0+git3f6e4113` | — | Verified |
| FlashInfer | `0.7.2.post1` (+ SM100a JIT cache) | — | Verified |
| Transformers | `5.22.1` | — | Verified |
| `deep_ep` / `quack-kernels` | `2.0.0+local` / `0.6.5` | — | Verified |
| `DeepseekV41ForCausalLM` | Registered (`True`) | Required | EXACT |
| `vllm-router` | Not preinstalled in image | `0.1.14` (installed by InferenceX setup script) | Note below |

### Key CLI & Frontend Findings (Pre-Launch Audit)
1. **`--kv-cache-memory-bytes` vs `--kv-cache-memory`:** In this vLLM build, `FlexibleArgumentParser` binds `--kv-cache-memory-bytes` (whereas `--kv-cache-memory` is not a defined option string in `cli_args.py`). `baselines/local/launch.sh` uses `--kv-cache-memory-bytes 12884901888`.
2. **`--profiler-config`:** This vLLM build configures PyTorch profiling via `--profiler-config '{"profiler":"torch","torch_profiler_dir":"/results/profiles/torch_prof",...}'` rather than `VLLM_TORCH_PROFILER_DIR` env var; `/start_profile` and `/stop_profile` routes are present in both Python and Rust (`vllm-rs`) frontends.
3. **`vllm-router`:** The InferenceX setup script pip-installed `vllm-router==0.1.14` externally. Our frozen image does not preinstall it, and per disk/simplicity rules we use vLLM's built-in Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) DP4 coordinator unless DP4 serving requires an external router; this difference is explicitly recorded in `reports/m1/BASELINE_RECIPE_DIFF.md`.

## 3. Profiling Toolchain Availability

| Tool | Host | Pinned vLLM Container | Status for M1 Phase 8 |
|---|---|---|---|
| `nvcc` | Not installed | `/usr/local/cuda/bin/nvcc` (`13.4.92`) | Available |
| `nsys` | Not installed | Not installed (`command not found`) | `NOT_AVAILABLE_IN_FROZEN_IMAGE` |
| `ncu` | Not installed | Not installed (`command not found`) | `NOT_AVAILABLE_IN_FROZEN_IMAGE` |
| PyTorch / Kineto Profiler | N/A | Built into vLLM (`ProfilerConfig`, `/start_profile`, `/stop_profile`) | **PRIMARY SYSTEM PROFILER FOR M1** |

Per project rules, neither the host CUDA installation nor alternative large images are modified/pulled solely to obtain `nsys`/`ncu`.

## 4. Isolated CPU-Only Client Environments

1. **AgentX Benchmark Client (`.venv/agentx`):** Python `3.11.15`, `agentx-harness==1.0.14`, `datasets==5.2.0`, `transformers==5.24.1`.
2. **Evaluation Client (`.venv/lmeval`):** Python `3.12.3`, `lm-eval==0.4.9.2` pinned to InferenceX's exact `EleutherAI/lm-evaluation-harness` commit `b315ef3b05176acc9732bb7fdec116abe1ecc476`, plus InferenceX `gsm8k.yaml` and `lm_eval_sitecustomize.py` staged in `baselines/local/quality/tasks/`.
