# M1 Baseline Recipe Diff (InferenceX B0 vs Local B1) — RSI-001

> Date: 2026-12-01 (M1 Phase 4).
> B0 Source: `baselines/inferencex/manifest.yaml` (InferenceX Run `41894132869`, commit `becc63b5`).
> B1 Source: `baselines/local/manifest.yaml`.

## 1. Field-by-Field Classification

| Dimension | InferenceX B0 | Local B1 | Classification | Impact on Comparability |
|---|---|---|---|---|
| **GPU Model & Count** | 4× NVIDIA B200 | 4× NVIDIA B200 (physical 0–3, NUMA 0) | `IDENTICAL` | Same GPU architecture & count; shared-node NVLink co-tenant possible |
| **NVIDIA Driver** | `580.159.03` | `580.159.03` | `IDENTICAL` | Exact match |
| **Container Image & Digest** | `vllm/vllm-openai:cu134-nightly-40941f2c…@sha256:13e92fcd…` | Same immutable digest (`sha256:13e92fcd…`) | `IDENTICAL` | Exact binary stack (`vllm 0.33.0rc1.dev573`, `torch 2.16`, CUDA `13.4`) |
| **Model Checkpoint** | `DeepSeek-V4.1-Flash` base @ `314113f8…` | `DeepSeek-V4.1-Flash-1017` @ `1bae0e1…` | `DIFFERENT_REQUIRED` | 48/48 weight shards differ (identical config/quant/tokenizer); B1 cannot be `STRICT_REPRODUCTION` |
| **Model Loading Mode** | Online HF snapshot | Read-only bind mount (`:ro`), `HF_HUB_OFFLINE=1` | `DIFFERENT_REQUIRED` | Prohibits weight downloads; zero runtime performance impact after load |
| **Device Isolation** | `CUDA_VISIBLE_DEVICES=0,1,2,3` (placement) | `--gpus '"device=<4 UUIDs>"'`, non-root, `--cap-drop=ALL`, `no-new-privileges` | `DIFFERENT_REQUIRED` | Mandatory multi-tenant safety; exposes exact same 4 GPUs |
| **Host CPU / DRAM Limits** | `192` CPUs, `dram-utilization: 0.8` (host spec unknown) | `--cpuset-cpus=0-31`, `--memory=256g`, `--shm-size=64g` | `DIFFERENT_RESOURCE_CONSTRAINT` | Bounded to NUMA 0 and 256 GiB DRAM; Engram is GPU-resident (`cpu_offload=false`) |
| **Parallelism** | `TP1 / DP4 / EP4`, DP-attn, `cumem`, `ep-weight-filter` | Identical | `IDENTICAL` | Exact match |
| **Attention / MoE / Engram** | `FLASHMLA_MEGA_ATTN_DSV41`, `mxfp4` indexer, `deep_gemm_mega_moe`, `deep_select`, `engram` across DP | Identical | `IDENTICAL` | Exact match |
| **KV Cache Memory Flag** | `kv-cache-memory: 12884901888` (YAML key) | `--kv-cache-memory-bytes 12884901888` | `DIFFERENT_REQUIRED` | CLI option name in vLLM `0.33.0rc1.dev573` is `--kv-cache-memory-bytes` |
| **CUDA Graph & Scheduler** | `VLLM_COMPILE`, `FULL_AND_PIECEWISE`, capture sizes up to 8190, `max-num-seqs 128`, `max-num-batched-tokens 32768`, `prefill-schedule-interval 96`, `long-prefill-token-threshold 3072` | Identical | `IDENTICAL` | Exact match |
| **Frontend / Router** | `vllm-router==0.1.14` (`consistent_hash`) | vLLM internal Rust frontend (`VLLM_USE_RUST_FRONTEND=1`) DP4 coordinator | `DIFFERENT_REQUIRED` | `vllm-router` is not installed in image; internal Rust frontend DP4 routing may differ slightly in cache affinity across DP ranks |
| **Speculative Decoding (Throughput)** | DSpark 5, `synthetic`, `synthetic_acceptance_length=3.51` | Identical for Phase 7 throughput (`block` for Phase 6 eval) | `IDENTICAL` | Exact dual-mode separation |
| **Prompt Encoding** | `deepseek_v41` + base Jinja (`314113f8`) | `deepseek_v41` (built from `encoding.py`) | `IDENTICAL` | Verified byte-identical on serving path (`test_prompt_encoding.py`) |
| **Benchmark Workload & Harness** | `agentx-harness 1.0.14`, `semianalysis_cc_traces_weka_062126`, C=66, 3600s | Identical (`agentx-harness==1.0.14`, rev `23f152f6`, C=66, 3600s) | `IDENTICAL` | Exact match |
| **Prefix Caching Default** | Default at `40941f2c` | Same image default | `IDENTICAL` | Same commit default; explicitly reset via `/reset_prefix_cache` between runs |
| **P99 Latency Metrics** | Not exposed on public B0 row | Captured from AIPerf raw artifacts | `UNKNOWN` (on B0) | B1 records full P50/P90/P95/P99 |
| **SGLang C=256 Secondary** | HiCache ~858 GiB DRAM | Deferred | `NOT_APPLICABLE` | Exceeds 256 GiB DRAM budget |

## 2. Preliminary Reproduction Classification

Because all 48 weight shards differ (`DeepSeek-V4.1-Flash-1017` vs base) and the frontend uses vLLM's internal Rust DP4 coordinator instead of external `vllm-router`, B1 is classified as **`APPROXIMATE_REPRODUCTION`** (or **`LOCAL_BASELINE`** if throughput/stability diverges significantly). No optimization changes were applied.
