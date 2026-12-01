# InferenceX Baseline Audit — B200 4×DeepSeek V4.1 Flash

> Audit date: 2026-12-01. Read-only audit of public sources. No GPU work, no model download, no benchmark execution.
> Primary evidence: InferenceX public dashboard API, GitHub Actions metadata and artifacts, the InferenceX repository at the run commits, and the Hugging Face API.

## 1. Executive summary

As of 2026-12-01 the current dashboard snapshot exposes **two** B200 AgentX (agentic trace-replay) runs for DeepSeek V4.1 Flash on the audited image digests, totalling 22 latest-snapshot rows. The API also carries older image-generation rows (47 B200 dsv41flash agentic rows across generations), so rows must not be treated as a 1:1 rendering of the audited recipe:

| Framework | Run | Date (dashboard) | 4-GPU points | Best 4-GPU output throughput |
|---|---|---|---|---|
| vLLM | [41894132869](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/41894132869) | created 2026-11-04; snapshot 2026-11-05 | TP4 c4/10/16/24; DP4+EP4+DP-attn c66 | **3 419.10 tok/s** (c66) |
| SGLang | [42416000043](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/42416000043) | created 2026-11-07; snapshot 2026-11-09 | TP4 c1/4/8; TP4+EP4 c16/24; DP4+EP4+DP-attn+HiCache c48–256 | **10 210.90 tok/s** (c256) |

Both runs completed successfully, have traceable image digests, recipe fingerprints, and evaluation evidence (GSM8K). The SGLang run is the latest B200 data; the vLLM run is the latest vLLM B200 data. A run-evidence ledger covering all 17 successful B200 4-GPU AgentX runs since 2026-09-11 was reconstructed from GitHub metadata; the dashboard exposes only the two latest curve snapshots. For the current vLLM run, `bmk_*` artifacts for all five points match the dashboard rows exactly (max absolute difference 0.0).

**Critical finding:** both runs used the base checkpoint `deepseek-ai/DeepSeek-V4.1-Flash` at HF snapshot **`314113f8a7dadb388215396ba5fbee2c610a04d6`**, confirmed in the runs' server logs. The local checkpoint is `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1…`; **all 48 weight shards differ** (identical config/tokenizer/index). Therefore a local run is an **approximate reproduction**, not a strict one.

**Recommendation:**
- **Primary target:** vLLM B200 4-GPU DP4/EP4/DP-attn, concurrency 66 — clean, no KV offload, complete recipe, rich kernel surface.
- **Secondary target:** SGLang B200 4-GPU DP4/EP4/DP-attn, concurrency 256 — highest published 4-GPU throughput, but depends on DRAM KV offload (HiCache).
- **M1 strategy:** reproduce the primary **recipe** on the local 1017 weights, freeze a **local baseline**, and show the published base-checkpoint number as an external reference only.

## 2. Method and sources

- Dashboard API: `https://inferencex.semianalysis.com/api/v1/benchmarks?model=deepseek-v4.1-flash` (245 rows across hardware; 22 B200 AgentX rows).
- Workflow metadata: `https://inferencex.semianalysis.com/api/v1/workflow-info?date=YYYY-MM-DD` for run dates 2026-11-05 and 2026-11-09.
- Evaluations: `https://inferencex.semianalysis.com/api/v1/evaluations?model=deepseek-v4.1-flash` (GSM8K rows).
- Recipe source: InferenceX repository at each run's head SHA:
  - vLLM run head `becc63b53de7eb8e4a68aa226305875ec52aa3d8`
  - SGLang run head `cf4008c76c86feff67f95a49f5e44fa32b3cb4f5`
  - Current main at audit `8cda79a16d9e00778f2cf808d5225c3051a652ff` (config blocks for these keys match the run heads).
- Checkpoint evidence: HF API + server-log artifacts (see §6).
- Recipe paths:
  - `inferencex-e2e/configs/nvidia-master.yaml` (keys `dsv41flash-fp4-b200-vllm-agentic-dspark`, `dsv41flash-fp4-b200-sglang-agentic-dspark`)
  - `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/b200-fp4-mtp/agentic.yaml`
  - `inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/sglang/b200-fp4-mtp/agentic.yaml`

## 3. Published 4-GPU curves

### 3.1 vLLM (run 41894132869, 2026-11-05)

| Conc | Parallelism | Output tok/s | Mean TTFT (s) | Mean TPOT (s) | Dashboard row |
|---:|---|---:|---:|---:|---|
| 4 | TP4 EP1 | 271.35 | 0.9008 | 0.00160 | 447337 |
| 10 | TP4 EP1 | 556.76 | 0.7479 | 0.00176 | 447334 |
| 16 | TP4 EP1 | 754.40 | 0.9216 | 0.00204 | 447335 |
| 24 | TP4 EP1 | 1 099.22 | 1.8105 | 0.00234 | 447336 |
| 66 | DP4 EP4 DP-attn | 3 419.10 | 1.9891 | 0.00370 | 447338 |

### 3.2 SGLang (run 42416000043, 2026-11-09)

| Conc | Parallelism | Output tok/s | Mean TTFT (s) | Mean TPOT (s) |
|---:|---|---:|---:|---:|
| 1 | TP4 EP1 | 187.51 | 0.5459 | 0.00141 |
| 4 | TP4 EP1 | 275.82 | 0.5578 | 0.00154 |
| 8 | TP4 EP1 | 463.68 | 0.5692 | 0.00163 |
| 16 | TP4 EP4 | 739.88 | 1.2631 | 0.00180 |
| 24 | TP4 EP4 | 1 079.01 | 2.1582 | 0.00212 |
| 48 | DP4 EP4 DP-attn + HiCache | 2 284.39 | 1.3044 | 0.00322 |
| 64 | DP4 EP4 DP-attn + HiCache | 3 362.81 | 1.2408 | 0.00369 |
| 96 | DP4 EP4 DP-attn + HiCache | 4 696.59 | 1.0982 | 0.00427 |
| 128 | DP4 EP4 DP-attn + HiCache | 5 884.45 | 1.0685 | 0.00491 |
| 192 | DP4 EP4 DP-attn + HiCache | 8 026.31 | 1.3106 | 0.00584 |
| 256 | DP4 EP4 DP-attn + HiCache | 10 210.90 | 1.5167 | 0.00791 |

All points use the uncapped AgentX trace corpus and ~3 600 s measured duration (observed 3 623–3 629 s).

## 4. Primary target recipe (vLLM, c66)

### 4.1 Identity and evidence

| Field | Value |
|---|---|
| InferenceX config key | `dsv41flash-fp4-b200-vllm-agentic-dspark` |
| Search-space point | `zip_override_dep4` (4 GPUs, DP4/EP4, DP attention) |
| Run | GitHub Actions `41894132869`, attempt 1, conclusion success |
| Run created / benchmark start | 2026-11-04T19:09:03Z / 2026-11-05T21:54:01Z |
| Dashboard snapshot date | 2026-11-05 |
| InferenceX head SHA | `becc63b53de7eb8e4a68aa226305875ec52aa3d8` |
| Model id | `deepseek-ai/DeepSeek-V4.1-Flash` (no revision pin) |
| Effective checkpoint | `314113f8a7dadb388215396ba5fbee2c610a04d6` (verified in logs) |
| Framework | vLLM (`v0.33.0rc1.dev573+g40941f2c4` per log) |
| Container | `vllm/vllm-openai:cu134-nightly-40941f2c4ba96fba0a7e282a5355e89cd74d9ac5` |
| Index digest | `sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0` |
| amd64 manifest digest | `sha256:d2a073f6b4da63907c8374313f66407798035649cc4b574287df6d20050753c6` (from the run changelog) |
| CUDA | 13.4.1 (CUDA_VERSION; nvcc 13.4.92), observed in run artifacts |
| Driver | 580.159.03 (observed; matches the local host) |
| Framework build | vLLM `0.33.0rc1.dev573+g40941f2c4`, torch `2.16.0.dev20261009+cu134`, Python 3.12.3, NCCL 2.30.7 |
| GPU count | 4 (single node) |
| Dashboard rows | 447338 (c66), 447337, 447334, 447335, 447336 |

### 4.2 Launch configuration

- Parallelism: tensor-parallel 1, data-parallel 4, expert-parallel 4, PP 1, DP attention on, cuMem allocator on, EP weight filter on. The dashboard normalizes this to `decode_tp=4, decode_ep=4`.
- `gpu-memory-utilization 0.93`; per-rank KV cache memory 12 884 901 888 B (12 GiB); `kv-cache-dtype fp8`; no KV offload.
- `max-model-len 1048576`; `max-num-seqs 128`; `max-num-batched-tokens 32768`; `prefill-schedule-interval 96`; `long-prefill-token-threshold 3072`.
- Attention backend `FLASHMLA_MEGA_ATTN_DSV41`, `indexer_kv_dtype=mxfp4`, `indexer_sparse_logits=true`, `sparse_mla_prefill_workspace_factor=4`.
- MoE backend `deep_gemm_mega_moe`; sparse indexer Top-K backend `deep_select`; FlashInfer autotune on.
- Engram: `{"cpu_offload":false,"embedding_across_dp":true}` (no host offload at this point).
- Compilation: `VLLM_COMPILE`, `FULL_AND_PIECEWISE` CUDA graphs, max capture size 8190, capture sizes including decoder replay sizes; DSpark verification block is 6 tokens, so capture sizes are multiples of 6.
- Speculative decoding: DSpark, 5 draft tokens, probabilistic drafting, adaptive verification off. **Throughput runs rewrite the config to `rejection_sample_method=synthetic` with `synthetic_acceptance_length=3.51`**; eval-only runs use `rejection_sample_method=block` and real verification. The AL gate is report-only (80 SPEED-Bench Qualitative coding prompts, conc 64, golden 3.51, within 5%).
- Frontend: `vllm-router 0.1.14` (pip-installed by the setup script), consistent-hash policy, request timeout 14 400 s, retries disabled. The reference script uses vLLM's internal DP coordinator as a simplification; M1 must verify or add the router.
- Runner-level `dram-utilization: 0.8` (host DRAM share; exact semantics not fully documented — UNVERIFIED).
- Environment: `VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_USE_RUST_FRONTEND=1`, `VLLM_RPC_TIMEOUT=600000`, `VLLM_LOG_STATS_INTERVAL=1`, `VLLM_SERVER_DEV_MODE=1`, `VLLM_ALLREDUCE_USE_SYMM_MEM=0`, `VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1`, `NCCL_CUMEM_ENABLE=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

The reconstructed command is in `baselines/inferencex/launch-reference.sh`. It simplifies the external router to vLLM's internal DP coordinator; M1 must verify routing/frontend equivalence or add the router sidecar.

### 4.3 Benchmark configuration

- Harness: InferenceX AgentX, agentx-harness **1.0.14** / AIPerf engine **1.0.13** `agentx profile` trace replay.
- Dataset loader `semianalysis_cc_traces_weka_062126` = HF `semianalysisai/cc-traces-weka-062126` @ `23f152f6…`, Apache-2.0. The corpus has 393 traces, 9,843 conversations, 98,827 turns, 21.6B input tokens and 106.5M output tokens; the largest observed peak context is **996,579 tokens**. Download is ~3.69 GB; AIPerf reconstructs a ~6.09 GB mmap cache. `dsv41flash` is not in the capped-family list.
- Warmup: 10 warmup requests per lane + 4 primers (harness), plus recipe grace settings.
- Concurrency 66; benchmark duration 3600 s; observed 3623.375 s; failure threshold 0.10.
- Server metrics scraped with prefix `vllm:`.
- GPU placement observed: `CUDA_VISIBLE_DEVICES=0,1,2,3` on an 8-GPU node — the same physical indices reserved locally, but this is placement, not isolation.
- Command reference: `baselines/inferencex/benchmark-reference.sh`.

### 4.4 Published metrics (c66)

| Metric | Value |
|---|---:|
| Output throughput | 3 419.1047 tok/s |
| Total throughput | 487 574.867 tok/s |
| Input throughput | 484 155.763 tok/s |
| Output throughput / GPU | 854.776 tok/s |
| Mean / median TTFT | 1.9891 s / 1.0078 s |
| p90 / p95 TTFT | 3.1542 s / 5.5019 s |
| Mean / median TPOT | 3.70 ms / 3.65 ms |
| p90 / p95 TPOT | 4.08 ms / 4.22 ms |
| Mean / p90 ITL | 3.70 ms / 4.08 ms |
| Mean end-to-end latency | 5.8732 s |
| Average power | 762.935 W |
| Joules / output token | 0.8942 |
| p99 | UNKNOWN (not exposed) |

### 4.5 Accuracy / quality evidence

- Same run, GSM8K: lm-eval 5-shot, `n_eff=1319`, `em_strict=0.970432`, `em_flexible=0.969674`, max_tokens 12 288, fallback context 16 384, publication threshold 0.90, at vLLM TP4 EP1 concurrency 24.
- InferenceX groups evaluations without distinguishing TP/EP, so the 4-GPU c66 point is covered by the **8-GPU c576** eval. This is weak evidence for the exact c66 configuration. M1 must run its own frozen evaluation on the local baseline.

## 5. Secondary target recipe (SGLang, c256)

| Field | Value |
|---|---|
| Config key | `dsv41flash-fp4-b200-sglang-agentic-dspark` |
| Search-space point | `override_dep4_c256` |
| Run | `42416000043`, success |
| Run created / benchmark start | 2026-11-07T21:28:12Z / 2026-11-09T01:12:52Z |
| Dashboard snapshot date | 2026-11-09 |
| InferenceX head SHA | `cf4008c76c86feff67f95a49f5e44fa32b3cb4f5` |
| Container | `lmsysorg/sglang:nightly-dev-cu13-20261107-e45e1d0c` |
| Digest | `sha256:81eb456abfaa3cf50a2ac463abe02705486f3f1e10929ca306e5929b937d5388` |
| CUDA | 13.0.3 (CUDA_VERSION; nvcc 13.0.88), observed in run artifacts |
| Driver | 580.159.03 (observed) |
| Tag availability | The Docker Hub tag now returns 404; the digest resolves. Pin the digest. |
| Runtime | SGLang `0.0.0.dev1+ge45e1d0c5`, Python 3.12.3, NCCL 2.30.7, extra `sgl-nvidia-mega @ 77360f1f…` |
| Parallelism | TP4, DP4, EP4, DP attention, DP LM head, DP-attention local control broadcast |
| KV | `kv-cache-dtype fp8_e4m3`; HiCache ratio 2, page-first direct, write-back, direct I/O; DRAM offload |
| Scheduling | chunked prefill 65536; max running requests 256; shortest-prefill-first; prefill-decode interval 24; SWA prefix tails 3072; prefill CUDA graphs disabled |
| MoE | `megamoe` AllToAll; `flashinfer_mxfp4` runner; `SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=16384` |
| Engram | `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`, layout `per_rank` |
| Spec decode | DSPARK block size 5; throughput uses simulated acceptance (`SGLANG_SIMULATE_ACC_*` 3.51); observed server args set `speculative_use_block_verification=false` and `speculative_use_rejection_sampling=false` |
| Benchmark | AgentX, uncapped trace corpus, conc 256, 3600 s (observed 3629.171 s), `KV_OFFLOADING=dram` |
| Metrics (c256) | 10 210.901 output tok/s; 1 458 369.934 total tok/s; mean TTFT 1.5167 s (median 0.9011, p90 1.5400, p95 2.7610); mean TPOT 7.91 ms (median 8.11, p90 9.06, p95 9.41); mean E2E 9.7439 s; 905.039 W; 0.3556 J/output token |
| Accuracy | Same run, GSM8K at conc 256: `n_eff=1319`, `em_strict=0.975739`, `em_flexible=0.974981` |

## 6. Checkpoint audit

| Item | Finding |
|---|---|
| InferenceX model id | `deepseek-ai/DeepSeek-V4.1-Flash`, no revision pin in the B200 configs or recipes |
| Runner behaviour | No staged checkpoint for this model; the launcher binds `hf:deepseek-ai/DeepSeek-V4.1-Flash` and resolves the HF cache at run time |
| Effective revision | **`314113f8a7dadb388215396ba5fbee2c610a04d6`** — vLLM log records `revision=main` and a tokenizer path under `snapshots/314113f8…`; SGLang log records a local HF snapshot at the same path |
| Base HF history | Main has been `314113f8` since 2026-10-16; weight shards last changed 2026-09-10 (commit `678ae2a2…`); no tags |
| Local checkpoint | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1…` (2026-10-17) |
| Config/index | `config.json` and `model.safetensors.index.json` are byte-identical across base `314113f8` and local `1bae0e1`; total size 510 286 023 000 B; 48 shards |
| Weights | **All 48 safetensors shards have different LFS SHA256** at identical sizes → different weights |
| Model card | 1017 is “a minor update” with substantial benchmark gains and shorter task execution/output length |
| Prompt encoding | Base `314113f8` ships a 15 348-byte Jinja chat template; local `1bae0e1` has none; 1017 main `08c8657f` adds a different 16 722-byte template |
| `-0909` / `-1014` | No public HF repos; `deepseekv41-flash-0909` is a **vLLM image tag**, not a checkpoint |

Artifact evidence: server-log artifacts `13370582735` (vLLM run, 11.3 MB) and `13598461942` (SGLang run, 45.8 MB).

## 7. Comparability and reproduction classification

| Dimension | Status |
|---|---|
| Hardware | Same GPU model, driver (580.159.03) and 4-GPU count; published runs used physical indices 0–3 on an 8-GPU B200 node, matching the local reservation. NUMA/NVLink co-tenant interference remains possible. |
| Model | **Different weights** (same architecture/config/tokenizer/quantization). |
| Framework and image | Exact image digests recorded; local driver/toolkit must be checked. |
| Workload | Same public trace corpus and harness, assuming the dataset can be fetched and the encoding matches. |
| Speculative decoding | Golden synthetic AL for throughput; real verification for evals. |
| Prompt encoding | Base uses a Jinja template; local 1017 frozen revision does not. Must align explicitly. |

**Classification for a local 1017 run: `APPROXIMATE_REPRODUCTION`** (or `LOCAL_BASELINE` if the gap is too large or unstable). It must never be labelled strict reproduction.

## 8. What is already in the baseline (avoid re-proposing)

The primary recipe already enables:
- FlashMLA sparse/MEGA attention path for DSV4.1 (`FLASHMLA_MEGA_ATTN_DSV41`);
- MXFP4 indexer KV and sparse logits; DeepSelect Top-K;
- DeepGEMM Mega-MoE; FlashInfer autotune; EP weight filtering; cuMem allocator;
- Engram across DP (GPU-resident at this point);
- FULL_AND_PIECEWISE CUDA graphs with DSpark-block-aligned capture sizes;
- DSpark 5-token speculative decoding with adaptive verification off;
- vLLM V2 model runner and Rust frontend.

SGLang additionally enables HiCache DRAM offload, Mega-MoE AllToAll, FlashInfer MXFP4 MoE runner, and per-rank Engram host tables.

A candidate that merely “turns on” any of these adds no new gain and should be rejected in M2 planning.

## 9. Open questions for M1

1. Can the exact image digest be resolved on the host without pulling (registry auth/disk space)?
2. Are `nsys`/`ncu` available inside the image, and at which versions?
3. What is the exact host CPU/DRAM requirement (`dram-utilization 0.8`) for the primary and secondary recipes? Observed: 192 CPUs per node; ~858 GB DRAM for the SGLang high-concurrency HiCache curve.
4. Does the local 1017 checkpoint require the 1017-main chat template, or is the `encoding/` reference / `deepseek_v41` tokenizer path sufficient and token-identical?
5. How large is the checkpoint-version throughput gap on the local hardware? This is measured in M1, not assumed.
6. Does the SGLang secondary point’s ~858 GB DRAM HiCache fit the project’s host-memory budget (proposed 256 GiB) and isolation limits?
7. Are published vLLM/SGLang results reproducible under the shared-node noise level? M1 must quantify run-to-run spread.

## 10. Source ledger

| Evidence | URL |
|---|---|
| Dashboard rows (B200 AgentX) | `https://inferencex.semianalysis.com/api/v1/benchmarks?model=deepseek-v4.1-flash` |
| Workflow info 2026-11-05 | `https://inferencex.semianalysis.com/api/v1/workflow-info?date=2026-11-05` |
| Workflow info 2026-11-09 | `https://inferencex.semianalysis.com/api/v1/workflow-info?date=2026-11-09` |
| Evaluations | `https://inferencex.semianalysis.com/api/v1/evaluations?model=deepseek-v4.1-flash` |
| vLLM run | `https://github.com/SemiAnalysisAI/InferenceX/actions/runs/41894132869` |
| SGLang run | `https://github.com/SemiAnalysisAI/InferenceX/actions/runs/42416000043` |
| Artifact (vLLM log) | `https://api.github.com/repos/SemiAnalysisAI/InferenceX/actions/artifacts/13370582735` |
| Artifact (SGLang log) | `https://api.github.com/repos/SemiAnalysisAI/InferenceX/actions/artifacts/13598461942` |
| Base model API | `https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash` |
| Local model API | `https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| Base shard tree | `https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6?recursive=true&expand=true` |
| Local shard tree | `https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170?recursive=true&expand=true` |
| Recipe (vLLM) | `https://github.com/SemiAnalysisAI/InferenceX/blob/becc63b53de7eb8e4a68aa226305875ec52aa3d8/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/b200-fp4-mtp/agentic.yaml` |
| Recipe (SGLang) | `https://github.com/SemiAnalysisAI/InferenceX/blob/cf4008c76c86feff67f95a49f5e44fa32b3cb4f5/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/sglang/b200-fp4-mtp/agentic.yaml` |
| Master config | `https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/configs/nvidia-master.yaml` |

## 11. M0 status

- Baseline audit: **complete** (this document).
- Baseline reproduction: **not started** (M1).
- Baseline PASS: **not claimed**.
- GPU hours used: **0**.
- Local checkpoint reuse: approved read-only; no download.
- M1 blockers: GPU 0–3 occupied by a foreign service; checkpoint mismatch requires `APPROXIMATE_REPRODUCTION`/`LOCAL_BASELINE` classification; prompt-encoding alignment.
