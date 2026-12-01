# DeepSeek V4.1 Flash — Architecture and Serving Notes

> Target: `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1` (local). Primary sources: the checkpoint `config.json` / `inference/config.json` (LOCAL_MODEL_FILE) and the official technical report *“DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression”* (PAPER; linked from the model card; page numbers below refer to that PDF).
> The 1017 release is a post-training/quality update of the base V4.1 Flash family; architecture facts below are corroborated by both the 1017 config and the report. Per-checkpoint numeric differences must be re-read from the local config before implementation.

## 1. Scale and macro-structure

| Fact | Value | Evidence |
|---|---|---|
| Backbone parameters | 552B | PAPER p.1, p.7 |
| Engram parameters | 196B | PAPER p.7 |
| Total parameters (checkpoint, excl. scales) | 763.2B: 551.57B backbone, 196.93B Engram, 14.23B DSpark/MTP, 0.49B vision/aligner | LOCAL safetensors metadata/index |
| Weight payload | 510,286,023,000 B in 48 shards, 96,085 tensors | LOCAL index |
| Activated per token | **8B prefill / 16B decode** | PAPER p.1, p.7 |
| Layers | 40 = 20-layer causal encoder + 20-layer decoder | PAPER p.7; LOCAL config `num_hidden_layers=40` |
| Hidden size | 5120 | LOCAL config |
| Vocabulary | 129,280 | LOCAL config |
| Max context | 1,048,576 tokens | LOCAL config; PAPER p.1 |
| Multimodal | DeepSeek-ViT (32 layers, 1024 hidden, 16 heads, patch 14) + 2-layer MLP projector | PAPER p.7–8; LOCAL config vision fields |
| Pretraining | 45T multimodal tokens | PAPER p.1, p.22 |
| Technical report | arXiv:2609.19969 (2026-09-17) | PAPER |

**CED (Causal Encoder–Decoder).** For global attention, decoder KV entries are projected from the encoder's final hidden state with layer-specific weights, so prefill only needs the encoder half plus bounded replay; reported prefill complexity drops from `O(NL)` to ≈`O(NL/2 + n_win·L/2)`. SWA KV is computed layer-locally in both halves. (PAPER §2.2, p.9.)

**Why it matters for optimization:** decode remains the full 20-decoder-layer path plus DSpark; prefill is structurally cheaper than a naive 40-layer model. Prefill vs decode bottlenecks must be profiled separately; a “prefill is half” assumption can mis-rank candidates.

## 2. Attention: CSA2 (Compressed Sparse Attention 2)

### 2.1 Dimensions
- 64 query heads, head dim 512 (448 NoPE + 64 RoPE), q-LoRA rank 1280, output-LoRA rank 1024, 8 output groups, QK-RoPE dim 64. (LOCAL config; PAPER p.22.)
- Projections: `wq_a [1280,5120]`, `wq_b [32768,1280]`, `wkv [512,5120]`, `wo_a [8192,4096]` block-diagonal over 8 groups, `wo_b [5120,8192]`; softmax scale `1/sqrt(512)`. (LOCAL `inference/model.py`.)
- One shared 512-dim MLA KV latent per token per KV-source layer (`num_key_value_heads=1`), not GQA. (LOCAL config.)
- Sliding-window attention window `n_win = 128`; first two layers are SWA-only. (PAPER p.22; LOCAL config.)
- CSA2 compression ratios: encoder `m=2` for 18 layers, decoder `m=1` for 20 layers (LOCAL `compress_ratios`). (PAPER p.22.)

### 2.2 Cross-layer reuse modes
Each CSA2 layer is statically **Full**, **Reindex**, or **Reuse**:
- **Full:** computes main KV + indexer K, scores all positions, produces fresh Top-K.
- **Reindex:** reuses main KV/indexer K from a previous layer, re-scores, produces fresh Top-K.
- **Reuse:** reuses main KV + the latest Top-K indices; computes no indexer Q/K. (PAPER §2.3.1, p.10–11.)

Layer assignment in the decoder: one Full group (first layer Full + 3 Reuse), four groups of (Reindex + 3 Reuse). Encoder: three groups of (Full + 5 Reuse). (PAPER p.22; LOCAL `compress_ratios` is consistent.)

### 2.3 Hierarchical Sparse Indexer
- Indexer: 32 heads, head dim 128, Top-K = 512. (PAPER p.22; LOCAL `index_topk=512`.)
- Decoder's first Full-mode layer builds a shared candidate pool: up to 2,048 blocks × 8 positions = 16,384 candidates; later Reindex layers score only this pool. (PAPER §2.3.2, p.11–12; LOCAL `candidate_topk_blocks`, `candidate_block_size`.)
- Consequence: per-query indexing cost of deeper layers becomes constant in context length, but the first Full layer still scans the full visible range. Profiling should separate “first Full indexer” from “Reindex indexers”.

### 2.4 KV cache
- Main KV is FP4 QAT (E2M1 with one E4M3 scale per 16 channels, no second-level global scale); SWA KV remains FP8. (PAPER §2.4.4, p.14.)
- Reported global KV footprint: **890 bytes/token** in HBM, ≈1/4 of DeepSeek-V4-Flash. (PAPER p.1.)
- Persistent KV cache stores only global KV; SWA KV lives in a host-DRAM pool (~10 % of host DRAM) with minute-scale TTL. (PAPER §3.2.1, p.19.)
- Serving recipes in scope use `kv-cache-dtype: fp8` / `fp8_e4m3` (InferenceX B200 recipes), which may differ from the model's trained FP4 KV path. **UNVERIFIED:** whether the deployed kernel actually stores main KV in FP4 or FP8 under these flags. Treat “FP4 KV enabled” as unproven until inspected in M1.

## 3. MoE

- 384 routed experts + 1 shared expert; 6 routed per token; expert intermediate size 2304; hidden 5120. (PAPER p.22; LOCAL config.)
- Weight dtypes in the checkpoint: routed experts are I8 tensors holding packed FP4 E2M1 (2 values/byte); other linear weights are F8_E4M3; embeddings/LM head/gates/norms/Markov/vision/aligner are BF16; norms are FP32. (LOCAL safetensors headers; `inference/model.py`.)
- Scale layout: FP8 weights use one E8M0 scale per 32×32 block; FP4 experts use one E8M0 scale per 32 elements along K; Engram rows use 8 E8M0 scales per 256-dim row. (LOCAL `inference/model.py`.)
- Scoring: `sqrtsoftplus`, `noaux_tc`, normalized top-k probabilities, routed scale 1.5; SwiGLU clamp 10.0. (LOCAL config.)
- Weights: FP8 with 32×32 block scaling (`ue8m0`), **FP4 expert dtype**. (LOCAL `quantization_config`.)
- Modality-specific auxiliary-loss-free bias for image vs text tokens (training detail; relevant because routing behaviour can differ on multimodal prompts). (PAPER p.8.)

**Optimization surface:** grouped GEMM (Mega-MoE / DeepGEMM), expert dispatch/combine (DeepEP-style AllToAll under EP), and the interplay between DSpark's 6-token verification block and expert load. The InferenceX recipes already enable `moe_backend: deep_gemm_mega_moe` and `moe-a2a-backend: megamoe` / `moe-runner-backend: flashinfer_mxfp4`.

## 4. Engram

- Two modules at layers **1 and 14** (zero-indexed), 196B parameters total. (PAPER §2.4.2, p.13; LOCAL `engram_layer_ids`.)
- The two tables store 202.76 GB (196.61 GB FP8 data + 6.14 GB E8M0 scales), ~39.7% of the weight payload; shapes `[384,006,168,256]` and `[384,016,682,256]`. Shards 47–48 are ~101.5 GB each. (LOCAL safetensors headers.)
- Per module: n-gram orders {2,3,4}, 8 hash heads, embedding dimension 2048 per order, ≈16M entries per head, tables and projections in FP8. (PAPER p.13; LOCAL `engram_*` fields.)
- Deterministic token-only addressing allows prefetch from host memory via background RDMA; prefetch of module 1 overlaps the first Transformer block. (PAPER p.13, p.19.)
- Serving recipes expose offload switches: vLLM `engram-config cpu_offload=true, use_thp=true`; SGLang `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`, layout `per_rank`. Exact host-memory multiplication per rank is **UNVERIFIED** and must be measured in M1.

**Optimization surface:** host→device transfer overlap, THP/huge pages, table layout (per-rank vs sharded), cache locality of n-gram lookups, and interference with KV/activation HBM pressure. This is a prime candidate area *if* profiling shows stalls on Engram fetches.

## 5. DSpark (speculative decoding)

- Drafter: 3 Transformer blocks, sliding window 128; one forward pass produces base logits for **5 draft positions** in parallel; a Markov head models inter-token dependence; a confidence head predicts per-position acceptance. (PAPER §2.4.3, p.13–14; LOCAL `n_mtp_layers=3`, `dspark_block_size=5`.)
- Scheduler selects verification length per request from confidence × profiled engine throughput curves. (PAPER p.14.)
- Trained after backbone pretraining; backbone frozen during DSpark training. (PAPER p.14.)

**Critical measurement distinction:**
- **Throughput benchmarks** in InferenceX use a *golden synthetic acceptance length* (thinking-on AL 3.51 for 5 drafts) and disable adaptive verification, to remove stochastic draft acceptance from throughput comparisons.
- **Evals** use real verification.
Never compare a golden-AL throughput number with a real-verification number as if they were the same metric. See `baselines/inferencex/manifest.yaml`.

## 6. Kernel flow and vendor guidance

The report states that for CSA2 Reuse-mode layers, inference runs with **15 kernels during prefill and 11 during decode**, thanks to fused kernels:
- FlashMLA fused RoPE-attention-RoPE-cast;
- DeepGEMM **Mega-Gate**, **Mega-mHC**, **Mega-MoE**;
- TileKernels;
- **DeepSelect** Top-K kernel. (PAPER §3.2, p.18–19.)

Deployment pattern: Encoder–Prefill–Decode (EPD) disaggregation. The InferenceX B200 recipes audited here are single-node aggregated; do not assume EPD benefits transfer to the 4-GPU aggregated baseline. (PAPER p.19; recipe files.)

## 7. Single-Pass mHC (residual mixing)

- mHC keeps `n=4` residual streams; deployment fuses residual update, input mixing, and coefficient prediction into a single **Mega-mHC** kernel with FP8 conversion and input pre-norm. (PAPER §2.4.1, p.12–13; LOCAL `hc_mult=4`.)
- InferenceX recipes expose `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL` and vLLM attention backend `FLASHMLA_MEGA_ATTN_DSV41`; these are already in the baseline for some concurrency points. Check per-point before proposing a fusion change.

## 8. Serving implications for RSI-001

1. **KV capacity is unlikely to be the first bottleneck** at 4×B200 for moderate concurrency: main KV is compressed and cross-layer-shared. Profile prefill compute, indexer/Top-K, MoE dispatch, and Engram transfers first.
2. **Prefill and decode have different active parameter counts** (8B vs 16B); sweeping concurrency changes the mix. Always report the concurrency/curve, not a single aggregated number.
3. **DSpark couples scheduling to verification length**; a kernel speedup that changes per-token latency can shift the optimal verification length and therefore throughput. Measure end-to-end, not only kernel time.
4. **TP4/EP4 communication** is in the critical path: MLA TP all-reduce and MoE EP dispatch/combine. On a single NVLink domain, topology is favourable but not free.
5. **Host DRAM and PCIe/C2C traffic** for Engram can contend with KV offload and graph capture; a “GPU-only” roofline analysis is insufficient.
6. **Tokenizer/prompt encoding is non-standard**: no Jinja chat template; `tokenizer-mode deepseek_v41` / `fastokens` and official `encoding/` reference must be used identically in baseline and candidates, or TTFT/throughput comparisons are invalid.

## 8.1 Reference-implementation caveats

The released `inference/` code is a readable reference, **not** the production serving path:
- It runs all 40 layers and does not implement the official CED half-prefill path. Do not use it to validate official prefill FLOPs/active-parameter claims.
- It stores quantize-dequantize BF16 caches (`act_quant`/`fp4_act_quant` with `inplace=True`), not production FP8/FP4 KV.
- It uses dense `all_reduce` for expert-sharded MoE; production communication (EP all-to-all / MegaMoE) differs.
- Low-level Engram hash/gate arithmetic is documented only in reference code; mechanism claims are MEDIUM/UNVERIFIED.
- `tokenizer_config.json` lists EOS id 1 as pad while `config.json`/`tokenizer.json` use id 2; runtime impact is unresolved.

## 9. Open questions carried into M1

- Exact checkpoint revision used by InferenceX (0909/1014/1017/base main) — see `docs/m0/INFERENCEX_BASELINE_AUDIT.md`.
- Whether the deployed engine uses FP4 or FP8 main KV under the recipe's `kv-cache-dtype` flags.
- Per-rank host memory for Engram under `cpu_offload`/`per_rank` layouts.
- Real acceptance-length distribution under the AgentX trace corpus vs the golden AL.
- Which kernels actually run inside the container image (names/versions), and whether `ncu`/`nsys` are available there.
