# Kernel Optimization Notes — DeepSeek V4.1 Flash on B200/SM100

> Scope: kernel-level mechanisms relevant to the audited serving recipes. Every entry is a mechanism, not a selected candidate. Selection requires measured baseline evidence and a correctness oracle.
> Version anchors: FlashMLA `bfba1fdf…`, DeepGEMM `09e7d8e7…`, DeepEP `091d5083…`, FlashInfer v0.7.6 (`ebf047a`), CUTLASS `3e81d0d`, Triton `a75aa4e`, vLLM 0.33.0 (`4ba787ec…`), SGLang main `2cbc6d00…`.

## 1. Attention path

### Sparse MLA / CSA2
- DSV4.1 Flash uses CSA2: a 128-token sliding window plus compressed KV latents; only 4 encoder layers (2, 8, 14, 20) compress their own main KV; an indexer scores entries and keeps the best 512 per query. `[OFFICIAL_REPO: vLLM recipe; PAPER]`
- FlashMLA is DeepSeek's kernel library for DSV4.1: token-level sparse DSA prefill/decode with FP8/FP4 KV, and a fused Q-norm/Q-RoPE/attention/O-RoPE/cast kernel. Current release requires SM100/SM103. `[OFFICIAL_REPO: FlashMLA README]`
- vLLM backends in our recipes: `FLASHINFER_MLA_SPARSE_DSV41` and `FLASHMLA_SPARSE_DSV41`, `indexer_kv_dtype=mxfp4`, `indexer_sparse_logits=true`. SGLang uses `dsv4-attn-backend: flashmla` (low concurrency) or `trtllm` (DP points). `[ALREADY_IN_BASELINE]`
- Page-size constraints for MLA backends: FlashInfer MLA 1, FlashMLA 64, TRT-LLM MLA 32/64, CUTLASS MLA 128, CuteDSL MLA 32/64. Changing backend can force a KV page-size change and invalidate comparisons. `[VERIFIED_UPSTREAM: SGLang attention backends]`

### Decode specialization
- CUTLASS's Blackwell decode-attention design specializes `q_seqlen=1`: one Q tile, a 16-warp warp-specialized CTA (TMA load warp, one MMA warp issuing `tcgen05.mma` into TMEM, two softmax warpgroups, one correction warpgroup), improving HBM utilisation from ~60% to ~94% on GB200 at `q_seqlen=1`. `[OFFICIAL_REPO: CUTLASS efficient attention doc]`
- Relevance: decode is latency/launch sensitive in AgentX; do not reuse prefill tiling for decode.

### Indexer / Top-K
- DeepSelect Top-K backend is enabled in the primary recipe (`sparse_indexer_topk_backend=deep_select`). `[ALREADY_IN_BASELINE]`
- Candidate lens: indexer cost is context-length dependent and hierarchical (first Full layer scans all positions; later layers score a 16,384-candidate pool). Profile the first Full layer separately from Reindex layers. `[PAPER §2.3.2]`

## 2. MoE path

- **DeepGEMM**: unified DeepJIT tensor-core library with FP8/FP4/BF16 GEMMs; contiguous M-grouped GEMM for MoE prefill (N,K fixed, M-block aligned) and masked grouped GEMM for CUDA-graph decode where CPU doesn't know per-expert counts; also MQA score kernels. `[OFFICIAL_REPO: DeepGEMM README]`
- **MegaMoE** (SGLang): fuses dispatch/combine with expert GEMMs over CUDA symmetric memory using DeepGEMM kernels; SM100 supports MXFP4/NVFP4 experts. `[OFFICIAL_REPO: SGLang megamoe]`
- **DeepEP**: high-throughput and low-latency expert-parallel all-to-all kernels for MoE dispatch/combine, including FP8 dispatch, a unified EPBuffer, DeepJIT-compiled kernels, NCCL Gin RDMA backend, NVLink weight/gradient exchange, and experimental Engram RMA. `[OFFICIAL_REPO: DeepEP README]`
- SGLang selects MoE backends by model/hardware/quantization: `deep_gemm`, `flashinfer_trtllm`, `flashinfer_mxfp4`, `flashinfer_cutedsl`, etc. Our secondary uses `moe-a2a-backend=megamoe`, `moe-runner-backend=flashinfer_mxfp4`; primary uses `deep_gemm_mega_moe`. `[ALREADY_IN_BASELINE]`

**Candidate lens:** expert imbalance, masked-GEMM padding, dispatch/combine overlap, FP4 dequant overhead, and the interaction with DSpark's 6-token verification block.

## 3. GEMM and tensor-core primitives (SM100)

- **CUTLASS SM100 `tcgen05.mma`**: 7 instruction kinds, 2–4× faster than Hopper WGMMA; block-scaled variants support MXFP4/MXFP6/MXFP8 (UE8M0 scales, SF vector 32 dense/64 sparse) and NVFP4 (UE4M3, 16/32) with strict layout/alignment rules. `[OFFICIAL_REPO: CUTLASS Blackwell functionality]`
- **Triton Gluon**: exposes Blackwell TCGen05; TMEM is 128 rows × 512 columns of 32-bit cells per SM; `tcgen05_mma` is asynchronous; `tcgen05_mma_scaled` fuses block dequantization (NVFP4 VEC_SIZE=16, etc.). `[OFFICIAL_REPO: Triton tutorial]`
- **TMA + warp specialization** is the standard feed path; a producer warp issues TMA, consumer warps run MMA/softmax. `[OFFICIAL_DOC]`

**Roofline rule:** use dense FP4/FP8 peak (9/4.5 PFLOPS dense per B200) and 7.7 TB/s HBM as conservative bounds; measured SOL should come from ncu, not arithmetic alone.

## 4. Engram and memory-bound gathers

- Engram performs deterministic n-gram lookups into large static FP8 tables with multi-head hashing. On GPU-resident layouts it is a gather; with host tables it is a PCIe/C2C transfer plus gather. `[OFFICIAL_REPO: vLLM Engram docs; PAPER §2.4.2]`
- Candidate lens: table layout (per-rank vs sharded), prefetch overlap, cache locality, and THP. Measure host→device bandwidth and stall reasons before changing kernels.

## 5. Fusion opportunities

- FlashMLA fuses Q-norm/Q-RoPE/attention/O-RoPE/cast; DeepGEMM fuses Mega-Gate/Mega-mHC/Mega-MoE; DeepSelect fuses Top-K. The report claims CSA2 Reuse-mode layers run 15 kernels in prefill and 11 in decode. `[PAPER §3.2]`
- Our recipes already enable Mega-mHC prefill (`SGLANG_OPT_DSV41_MEGA_MHC_PREFILL`) and Mega-MoE. `[ALREADY_IN_BASELINE]`
- Additional fusion is only a candidate if profiling shows kernel-launch/tail overhead that fusion can remove without increasing workspace or breaking graph capture.

## 6. Quantization and layout

- DSV4.1 Flash checkpoint: routed expert weights MXFP4, other linear weights MXFP8 block-quantized with UE8M0 scales (vLLM recipe); embeddings/LM head BF16 and norm weights FP32 per the local safetensors headers. `[OFFICIAL_REPO + LOCAL_MODEL_FILE]`
- FP4 main KV (model design) uses E2M1 with one E4M3 scale per 16 channels; SWA KV stays FP8. The serving recipes set `kv-cache-dtype=fp8` / `fp8_e4m3`, so **verify whether FP4 KV is actually active** in the deployed kernels. `[PAPER §2.4.4 + recipe; UNVERIFIED runtime]`
- Layout/alignment is a common source of silent slowdowns: block-scaled MMA requires specific A/B layouts and scale-vector alignment. `[VERIFIED_UPSTREAM: CUTLASS]`

## 7. Collective communication

- TP4 MLA uses all-reduce; EP4 MoE uses all-to-all dispatch/combine. NVLink 5 gives 1.8 TB/s bidirectional per GPU, but decode messages are small and latency/launch dominates.
- Megamoe/DeepEP fusion reduces exposed communication; symmetric-memory all-reduce (`VLLM_ALLREDUCE_USE_SYMM_MEM`) is disabled in the primary recipe. `[ALREADY_IN_BASELINE]`
- Candidate lens: comm/compute overlap, NCCL algorithm selection, DP-rank alignment, and straggler effects. Measure with nsys/NCCL traces, not intuition.

## 8. Integration constraints

1. **Dispatch path**: a new kernel must be reachable from the serving backend enum and actually selected at the target concurrency/shape.
2. **CUDA graphs**: fixed shapes, no host sync, capture memory budget. A kernel that supports dynamic shapes may still break graph capture.
3. **Page size / KV layout**: attention backend changes force page-size changes; re-baseline after integration.
4. **Precision**: correctness tolerances must match the model's mixed MXFP4/MXFP8 semantics; a “close” result can change output distributions.
5. **Workspace**: extra scratch memory competes with KV cache; report memory delta.
6. **Version coupling**: FlashMLA/DeepEP main may require CUDA 13.1+ and newer drivers; the audited image is cu134 (CUDA 13.4) but bundled FlashInfer/NCCL versions must be checked in M1.

## 9. Measurement protocol for kernels

- Microbenchmark with real shapes/dtypes/layouts and CUDA events; warmup + repeats; report median and spread.
- Use `ncu-report-skill` for SOL/occupancy/stall analysis on B200; use `perf-nsight-systems` for timeline/overlap; use `torch-profiler-analysis` for framework attribution.
- Never promote a kernel on microbenchmark alone: re-run the frozen AgentX point and check DSpark/serving interactions.

## 10. Already in the baseline

FlashMLA sparse attention, MXFP4 indexer KV + sparse logits, DeepSelect Top-K, DeepGEMM Mega-MoE / Mega-mHC / Mega-Gate, FlashInfer autotune, EP weight filter, cuMem allocator, FULL_AND_PIECEWISE graphs, DSpark 5-token, Engram across DP (primary) / host tables (secondary). Do not re-propose these as new gains.
