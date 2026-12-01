# M0 Model Inventory — DeepSeek V4.1 Flash (local checkpoint)

> Audit date: 2026-12-01. Metadata-only inspection; **no weights were downloaded, copied, moved, hashed in full, or modified**.
> The real local path is recorded only in the gitignored `configs/local/models.yaml` and is referred to here as `model://deepseek-v4.1-flash-1017`.

## 1. Identity and verification

| Field | Value |
|---|---|
| Model | DeepSeek V4.1 Flash 1017 |
| Hugging Face repo | `deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| Checkpoint revision | `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| Revision commit date | 2026-10-17 13:46:55 +0800 |
| Revision evidence | local `.git` metadata: `git rev-parse HEAD`, `git log -1` (read-only, one-shot `safe.directory` override; no global config change) |
| Verification status | **VERIFIED (metadata)** — the local clone's HEAD matches the named HF release commit. Weight tensors were **not** re-hashed; integrity of individual shards is UNVERIFIED. |
| License | MIT (model repo `LICENSE`, model card) |
| Format | 48 × `model-*-of-00048.safetensors`; `model.safetensors.index.json` present |
| Index `total_size` | 510 286 023 000 bytes (~475.2 GiB), 96,085 tensors |
| Parameter composition (excl. scales) | 763.2B total: 551.57B backbone, 196.93B Engram, 14.23B DSpark/MTP, 0.49B vision/aligner |
| Weight dtypes | I8 packed FP4 E2M1 (routed experts), F8_E4M3 (other linears), F8_E8M0 scales, BF16 embeddings/head/vision, F32 norms |
| Storage | local NVMe, ext4; root-owned but world-readable; **read-only reuse only** |
| Tokenizer | `tokenizer.json` (6.4 MB), `tokenizer_config.json` present; **no Jinja chat template** at the frozen revision (`1bae0e1`) — the release ships the official `encoding/` Python reference instead. A different Jinja template is added only in 1017 main `08c8657f` (2026-11-10). |
| Extra files | `inference/` reference implementation (`model.py`, `kernel.py`, `engram.py`, `convert.py`, `generate.py`), `encoding/` reference encoder + tests, tech report link |

The model card describes 1017 as a minor update to the base `DeepSeek-V4.1-Flash`, with improved agentic and reasoning benchmarks. **This does not prove weight-level identity with the base repo used by InferenceX**; see §5.

## 2. Architecture facts (from the target checkpoint config)

Source: `config.json`, `inference/config.json`, and the official technical report *“DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression”* (linked from the model card; downloaded and text-extracted during M0, not committed).

### Scale and structure
- 40 Transformer layers: 20-layer causal encoder + 20-layer decoder (CED, Causal Encoder–Decoder).
- 552B backbone parameters + 196B Engram parameters.
- Activation per token: **8B during prefill**, **16B during decode** (report §2.1).
- Multimodal: DeepSeek-ViT vision encoder (32 layers, 1024 hidden, 16 heads, patch 14) + 2-layer MLP projector; image tokens and text tokens share the backbone.
- First two layers use sliding-window attention (window 128); remaining layers use CSA2 (Compressed Sparse Attention 2) with compression ratio 2 in the encoder and 1 in the decoder.

### Attention / KV
- 64 query heads, head dim 512, q-LoRA rank 1280, output-LoRA rank 1024, 8 output groups, QK-RoPE dim 64.
- CSA2 cross-layer KV reuse with three static modes: Full, Reindex, Reuse; indexer K projected from main KV.
- Hierarchical Sparse Indexer in the decoder: first Full-mode layer builds a candidate pool (max 2 048 blocks × 8 positions = 16 384 candidates); later Reindex layers score only the pool; attention top-k = 512.
- FP4 main KV cache (MXFP4-like E2M1 with one E4M3 scale per 16 channels, no second-level global scale); SWA KV stays FP8. Report claims **890 bytes/token** global KV footprint in HBM (~1/4 of DeepSeek-V4-Flash).
- Persistent KV cache stores only global KV; SWA KV lives in a host-DRAM pool (≈10 % of host DRAM) with minute-scale TTL and bounded replay fallback. SWA Bounded Replay reconstructs at most `n_win` tokens, avoiding `L × n_win` full replay.

### MoE
- 384 routed experts + 1 shared expert per layer; 6 routed experts activated per token.
- Expert intermediate size 2304; hidden size 5120; SwiGLU with clamp 10.0; routing score `sqrtsoftplus`, `noaux_tc`, routed scaling 1.5.
- FP8 weights with 32×32 block scaling (`ue8m0`); **FP4 expert weights** (`expert_dtype: fp4`).

### Engram
- Two Engram modules at layers 1 and 14 (zero-indexed), 196B parameters total; the two tables occupy ~202.8 GB (39.7% of the weight payload), stored in shards 47–48 (~101.5 GB each).
- Per module: n-gram orders {2,3,4}, 8 hash heads, embedding dimension 2048 per order, tables ≈16M entries per head (`engram_num_embeddings` ≈ 384M per module across heads), FP8 tables/key/value projections.
- Deterministic addressing enables host-memory prefetch via background RDMA (report §2.4.2); serving recipes therefore expose host-table/CPU-offload switches.

### Speculative decoding — DSpark
- 3 Transformer layers as drafter, sliding window 128; one forward pass yields base logits for **5 draft positions** in parallel; Markov head models inter-token dependence; confidence head predicts per-position acceptance; scheduler selects verification length from profiled throughput curves.
- Config: `n_mtp_layers: 3`, `dspark_block_size: 5`, target layers 37–39, Markov rank 256, 128 routed experts / 3 activated in the drafter.
- Published throughput recipes often replace real rejection sampling with a **golden synthetic acceptance length** (3.51 thinking-on for 5 drafts), while evaluation runs use real verification. These must not be conflated.

### Context
- `max_position_embeddings` 1 048 576; YaRN rope scaling factor 16, original length 65 536; `rope_theta` 10 000; `compress_rope_theta` 160 000.
- Vocabulary 129 280; image token id 129 264.

### Serving-relevant derived facts
- KV/attention path is unusually compressed (FP4 main KV, cross-layer reuse), so **KV-cache capacity is rarely the first bottleneck**; prefill compute, DSpark verification, MoE dispatch/combine and host Engram transfers dominate the optimization space.
- The 196B Engram parameters are a major host-DRAM and PCIe/C2C traffic consideration on a 4-GPU node.
- `Disaggregation` (EPD: encoder/prefill/decode) is the vendor deployment pattern; the InferenceX B200 recipe audited here is single-node aggregated (TP4/DEP4), not disaggregated — verify in M1.

## 3. Files present (metadata check)

| Required file | Present |
|---|---|
| `config.json` | ✅ |
| `model.safetensors.index.json` | ✅ |
| 48 safetensors shards | ✅ |
| `tokenizer.json` / `tokenizer_config.json` | ✅ |
| `generation_config.json` | ❌ (not required by the serving recipes studied) |
| Jinja chat template | ❌ (by design; use `encoding/` reference or framework tokenizer mode `deepseek_v41`) |
| `LICENSE` | ✅ MIT |

## 4. Reuse assessment

- **Can the existing weights be reused?** Yes for read-only model loading, subject to the M1 checkpoint decision below. The files are readable; no copy is needed.
- **Constraints:** root-owned; never `chmod`/`chown` recursively, never move or delete, never re-download, never run a full-file hash sweep as part of routine work.
- **Revision pinning:** M1 must pass the verified local path and treat the revision as `1bae0e1…`; do not let a framework silently resolve a remote HF revision.

## 5. Comparison with the InferenceX reference checkpoint

| Item | Value | Status |
|---|---|---|
| Existing local checkpoint | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1…` | VERIFIED (metadata) |
| InferenceX model id | `deepseek-ai/DeepSeek-V4.1-Flash` (no date suffix) | VERIFIED in InferenceX configs |
| InferenceX effective checkpoint revision | `314113f8a7dadb388215396ba5fbee2c610a04d6` (HF base main; last modified 2026-10-16; weight shards unchanged since 2026-09-10) | **VERIFIED from run server logs** — vLLM run 41894132869 logs `revision=main` and a tokenizer path under `snapshots/314113f8…`; SGLang run 42416000043 logs a local HF snapshot `314113f8…` |
| Checkpoint match status | **WEIGHTS DIFFER** — configs, tokenizer files and index sizes are byte-identical, but all 48 safetensors shards have different Hugging Face LFS SHA256 OIDs | CONFIRMED |
| Impact on performance comparability | A local 1017 run is an **approximate** reproduction of the published base-checkpoint number. Architecture, tokenizer and quantization match, so the recipe transfers, but DSpark acceptance/quality and output-length distributions can differ. | Recorded as a comparability risk |

**Prompt-encoding caveat:** base `314113f8` ships a 15 348-byte Jinja chat template; the local frozen revision `1bae0e1` has none; 1017 main `08c8657f` adds a different 16 722-byte template. Do not assume template-based tokenization is identical across these revisions. Use the official `encoding/` reference or the framework's `deepseek_v41` tokenizer mode and verify token IDs against the local checkpoint.

**Decision:** do not download the base checkpoint. M1 reproduces the *recipe* on the local 1017 weights, freezes a **local baseline**, and reports the published InferenceX number only as an external reference. Classification: `APPROXIMATE_REPRODUCTION` (or `LOCAL_BASELINE` if no stable comparison is possible).
