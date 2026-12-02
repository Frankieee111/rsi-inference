# M1.1 Forensic Audit: InferenceX B0 vs Local B1 vs Proposed B1A — RSI-001

> **Audit Date:** `2026-12-02` | **Milestone:** `M1.1 Phase 1`
> **Primary B0 Evidence:** InferenceX GitHub Actions Run [`41894132869`](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/41894132869) (Job `126864646778`, PR [`#4786`](https://github.com/SemiAnalysisAI/InferenceX/pull/4786), commit `c8d325fee1d361ba149088182e457bcd03cf7b1c` / `becc63b5`), artifacts `13369596675` (`bmk_agentic`) and `13369117681` (`server_logs`, containing `im-b200-c003_agg_w0.out`, `im-b200-c003_vllm-router_0.out`, `fingerprint_agg_w0.json`, `benchmark_command.txt`, `profile_export_aiperf.json`, `server_metrics_export.json`).
> **Machine-Readable Diff:** [`reports/m1.1/recipe-diff.yaml`](recipe-diff.yaml)

---

## 1. Executive Audit Conclusions

1. **Primary Deployment Mismatch Confirmed — Missing External `vllm-router==0.1.14` (`consistent_hash`):**
   - B0 deployed `vllm-router==0.1.14` in front of the 4-rank DP4/EP4 worker (`--policy consistent_hash --intra-node-data-parallel-size 4 --disable-retries --request-timeout-secs 14400 --worker-startup-timeout-secs 7200`).
   - B0's router log (`im-b200-c003_vllm-router_0.out`) proves that `vllm-router` extracted `header:x-correlation-id:<uuid>` from `agentx` requests and injected `X-data-parallel-rank=<0..3>` so all turns of a multi-turn conversation stayed pinned to the same DP rank.
   - This lifted B0's **actual measured server prefix-cache hit rate to `96.847%`** (`engine=0: 97.66%`, `engine=1: 96.02%`, `engine=2: 95.30%`, `engine=3: 97.37%`, vs `97.376%` theoretical). By contrast, B1 omitted `vllm-router` and relied on vLLM's internal Rust DP4 frontend (`vllm-rs`), dropping server prefix-cache hit rate to **`76.259%`** (`6.9×` more uncached prefill computation).
2. **Compilation Discrepancy Resolved — `CompilationMode.NONE` Is NOT a B1 Bug (B0 Also Ran `CompilationMode.NONE`):**
   - Answer to Section 1.1: **C (and B)** — `CompilationMode.NONE` with `use_breakable_cudagraph=True` occurred in **all formal B1 runs AND in B0 itself**.
   - Exact evidence from B0 (`im-b200-c003_agg_w0.out` lines 13, 27, and `EngineCore_DP0` `core.py:152`) and vLLM commit `40941f2c` (`vllm/config/vllm.py:87-144, 827-851`):
     - Both B0 and B1 pass `--compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE",...}'` on the CLI (`startup.py:96`).
     - At `VllmConfig.__post_init__` (`vllm/config/vllm.py:832`), vLLM logs `Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out.` because `DeepseekV41ForCausalLM` is listed in `DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES` (`vllm.py:96`; comment at `vllm.py:134`: `# DeepseekV41ForCausalLM cannot torch.compile`).
     - `_maybe_enable_breakable_cudagraph()` (`vllm.py:848-850`) then sets `self.compilation_config.use_breakable_cudagraph = True` and **forces `self.compilation_config.mode = CompilationMode.NONE`**, leaving `pass_config` with `fuse_norm_quant=True, fuse_act_quant=True` and `fuse_attn_quant=False, fuse_allreduce_rms=False, enable_qk_norm_rope_fusion=False, fuse_rope_kvcache_cat_mla=False`.
   - **Implication:** Compilation and CUDA graph capture are **`MATCHED`** between B0 and B1. Experiment C (compilation alignment) is **`NOT_REQUIRED`** and will not be executed.
3. **All Other Engine, Kernel, Attention, KV Cache, Scheduler & Speculative Settings Match B0:**
   - Identical immutable container digest (`sha256:13e92fcd...`, `vllm 0.33.0rc1.dev573+g40941f2c4`, `torch 2.16.0.dev20261009+cu134`, `CUDA 13.4.1`, `NCCL 2.30.7`), identical driver (`580.159.03`), identical KV cache capacity (`4,331,121 tokens/rank`, `kv_cache_memory_bytes=12884901888`), identical backends (`FLASHMLA_MEGA_ATTN_DSV41`, `deep_gemm_mega_moe`, `deep_select`, `mxfp4` indexer, `fp8` KV, `engram` GPU-resident across DP), and identical DSpark synthetic `AL=3.51`.
4. **Two Metric-Definition Nuances Identified in B0 Artifacts:**
   - **Throughput aggregation:** InferenceX's `request_metrics.py` computes `sum(output_tokens) / (max(end_ns) - min(start_ns))` (`3,419.1047 tok/s` for B0), whereas AIPerf's `profile_export_aiperf.json` reports `output_token_throughput.avg = 3,412.8627 tok/s` (B1's `summary.json` used AIPerf's `output_token_throughput.avg = 2,322.70 tok/s`, whereas `request_metrics.py` gives `2,331.48 tok/s` for B1). B1A will report **both** formulas.
   - **TPOT definition:** InferenceX `request_metrics.py:134` sets `tpot_stats = stats_for("tpot", itls)` (so B0's `mean_tpot = 3.70 ms` equals `mean_itl = 3.70 ms`). B1 reported both `inter_token_latency` (`4.594 ms`) and `1 / output_token_throughput_per_user` (`4.000 ms`). B1A will report **both** separately.
5. **Minor Client Version Difference (`agentx-harness 1.0.13` vs `1.0.14`):**
   - Full source diff between PyPI wheels `1.0.13` and `1.0.14` shows only O(1) warmup-lane counting (`agentic_replay.py`), client string deduplication (`string_dedup.py`), `CONVERSATION_CACHE_MIN_ENTRIES`, and `SO_RCVBUF>=0` validation (default remains `10485760`). Request generation, trace replay, and HTTP affinity headers are identical.

---

## 2. Field-by-Field Discrepancy Matrix

| Field | B0 (Run `41894132869`) | B1 (`baselines/local`) | Current `recipes.vllm.ai` (`dep4_c66`) | Proposed B1A (`baselines/aligned`) | Classification |
|---|---|---|---|---|---|
| **Container Image & Digest** | `vllm/vllm-openai:cu134-nightly-40941f2c...@sha256:13e92fcd...` | Identical digest | Same image (`amd64` digest `sha256:d2a073f6...`) | Identical digest | `MATCHED` |
| **vLLM / Torch / CUDA / NCCL** | `0.33.0rc1.dev573+g40941f2c4`, torch `2.16.0.dev20261009+cu134`, CUDA `13.4.1`, NCCL `2.30.7` | Identical | Identical | Identical | `MATCHED` |
| **NVIDIA Driver** | `580.159.03` | `580.159.03` | N/A | `580.159.03` | `MATCHED` |
| **Model Checkpoint** | `DeepSeek-V4.1-Flash` @ `314113f8` (0909) | `DeepSeek-V4.1-Flash-1017` @ `1bae0e10` (48/48 shards differ) | `1017` default (`fp8` variant uses base) | `DeepSeek-V4.1-Flash-1017` @ `1bae0e10` (`:ro`, offline) | `CHECKPOINT_REQUIRED_DIFFERENCE` |
| **GPU Topology & Isolation** | 4× B200 (`CUDA_VISIBLE_DEVICES=0,1,2,3`) | 4× B200 (UUID allowlist `0..3`, NUMA 0, NV18, non-root, `--cap-drop=ALL`) | `docker --gpus all --privileged` | Identical strict UUID isolation on GPU `0..3` | `HARDWARE_REQUIRED_DIFFERENCE` |
| **Host CPU / NUMA / DRAM / FS** | Intel Xeon 8568Y+ (192 CPUs, `0-191`), 1.49 TiB RAM free, NFS4 | AMD EPYC 9755, `--cpuset-cpus=0-31` (NUMA 0), `--memory=256g`, local NVMe EXT4 | Unconstrained | `--cpuset-cpus=0-31`, `--memory=256g`, `--shm-size=64g` | `HARDWARE_REQUIRED_DIFFERENCE` |
| **Parallelism** | TP1 / DP4 / EP4, DP-attn, `cumem`, `ep-weight-filter` | Identical | Identical | Identical | `MATCHED` |
| **External Router & Policy** | `vllm-router==0.1.14`, `consistent_hash`, `--intra-node-data-parallel-size 4`, `--disable-retries`, `--request-timeout-secs 14400`, `--worker-startup-timeout-secs 7200` | **Absent** (internal `vllm-rs` DP4 balancing) | `vllm-router` `consistent_hash` (omits `--disable-retries`) | **`vllm-router==0.1.14` restored with exact B0 flags** (`:30000 -> :30001`) | **`MISMATCHED` (Fixed in B1A)** |
| **Routing Key / Affinity** | `header:x-correlation-id:<uuid>` -> `X-data-parallel-rank=<0..3>` | None | `consistent_hash` | `header:x-correlation-id:<uuid>` -> `X-data-parallel-rank=<0..3>` | **`MISMATCHED` (Fixed in B1A)** |
| **Rust Frontend** | `VLLM_USE_RUST_FRONTEND=1` (external coordinator mode) | `VLLM_USE_RUST_FRONTEND=1` | `VLLM_USE_RUST_FRONTEND=1` | `VLLM_USE_RUST_FRONTEND=1` | `MATCHED` |
| **Prefix Caching & KV Cache** | `enable_prefix_caching=True`, `fp8`, `kv_cache_memory_bytes=12884901888` (`4,331,121` tok/rank), `gpu_memory_utilization=0.93` | Identical (`4,331,121` tok/rank) | Identical | Identical | `MATCHED` |
| **Scheduler / Batching** | `max_num_seqs=128`, `max_num_batched_tokens=32768`, `prefill_schedule_interval=96`, `long_prefill_token_threshold=3072`, `max_model_len=1048576` | Identical | Identical | Identical | `MATCHED` |
| **Attention / MoE / Indexer / Engram** | `FLASHMLA_MEGA_ATTN_DSV41` (`mxfp4`, sparse logits, ws=4), `deep_gemm_mega_moe`, `deep_select`, `flashinfer_autotune`, `engram` (`cpu_offload=false`, `embedding_across_dp=true`) | Identical | Identical | Identical | `MATCHED` |
| **Speculative Decoding** | DSpark 5, `probabilistic`, `synthetic AL=3.51` (throughput) / `block` (eval), adaptive off | Identical dual-mode | `block` default | Identical dual-mode | `MATCHED` |
| **Compilation & CUDA Graphs** | CLI `VLLM_COMPILE`, `FULL_AND_PIECEWISE`, capture `6..8190`, replay `6..4096`; runtime auto-sets `VLLM_USE_BREAKABLE_CUDAGRAPH=1` -> `CompilationMode.NONE` | Identical in all 3 M1 logs (`synthetic`, `block`, `prof`) | Identical CLI config | Identical | `MATCHED` |
| **Worker Env Vars** | `VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_RPC_TIMEOUT=600000`, `VLLM_LOG_STATS_INTERVAL=1`, `VLLM_SERVER_DEV_MODE=1`, `VLLM_ALLREDUCE_USE_SYMM_MEM=0`, `VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1`, `NCCL_CUMEM_ENABLE=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | Identical (`VLLM_*` + `NCCL_CUMEM_ENABLE=1`) | Identical | Identical | `MATCHED` |
| **Benchmark Client & Trace** | `agentx-harness==1.0.13`, `semianalysis_cc_traces_weka_062126`, `C=66`, `3600s`, `--server-metrics` on worker `:6100/metrics` | `agentx-harness==1.0.14` (replay identical), same dataset `23f152f6`, `C=66`, `3600s` | N/A | Same as B1, `--url :30000` (router), `--server-metrics :30001/metrics` (worker) | `MATCHED` |
| **Cluster IB / NVSHMEM Vars** | `NVSHMEM_REMOTE_TRANSPORT=none`, `NCCL_MNNVL_ENABLE=1`, `NCCL_IB_*` | Not set (single-node NVSwitch NV18) | Not set | Same as B1 | `NOT_APPLICABLE` |
