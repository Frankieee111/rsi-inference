# Framework Optimization Notes — vLLM / SGLang on B200 with DeepSeek V4.1 Flash

> Scope: serving-framework mechanisms that can move end-to-end AgentX throughput/latency for the RSI-001 baseline. Facts are pinned to the versions audited in M0 and tagged. A mechanism is a **hint** until baseline profiling shows it matters.
> Version anchors: vLLM 0.33.0 (commit `4ba787ec…`), SGLang main `2cbc6d00…`, InferenceX recipe `8cda79a…`.

## 1. Scheduler and continuous batching

- **vLLM V1** schedules running requests first, then waiting requests under a per-step token budget (`max_num_batched_tokens`) and a sequence cap (`max_num_seqs`). These are not fixed 2048/128: `EngineArgs` leaves the token budget unset and hardware-derived batch defaults apply (16,384 tokens / 1,024 seqs for ≥160 GiB GPUs such as B200). The frozen recipe explicitly overrides them (32768 tokens, 128 seqs on the primary). Chunked prefill is on by default; KV pressure preempts/recomputes. `[VERIFIED_UPSTREAM: vLLM config/scheduler.py + EngineArgs; corrected after adversarial verification]`
- **SGLang** default policy is FCFS, with `lpm`, `random`, `fcfs`, `dfs-weight`, `lof`, `priority`, `routing-key`, `hrrn`, `shortest-prefill-first`, `uniboost`. LPM raises cache hits but adds scheduling overhead; shortest-prefill-first reduces head-of-line blocking at the cost of fairness. `[VERIFIED_UPSTREAM: SGLang scheduler docs]`
- Our recipes: vLLM uses `prefill-schedule-interval` and `max-num-active-seqs`; SGLang uses `shortest-prefill-first` + `prefill-decode-interval`. Both are already tuned for the published points — re-tuning them is a new candidate only with profiling evidence.

**What to measure:** step time distribution, queueing delay, preemption count, batch-token utilization, and the split of prefill vs decode time. A scheduler change that lowers TTFT but starves decode may lower throughput.

## 2. KV cache and prefix reuse

- **vLLM PagedAttention**: fixed-size KV blocks, per-sequence block table, on-demand allocation; shared prefixes can share blocks. `[PAPER: arXiv 2309.06180]`
- **vLLM automatic prefix caching**: each block is hashed by parent hash + block tokens + extra hashes (LoRA, multimodal, cache salt); default hash is sha256 with pickle serialization, not guaranteed reproducible across versions. `[VERIFIED_UPSTREAM: vLLM prefix caching design]`
- **SGLang RadixAttention**: a radix tree of token spans; shared prefixes reuse nodes; eviction only removes evictable leaves under pressure. `[VERIFIED_UPSTREAM: SGLang radix cache docs]`
- **SGLang HiCache**: L1 GPU HBM, L2 host DRAM, L3 external storage (file/mooncake/hf3fs/nixl/aibrix); HiRadixTree tracks tiers and addresses; prefetch and write-back policies matter. `[VERIFIED_UPSTREAM: SGLang HiCache docs]`
- **Baseline mapping:** the secondary SGLang point uses HiCache ratio 2 with DRAM offload and requires a large host-DRAM budget (audit note: ~858 GB for the high-concurrency curve). The primary vLLM point uses no KV offload and 12 GiB per-rank KV memory. `[ALREADY_IN_BASELINE]`

**What to measure:** cache hit rate by prefix length, host↔device transfer time, allocator fragmentation, and whether offload bandwidth or capacity is the limiter.

## 3. Chunked prefill and prefill/decode interaction

- vLLM: chunked prefill on by default; `max_num_batched_tokens` controls the prefill chunk and decode piggybacking. A large chunk improves prefill throughput but can delay decode.
- SGLang: `chunked-prefill-size` 8192/65536 in our recipes; `prefill-decode-interval` (24–256) controls how often decode is interleaved.
- AgentX workloads are input-heavy and long-context; harness steps and the shared prefix distribution make cache behaviour central. `[VERIFIED_UPSTREAM + recipe]`

**Candidate lens:** imbalance between prefill and decode is a framework-level target; kernel-level wins may shift the optimum.

## 4. CUDA graphs and host overhead

- **vLLM** `CudagraphMode`: NONE / PIECEWISE / FULL / FULL_DECODE_ONLY / FULL_AND_PIECEWISE; default with piecewise compilation is FULL_AND_PIECEWISE (full graph for uniform decode, piecewise for prefill/mixed). Attention backends advertise graph-capture support levels. `[VERIFIED_UPSTREAM: vLLM CUDA graphs design]`
- **SGLang** captures graphs per phase with backend `full`/`breakable`/`disabled`, explicit capture batch sizes, max batch sizes and prefill max sequence length; breakable graphs split the forward into captured segments. `[VERIFIED_UPSTREAM: SGLang CUDA graph docs]`
- Our primary recipe captures decode sizes that are multiples of the 6-token DSpark verification block, up to 8190, plus decoder replay sizes. `[ALREADY_IN_BASELINE]`

**Pitfalls:** capture memory, graph invalidation on shape changes, host synchronization breaking replay, and profiler traces that hide per-kernel launches. Graph tuning must be measured end-to-end.

## 5. Speculative decoding (DSpark)

- vLLM `RejectionSampler` implements speculative sampling: draft tokens accepted by target/draft probability ratio, rejected positions resampled from the adjusted distribution; adaptive verification scores `(request, position)` slots by survival probability and admits the highest-value slots under a budget. `[VERIFIED_UPSTREAM: vLLM spec decode docs/source]`
- SGLang DSPARK: draft block size γ sets the verify window to γ+1; a ragged-verify scheduler admits a per-request subset using a pre-profiled SPS cost table plus confidence. `[VERIFIED_UPSTREAM: SGLang DSPARK docs/source]`
- InferenceX throughput runs use a **golden synthetic AL 3.51** (thinking-on, 5 drafts) and disable adaptive verification; evals use real verification. `[ALREADY_IN_BASELINE / measurement rule]`

**Optimization surface:** verification-length policy, graph capture sizes aligned to the verify block, draft/target kernel overlap, and acceptance-rate sensitivity to prompt/thinking mode. Never compare golden-AL throughput with real-verification throughput.

## 6. Parallelism: TP / DP attention / EP

- vLLM DP attention replicates weights per DP rank and processes independent batches; MoE DP ranks must align forward passes and synchronize expert layers every step, even for idle ranks. Experts are TP-sharded over DP×TP by default, or EP-sharded with `--enable-expert-parallel`. `[VERIFIED_UPSTREAM: vLLM DP attention docs]`
- SGLang DP attention (`--attn-dp-size N`) splits the TP group into attention-DP groups sharing one TP/EP FFN; each attention replica keeps its own KV, avoiding KV duplication for MLA. All-to-all dispatch/combine sits in the critical path. `[VERIFIED_UPSTREAM: SGLang DP attention docs]`
- Our primary point: TP1/DP4/EP4/DP-attn; secondary: TP4/DP4/EP4/DP-attn. `[ALREADY_IN_BASELINE]`

**What to measure:** all-reduce/all-to-all time share, DP-rank idle time, dummy-input overhead, and load imbalance across experts.

## 7. Engram placement

- vLLM Engram: startup builds a compressed token map; each n-gram order has multiple hash heads indexing static FP8 tables; retrieved rows are gated and added residually. `cpu_offload` controls host placement. `[VERIFIED_UPSTREAM: vLLM Engram docs]`
- Our primary recipe: `cpu_offload=false`, `embedding_across_dp=true`; SGLang secondary uses host tables with `per_rank` layout. The 196B Engram parameters dominate host/GPU memory choices. `[ALREADY_IN_BASELINE]`

**Candidate lens:** prefetch/transfer overlap and table layout only after profiling shows stalls; moving Engram on/off GPU changes the KV/activation budget.

## 8. Framework overhead and frontend

- vLLM V2 model runner + Rust frontend (`VLLM_USE_V2_MODEL_RUNNER=1`, `VLLM_USE_RUST_FRONTEND=1`) reduce Python overhead; tokenization mode `deepseek_v41` is required (no Jinja template at the local frozen revision).
- SGLang tokenizer backend `fastokens`/`huggingface`; agentic recipe uses `huggingface` for the DP router points and `fastokens` for low-concurrency points.
- AgentX uses AIPerf trace replay; request/response serialization and router policy can become the bottleneck at high concurrency.

**What to measure:** CPU utilization, Python/GC time, tokenizer time, HTTP queueing, and host→GPU submission gaps. Host-side gains can exceed kernel gains when the GPU is not saturated.

## 9. Memory sizing and allocator

- vLLM `gpu-memory-utilization` 0.93; per-rank KV memory 12 GiB on the primary point; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; cuMem allocator and EP weight filter enabled.
- SGLang `mem-fraction-static 0.76`, HiCache ratio 2, DRAM offload.
- KV/activation/Engram compete for HBM. A kernel that increases workspace can force a KV reduction and lose end-to-end throughput.

**Candidate lens:** allocator fragmentation, workspace sizing, and graph-capture memory are real but must be tied to measured OOM/headroom issues.

## 10. Already in the baseline (do not re-propose as a new gain)

`FULL_AND_PIECEWISE` graphs, DSpark 5-token with adaptive off, `max-num-seqs 128`, `prefill-schedule-interval`, chunked prefill, DP attention + EP, Engram across DP (primary), vLLM V2/Rust frontend, SGLang HiCache/DRAM offload (secondary), MegaMoE, FlashInfer autotune, DeepSelect. Check `baselines/inferencex/manifest.yaml` before writing a candidate.
