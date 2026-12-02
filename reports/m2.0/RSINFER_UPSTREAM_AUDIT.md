# M2.0 Phase 0 — Upstream RSInfer Repository Audit

> **Campaign:** `RSI-001` | **Milestone:** `M2.0` | **Audit Date:** `2026-12-02`
> **Upstream Repository:** `https://github.com/open-agent-infra/RSInfer`
> **Pinned Baseline Branch & Commit:** `master` @ `fd37e72101adf871a2f284c20a73c6be84e196ba` (`2026-11-30T14:40:30Z`)
> **Machine-Readable Lock:** [`baselines/rsinfer/upstream-lock.yaml`](../../baselines/rsinfer/upstream-lock.yaml)

---

## Executive Summary of Upstream Audit

RSInfer (`open-agent-infra/RSInfer`, Apache-2.0) is a standalone, microkernel-based LLM serving engine built specifically for live Recursive Self-Improvement (RSI). It is **not** a vLLM or SGLang plugin; it has its own process topology (`control` -> `nodeagent` -> `frontend`, `sched`, `worker` processes), IPC/record channels (`StepChannel` over ZMQ/shared-memory rings), scheduler (`core.sched`), radix prefix ledger (`core.state.alloc`), HTTP server (`frontend.http`), and unit hot-reload runtime (`unit.runtime`).

Direct source inspection of `master` (`fd37e721`) confirms strong checkpoint/topology support for `DeepSeek-V4.1-Flash-1017` on 4×SM100 (`DP4+EP4`), **but surfaces four major M2.0 comparability & integration gaps** that must be explicitly accounted for in Phase 2 before any formal benchmark comparison against B1A:

1. **DSpark / Synthetic Acceptance Length (`AL=3.51`) is UNSUPPORTED on DS1017:** `engine/models/ds1017/unit.py` explicitly skips all `mtp.*` draft tensors (`SKIPPED = ("mtp.", "vision.", "aligner.", "image_")`) and `engine/layers/ds1017/unit.py:581` raises `ValueError("layers.ds1017 runs no speculative step yet")` if `plan.draft_tokens` is set. Only `qwen38` implements `EAGLE/NEXTN` chain speculation (`spec.py`).
2. **External `vllm-router` `X-data-parallel-rank` Header Is NOT Honored; RSInfer Uses Native Prefix-Aware Domain Routing:** RSInfer runs 1 `frontend` + 1 `sched` host with `sched.domains = 4`. Waiting requests are routed inside `Scheduler._route()` (`engine/core/sched/loop.py:1192-1222`) to the domain with the longest `RadixLedger.match()` prefix hit, breaking ties by free rows (or queued prompt tokens when `sched.balance_prefill=true`). It never reads `X-Correlation-ID`, `X-Session-ID`, or `X-data-parallel-rank`.
3. **OpenAI HTTP Frontend (`engine/frontend/http/api.py`) Has Critical Gaps vs InferenceX `agentx-harness==1.0.14` & Quality Suite:** RSInfer's `OpenAICompletionRequest` only supports `messages` with `role: Literal["system", "user", "assistant"]` (no `tool` role, no `tools` schema, no `tool_calls`, no `max_completion_tokens`, no `stream_options`, no `logprobs`, no `reasoning_content` extraction, no `/metrics` Prometheus endpoint, and no `/reset_prefix_cache`).
4. **External Kernel Dependencies Exceed the Frozen vLLM Image:** RSInfer's `deepinfer` DS1017 backend requires `deep_gemm`, `flash_mla`, `tile_kernels`, `deep_select` (plus `tilelang` and optionally `deep_ep`), as well as `msgspec` and `pyzmq`.

---

## Detailed 17-Point Audit Matrix

### 1. Upstream Commit & Release Tags
- **Default branch (`master`):** `fd37e72101adf871a2f284c20a73c6be84e196ba` (`2026-11-30T14:40:30Z`, `"Merge pull request #5 from lxycopper/mooncake-kv-engine"`).
- **Release tags:** None (`git tag -l` returns empty).
- **Remote branches audited:**
  - `master` (`fd37e721...`) — **Selected for B2** per M2.0 specification.
  - `optimized-deepinfer` (`c5dc51d8...`) — Vendors standalone AKA DS1017 source wheel (`be1b29a`), layout-based prefill kernel selection (`b3d75be`), EP4 memory locality callback (`32559ac`), and `--aka-profile`/`--aka-warmup` benchmark options. **Excluded from B2** (recorded for future M2+ reference only).
  - `exp/agentx-opt` (`d7825300...`) — Adds NVLink5 vocab-parallel greedy LM head, multi-stream decode overlap, and zero-copy worker path (`a81efef`). **Excluded from B2** (recorded for future M2+ reference only).
  - `fix/orphan-build-cleanup` (`c7a1947e...`), `fix/participant-lease-check` (`1e6944d8...`) — Ancestor/PR fix branches already represented on/before `master`.

### 2. License & Redistribution Restrictions
- **Repository license:** `Apache-2.0` (`LICENSE`).
- **Third-party licenses preserved in subdirectories:**
  - SGLang (`e838360`) derivatives: `Apache-2.0` (`engine/{executors,layers,models,state,worker,kernels/reference,kernels/flashinfer,kernels/triton,kernels/cuda,sched/reqs,core/state/weights,frontend/tokenizer}/LICENSE.sglang`).
  - `mini-sglang` (`9a91cfa`) derivatives: `MIT` (`engine/{frontend,core/sched,core/state/alloc}/LICENSE.mini-sglang`).
  - DeepSeek checkpoint reference (`inference/model.py`, `kernel.py`): `MIT` (`engine/kernels/{ds1017,tilelang}/LICENSE.deepseek`).
  - DeepInfer (`a679bb8`) derivatives: `Apache-2.0` (`engine/kernels/deepinfer/tilelang_ops/LICENSE.deepinfer`, `engine/policies/eplb/LICENSE.deepinfer`).
- **Restrictions:** Standard Apache-2.0 / MIT attribution and notice preservation; no copyleft or proprietary license blockers in `master`.

### 3. Supported Python, CUDA, PyTorch & GPU Architectures
- **`pyproject.toml` / `uv.lock` (CPU & base GPU / Qwen3.8):**
  - Python `>=3.12` (locked `3.12` in CI `.github/workflows/ci.yml`).
  - Core: `msgspec==0.22.0` (`>=0.19`), `pyzmq==27.3.0` (`>=26`).
  - Frontend: `transformers==5.22.1` (`>=5,<6`), `jinja2==3.1.6`, `fastapi==0.162.2`, `uvicorn==0.54.0`.
  - GPU extra: `torch==2.11.0+cu130`, `safetensors==0.8.0`, `triton==3.6.0`, `flashinfer-python==0.7.2`.
- **DS1017 production (`deepinfer`) backend (`doc/specs/v1-ds1017.md` §9.2 & `deploy/serve_ds1017.sh`):**
  - Requires **SM100 (NVIDIA Blackwell B200/B300)** (`engine/kernels/deepinfer/unit.py:64`: checks `"sm_100" in devices[0].capabilities`).
  - Upstream documented SM100 environment (`doc/specs/v1-ds1017.md` §9.2) used `torch==2.13.0+cu132`, CUDA `13.2` (`nvcc >= 13.1` required by `flash_mla`), `NCCL 2.32.3`, `deep_gemm 2.8.2`, `flash_mla 1.0.0`, `tile_kernels 2.1.0`, `deep_select 1.0.0`, `tilelang 0.1.15`.
  - `deploy/serve_ds1017.sh` dynamically aligns `CUDA_HOME` / `nvcc` / `LD_LIBRARY_PATH` / `TRITON_PTXAS_PATH` with `torch.version.cuda` and adds `nvidia.cu13` headers to `CPATH`.

### 4. Supported DeepSeek V4.1 Flash-1017 Configurations
- Verified directly against our local `<LOCAL_MODEL_DIR>` (`configs/local/models.yaml`) `config.json` and `model.safetensors.index.json` (`96,085` tensors):
  - `models.ds1017` (`DeepseekV41ForCausalLM`, `model_type="deepseek_v41"`) declares and loads all `93,378` backbone tensors (`40` layers, `hidden_size=5120`, `64` heads × `512` dim, `384` routed FP4 experts + `1` shared FP8 expert, `4`-stream mHC, `2` Engram tables at layers `1, 14`, Sparse MLA + SWA `128`).
  - `2,707` tensors (`mtp.*`, `vision.*`, `aligner.*`, `image_*`, `*bias_vl`) are cleanly skipped (`SKIPPED` in `engine/models/ds1017/unit.py:42`).
  - **Weight format compatibility:** Reads checkpoint safetensors **read-only** directly; performs in-memory weight/scale packing (`formats.pack_scales`, `w1`+`w3` -> `w13` stacking, `wo_a` dequantization/re-pack, `formats.expert_layout` row permutation). No persistent conversion needed.
  - **Engram compressed token map:** If `engram_token_map.json` is absent in the read-only checkpoint directory, `layers.ds1017/unit.py:1622-1631` builds it **in memory** from `tokenizer.json` and checks `size == 99092` (`engram_compressed_vocab_size`).
  - **Modes:** `dsv4.backend` supports `auto`, `reference` (pure PyTorch), `tilelang` (reference TileLang, non-capturable), and `deepinfer` (SM100 production). `dsv4.yoco_mode` supports `off`, `compact` (`serve_ds1017.sh` default `yoco_clip=140`), and `mask`. Optional online EPLB (`eplb.interval`, `eplb.window`, `eplb.extra_experts`, default `0` / off).
  - **Model dtype:** `model.dtype` must be `"bf16"` (`engine/models/ds1017/unit.py:141`). KV/state cache formats follow DeepInfer (`ring` SWA FP8 `528 B/tok`, `kv` latent FP4 `288 B/latent`, `ik` indexer key FP4 `68 B/latent`, `page_size=128` default).

### 5. Required Kernel Libraries
- `engine/kernels/deepinfer/unit.py:22`: Hard requires `("deep_gemm", "flash_mla", "tile_kernels", "deep_select")` — if any is missing from `importlib.util.find_spec()`, the `kernels.deepinfer` unit registers **zero** solutions and silently falls back unless `--ds-backend deepinfer` fails resolution!
- Additional libraries used:
  - `tilelang` (optional `tilelang` backend; `deepinfer/tilelang_ops/` uses vendored TileLang Python ops at runtime, so `tilelang` package is required for `fused_norm_rope_hadamard_cast_store_kvcache`, `load_paged_kv_cache`, `store_kv_cache`, `compress`, `candidate_blocks`, `convert_kv_index`!).
  - `triton` (used by `kernels.deepinfer.sampling` and `kernels.ds1017_triton.NvlinkEngram` when `deepinfer.nvlink_engram=true`).
  - `deep_ep` (optional fallback for `ds.engram_fetch@1` if `NvlinkEngram` fails or `deepinfer.nvlink_engram=false`).

### 6. DeepInfer Dependencies & Integration Boundaries
- RSInfer does **not** import `deepinfer` Python package directly; it integrates DeepInfer's four kernel libraries (`deep_gemm`, `flash_mla`, `tile_kernels`, `deep_select`) plus vendored `tilelang_ops` (from DeepInfer commit `a679bb8`) inside `engine/kernels/deepinfer/` (`ops.py`, `mega.py`, `sampling.py`, `tilelang_ops/`).
- Two optional `deep_gemm` C++/CUDA patches ship alongside RSInfer (`engine/kernels/deepinfer/ep4-dispatch.patch`, `ep4-prefill-tiles.patch`) for single-CTA EP4 dispatch (`num_tokens <= 128`) and `block_m=240` tile heuristics for `num_experts=416`.
- Known arithmetic differences vs checkpoint reference (`ops.py:9-20`): (1) `moe_experts` & `shared_expert` quantize SwiGLU from `fp32` directly to `fp8` rather than rounding to `bf16` first; (2) `hc_mixes` uses `tf32_hc_prenorm_gemm`; (3) `fake_quant_fp4` with `e4m3` scale multiplies by reciprocal instead of dividing.

### 7. DP4 / EP4 Execution Topology
- `deploy/rsinfer.py:258-265`: Launches `1` `control` process (`core.control`), `1` `nodeagent` (`host-a`), `1` `frontend` process, `1` `sched` process (`leads_epochs=True`), and `4` `worker` processes (`per_rank=True`, `mesh={"dp": 4}`, `RankPlacement(rank, "host-a", gpu)`).
- Each worker runs on 1 physical GPU (`tp=1` per rank), communicates via `worker.comm` (`torch.distributed` gloo control + `comm.device_backend="nccl"` device group), shards routed experts (`384/4 = 96` experts/rank + optional `eplb.extra_experts`) and Engram tables (`rows/4` per rank).
- All 4 domains step synchronously (`Scheduler._send_plan()` sends empty plans to idle domains; idle ranks invoke `model.idle()` / replayed idle CUDA graphs when `dsv4.graph_idle_experts=true` so collective `fp8_fp4_mega_moe` never deadlocks).

### 8. Prefix Caching & Session Routing Mechanisms
- **Per-domain prefix cache:** `alloc.radix_cache=true` (default in `serve_ds1017.sh` / `rsinfer.py`) instantiates `4` independent `RadixLedger` instances (`ledger.domains@1`), 1 per DP rank/domain (`engine/core/state/alloc/unit.py:197`). Page size is `128` tokens (`DS 1017` default). For YoCo `compact` (`yoco_clip=140`), `PrefixSnapshot` checkpoints SWA slots at step end while keeping compressed KV pages shared (`alloc/radix.py:24-25`).
- **Routing (`core.sched/loop.py:1192-1222`):** `Scheduler._route()` assigns each waiting request to the open domain with the **longest `RadixLedger.match(rid, prompt_tokens)`** prefix match, breaking ties by `free_rows` (or `-queued_prompt_tokens` if `sched.balance_prefill=true`, a live config key).
- **Important difference vs B1A:** Because RSInfer uses a single scheduler holding all 4 domain radix trees, prefix affinity works **by token prefix matching** rather than HTTP `X-Correlation-ID` / `X-Session-ID` headers (`vllm-router consistent_hash`). However, `Scheduler` **only runs 1 scheduling domain selection per step** and never reads HTTP headers. Also note: `sched.prefill_coalesce_s`, `sched.prefill_interval`, `sched.overlap_lead_s`, and `sched.balance_prefill` default to `0`/`false` on `master` (whereas `exp/agentx-opt` tunes them).

### 9. Speculative Decoding Support
- **DS1017 (`models.ds1017`, `layers.ds1017`): NOT SUPPORTED on `master` (`fd37e721`).**
  - `models.ds1017` skips all `mtp.*` weights (`SKIPPED = ("mtp.", ...)` at `unit.py:42`) and has no `draft_tokens` attribute.
  - `layers.ds1017/unit.py:581`: `if plan.draft_tokens: raise ValueError("layers.ds1017 runs no speculative step yet")`.
  - `executors.pytorch/unit.py:433`: `if not getattr(model, "draft_tokens", 0): raise ValueError(...)`.
  - Only `models.qwen38` supports `spec.algorithm="eagle"` (`EAGLE/NEXTN`).

### 10. Synthetic Acceptance Length Support
- **UNSUPPORTED across the entire RSInfer repository.** Grep across `engine/` and `deploy/` for `dspark` and `synthetic` returns zero implementation matches; `executors/pytorch/spec.py` only implements EAGLE/MTP chain verification (`spec.algorithm in ("", "eagle")`).

### 11. OpenAI-Compatible HTTP API Support
- Implemented in `engine/frontend/http/api.py`:
  - **Endpoints:** `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, `DELETE /v1/requests/{uid}`.
  - **Missing endpoints vs vLLM:** No `/metrics` (Prometheus), no `/reset_prefix_cache`, no `/start_profile` / `/stop_profile` HTTP routes.
  - **Request schema restrictions (`OpenAICompletionRequest`, lines 49-65, 243-256):**
    - `messages`: `role: Literal["system", "user", "assistant"]`, `content: str` — **rejects `role="tool"` (HTTP 422)**, **ignores/drops `tools` / `tool_choice`**, **ignores `max_completion_tokens`** (uses `max_tokens` default `16`), **ignores `stream_options`** (always emits `usage` on final SSE chunk), **ignores `logprobs`** (never returns token/top logprobs), rejects `n != 1`, rejects non-zero `presence_penalty` / `frequency_penalty`, and enforces `max_tokens <= frontend.max_tokens` (default `4096`, configurable at startup).
    - **Response fields:** Chat responses emit `choices[0].message = {"role": "assistant", "content": content}` with **no `reasoning_content` / `reasoning` parser** and **no `tool_calls` parser** (raw DSML/thinking tags stay inline in `content`), and `usage` omits `prompt_tokens_details.cached_tokens`.

### 12. AgentX Compatibility
- **Upstream RSInfer `tests/gpu/ds1017_bench/agentx_driver.py`:** Does **not** use HTTP or `agentx-harness`; it uses `StepChannel` (direct pre-tokenized ZMQ/SHM IPC to `sched`) on a custom 48-session / 16-session dataset (`cc-traces-weka-062126-256k`) with `C=16, 24, 48` and `yoco_clip=140`.
- **Frozen InferenceX `agentx-harness==1.0.14` (via AIPerf HTTP client):** Will **FAIL** against unmodified RSInfer `frontend.http` on multiple fronts (detailed in Phase 2 audit): `max_completion_tokens` vs `max_tokens=16` default, `role="tool"` / `tools` in multi-turn CC traces (`HTTP 422`), `frontend.max_tokens=4096` cap, and missing `/metrics` Prometheus scrape endpoint.

### 13. Hot-Reload Architecture
- Microkernel boundary in `engine/framework.toml`: `core`, `core.{common,context,ipc,nodeagent,supervisor,change,control}`, `unit`, `unit.runtime`, `platforms.*` require **full engine restart**.
- All serving logic (`frontend.*`, `core.sched`, `policies.*`, `core.state.alloc`, `core.plan`, `core.worker`, `executors.pytorch`, `models.*`, `layers.*`, `kernels.*`, `worker.*`, `state.*`) are hot-reloadable **Units** (`unit.toml`).
- `core.change` (`coordinator.py` + `participant.py`) executes a 2-phase transaction: `RECEIVED -> CHECKED (core.manifest) -> PLANNED (core.deps) -> PREPARING -> PAUSING (empty-engine drain + quiesce at epoch E) -> EXECUTING (reload units, recapture graphs) -> COMMITTING -> RESUMING` (`doc/specs/change.md`, `empty-apply.md`).
- **Live config keys (`binding="live"`):** Apply immediately without draining or reloading (e.g., `sched.overlap`, `sched.balance_prefill`, `sched.prefill_interval`, `dsv4.yoco_paged_consumer`).
- **RSI infrastructure separability:** The unit runtime, nodeagent, supervisor, and control-plane process (`core.control`) are integral to process launch, IPC directory lookup, and step orchestration; there is **no supported "RSI-disabled" serving mode**.

### 14. Rollback Mechanisms
- On `Prepare` / `Pause` / `Execute` failure (or coordinator timeout), `Coordinator` writes `Abort` to `events.sqlite` and instructs participants to roll back via `UnitRuntime._rollback()`.
- **Known multi-rank rollback limits:**
  - If a rank crashes (`StepFailure` or CUDA sticky error) during `Execute` or `_rollback` while peers enter cross-rank collectives (`all_gather_into_tensor` in `core.plan` / `eager_padding_step`), peers can block up to `comm.timeout_s` (`1800 s`) / `change.execute_timeout_s` (`3600 s`) (`doc/framework-bugs/2026-11-16-partial-rank-reload-failure-hangs-rollback-collectives.md`, status: **UNFIXED**).
  - If a `Commit` or `Resume` ack fails after the commit decision is logged, engine enters `change.recovery_required` and requires a **full engine restart** (`doc/specs/change.md` §4.8).

### 15. CUDA Graph Recapture Requirements
- Configured via `plan.cuda_graph` (`auto`/`off`/`required`; `serve_ds1017.sh` passes `auto` and buckets `1,2,4,8,12,16,24,32,48,64,96,128` when `max_rows=128`).
- `core.plan` registers `ctx.derived("decode_graphs", rebuild="", units=...)` (`doc/specs/cuda-graph.md`). Any code or startup-config change to `kernels.*`, `layers.*`, `models.*`, or `core.plan` triggers **reload of `core.plan` during `Execute` (paused empty engine)**, which destroys the old graph pool and **recaptures all decode buckets** (reported `58–74 s` for 4×SM100 DS1017 in `doc/rsi/2026-11-16-ds1017-hot-apply-time-saved.md`).
- Live config changes (`sched.overlap`) and scheduler-only reloads (`policies.fcfs`, `core.sched`) do **not** invalidate or recapture worker CUDA graphs (`2–6 s`).

### 16. Weight & KV State Preservation Guarantees
- **Weights (`core.state.weights`, `kind="state"`):** Stay resident in GPU HBM across reloads of `models.*`, `layers.*`, `kernels.*`, `executors.pytorch`, `core.plan`, `core.sched`, and `policies.*`. `WeightStore.load()` checks generation/declarations and avoids re-reading safetensors unless `weights.path`, `model.dtype`, `eplb.extra_experts` (slot count), or `core.state.weights` itself changes. `experts.layout` and `experts.placed` tensors persist in the weight store so EPLB placement survives model reloads (`doc/framework-bugs/2026-11-16-eplb-model-reload-resets-maps-without-restoring-weights.md`).
- **KV / SWA state (`state.kv.paged`, `state.swa.slots`, `core.state.alloc`):** Under `empty-apply.md`, every non-live `apply` requires an **empty engine** (`--wait-empty` or `--force`), so there are no in-flight requests. Worker KV/SWA buffers remain allocated unless `state.kv.*` or `holder.*` config/code changes. Prefix cache entries in `RadixLedger` (`core.state.alloc`) survive worker-only reloads (`layers.*`/`kernels.*`) **only if** `core.state.alloc` itself is not reloaded (if `core.state.alloc` or `state.kv.*` reloads, the radix tree is rebuilt empty).

### 17. Known Bugs & Current Limitations (`doc/framework-bugs/` & `doc/specs/v1-ds1017.md`)
1. **Unfixed — Partial-rank reload failure hangs rollback collectives** (`2026-11-16-partial-rank-reload-failure-hangs-rollback-collectives.md`): Sticky CUDA error on 1 rank causes remaining 3 ranks to hang on `all_gather_single` up to `comm.timeout_s` (`1800 s`).
2. **Unfixed — Idle restarted worker `Pause` 30s timeout** (`2026-11-15-a-restarted-worker-times-out-on-pause-while-idle.md`): After a process-restart change while idle, the next in-place `apply` times out after `30 s` because `host.epoch` is `None` until 1 request runs.
3. **OOM risk with `sched.token_budget=32768` at `--mem-fraction 0.85`** (`.claude/skills/rsinfer/SKILL.md:120`, `doc/rsi/2026-11-16-ds1017-hot-apply-time-saved.md:34`): `serve_ds1017.sh` lowered default `--mem-fraction` to `0.80` for stability with `token_budget=32768`.
4. **Control-plane `stop` latency (`60–90 s` reported)** (`deploy/README.md`).
5. **EPLB / EP scaling:** Changing `comm.size` (number of GPUs/workers) requires full engine restart (`stop` -> `serve`).
6. **DS1017 feature gaps vs B1A:** No DSpark speculative decoding, no synthetic acceptance length, no `logprobs`, no reasoning/tool-call parser, no `role="tool"`, no `/metrics`, no `/reset_prefix_cache`.
