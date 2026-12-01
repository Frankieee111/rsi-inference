# M0 Preparation Report — RSI-001

> Report date: 2026-12-01. Milestone: **M0 — Environment, Knowledge and Skills Preparation**.
> M0 is preparation only: **0 GPU-hours, 0 model downloads, 0 benchmark runs, 0 inference servers, 0 service changes**.

## A. Executive summary

### Final status
**M0 is complete as a preparation milestone.** All required artifacts exist, all static validation passes, and the baseline/skills/knowledge/governance handoff is ready. No functional claim about GPU performance is made.

### Is M0 exit condition met?
Yes, with two compatibility gates deliberately PARTIAL:
- Runtime loading of project skills under Claude Code and Antigravity is **not** tested (`PARTIAL`); static structure and symlinks resolve.
- All other gates PASS, including GitHub synchronization (commit and `m0-preparation-v0.1.0` tag) after this report.

### Is M1 ready to execute?
**No, not today.** M1 is prepared but blocked by hardware availability:
1. All eight GPUs are occupied; GPU 0–3 (the approved set) host a foreign root-owned SGLang service.
2. The local checkpoint (1017) differs from the published InferenceX base checkpoint; M1 must run an **approximate/local baseline**, not a strict reproduction.
3. Prompt encoding, image pull, disk headroom, and (for SGLang) ~858 GB host DRAM require owner decisions.

### Completed
- Environment, model, baseline, skills, kernel-resource and upstream audits.
- Frozen reference recipe + evidence ledger for the primary and secondary InferenceX targets.
- 15 canonical skills with two harness compatibility layers and license/provenance records.
- Knowledge base with 27 evidence-tagged upstream optimization records.
- Campaign protocol, budget policy, machine-readable campaign manifest, isolation plan, read-only preflight, static validator.
- M1 handoff with a concrete checklist.

### Not completed / deferred
- Baseline reproduction (M1).
- Runtime validation of any skill, profiler, kernel or container.
- GPU isolation enforcement (requires an actual run and admin/owner coordination).

## B. Existing model

| Item | Result |
|---|---|
| Model | DeepSeek V4.1 Flash 1017 |
| HF repo / revision | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| Revision verification | VERIFIED via local `.git` metadata (read-only); weights not re-hashed |
| Payload | 510,286,023,000 B, 48 safetensors shards, 96,085 tensors; 763.2B parameters excluding scales |
| Architecture | 40 layers (20 encoder + 20 decoder, CED), 384 routed experts (6 active), CSA2 sparse MLA, Engram at layers 1/14 (196B), DSpark 5-token MTP, FP4 main KV design, vision encoder, 1M context |
| Serving precision | MXFP8 block-quantized linears + MXFP4 routed experts; BF16 embeddings/head; FP32 norms |
| License | MIT |
| Local path | stored in gitignored `configs/local/models.yaml` |
| Reuse | Read-only reuse approved; no download, copy, move, chmod/chown or full hash sweep |
| InferenceX comparison | InferenceX used base `deepseek-ai/DeepSeek-V4.1-Flash` @ `314113f8…` (verified in server logs). Configs/tokenizer/index are byte-identical, but **48/48 weight shards differ**. |
| Match status | **WEIGHTS DIFFER** → local reproduction is `APPROXIMATE_REPRODUCTION` or `LOCAL_BASELINE`; never strict. |
| Prompt encoding | Base ships a 15,348-B Jinja template; local `1bae0e1` has none; 1017 main `08c8657f` adds a different 16,722-B template. Must align explicitly in M1. |

## C. InferenceX baseline

### Selected targets

| | Primary | Secondary |
|---|---|---|
| Framework | vLLM | SGLang |
| Hardware | 4× B200 (single node, physical 0–3 placement observed) | 4× B200 |
| Parallelism | DP4 / EP4 / DP-attn (TP1) | DP4 / EP4 / DP-attn (TP4) |
| Concurrency | 66 | 256 |
| Image | `vllm/vllm-openai:cu134-nightly-40941f2c…@sha256:13e92fcd…` | `lmsysorg/sglang:nightly-dev-cu13-20261107-e45e1d0c@sha256:81eb456a…` |
| CUDA / driver | 13.4.1 / 580.159.03 | 13.0.3 / 580.159.03 |
| Published output throughput | **3,419.10 tok/s** | **10,210.90 tok/s** |
| Mean TTFT / TPOT | 1.989 s / 3.70 ms | 1.517 s / 7.91 ms |
| KV offload | none | DRAM HiCache (~858 GB at high concurrency) |
| Run | [41894132869](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/41894132869) | [42416000043](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/42416000043) |
| InferenceX commit | `becc63b5…` | `cf4008c7…` |
| Dashboard snapshot | 2026-11-05 | 2026-11-09 |

### Recipe essentials
- AgentX trace replay, dataset `semianalysisai/cc-traces-weka-062126` @ `23f152f6…` (393 traces, max observed context 996,579 tokens), agentx-harness 1.0.14 / AIPerf engine 1.0.13, duration 3600 s, 10 warmup requests/lane + 4 primers.
- vLLM: FULL_AND_PIECEWISE CUDA graphs (capture sizes aligned to the 6-token DSpark block), FlashMLA sparse attention, MXFP4 indexer KV, DeepSelect Top-K, DeepGEMM Mega-MoE, Engram across DP (GPU-resident), DSpark 5 drafts, golden AL 3.51 for throughput.
- SGLang: HiCache ratio 2/write-back/direct IO, MegaMoE AllToAll, FlashInfer MXFP4 MoE runner, per-rank Engram host tables, DSPARK block 5.
- Accuracy: lm-eval GSM8K 5-shot, n_eff 1319, threshold 0.90; the c66 point has no standalone eval (covered by an 8-GPU c576 eval in InferenceX grouping).

### Evidence quality
- Dashboard API returned 245 DSV4.1 agentic rows; the latest snapshot has 22 B200 AgentX rows (5 vLLM 4-GPU + 11 SGLang 4-GPU plus 8-GPU rows). The API also exposes older image-generation rows (47 B200 dsv41flash agentic rows across generations); the audit targets the pinned images only.
- Both runs are successful attempt-1 `pull_request` runs; 17 successful B200 4-GPU runs since 2026-09-11 were traced.
- Downloaded `bmk_*` artifacts match dashboard rows exactly (max abs diff 0.0 for the primary run).
- Adversarial verification: no fabricated numbers/IDs/digests; checkpoint conclusion independently reproduced from server logs and HF LFS hashes; provenance verification confirmed 31/33 license/path/commit claims (2 UNVERIFIED are runtime vendor numbers and a truncated JSON tail, not contradictions).
- Full detail: `docs/m0/INFERENCEX_BASELINE_AUDIT.md`; machine-readable: `baselines/inferencex/manifest.yaml`.

## D. Skills and resources

| Resource | Source | Commit | Purpose | Install status | Claude Code | Antigravity | Runtime validation |
|---|---|---|---|---|---|---|---|
| `inferencex-baseline-reproduction` | Project-authored | n/a | M1 baseline protocol | STATIC_VALIDATED | Yes (symlink) | Yes (symlink) | Not applicable (docs) |
| `agentx-serving-benchmark` | Project-authored | InferenceX `8cda79a…` | AgentX/AIPerf benchmark mechanics | STATIC_VALIDATED | Yes | Yes | RUNTIME_UNVERIFIED |
| `upstream-pr-research` | Project-authored | n/a | GitHub PR/issue evidence research | STATIC_VALIDATED | Yes | Yes | Not applicable (docs) |
| `model-pr-history-research` | Project-authored | n/a | Model-specific PR history method | STATIC_VALIDATED | Yes | Yes | Not applicable (docs) |
| `torch-profiler-analysis` | Project-authored | n/a | Framework trace attribution | STATIC_VALIDATED | Yes | Yes | RUNTIME_UNVERIFIED |
| `blackwell-kernel-optimization` | Project-authored | n/a | SM100 kernel workflow | STATIC_VALIDATED | Yes | Yes | RUNTIME_UNVERIFIED |
| `correctness-performance-validation` | Project-authored | n/a | Promotion gates/ledger | STATIC_VALIDATED | Yes | Yes | Not applicable (docs) |
| `rsinfer-hot-patch` | Project (summary of RSInfer) | RSInfer `fd37e721…` | Hot-update boundary | STATIC_VALIDATED | Yes | Yes | RUNTIME_UNVERIFIED |
| `ncu-report-skill` | mit-han-lab/ncu-report-skill | `c7980a43…` | Nsight Compute analysis | STATIC_VALIDATED | Yes | Yes | RUNTIME_UNVERIFIED |
| `vllm-bench-serve` | vllm-project/vllm-skills | `c9962341…` | Serving benchmark | STATIC_VALIDATED | Yes | Yes | RUNTIME_UNVERIFIED |
| `vllm-prefix-cache-bench` | vllm-project/vllm-skills | `c9962341…` | Prefix-cache benchmark | STATIC_VALIDATED | Yes | Yes | RUNTIME_UNVERIFIED |
| `perf-nsight-systems` | NVIDIA/TensorRT-LLM | `83c55dd6…` | nsys timeline analysis | STATIC_VALIDATED | Yes | Yes | RUNTIME_UNVERIFIED |
| `perf-workload-profiling` | NVIDIA/TensorRT-LLM | `83c55dd6…` | CUDA-event instrumentation | STATIC_VALIDATED | Yes | Yes | RUNTIME_UNVERIFIED |
| `rsinfer` | open-agent-infra/RSInfer | `fd37e721…` | RSInfer directory map/hot apply | STATIC_VALIDATED | Yes | Yes | RUNTIME_UNVERIFIED |
| `optimize-kernels-with-aka` | open-agent-infra/RSInfer | `fd37e721…` | AKA kernel research route | RUNTIME_UNVERIFIED | Yes | Yes | Requires SDK/backend |

- Canonical source: `skills/<name>/`; compatibility layers are symlinks (no duplicated content).
- Licenses/provenance: `skills/SOURCES.yaml`, each skill's `PROVENANCE.md` + `UPSTREAM_LICENSE`, and `THIRD_PARTY_NOTICES.md`.
- Blocked for vendoring (no license): BBuf/AI-Infra-Auto-Driven-SKILLS, BBuf/KDA-Pilot. External references only.

## E. Knowledge base

### Topics established
- `knowledge/blackwell.md` — B200/SM100 compute, HBM, TMEM/TMA, occupancy, NVLink, power, with source tags and B200-vs-GB200/B300 separation.
- `knowledge/deepseek-v41-flash.md` — CED, CSA2 sparse MLA, hierarchical indexer, MoE, Engram, DSpark, FP4 KV, kernel flow, reference-implementation caveats.
- `knowledge/framework-optimization.md` — scheduler, PagedAttention/RadixAttention/HiCache, chunked prefill, CUDA graphs, DSpark/adaptive verification, DP attention/EP, Engram placement, frontend overhead.
- `knowledge/kernel-optimization.md` — FlashMLA, DeepGEMM, DeepEP, FlashInfer, CUTLASS tcgen05, TMA/warp specialization, fusion, quant/layout, collective constraints.
- `knowledge/upstream-optimization-index.yaml` — 27 records + 12-repo monitoring index + 21 already-in-baseline items + 19 candidate-gap notes.

### Upstream optimization records
27 records (15 model/kernel, 12 serving) with verbatim evidence, merged commits/PRs, tested hardware and applicability tags. Examples:
- vLLM DeepSelect auto-rank on SM100 (#66352), Engram host-NUMA cuMem sharing (#62359), KV-block CPU cost (#65831), EPLB copy-back (#66660).
- SGLang DSpark prefill/decode fusion (#39370), decoder replay tail graphs (#45107), DP scheduler sync collapse (#34338), HiCache write-back overlap (#50469), batch-1 host-work reduction (#50032), radix verify top-K (#46186), DSpark MXFP8 LM head (#49595), mHC/MXFP8 autotune (#53032).

### Already in the baseline (do not re-propose)
FlashMLA sparse attention, MXFP4 indexer KV + sparse logits, DeepSelect Top-K, DeepGEMM Mega-MoE/Mega-mHC, FlashInfer autotune, EP weight filter, cuMem allocator, FULL_AND_PIECEWISE graphs, DSpark 5 with adaptive off, Engram across DP (primary), SGLang HiCache/DRAM offload (secondary), vLLM V2/Rust frontend, chunked prefill and tuned scheduler intervals.

### Potential opportunities (hints, not selected candidates)
- Newer nightly features merged after the frozen image commits (e.g. SGLang #50032/#50469/#46186/#53032, vLLM #65831/#66352) — require a nightly bump and full re-baseline.
- SGLang opt-in persistent MXFP4 decode MoE, W4A4 MegaMoE (accuracy-gated), Engram local-gather (SM103-gated, not B200).
- Framework host-overhead reduction at low concurrency; HiCache eviction overlap on the secondary target.
- Kernel-level: DSpark verify-path top-K, sparse MLA decode tile/P DL techniques, Mega-MoE layout/tuning — only after profiling.

### Recommended profiling focus for M1
1. Decode step time and CPU launch gaps at the primary c66 point (DSpark + DP4 EP4).
2. Prefill/indexer cost at long context (first Full indexer vs Reindex layers).
3. MoE dispatch/combine vs expert GEMM time under EP4.
4. Engram host/GPU traffic (primary GPU-resident; secondary host tables).
5. KV/cache behaviour and host DRAM pressure on the SGLang secondary.

## F. Resource and safety

| Item | M0 usage |
|---|---|
| GPU experiments | **0 GPU-hours**; only read-only `nvidia-smi` queries (no CUDA init, no model load) |
| Model downloads | **0**; local checkpoint untouched |
| Inference servers / containers | **0 launched** |
| Profiler captures | **0** |
| Production/foreign services | **No signal, restart, reconfiguration or attachment** |
| System changes | None (no driver/CUDA/Docker/systemd/Kubernetes changes) |

- Isolation design: approved/protected UUID allowlists, device-level allowlist, non-root/capability-dropped containers, cpuset/memory/port budgets, project labels, safe cleanup. Status: `GOVERNANCE_DESIGNED` / `STATIC_CHECKED` / `RUNTIME_ENFORCEMENT_UNVERIFIED`.
- Preflight run: `scripts/preflight-readonly.sh --report-only` → **22 PASS, 0 FAIL, 4 BLOCKED** (approved GPUs occupied); 48 model shards visible; model metadata readable; project ports free; disk/memory budgets met.
- Admin/owner approvals still required: release of GPU 0–3, image pull/disk, in-container profiler verification, and (if secondary) ~858 GB host DRAM.
- Protected GPUs (4–7) state was captured read-only before/after checks; no project process ran on them.

## G. Gate matrix

| Gate | Validation | Status | Evidence |
|---|---|---|---|
| M0-G01 | Repository and Git remote verified | **PASS** | `git status`, `git remote -v`, `ssh -T git@github.com`, `gh auth status` (branch main, clean, authenticated) |
| M0-G02 | Existing model metadata inventory | **PASS** | `docs/m0/MODEL_INVENTORY.md`; local `.git` revision, config, index, 48 shards |
| M0-G03 | No model weights downloaded | **PASS** | `docs/m0/MODEL_INVENTORY.md`; only small public docs/skills/PDF fetched; no `hf download` of weights |
| M0-G04 | No GPU computation launched | **PASS** | `docs/m0/ENVIRONMENT_INVENTORY.md` §7; only read-only `nvidia-smi`; preflight; no server/CUDA init |
| M0-G05 | InferenceX baseline source audited | **PASS** | `docs/m0/INFERENCEX_BASELINE_AUDIT.md`; dashboard API, 2 runs, 17-run ledger, adversarial verification |
| M0-G06 | Reference launch recipe documented | **PASS** | `baselines/inferencex/launch-reference.sh` + manifest (c66 argv reconstructed; runtime unverified) |
| M0-G07 | Reference benchmark recipe documented | **PASS** | `baselines/inferencex/benchmark-reference.sh`; verbatim AIPerf argv for c4; dataset/revision/duration |
| M0-G08 | Core Skills audited | **PASS** | `docs/m0/SKILL_AUDIT.md` (Tier 1/2/3, licenses, portability) |
| M0-G09 | Selected Skills installed or staged | **PASS** | 15 canonical skills; `.claude/skills` + `.agents/skills` symlinks; `skills/SOURCES.yaml` |
| M0-G10 | Upstream provenance recorded | **PASS** | `skills/SOURCES.yaml`, per-skill `PROVENANCE.md`, `THIRD_PARTY_NOTICES.md` |
| M0-G11 | License requirements reviewed | **PASS** | License table; unlicensed BBuf/KDA-Pilot not vendored; NVIDIA mixed catalog flagged |
| M0-G12 | Optimization knowledge base available | **PASS** | `knowledge/*.md` + `knowledge/upstream-optimization-index.yaml` (27 records) |
| M0-G13 | Campaign budget policy documented | **PASS** | `docs/OPTIMIZATION_BUDGET_POLICY.md`, `configs/campaigns/RSI-001.yaml`; budget unit tests in validator |
| M0-G14 | Hardware isolation design documented | **PASS** | `docs/m0/RESOURCE_ISOLATION_PLAN.md`, `configs/resources.example.yaml`, preflight script |
| M0-G15 | Claude Code compatibility checked | **PARTIAL** | `.claude/skills` symlinks resolve (validator); runtime loading not tested in M0 |
| M0-G16 | Antigravity compatibility reviewed | **PARTIAL** | Antigravity builtin customization guide reviewed; `.agents/skills` symlinks resolve; runtime loading not tested |
| M0-G17 | Static validation completed | **PASS** | `python3 -I scripts/validate_m0.py` → **117 PASS / 0 FAIL / 0 WARN** with this report and gate matrix present |
| M0-G18 | Sensitive information protection checked | **PASS** | Sensitive-data scan over tracked + untracked files: no private IPs, hostnames, UUIDs, real paths or tokens; local configs gitignored |
| M0-G19 | Production service protection actions audited | **PASS** | Read-only observations only; no signals/restarts; preflight reports protected GPUs; no project process on them |
| M0-G20 | Handoff and GitHub synchronization completed | **PASS** | M0 preparation commit `e443589` + this finalization commit pushed to `origin/main`; annotated tag `m0-preparation-v0.1.0`; handoff at `docs/m0/HANDOFF_M1.md` |

**No gate is marked PASS without direct evidence.** G15/G16 are deliberately PARTIAL because runtime loading was not permitted in M0. G20 is finalized only after the push/tag.

## H. Blockers and risks

| ID | Type | Description | Owner action |
|---|---|---|---|
| B1 | BLOCKER (M1) | GPU 0–3 occupied by a foreign SGLang TP4 service; GPU 4–7 production | Coordinate release/reservation of GPU 0–3; do not stop services yourself |
| B2 | COMPARABILITY | Local 1017 weights differ from InferenceX base `314113f8` (48/48 shards) | Accept approximate/local baseline; do not download base checkpoint |
| B3 | ENCODING | Base has Jinja template; local 1017 frozen revision does not | Choose and verify one encoding path in M1 |
| B4 | RESOURCE | SGLang secondary HiCache needs ~858 GB host DRAM vs proposed 256 GiB | Approve larger allocation or defer secondary |
| B5 | RESOURCE | Image pull (~10.6 GB vLLM amd64) and ~223 GB disk headroom | Approve pull/disk; verify digest first |
| B6 | TOOLING | `nsys`/`ncu`/`nvcc` missing on host | Verify inside container; no system CUDA install |
| R1 | RISK | Published vLLM c66 has no standalone eval (grouped with 8-GPU c576) | Run own correctness eval in M1 |
| R2 | RISK | SGLang image tag 404s; pin digest | Pull by digest only |
| R3 | RISK | Shared-node interference (NVLink/NVSwitch, co-tenants) | Quantify noise; pre/post protected state |
| R4 | RISK | Upstream nightly drift | Re-audit commits before M2; full re-baseline after image bump |
| R5 | RISK | Golden AL vs real verification | Never mix metrics; document which regime each number uses |

## I. M1 handoff

A self-contained handoff is in **`docs/m0/HANDOFF_M1.md`**. In brief:
1. Resolve GPU 0–3 availability and run the preflight in enforcement mode.
2. Approve the M1 baseline budget (proposed 28 GPU-hours) and image pull.
3. Reproduce the **recipe** with the local 1017 checkpoint; align prompt encoding.
4. Freeze a local baseline and classify it `APPROXIMATE_REPRODUCTION` / `LOCAL_BASELINE`.
5. Do not start optimization; M1 ends at a frozen baseline and report.

## Appendix — M0 usage attestation

- GPU-hours: **0**.
- Model downloads: **0**.
- Benchmark runs: **0**.
- Inference servers launched: **0**.
- Containers launched: **0**.
- Profiler captures: **0**.
- Production/foreign service actions: **none**.
- Static validation: `python3 -I scripts/validate_m0.py` (final run recorded in the terminal/commit evidence).
- Preflight: `scripts/preflight-readonly.sh --report-only` → 22 PASS / 0 FAIL / 4 BLOCKED (approved GPUs occupied).
