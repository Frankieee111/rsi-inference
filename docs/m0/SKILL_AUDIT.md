# M0 Skill and Upstream Resource Audit

> Audit date: 2026-12-01. All audits were **read-only**: GitHub API/raw reads, shallow/sparse clones, and local file inspection. No skill, kernel, profiler, server, or installer was executed. No GPU work or model download occurred.

## 1. Executive summary

- 16 canonical project skills are staged under `skills/`, with symlinked compatibility layers for Claude Code (`.claude/skills/`) and Antigravity (`.agents/skills/`).
- 8 skills are vendored from permissively licensed upstreams (MIT/Apache-2.0) with pinned commits, `LICENSE` or `UPSTREAM_LICENSE`, and `PROVENANCE.md`.
- 8 skills are project-authored because the best upstream options are either unlicensed or too repo-specific.
- All 10 required capability categories are covered.
- Two high-value upstream skill repositories are **not vendorable**: BBuf/AI-Infra-Auto-Driven-SKILLS and BBuf/KDA-Pilot have **no license**.
- RSInfer is a standalone serving engine with a real hot-update boundary — not a vLLM/SGLang plugin. It has first-class support for the exact target model and 4× SM100.
- No runtime validation was possible under M0 constraints; every installed skill is `STATIC_VALIDATED` and `RUNTIME_UNVERIFIED` where execution is required.

## 2. Tier 1 — core resources

### 2.1 RSInfer (`open-agent-infra/RSInfer`)

- Audited at `master` @ `fd37e72101adf871a2f284c20a73c6be84e196ba` (2026-11-30), Apache-2.0, 190 stars, no tags/releases, package version 0.0.0.
- It is a **standalone OpenAI-compatible serving engine** with its own microkernel and hot-reloadable Unit runtime. It is explicitly not a vLLM/SGLang hot-update plugin and not pip-installable (`package=false`).
- **Target support:** DeepSeek-V4.1-Flash-1017 (`DeepseekV41ForCausalLM`) is the v1 milestone, DP4+EP4 on four SM100-180GB GPUs. B200 is the validated deployment target on the `optimized-deepinfer` branch; master code is SM100-gated but does not use the literal string “B200”.
- **Hot-update boundary:**
  - Live-bound config keys only: no restart, no reload, no drain.
  - Python unit/kernel changes: drain/pause, reload in place, weights retained; CUDA decode graphs invalidated and re-recorded.
  - `engine/framework.toml` modules: whole-engine restart.
  - Declared native `.so`/`.pyd`, topology/placement/platform changes: process restart.
  - EP rank-count/comm size changes: restart.
  - Multi-process updates use a TLA+-verified two-phase commit; known limitations include multi-rank rollback and no online recovery.
- **AKA integration:** optional off-process kernel research via a submodule pinned to `alibaba/atrex-kernel-agent` @ `e6e2926…` (`aka-for-rsi`), plus a skill. AKA is not in the serving hot path; the vendored `optimized-deepinfer` branch carries AKA prefill kernels.
- **Official skills:** `.claude/skills/rsinfer/SKILL.md` and `.claude/skills/optimize-kernels-with-aka/SKILL.md`; both vendored.
- **Project stance:** RSInfer is a viable *alternative engine* for a later campaign, but the RSI-001 baseline remains vLLM. Do not mix engine baselines.

### 2.2 BBuf/AI-Infra-Auto-Driven-SKILLS

- Audited at `6df1927a0c7f6083a1a9b9183fa49ef93cf4f4de` (2026-11-25).
- **License: NO LICENSE.** GitHub API returns null; no LICENSE/COPYING/NOTICE in the tree; `/license` returns 404; `plugin.json` points to a missing LICENSE. **Not vendorable.**
- 11 skills exist (10 under `skills/` plus `model-pr-optimization-history`). Verified mapping for the requested names:
  - Model PR History Knowledge → `model-pr-optimization-history` (frontmatter `model-pr-history-knowledge`), exact title.
  - LLM Serving Benchmark → `llm-serving-auto-benchmark` (renamed).
  - Torch Profiler Analysis → `llm-torch-profiler-analysis` (prefixed).
  - LLM Pipeline Analysis → `llm-pipeline-analysis` (exact).
  - Serving Capacity Planning → `llm-serving-capacity-planner` (renamed).
  - Model Compute Analysis → no exact skill; closest is `model-compute-simulation`.
  - SGLang Incident Triage → `sglang-prod-incident-triage` (H1 “SGLang Serving Debug”).
  - Layer-level Profiling → no distinct skill; split across `torch-profiler-layer-track` + `llm-pipeline-analysis`.
- Restrictions: whole-repo layout needed for relative links; undeclared PyYAML/requests dependencies; live-capture scripts hardcode a container name and an H100 host; explainer-video needs Node/ffmpeg/Chrome/network; mixed Claude/Codex metadata.
- **Project stance:** external reference only. Our `model-pr-history-research`, `torch-profiler-analysis`, and `upstream-pr-research` skills encode the method without copying content.

### 2.3 NVIDIA TensorRT-LLM performance skills

- Audited at `83c55dd6b09115b7b22fa122f83818a7be7d7e4c` (2026-12-01), Apache-2.0 (LICENSE text; GitHub API NOASSERTION).
- Assets under `.claude/`: `perf-nsight-systems`, `perf-nsight-compute-analysis`, `perf-host-analysis`, `perf-host-optimization`, `perf-workload-profiling`, and the `perf-profiling-specialist` subagent. There is **no asset literally named “GPU Performance Specialist Agent”**.
- Portability:
  - Generic and vendored: `perf-nsight-systems` (zero TRT-LLM references), `perf-workload-profiling` (PyTorch/CUDA-generic).
  - Method-portable but NVTX-specific: `perf-host-analysis` (stdlib nsys SQLite scripts, TRT-LLM NVTX ranges).
  - Not portable as-is: `perf-host-optimization`, `perf-profiling-specialist` (TRT-LLM/harness-specific).
- Antigravity caveat: all perf assets live only under `.claude/`; Antigravity reads `.agents/skills`, so copying/symlinking is required (done here for the vendored ones).
- `NVIDIA/skills` is a 504-skill catalog with mixed per-skill licensing (Apache-2.0, CC-BY-4.0, one proprietary). It lacks a general LLM-serving nsys/ncu/host-profiling skill. Not vendored.

### 2.4 MIT Han Lab `ncu-report-skill`

- Audited at `c7980a43cb88a8734d113b22b57ff66746cf5719`, MIT, single skill at repo root.
- Written for Nsight Compute **2026.3.x** (2026.1.1 also supported) on Blackwell B200 (SM100) and B300 (SM103), 148 SMs.
- Covers NCU metrics, roofline, warp-stall/per-line hotspots, tensor-core utilization, memory throughput, L2, occupancy, and a 15-pattern bottleneck playbook, with helper scripts for report extraction.
- Requires GPU counter permissions for real collection; RUNTIME_UNVERIFIED in M0.
- **Vendored as `skills/ncu-report-skill`.**

### 2.5 vLLM official skills

- Audited at `c99623410c1531148ff9b39fe1dcb27efbf4bf23`, Apache-2.0, 6 skills: 3 deployment (simple/docker/k8s), 2 serving benchmark (`vllm-bench-serve`, `vllm-bench-random-synthetic`), 1 prefix-cache benchmark (`vllm-prefix-cache-bench`).
- Last upstream update 2026-04-03; verify CLI flags against the installed vLLM version.
- **Vendored:** `vllm-bench-serve`, `vllm-prefix-cache-bench`. Deployment skills were not installed (project uses a frozen container recipe, not ad-hoc deployment).

## 3. Tier 2 — kernel optimization resources

| Resource | Commit | License | B200 | Real LLM shapes | Correctness | DSLs | Single-GPU | Verdict |
|---|---|---|---|---|---|---|---|---|
| alibaba/atrex-kernel-agent | `e5ed45a2…` | Apache-2.0 | Yes | External Atrex-Bench (60 shapes reported) | Yes (5 cases, submit-gated) | CUDA/Triton/CuTe/TileLang | Yes | Primary kernel-agent orchestrator if Agate/SSH + bench available; DEFERRED |
| NVlabs/kda | `acdd7934…` | CC-BY-4.0 + Apache-2.0 | Workflow only | None bundled | No harness | CUDA/CuTe | No harness | Methodology/prompt layer; external reference |
| mit-han-lab/KernelWiki | `b6b4301f…` | MIT (artifacts inherit upstream) | Yes (SM100-first) | Knowledge only | No | CuTe/CUDA/PTX/Triton | No | High-value knowledge skill; external reference (35 MB, not vendored) |
| BBuf/KDA-Pilot | `bac966ba…` | **NO LICENSE** | Yes (b200 tasks) | Yes (real SGLang shapes) | Yes (oracle/anti-hack) | CUDA/Triton/CuTe | Yes | Read-only reference; not redistributable |
| flashinfer-ai/flashinfer-bench | `15618a67…` | Apache-2.0 | Yes | Yes (10 op types) | Yes (rtol/atol 1e-2) | Python/Triton/CUDA/TileLang | Yes | Primary single-GPU benchmark/correctness harness; DEFERRED |
| flashinfer-ai/flashinfer-trace | `31fbc2ee…` | Apache-2.0 declared (no LICENSE file) | Yes (6,694 B200 traces) | Yes (35 definitions) | References only | CUDA/Triton/Python | Dataset only | Data behind flashinfer-bench; use current HF dataset |
| meta-pytorch/KernelAgent | `e0647170…` | Apache-2.0 | Partial (Oink SM100/103) | Partial (KernelBench) | Yes (tests may be LLM-generated) | Triton/CuTe/CUDA | Yes | Triton generation + Oink kernels; DEFERRED |

No public RSInfer integration exists in these repositories (UNVERIFIED externally); RSInfer's own AKA submodule is the concrete integration.

## 4. Tier 3 — upstream monitoring

All 12 requested repositories exist, are active (pushed within 7 days), and none are archived:

`sgl-project/sglang`, `vllm-project/vllm`, `NVIDIA/TensorRT-LLM`, `flashinfer-ai/flashinfer`, `deepseek-ai/FlashMLA`, `deepseek-ai/DeepGEMM`, `deepseek-ai/DeepEP`, `Dao-AILab/flash-attention`, `NVIDIA/cutlass`, `NVIDIA/nccl`, `triton-lang/triton`, `tile-ai/tilelang`.

Notable flags:
- FlashMLA's default branch dropped Hopper and pre-V4.1 models on 2026-09-30; it has no releases/tags.
- DeepEP and DeepGEMM GitHub releases lag main by over a year; watch main commits.
- TensorRT-LLM is ~2.23 GB; cutlass/nccl/tilelang report NOASSERTION via the API but have explicit license files.
- The full index, per-repo relevance tags and monitoring priorities are in `knowledge/upstream-optimization-index.yaml`.

## 5. Installed skills (canonical source + compatibility layers)

| Skill | Kind | Upstream / commit | License | Status |
|---|---|---|---|---|
| `inferencex-baseline-reproduction` | Project | n/a | Project-internal | STATIC_VALIDATED |
| `agentx-serving-benchmark` | Project | n/a (InferenceX mechanics) | Project-internal | STATIC_VALIDATED |
| `upstream-pr-research` | Project | n/a | Project-internal | STATIC_VALIDATED |
| `model-pr-history-research` | Project | n/a (references unlicensed BBuf externally) | Project-internal | STATIC_VALIDATED |
| `torch-profiler-analysis` | Project | n/a | Project-internal | STATIC_VALIDATED |
| `blackwell-kernel-optimization` | Project | n/a (cites KernelWiki) | Project-internal | STATIC_VALIDATED |
| `correctness-performance-validation` | Project | n/a | Project-internal | STATIC_VALIDATED |
| `rsinfer-hot-patch` | Project | RSInfer `fd37e721…` (summary) | Project-internal | STATIC_VALIDATED |
| `ncu-report-skill` | Vendored | mit-han-lab `c7980a43…` | MIT | STATIC_VALIDATED |
| `vllm-bench-serve` | Vendored | vllm-skills `c9962341…` | Apache-2.0 | STATIC_VALIDATED |
| `vllm-prefix-cache-bench` | Vendored | vllm-skills `c9962341…` | Apache-2.0 | STATIC_VALIDATED |
| `perf-nsight-systems` | Vendored | TensorRT-LLM `83c55dd6…` | Apache-2.0 | STATIC_VALIDATED |
| `perf-workload-profiling` | Vendored | TensorRT-LLM `83c55dd6…` | Apache-2.0 | STATIC_VALIDATED |
| `rsinfer` | Vendored | RSInfer `fd37e721…` | Apache-2.0 | STATIC_VALIDATED |
| `optimize-kernels-with-aka` | Vendored | RSInfer `fd37e721…` | Apache-2.0 | RUNTIME_UNVERIFIED |

Compatibility layers:
- `.claude/skills/<name> -> ../../skills/<name>` (Claude Code)
- `.agents/skills/<name> -> ../../skills/<name>` (Antigravity)
- Canonical copy only; no duplicated content. `skills/SOURCES.yaml` is the machine-readable manifest.

## 6. Required capability coverage

| Required capability | Covering skill(s) | Status |
|---|---|---|
| InferenceX baseline reproduction | `inferencex-baseline-reproduction`, `agentx-serving-benchmark` | Covered |
| GitHub Issue/PR research | `upstream-pr-research` | Covered |
| Model PR history knowledge | `model-pr-history-research` (+ external BBuf reference) | Covered with license caveat |
| LLM serving benchmark | `agentx-serving-benchmark`, `vllm-bench-serve`, `vllm-prefix-cache-bench` | Covered |
| Torch profiler analysis | `torch-profiler-analysis` | Covered |
| Nsight Systems analysis | `perf-nsight-systems` | Covered |
| Nsight Compute analysis | `ncu-report-skill` | Covered |
| Blackwell kernel optimization | `blackwell-kernel-optimization`, `optimize-kernels-with-aka` | Covered (AKA deferred) |
| RSInfer hot patch | `rsinfer`, `rsinfer-hot-patch` | Covered (runtime unverified) |
| Correctness/performance validation | `correctness-performance-validation` | Covered |

## 7. Compatibility assessment

| Harness | Discovery path | Status | Notes |
|---|---|---|---|
| Claude Code 2.1.333 | `.claude/skills/<name>/SKILL.md` | STATIC_VALIDATED | Symlinks resolve; upstream Claude-specific agents/hooks/plugins were not installed. |
| Antigravity CLI 1.5.21 | `.agents/skills/<name>/SKILL.md` | STATIC_VALIDATED | Antigravity reads `.agents/` per its builtin customization guide; progressive disclosure supported. Runtime loading was not tested in M0. |

Harness-specific metadata (Claude Code plugin manifests, Codex `openai.yaml`, TRT-LLM subagent definitions) was deliberately not carried over. Skills are plain `SKILL.md` + scripts/references.

## 8. Blocked / deferred resources

| Resource | Status | Reason |
|---|---|---|
| BBuf AI-Infra-Auto-Driven-SKILLS | BLOCKED FOR VENDORING | No license; no redistribution rights |
| BBuf KDA-Pilot | BLOCKED FOR VENDORING | No license |
| KernelWiki | EXTERNAL REFERENCE | 35 MB + mixed artifact licenses; fetch sparsely if needed |
| NVlabs/kda | EXTERNAL REFERENCE | Methodology only; mixed CC-BY/Apache |
| atrex-kernel-agent | DEFERRED | Requires Agate/SSH + external Atrex-Bench |
| flashinfer-bench / trace | DEFERRED | GPU harness; not part of M0 |
| meta-pytorch/KernelAgent | DEFERRED | LLM API keys + GPU; alpha |
| NVIDIA/skills | EXTERNAL REFERENCE | Mixed per-skill licensing; no general serving profiler skill |
| TRT-LLM unvendored perf assets | EXTERNAL REFERENCE | TRT-LLM-specific or cross-skill-relative |
| RSInfer/AKA runtime | RUNTIME_UNVERIFIED | Needs submodule, SDK and approved GPUs |

## 9. Limitations

- No skill was executed; functional quality, dependency resolution and runtime compatibility are unverified.
- Dependency declarations were inferred statically; no environment was provisioned.
- Antigravity skill loading via symlinks is structurally correct but not runtime-tested.
- Upstream commits move; the recorded SHAs are a 2026-12-01 snapshot.
- No GPU, profiler, kernel, model or container was used.

## 10. Recommendations for M1/M2

1. Keep the 15-skill set; do not add unlicensed content without written permission.
2. In M1, verify the two profiler skills' tools (`nsys`, `ncu`) inside the approved container and record versions.
3. Before M2, fetch flashinfer-bench/trace and (optionally) KernelWiki via pinned manifests if kernel work is selected.
4. Only consider RSInfer/AKA after the vLLM baseline is frozen; switching engines creates a new baseline.
5. Re-audit upstream SHAs at the start of each campaign; nightly drift is material.
