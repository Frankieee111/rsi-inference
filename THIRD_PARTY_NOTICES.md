# Third-Party Notices and Attribution

> Audit date: 2026-12-01; revised 2026-12-03 for the M2.0B/M2.1 public delivery. This repository does **not** include model weights, container images, or third-party source repositories. It includes vendored skill files, project-authored reports/ledgers/charts/scripts, project-authored patches against third-party engines, staged evaluation task files, and cited metadata.

## 1. Vendored skills

Each vendored skill keeps its upstream license text in `LICENSE` or `UPSTREAM_LICENSE` and a `PROVENANCE.md` recording the source commit and modifications (only `PROVENANCE.md` / `UPSTREAM_LICENSE` were added; upstream files are unmodified unless stated).

| Local skill | Upstream | Pinned commit | License | Original path |
|---|---|---|---|---|
| `skills/ncu-report-skill` | https://github.com/mit-han-lab/ncu-report-skill | `c7980a43cb88a8734d113b22b57ff66746cf5719` | MIT | repository root |
| `skills/vllm-bench-serve` | https://github.com/vllm-project/vllm-skills | `c99623410c1531148ff9b39fe1dcb27efbf4bf23` | Apache-2.0 | `plugins/vllm-skills/skills/vllm-bench-serve` |
| `skills/vllm-prefix-cache-bench` | https://github.com/vllm-project/vllm-skills | `c99623410c1531148ff9b39fe1dcb27efbf4bf23` | Apache-2.0 | `plugins/vllm-skills/skills/vllm-prefix-cache-bench` |
| `skills/perf-nsight-systems` | https://github.com/NVIDIA/TensorRT-LLM | `83c55dd6b09115b7b22fa122f83818a7be7d7e4c` | Apache-2.0 | `.claude/skills/perf-nsight-systems` |
| `skills/perf-workload-profiling` | https://github.com/NVIDIA/TensorRT-LLM | `83c55dd6b09115b7b22fa122f83818a7be7d7e4c` | Apache-2.0 | `.claude/skills/perf-workload-profiling` |
| `skills/rsinfer` | https://github.com/open-agent-infra/RSInfer | `fd37e72101adf871a2f284c20a73c6be84e196ba` | Apache-2.0 | `.claude/skills/rsinfer` |
| `skills/optimize-kernels-with-aka` | https://github.com/open-agent-infra/RSInfer | `fd37e72101adf871a2f284c20a73c6be84e196ba` | Apache-2.0 | `.claude/skills/optimize-kernels-with-aka` |
| `skills/rsipod-livelab` | https://github.com/hao-ai-lab/rsipod | `bd7ac16d481190080b712659d080427b2d3476f0` | Apache-2.0 | `core/agents/livelab_overview.md` |

### 1.1 Derived framework patches and staged evaluation files

These tracked files contain or are derived from third-party source and are distributed under the upstream license. Upstream portions retain their upstream copyright; local modifications are project-authored.

| Local path | Upstream | Pinned revision | License | Nature |
|---|---|---|---|---|
| `experiments/m2.1/patches/{F01_a1,F01_a2,F01_a3,F02_a1,F02_a2,F02_a3,F04_a1,K04_a1}.patch` | vLLM (https://github.com/vllm-project/vllm) | `v0.33.0rc1.dev573+g40941f2c4` (`40941f2c4ba96fba0a7e282a5355e89cd74d9ac5`) | Apache-2.0 | Diffs against vLLM source; upstream code remains under the vLLM license |
| `experiments/m2.1/patches/{F03_a1,K01_a1}.patch` | FlashInfer (https://github.com/flashinfer-ai/flashinfer) | `0.7.2.post1` (pinned in `baselines/local/environment-manifest.yaml`) | Apache-2.0 | Diffs against FlashInfer source; upstream code remains under the FlashInfer license |
| `experiments/m2.2/patches/{F22_a1,F22_a2,F22_a3,F23_a1}.patch` and `baselines/optimized/m2.2/patches/F23_a1.patch` | vLLM (https://github.com/vllm-project/vllm) | `v0.33.0rc1.dev573+g40941f2c4` (`40941f2c4ba96fba0a7e282a5355e89cd74d9ac5`) | Apache-2.0 | Project-authored framework diffs against vLLM source; upstream code remains under the vLLM license |
| `experiments/m2.2/patches/{K21_a1,K23_a1,K23_a2}.patch` | DeepGEMM (https://github.com/deepseek-ai/DeepGEMM), as bundled in the frozen vLLM image | Bundled at image digest `sha256:13e92fcd…`; no standalone DeepGEMM checkout is vendored | MIT | Project-authored experimental kernel diffs against DeepGEMM sources inside the frozen vLLM tree |
| `baselines/rsipod/compat/0001-dp-engine-core-loop-hook.patch` | RSIPod (https://github.com/hao-ai-lab/rsipod) | `bd7ac16d481190080b712659d080427b2d3476f0` | Apache-2.0 | One project-authored compatibility patch against RSIPod |
| `baselines/local/quality/tasks/gsm8k.yaml`, `baselines/local/quality/tasks/lm_eval_sitecustomize.py` | SemiAnalysisAI/InferenceX (https://github.com/SemiAnalysisAI/InferenceX) | `8cda79a16d9e00778f2cf808d5225c3051a652ff` | Apache-2.0 | Evaluation task configuration and a compatibility hook staged from InferenceX; the underlying `lm-evaluation-harness` base is MIT (`EleutherAI/lm-evaluation-harness@b315ef3b05176acc9732bb7fdec116abe1ecc476`) |

A copy of the Apache-2.0 license text is included at `LICENSES/Apache-2.0.txt`. The MIT license for the vendored `ncu-report-skill` is at `skills/ncu-report-skill/UPSTREAM_LICENSE`.

## 2. Referenced but not vendored

| Resource | Commit observed | License | Use |
|---|---|---|---|
| SemiAnalysisAI/InferenceX | `8cda79a16d9e00778f2cf808d5225c3051a652ff` (recipes); run heads `becc63b5…`, `cf4008c7…` | Apache-2.0 | Recipe and published-result citations in `baselines/` and `docs/m0/`; two staged evaluation task files in §1.1 |
| BBuf/AI-Infra-Auto-Driven-SKILLS | `6df1927a0c7f6083a1a9b9183fa49ef93cf4f4de` | **No license** | External reference only; no content copied |
| mit-han-lab/KernelWiki | `b6b4301f15e8ce6955a56776690643ce5db369e6` | MIT (artifacts inherit upstream terms) | External knowledge reference; not vendored |
| BBuf/KDA-Pilot | `bac966ba09fe22f6220ff527c7c3555e539d5fe6` | **No license** | External reference only; no content copied |
| NVlabs/kda | `acdd79343c5e9d0c7cb96289f26fd3f1051ce785` | CC-BY-4.0 + Apache-2.0 (mixed) | External methodology reference |
| alibaba/atrex-kernel-agent | `e5ed45a2ce82712dde5c0b9d4dcffbe7da6528fd` | Apache-2.0 | Deferred external tool |
| flashinfer-ai/flashinfer-bench | `15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee` | Apache-2.0 | Deferred benchmark harness |
| flashinfer-ai/flashinfer-trace | `31fbc2eee6cfb9a4164ad9f3bf1e67eb452a9d1c` | Apache-2.0 declared (no LICENSE file) | Deferred dataset |
| meta-pytorch/KernelAgent | `e0647170da36ef9b059ac0bd3d60103aa4ed378b` | Apache-2.0 | Deferred kernel agent |
| NVIDIA/skills | `b3d4dff4fb18e563b35a736b7b8638917f6e1975` | Mixed (Apache-2.0 / CC-BY-4.0 / one proprietary) | External catalog reference |
| NVIDIA/TensorRT-LLM (unvendored perf assets) | `83c55dd6b09115b7b22fa122f83818a7be7d7e4c` | Apache-2.0 | Audited; not vendored |
| hao-ai-lab/rsipod (runtime source) | `bd7ac16d481190080b712659d080427b2d3476f0` | Apache-2.0 | Read-only runtime overlay in `runs/m2.0b/upstream/rsipod` (gitignored); not tracked. One project-authored compatibility patch is recorded in `baselines/rsipod/compat/` |

**No-license resources are never copied into this repository.** They may be linked or consulted externally at the user's discretion; their copyright remains with their authors.

## 3. Model and technical report

- DeepSeek V4.1 Flash weights are **not** included. The local checkpoint is used read-only and is licensed MIT by DeepSeek-AI. This repository records metadata only (config values, revision, file layout).
- *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression* (DeepSeek-AI, 2026) is cited for architecture facts. The PDF is not redistributed; the download used during the audit lived outside the repository and is gitignored.

## 4. Hardware and framework documentation

NVIDIA B200/SM100 specifications, CUDA/Nsight documentation, vLLM/SGLang/CUTLASS/Triton/FlashMLA/DeepGEMM/DeepEP documentation and papers are cited by URL in the knowledge base. They are not redistributed here.

## 5. Trademarks

NVIDIA, CUDA, Nsight, Blackwell, B200 are trademarks of NVIDIA Corporation. DeepSeek is a trademark of its respective owner. vLLM, SGLang, TensorRT-LLM and other project names belong to their respective owners. This project is independent and not endorsed by them.

## 6. Compliance notes

- Third-party source code is limited to: vendored skills under `skills/`; project-authored patches against vLLM, DeepGEMM, FlashInfer, and RSIPod under `experiments/m2.1/patches/`, `experiments/m2.2/patches/`, `baselines/optimized/m2.2/patches/`, and `baselines/rsipod/compat/`; and staged evaluation task files under `baselines/local/quality/tasks/`. All are Apache-2.0 (vLLM/FlashInfer/RSIPod) or MIT (DeepGEMM and `ncu-report-skill`), attributed above, with license texts included.
- No model weights, safetensors, container images, or large datasets are tracked.
- Upstream files were fetched read-only at pinned commits. If a license is found to be incompatible, the corresponding skill must be removed; the provenance table makes this auditable.
