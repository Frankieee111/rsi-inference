# InferenceX Reference Baseline

> Status: **M0 audit complete; baseline not reproduced**. Nothing in this directory was executed in M0. The reference scripts are guarded and refuse to run unless M1 is explicitly approved.

## What this directory contains

| File | Purpose |
|---|---|
| `manifest.yaml` | Frozen reference recipe and published evidence for the selected InferenceX targets (B200, 4 GPUs, DeepSeek V4.1 Flash). |
| `launch-reference.sh` | Reference server launch command reconstructed from the audited recipe. Guarded; **do not run in M0**. |
| `benchmark-reference.sh` | Reference AgentX/AIPerf benchmark command. Guarded; **do not run in M0**. |
| `README.md` | This file. |

The full audit — dashboard rows, run evidence, checkpoint comparison and comparability risks — is in `docs/m0/INFERENCEX_BASELINE_AUDIT.md`.

## Selected targets

### Primary — vLLM, 4× B200, EP4 + DP attention, concurrency 66
- Published: run created 2026-11-04, dashboard snapshot 2026-11-05; GitHub Actions run [41894132869](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/41894132869)
- Image: `vllm/vllm-openai:cu134-nightly-40941f2c4ba96fba0a7e282a5355e89cd74d9ac5` (multi-arch index `sha256:13e92fcd…`; amd64 manifest `sha256:d2a073f6…`)
- Output throughput **3 419.10 tok/s** at mean TTFT 1.989 s / mean TPOT 3.70 ms (published throughput uses synthetic acceptance length 3.51; evals use real block verification)
- Why primary: single-node aggregated, no KV offload, complete 4-GPU recipe, traceable successful run, and a rich kernel surface already enabled (FlashMLA sparse, DeepGEMM Mega-MoE, DeepSelect, CUDA graphs, DSpark).

### Secondary — SGLang, 4× B200, EP4 + DP attention, concurrency 256
- Published: run created 2026-11-07, dashboard snapshot 2026-11-09; GitHub Actions run [42416000043](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/42416000043)
- Image: `lmsysorg/sglang:nightly-dev-cu13-20261107-e45e1d0c` (`sha256:81eb456a…`)
- Output throughput **10 210.90 tok/s** at mean TTFT 1.517 s / mean TPOT 7.91 ms (synthetic AL 3.51 for throughput; real verification for evals)
- Why secondary: highest published 4-GPU throughput, but the point relies on hierarchical KV cache with DRAM offload, which adds host-memory and variability risks. Use after the primary baseline is stable.

## Important: checkpoint mismatch

The InferenceX model id is `deepseek-ai/DeepSeek-V4.1-Flash` with **no pinned revision**. Its HF main on the run dates was `314113f8…` (last modified 2026-10-16). The local checkpoint is `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1…` (2026-10-17). The model configs and index sizes are identical, but **all 48 safetensors shards have different LFS OIDs** — the weights are different.

Therefore:
- Do **not** describe a local 1017 run as a strict reproduction of the published number.
- M1 should reproduce the **recipe**, freeze a local baseline on 1017, and classify it `APPROXIMATE_REPRODUCTION` or `LOCAL_BASELINE`.
- The published InferenceX number remains the external reference only.
- Do **not** download the base checkpoint; reuse policy forbids it.
- Prompt encoding is not automatically comparable: the base revision ships a Jinja chat template, while the local frozen 1017 revision does not. Use the official `encoding/` reference or `deepseek_v41` tokenizer mode and verify token IDs.

## How M1 should use this

1. Read `manifest.yaml` and `docs/m0/INFERENCEX_BASELINE_AUDIT.md`.
2. Verify the image digest resolves on the target host (without pulling until approved).
3. Apply the isolation gate in `docs/m0/RESOURCE_ISOLATION_PLAN.md`; GPU 0–3 are not currently free.
4. Launch the server with `launch-reference.sh` only after setting the approval variables.
5. Run `benchmark-reference.sh` with the frozen duration and concurrency.
6. Record raw artifacts and compare against the published metrics; document differences.
7. Freeze the local baseline before any optimization.

## Safety

The reference scripts contain a hard M0 guard. They require both:
- `RSI_M1_APPROVED=1`
- `RSI_M1_HARDWARE_WINDOW_CONFIRMED=1`

Without them they exit immediately. This is intentional: M0 has a zero-GPU budget.
