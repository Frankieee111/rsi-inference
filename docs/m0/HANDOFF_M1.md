# M1 Handoff — Baseline Reproduction

> Written at the end of M0 (2026-12-01). A fresh agent should be able to start M1 from this document without any prior chat history.

## 1. Read order

1. `AGENTS.md` — project rules and current prohibitions.
2. `baselines/inferencex/manifest.yaml` — frozen targets, image digests, evidence.
3. `docs/m0/INFERENCEX_BASELINE_AUDIT.md` — recipe details and checkpoint mismatch.
4. `docs/m0/RESOURCE_ISOLATION_PLAN.md` — isolation gate.
5. `docs/RSI_PROTOCOL.md` — baseline/attempt/measurement rules.
6. `docs/OPTIMIZATION_BUDGET_POLICY.md` and `configs/campaigns/RSI-001.yaml` — approval state.
7. `skills/inferencex-baseline-reproduction/SKILL.md` — step-by-step procedure.

## 2. Current status

- M0 preparation: complete (see `reports/M0_PREPARATION_REPORT.md`).
- M1 baseline reproduction: **not started**.
- GPU hours consumed: **0**. Model downloads: **0**.
- Baseline PASS: **not claimed**.

## 3. Blockers that must be resolved before any M1 GPU work

| # | Blocker | Resolution needed |
|---|---|---|
| B1 | **All eight GPUs are occupied.** GPU 0–3 by a foreign root-owned SGLang TP4 service (~142–150 GB each); GPU 4–7 by the protected KServe production predictor (~178 GB each). | Owner/admin coordination to release GPU 0–3 for an exclusive window. Do not stop the foreign service yourself. Then run `scripts/preflight-readonly.sh` in enforcement mode; it must PASS. |
| B2 | **Checkpoint mismatch.** InferenceX used `deepseek-ai/DeepSeek-V4.1-Flash` @ HF `314113f8…`; the local checkpoint is `DeepSeek-V4.1-Flash-1017` @ `1bae0e1…`; 48/48 weight shards differ. | Accept `APPROXIMATE_REPRODUCTION`/`LOCAL_BASELINE`. Do **not** download the base checkpoint. Record the difference in every comparison. |
| B3 | **Prompt encoding differs.** Base `314113f8` ships a Jinja chat template; local `1bae0e1` does not (1017 main `08c8657f` adds a different one). | Choose one encoding path (official `encoding/` reference or framework `deepseek_v41` mode), verify token IDs against the local checkpoint, and use it identically for baseline and candidates. |
| B4 | **SGLang secondary host-DRAM footprint.** The high-concurrency HiCache curve needs a large host-DRAM budget (audit note: ~858 GB for the high-concurrency configuration). The proposed project budget is 256 GiB. | Either approve a larger host-DRAM allocation for the secondary target, or start with the primary vLLM target and defer SGLang. |
| B5 | **Image availability/disk.** The vLLM image is ~multi-GB and not present locally; root filesystem has ~223 GB free. | Approve the image pull and disk allocation; verify the digest resolves before pulling. |
| B6 | **Profiling toolchain.** `nsys`/`ncu`/`nvcc` are missing on the host; they may exist inside the container. | Verify inside the approved container in M1; do not install system CUDA/driver. |

## 4. Recommended target

**Primary:** vLLM B200, 4 GPUs, DP4/EP4/DP-attn, concurrency 66, AgentX traces, 3600 s.
- Image: `vllm/vllm-openai:cu134-nightly-40941f2c4ba96fba0a7e282a5355e89cd74d9ac5@sha256:13e92fcd…`
- Published reference: 3 419.10 output tok/s, mean TTFT 1.989 s, mean TPOT 3.70 ms.
- Why: single-node aggregated, no KV offload, complete recipe, traceable run, rich kernel surface.

**Secondary (optional):** SGLang B200, 4 GPUs, DP4/EP4/DP-attn + HiCache, concurrency 256.
- Image: `lmsysorg/sglang:nightly-dev-cu13-20261107-e45e1d0c@sha256:81eb456a…`
- Published reference: 10 210.90 output tok/s; requires DRAM KV offload and large host memory.

## 5. Model and framework decision

- Use the **local 1017 checkpoint** read-only. Do not download or copy it.
- Serve it under the name `deepseek-ai/DeepSeek-V4.1-Flash` to match the recipe.
- Freeze the local baseline; show the published base-checkpoint number only as an external reference.
- Do not switch frameworks mid-baseline. vLLM first; SGLang only as a separate baseline if approved.

## 6. M1 execution checklist

1. [ ] Owner approves M1 GPU-hours (proposal: 28 GPU-hours for baseline) and the hardware window. Set `RSI_M1_APPROVED=1` and `RSI_M1_HARDWARE_WINDOW_CONFIRMED=1`.
2. [ ] GPU 0–3 released; preflight PASS; device allowlist by UUID verified in-container with `nvidia-smi -L`.
3. [ ] Verify the image digest resolves; pull only with approval; record the digest and CUDA runtime.
4. [ ] Verify the local model revision `1bae0e1…` and choose the tokenizer/encoding path; verify token IDs.
5. [ ] Launch `baselines/inferencex/launch-reference.sh` with the required env vars; prove only four approved UUIDs are visible.
6. [ ] Wait for health; record startup and graph-capture time.
7. [ ] Run `baselines/inferencex/benchmark-reference.sh` at concurrency 66, duration 3600 s, dataset `semianalysis_cc_traces_weka_062126`.
8. [ ] Save raw AIPerf artifacts, server logs, launch command, image digest, and GPU state before/after.
9. [ ] Run the frozen GSM8K evaluation (n_eff 1319) and record the exact harness.
10. [ ] Compare metrics to the manifest; document deltas and the checkpoint/encoding differences.
11. [ ] Classify `STRICT_REPRODUCTION`, `APPROXIMATE_REPRODUCTION`, or `LOCAL_BASELINE`.
12. [ ] Freeze the baseline (manifest update, raw artifact paths, tag) only after owner approval.
13. [ ] Stop. **Do not start optimization in the same step.**

## 7. Budget request for M1

- Baseline GPU-hours: **28 (PROPOSED)** — roughly six full-duration 4-GPU runs including startup.
- Benchmark runs: ≤ 6 at 3600 s; repeat only for noise estimation, pre-declared.
- Wall-clock: within the 21-day campaign proposal; M1 should not consume the M2 optimization budget.
- No optimization attempts may be charged until the baseline is frozen.

## 8. Hard prohibitions

- Do not download the base model or any checkpoint.
- Do not modify, move, chmod/chown, or re-hash the local model.
- Do not touch GPU 4–7, foreign containers, the production service, Docker daemon, systemd, or Kubernetes.
- Do not use `CUDA_VISIBLE_DEVICES` as the only isolation.
- Do not skip the baseline and jump to optimization.
- Do not claim a strict reproduction on mismatched weights.
- Do not treat golden-AL throughput and real-verification evaluation as the same metric.
- Do not run anything without an approved budget and hardware window.

## 9. Expected M1 artifacts

- Baseline run record (YAML/JSON) with image digest, model revision, launch/benchmark commands, raw artifact paths.
- Server and benchmark logs, AIPerf result artifacts.
- Correctness evaluation output.
- Updated `baselines/inferencex/manifest.yaml` with the local baseline result and classification.
- A short M1 report: reproduced vs published deltas, noise estimate, blockers encountered.

## 10. Stop/block conditions

Stop and report if: GPU 0–3 cannot be freed; preflight fails; the image digest cannot be resolved; the model/tokenizer cannot be matched; a protected GPU or foreign service is affected; correctness cannot be established; or the baseline budget is exhausted before a frozen baseline exists.

## 11. Open decisions for the campaign owner

1. Approve the M1 hardware window and 28 GPU-hours (or a different baseline budget).
2. Confirm the checkpoint strategy: local 1017 with approximate/local-baseline classification (recommended) vs. obtaining the base checkpoint (currently forbidden).
3. Confirm whether the SGLang secondary target is in scope given its ~858 GB host-DRAM HiCache footprint.
4. Approve the image pull and disk allocation.
5. Approve profiling tool verification inside the container.
