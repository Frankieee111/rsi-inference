# RSI Inference — Autonomous LLM Inference Optimization

A **budget-bounded, hardware-grounded, correctness-preserving** workflow for optimizing real LLM inference serving. The first campaign, **RSI-001**, targets **DeepSeek V4.1 Flash on 4× NVIDIA B200**, starting from a traceable InferenceX baseline and pursuing framework- and kernel-level optimizations toward a **soft +10 % throughput target**.

> Current milestone: **M0 — Preparation** (2026-12-01). M1 baseline reproduction has **not** started. GPU hours consumed: **0**. Model downloads: **0**.

## What M0 established

| Area | Result |
|---|---|
| Environment | 8× B200 SXM, driver 580.159.03, 512 CPU threads, 1.5 TiB RAM; host profiling tools missing; ~223 GB free disk |
| Model | Local `DeepSeek-V4.1-Flash-1017` @ `1bae0e1…`, 510.3 GB / 48 shards, MIT, reusable read-only |
| Baseline | Primary: InferenceX vLLM B200 4-GPU DP4/EP4/DP-attn c66 (3 419 tok/s published). Secondary: SGLang 4-GPU DP4/EP4 c256 (10 211 tok/s, HiCache) |
| Checkpoint match | **Different weights.** InferenceX used base `DeepSeek-V4.1-Flash` @ `314113f8…`; local 1017 has different shard hashes → approximate reproduction/local baseline |
| Skills | 15 canonical skills (7 vendored MIT/Apache-2.0 + 8 project-authored), with Claude Code and Antigravity compatibility layers |
| Knowledge | 27 evidence-tagged upstream optimization records; Blackwell/B200, model architecture, framework and kernel notes |
| Governance | RSI protocol, budget policy, campaign manifest, resource isolation design, read-only preflight |
| Safety | GPU 0–3 currently occupied by a foreign service; GPU 4–7 are protected production. No GPU work, no service changes |

## Critical M1 blockers

1. **GPU 0–3 are not free.** All eight GPUs are occupied. An exclusive hardware window must be coordinated with the owner/admin.
2. **Checkpoint mismatch.** Local 1017 weights differ from the published base checkpoint. M1 must classify its result `APPROXIMATE_REPRODUCTION` or `LOCAL_BASELINE`; never claim strict reproduction.
3. **Prompt encoding** differs (base ships a Jinja template; the frozen 1017 revision does not).
4. **SGLang secondary** needs ~858 GB host DRAM for the high-concurrency HiCache curve, above the proposed 256 GiB project budget.
5. **Image pull / profiling tools** need approval and verification.

See `docs/m0/HANDOFF_M1.md` for the exact checklist.

## Repository map

| Path | Contents |
|---|---|
| `AGENTS.md` | Primary entry point for any agent (Antigravity, Claude Code, future harnesses) |
| `CLAUDE.md` | Claude Code entry point (imports AGENTS.md) |
| `docs/RSI_PROTOCOL.md` | Baseline-first, correctness-first, candidate/attempt, measurement and rollback rules |
| `docs/OPTIMIZATION_BUDGET_POLICY.md` | Budget categories and proposed RSI-001 budgets (all PROPOSED; M0 = 0 GPU-hours) |
| `configs/campaigns/RSI-001.yaml` | Machine-readable campaign definition (NOT_STARTED) |
| `docs/m0/` | Environment, model, baseline audit, skill audit, isolation plan, M1 handoff |
| `baselines/inferencex/` | Frozen reference recipe, manifest, guarded launch/benchmark scripts |
| `knowledge/` | Evidence-tagged Blackwell, model, framework, kernel notes and upstream index |
| `skills/` | Canonical skills; `.claude/skills` and `.agents/skills` are symlinked compatibility layers |
| `scripts/` | Read-only preflight, M0 validator, pinned external fetcher |
| `reports/M0_PREPARATION_REPORT.md` | M0 status, gate matrix, blockers |
| `external/` | Policy for pinned upstream checkouts (not vendored) |

## Baseline at a glance

**Primary (vLLM, 4× B200, c66)** — published 2026-11-05 (run created 2026-11-04):
- image `vllm/vllm-openai:cu134-nightly-40941f2c…@sha256:13e92fcd…` (CUDA 13.4.1)
- 3 419.10 output tok/s, mean TTFT 1.989 s, mean TPOT 3.70 ms
- AgentX trace replay, 3600 s, 66 requests, no KV offload

**Secondary (SGLang, 4× B200, c256)** — published 2026-11-09 (run created 2026-11-07):
- image `lmsysorg/sglang:nightly-dev-cu13-20261107-e45e1d0c@sha256:81eb456a…` (CUDA 13.0.3; tag now 404 — pin the digest)
- 10 210.90 output tok/s, mean TTFT 1.517 s, mean TPOT 7.91 ms
- AgentX trace replay, 3600 s, DRAM HiCache

Full evidence: `baselines/inferencex/manifest.yaml` and `docs/m0/INFERENCEX_BASELINE_AUDIT.md`.

## Validation

CPU-only static validation:

```bash
python3 -I scripts/validate_m0.py
bash scripts/preflight-readonly.sh --report-only   # read-only; expects BLOCKED on GPU 0-3 today
```

The reference launch/benchmark scripts are guarded and refuse to run without explicit M1 approval.

## Ground rules

- **Baseline first.** No optimization before a frozen baseline.
- **Correctness first.** A speedup with failed/missing correctness evidence is invalid.
- **Budget-bounded.** 4 framework + 4 kernel candidates, 3 attempts each, 24 total (PROPOSED). Stop and report when exhausted.
- **Evidence-driven.** Candidates come from real profiling, with raw artifacts; not from blog posts.
- **Hardware isolation.** Only approved GPU UUIDs; protected GPUs and foreign services remain untouched.
- **Report always.** Missing the +10 % target is a valid outcome; skipping correctness or the report is not.
- **Reuse first.** The local model is reused read-only; third-party skills are audited, pinned and licensed.

## License and provenance

Third-party skills retain their upstream licenses and commits; see `THIRD_PARTY_NOTICES.md` and `skills/SOURCES.yaml`. No model weights, container images or full upstream repositories are tracked in Git.
