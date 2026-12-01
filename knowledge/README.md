# Optimization Knowledge Base

> Scope: **4× NVIDIA B200 + DeepSeek V4.1 Flash + InferenceX AgentX workload**.
> This base is a set of **evidence-tagged hints**, not a candidate list. No entry here is selected for implementation; candidates are frozen only after real baseline profiling (see `docs/RSI_PROTOCOL.md`).

## Files

| File | Contents |
|---|---|
| `blackwell.md` | SM100/B200 hardware mechanisms and numbers relevant to kernel work, with source tags. |
| `deepseek-v41-flash.md` | Target checkpoint architecture: CED, CSA2, MoE, Engram, DSpark, FP4 KV, serving implications. |
| `framework-optimization.md` | Serving-framework mechanisms (scheduler, graphs, cache, parallelism, overhead) mapped to our target. |
| `kernel-optimization.md` | Kernel-level mechanisms (GEMM, grouped GEMM, MoE dispatch, attention, TMA, layout, collectives). |
| `upstream-optimization-index.yaml` | Machine-readable monitoring index and upstream optimization records. |

## Evidence taxonomy

Every substantive claim is tagged with one of:

| Tag | Meaning |
|---|---|
| `VERIFIED_UPSTREAM` | Traceable upstream evidence (merged PR/commit/doc) with a URL and, where applicable, benchmark evidence. |
| `OFFICIAL_DOC` / `PAPER` / `MODEL_CARD` | Primary vendor or paper source. |
| `LOCAL_MODEL_FILE` | Directly read from the target checkpoint metadata (config/index), no weight inference. |
| `POTENTIALLY_APPLICABLE` | Mechanism exists, but applicability to our exact recipe is untested. |
| `ALREADY_IN_BASELINE` | The frozen InferenceX recipe already enables it; do not re-propose as a new gain. |
| `NOT_APPLICABLE` | Ruled out for our hardware/model/recipe, with reason. |
| `UNVERIFIED` | Insufficient evidence; must not be promoted to a candidate. |

## Rules for agents

1. **No candidate from this base without profiling evidence.** A knowledge record explains a mechanism; a candidate requires a measured bottleneck in *our* baseline.
2. **Check `ALREADY_IN_BASELINE` first.** Re-discovering an enabled feature as an “optimization” wastes an attempt.
3. **Never conflate benchmark regimes.** Golden synthetic acceptance length (throughput runs) ≠ real speculative verification; fixed-sequence ≠ AgentX trace replay.
4. **Record provenance.** New records need source URL, date, repo commit/version, and a verification status.
5. **Prefer primary sources.** Newsletters/blogs are secondary and must be labelled.
6. **Keep it dense.** No generic tutorials; each line should change a decision.

## Freshness

- Upstream repositories move daily. The index records the commit observed at M0 (2026-12-01). Re-verify before acting.
- Knowledge does not override the frozen baseline manifest or measured data.
