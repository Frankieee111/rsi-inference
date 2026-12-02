# M2.0B → M2.1 Handoff — RSIPod Qualification Result

> **From:** M2.0B — RSIPod Integration, Compatibility and Overhead Qualification (`2026-12-02`)
> **To:** M2.1 (not started; awaits the owner's infrastructure selection)
> **Authoritative baseline:** B1A (`baselines/aligned/`, tag `m1.1-baseline-alignment-v0.1.0`)
> **Candidate record:** B1P (`baselines/rsipod/manifest.yaml`)

---

## 1. Result in one paragraph

RSIPod's pinned `main` revision (`bd7ac16`) can be injected into the frozen B1A vLLM engine without changing the image or vLLM revision, and serving (DSpark, DP4/EP4, router, prefix cache, CUDA graphs) works. It **cannot** perform the campaign's required all-rank live patch: the adapter reaches only DP rank 0 and its own worker and refuses every DP4 transaction with `participant_missing` for `dp1, dp2, dp3`. A second, smaller incompatibility — the frozen `DPEngineCoreProc` overrides the loop the upstream hook patches — was fixed with a one-file bounded patch, but that only exposes the refusal. Formal 3,600 s performance and full correctness requalification were not entered because the Phase 3.3 early-stop gate failed. Recommended infrastructure: **retain native vLLM** for DP4 work; do not adopt RSIPod for all-rank live edits at this revision.

---

## 2. Status fields (proposed; owner decides)

```yaml
campaign_status: COMPLETED          # a negative qualification is a completed campaign
serving_compatibility: PARTIAL      # serving preserved; control plane needs a bounded patch
performance_qualification: INCONCLUSIVE  # only a 900 s diagnostic, not formal runs
correctness_qualification: UNQUALIFIED   # NOT_TESTED; no threshold relaxed
distributed_hot_patch: UNSUPPORTED
kernel_hot_patch: NOT_TESTED
infrastructure_recommendation: RETAIN_NATIVE_VLLM
infrastructure_selection_status: PENDING_OWNER_DECISION
```

---

## 3. What is frozen and trustworthy

| Artifact | What it proves |
|---|---|
| `baselines/aligned/*` | B1A remains the authoritative performance/correctness baseline; 15/15 hashes verified before and after M2.0B |
| `baselines/rsipod/upstream-lock.yaml` | Exact RSIPod repository, commit, tree, license, release-status verification |
| `baselines/rsipod/source-manifest.json` | 211/211 files match the pinned Git blob SHA1 |
| `baselines/rsipod/environment-lock.yaml` | No image/system changes; no-network venv; test matrix |
| `baselines/rsipod/launch.sh` | B1P/B1A-control launcher preserving the B1A config and isolation |
| `baselines/rsipod/compat/0001-dp-engine-core-loop-hook.patch` | The only source patch; DP loop registration |
| `reports/M2.0B_RSIPOD_QUALIFICATION_REPORT.md` | Full engineering report and gate matrix |
| `reports/m2.0b/*.md` | Per-phase evidence (audit, compatibility, serving, DSpark, live patch, state, overhead, cost) |

---

## 4. What M2.1 must not assume

- **Do not assume RSIPod can hot-patch the DP4 engine.** It cannot at this revision. Any plan that depends on it must first fund upstream DP coordination.
- **Do not treat the 900 s diagnostic as a formal performance point.** It is labelled `DIAGNOSTIC_NOT_FORMAL`; formal CV/qualification requires 3,600 s runs.
- **Do not assume B1P correctness.** The full suite was not run; B1A's correctness remains the only qualified result.
- **Do not resume RSInfer.** It remains `SUSPENDED_BY_OWNER`.
- **Do not enable RSIPod's pool/shadow/snapshot features** on this shared node without a new owner decision and isolation review.

---

## 5. Recommended M2.1 path

1. **Baseline:** use B1A as the reference; keep B1P as a serving-only infrastructure record.
2. **Optimization:** resume the native vLLM campaign from the M1.1 Kineto evidence (MoE Mega-GEMM, Dense BlockScaled GEMM, mHC, Sparse MLA, host `cudaEventSynchronize`), using the native warm/full restart workflow for each change.
3. **Live-edit decision:** if the owner wants live editing, require either:
   - upstream RSIPod DP>1 coordination (a new milestone with explicit scope), or
   - a different framework that supports DP4 all-rank atomic commits.
4. **Correctness:** use the frozen B1A suite unchanged; do not relax thresholds.
5. **Budget:** M2.1 needs a fresh owner GPU window and budget; do not infer it from M2.0B.

---

## 6. Owner decisions pending

| ID | Decision |
|---|---|
| `M2_1_INFRASTRUCTURE` | Adopt RSIPod (conditional/native-restart-only) or retain native vLLM? |
| `M2_1_FUND_UPSTREAM_DP` | Fund a bounded upstream RSIPod DP-coordination effort, or defer? |
| `M2_1_SCOPE` | Resume kernel/framework optimization on native vLLM, or re-evaluate another live-edit framework first? |
| `M2_1_BUDGET` | Approve a fresh GPU-hour and attempt budget. |

---

## 7. Resource and safety accounting

- GPU authorization: `2026-12-02T10:26:10Z` → `2026-12-04T10:26:10Z` (cleanup cutoff `2026-12-04T09:56:10Z`), GPUs 0–3 only.
- GPU-hours used: recorded in `experiments/m2.0b/ledger.json` (launches, diagnostics, probes).
- Model weight downloads: **0**.
- Protected GPUs 4–7: **never accessed**; no host, driver, Docker daemon, Kubernetes, clock, or power changes.
- Cleanup: all project containers/routers/watchdog stopped; GPUs 0–3 released; `preflight-readonly.sh` PASS; disk floor maintained.
- Full cleanup and hash evidence is in the final report and `reports/m2.0b/CLEANUP_AND_GITHUB.md` if present.
