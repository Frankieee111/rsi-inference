# M2.2 — Cleanup, Storage Audit and GitHub Delivery

> **Campaign / milestone:** `RSI-001` / `M2.2` (`RETAIN_NATIVE_VLLM`)
> **Status:** `COMPLETED`
> **Authorization window:** `2026-12-03T06:32:58Z` → `2026-12-05T06:32:58Z` (mandatory cutoff `2026-12-05T06:02:58Z`)
> **Cleanup completed:** `2026-12-04T02:28:28Z` (well before the cutoff)
> **Delivery:** commit `64f17de30fc703388253980c4e21231b62913277`; annotated tag `m2.2-dep-critical-path-rsi-v0.1.0` object `d479502bc0bf5e77c38b26628c25accd640af0f8` → peeled `64f17de30fc703388253980c4e21231b62913277`; remote-verified `2026-12-04T02:33:25Z` (Push 1).

---

## 1. Safe cleanup checklist

| # | Action | Result |
|---:|---|---|
| 1 | Stop all project-owned benchmark clients (`agentx`/`aiperf`) | **PASS** — 0 processes remain |
| 2 | Stop all project-owned profilers (`nsys`/`ncu`/Kineto workers) | **PASS** — 0 processes remain |
| 3 | Stop all project-owned build workers | **PASS** — 0 processes remain |
| 4 | Stop all M2.2 vLLM containers | **PASS** — 0 containers with `org.rsi-inference.milestone=M2.2` |
| 5 | Stop the project router sidecar | **PASS** — 0 `vllm-router` processes; pid files removed |
| 6 | Verify no detached project processes | **PASS** — process scan clean |
| 7 | Verify GPUs 0–3 released | **PASS** — physical `0–3` at `0 MiB`, `0 %` |
| 8 | Verify protected GPUs 4–7 untouched | **PASS** — memory unchanged at their pre-campaign values; no access |
| 9 | Stop the independent watchdog after GPU release | **PASS** — stopped only after steps 7–8; pid file removed |
| 10 | Preserve evidence and frozen artifacts | **PASS** — raw runs/logs remain under gitignored `runs/`, `logs/`; weights/image untouched |
| 11 | Record final storage | **PASS** — root free `112 GiB` (floor 100) |
| 12 | No new GPU work after cleanup | **PASS** |

## 2. Storage audit

| Item | Measurement | Notes |
|---|---:|---|
| Root `/` free at close-out | `112 GiB` | floor `100 GiB`; planning warning `150 GiB` was already active |
| `runs/m2.2` (retained, gitignored) | `11G` | worktrees, caches, raw benchmark/correctness outputs, profiles |
| `logs/m2.2` (retained, gitignored) | `168M` | router, service and benchmark logs |
| Committed sanitized evidence | `1.1M` | reports, charts, ledgers, patches, quality verdicts |
| Raw traces / logs / checkouts in Git | **0** | gitignored; only sanitized aggregate inventories committed |
| Forbidden deletions | **0** | no model weights, images, baselines, or prior-milestone evidence removed; no global prune |

## 3. Baseline integrity and hygiene

- **Frozen `B1`:** `9/9` SHA-256 PASS (`baselines/local/BASELINE_FREEZE.json`).
- **Frozen `B1A`:** `15/15` SHA-256 PASS (`baselines/aligned/BASELINE_FREEZE.json`); unchanged.
- **`B1A-RSI1`:** `BASELINE_FREEZE.json` records SHA-256 for every file in `baselines/optimized/m2.2/` (`21` files).
- **YAML/JSON/JSONL:** all modified/created files parse cleanly (`python3 -m json.tool`, `yaml.safe_load`, JSONL per-line check).
- **Sensitive-data scan:** 0 credentials/tokens/private keys, 0 GPU UUIDs/serials, 0 internal IPs/hostnames, 0 real local account paths, 0 container IDs in committed artifacts; raw logs/traces are not tracked. The pre-existing public detector literals in `scripts/validate_m0.py` remain and are unchanged.
- **Large-file check:** largest new tracked file `reports/m2.2/charts/07_rank_dummy_steps.png` (84 KiB); 0 files > 5 MiB; charts are PNG/SVG under 100 KiB each.
- **License/provenance:** the F23_a1 patch is a project-authored Apache-2.0 derivative of vLLM; attribution updated in `THIRD_PARTY_NOTICES.md` §1.1. The kernel patches target DeepGEMM (MIT) bundled in the frozen image. No third-party source is vendored; no model weights or images are committed.

## 4. Git commit, tag and remote verification

| Item | Value |
|---|---|
| Branch | `main` |
| Milestone commit | `64f17de30fc703388253980c4e21231b62913277` |
| Annotated tag | `m2.2-dep-critical-path-rsi-v0.1.0` |
| Tag object SHA | `d479502bc0bf5e77c38b26628c25accd640af0f8` |
| Peeled commit | `64f17de30fc703388253980c4e21231b62913277` |
| `origin/main` after milestone push | `64f17de30fc703388253980c4e21231b62913277` |
| Remote verification method | `git ls-remote origin main` + peeled tag refs; `gh api` tree check |
| Force push / tag overwrite / history rewrite | **None** |
| GitHub Release | **None** (ordinary milestone) |

## 5. Residual exposure and notes

1. **Watchdog continuity gap.** The watchdog was dead during the agent handoff (`EV-M22-02`). No workload was executing; it was restarted before the resumed benchmark. Disclosed in the campaign execution events and gate matrix as `PARTIAL`.
2. **Protocol interpretation for concurrent stress.** The stress run is `16/17` answer content with `0` request errors; the deterministic local suite is `PARTIAL`. The promotion relies on the pre-declared hard gates and the reliability interpretation of stress, documented in `experiments/m2.2/quality/F23_a1/gate_interpretation.json`. This is disclosed, not hidden.
3. **Retry labeling.** Three microbench harness/JIT iterations (`FAILED_RC_1`) are charged in GPU-hours and now classified in the budget ledger; no candidate attempt was renamed or reset.
4. **Compiled-kernel provenance.** `binary_provenance_sha256` attests image/source identity, not the exact compiled artifacts (no `.so/.cubin` entries in the recorded cache).
5. **Historical public literals.** The pre-existing M0 validator detector literals are already in public history; the tip remains unchanged. No new sensitive content was published.

## 6. Delivery gates

| Gate | Status |
|---|---|
| Sensitive-information check | **PASS** |
| Large-file check | **PASS** |
| License/provenance check | **PASS** |
| Campaign correctness gates complete | **PASS** |
| Campaign performance gates complete | **PASS** |
| Remote branch and tag verified | **PASS** |
| No GitHub Release | **PASS** |
