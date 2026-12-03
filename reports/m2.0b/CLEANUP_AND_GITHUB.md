# M2.0B Phase 15 — Cleanup, Storage Audit and GitHub Delivery

> **Status:** `COMPLETED`
> **Authorization:** `2026-12-02T10:26:10Z` → `2026-12-04T10:26:10Z`; cleanup cutoff `2026-12-04T09:56:10Z`
> **Cleanup completed:** `2026-12-02T12:10Z` (well before the cutoff)
> **Delivery:** publication completed and remote-verified at `2026-12-03T06:12:26Z`; milestone-push `origin/main` = `97555d0`; annotated tag `m2.0b-rsipod-qualification-v0.1.0` (tag object `c17ba0c`, peeled commit `cc25f75`) pushed and verified. See §5 and `reports/M2_GITHUB_DELIVERY.md`.

---

## 1. Cleanup checklist

| # | Action | Result |
|---:|---|---|
| 1 | Stop project-owned benchmark clients | **PASS** — `agentx`/`aiperf` exited; no project benchmark process remains |
| 2 | Stop project-owned profilers | **N/A** — no profiler was attached |
| 3 | Stop RSIPod control-plane processes | **PASS** — host thread died with the `rsi-001-b1p-synth3` container |
| 4 | Stop agent-side execution workers | **PASS** — no project agent/worker process remains |
| 5 | Stop project-owned inference containers | **PASS** — `rsi-001-b1p-synth`, `-synth2`, `-synth3`, `rsi-001-b1a-control` removed |
| 6 | Stop project-owned routers | **PASS** — `vllm-router` PIDs stopped |
| 7 | Verify no project-owned detached processes | **PASS** — `preflight-readonly.sh`: no project-marked processes |
| 8 | Verify GPU 0–3 released | **PASS** — all four at `0 MiB`, `0 %` |
| 9 | Verify protected GPU 4–7 untouched | **PASS** — observed read-only at `178,043/178,111/178,107/177,789 MiB`, production k8s SGLang; never accessed |
| 10 | Stop the watchdog after safe cleanup | **PASS** — `runs/m2.0b/watchdog.pid` removed after the last container stopped |

## 2. Storage audit

| Item | Before M2.0B | After |
|---|---:|---:|
| Root `/` free | 162 GiB | **148 GiB** |
| M2.0B source + venv | 0 | 7.75 MiB |
| M2.0B diagnostics/raw evidence (`runs/m2.0b`) | 0 | 522 MiB |
| M2.0B logs (`logs/m2.0b`) | 0 | 21 MiB |
| Minimum floor (M2.0B spec) | 100 GiB | **maintained (148 GiB)** |

**Preflight discrepancy:** the legacy `scripts/preflight-readonly.sh` budget is 150 GiB (from the M1.1 local config), so it reports `PASS=25 FAIL=1` at 148 GiB. The M2.0B specification's floor is **100 GiB**, which is met. The 14 GiB difference from the start includes benchmark evidence (~0.5 GiB), shared/pre-existing caches, and a hard-linked 6.39 GiB dataset cache still referenced outside the project. No model, image, baseline, RSInfer evidence, profiling tool, or foreign file was deleted, and no global Docker prune was run.

Temporary caches removed (project-owned, unused):
- `/tmp/aiperf_mmap_affc87434b90/`, `/tmp/aiperf_mmap_034424c8bb3e/` (dataset mmap caches)
- `/tmp/patchtest/`, `/tmp/rsi-m2.0b/` (scratch source/test copies)

Raw request-level benchmark evidence remains under `runs/m2.0b/*/bench900/aiperf_artifacts/` (gitignored).

## 3. Frozen baseline verification

- B1A: **15/15 SHA256 match**, `baselines/local/` and `baselines/aligned/` unmodified.
- B1/B0 and RSInfer artifacts preserved.
- RSIPod source: 211/211 pinned blobs verified; one documented patch accepted.

## 4. Git hygiene

| Check | Result |
|---|---|
| Sensitive scan (real GPU UUIDs, `/home` paths, internal IPs) in staged files | **PASS with disclosed limitation** — the original M2.0B scanner excluded its own script and used an account-specific home-path pattern. The independent pre-publication audit (2026-12-03) found 0 credentials, 0 GPU UUIDs, 0 private IPs, and 2 tracked account-name literals (one already public since M0, one in `scripts/m2_0b_final_checks.sh`); both are sanitized at the tip. See `reports/M2_GITHUB_DELIVERY.md`. |
| Large-file scan (>10 MiB tracked) | **PASS** (0 files) |
| Secret scan | **PASS** (0 findings) |
| Git diff review | **PASS** (reviewed before commit) |
| Commit | **PASS** — `fcf196c` (artifacts) + `cc25f75` (delivery record); both included in `origin/main` |
| Push | **PASS** — `0942f40..97555d0 main -> main`; verified with `git ls-remote` and the GitHub API |
| Annotated tag | **PASS** — `m2.0b-rsipod-qualification-v0.1.0` (tag object `c17ba0c`, peeled commit `cc25f75`) pushed and verified on origin |
| Force push | **No** |
| Previous tags overwritten | **No** |

## 5. Delivery

| Item | Value |
|---|---|
| Commit (main) | `fcf196c` (artifacts) + `cc25f75` (delivery record); milestone-push `origin/main` = `97555d0` |
| Push | **PASS** — fast-forward `0942f40..97555d0` to `https://github.com/Frankieee111/rsi-inference`; no force push |
| Tag | `m2.0b-rsipod-qualification-v0.1.0` (annotated; tag object `c17ba0c`, peeled commit `cc25f75`) pushed and verified |
| Branch | `main` |
| Verification | `2026-12-03T06:12:26Z` — `git ls-remote origin main` = `97555d0`; GitHub API confirms both new tag refs are annotated tag objects |
