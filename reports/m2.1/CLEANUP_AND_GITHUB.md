# M2.1 Phase 20 — Cleanup, Storage Audit, and GitHub Delivery

> **Campaign / Milestone:** `RSI-001` / `M2.1` (`RETAIN_NATIVE_VLLM`)
> **Status:** `COMPLETED_LOCAL_COMMIT_TAG_PUSH_BLOCKED`
> **Authorization Window:** `2026-12-02T14:13:04Z` → `2026-12-04T14:13:04Z` (Hard cutoff `2026-12-04T13:43:04Z`)
> **Cleanup Completed:** `2026-12-03T03:02:43Z` (well before cutoff)
> **Delivery Blocker:** `BLOCKED_BY_PUBLICATION_APPROVAL` — remote `origin` (`git@github.com:Frankieee111/rsi-inference.git`) is public; local commit and annotated tag `m2.1-native-vllm-rsi-v0.1.0` completed cleanly without pushing.

---

## 1. Safe Cleanup Checklist (§20)

| # | Action | Result |
|---:|---|---|
| 1 | Stop all project-owned benchmark clients | **PASS** — zero `aiperf`/`agentx` processes remain |
| 2 | Stop all project-owned profilers | **PASS** — zero `nsys`/profiler processes remain |
| 3 | Stop all project-owned build workers | **PASS** — zero build processes remain |
| 4 | Stop experimental vLLM service | **PASS** — zero `rsi.campaign=RSI-001` containers remain |
| 5 | Stop project-owned router | **PASS** — zero `vllm-router` processes remain |
| 6 | Verify zero detached project processes | **PASS** — `ps` scan clean (`NONE`) |
| 7 | Verify GPU 0–3 released | **PASS** — GPUs `0, 1, 2, 3` all at `0 MiB`, `0%` |
| 8 | Verify protected GPU 4–7 untouched | **PASS** — observed read-only unchanged at `178043 / 178111 / 178107 / 177789 MiB` |
| 9 | Stop independent watchdog after GPU release | **PASS** — `PID 3641550` stopped cleanly after step 7; `runs/m2.1/watchdog.pid` removed |

---

## 2. Storage Audit

| Item | Measurement | Notes |
|---|---:|---|
| Root `/` available space | **`133 GiB`** (`>= 100 GiB` M2.1 floor PASS) | `145 GiB` at Phase 14 start -> `133 GiB` post-campaign |
| Retained evidence (`runs/m2.1`) | `12 GiB` | Extracted `vllm_worktree` / `flashinfer_worktree` at `b1a-base`, Kineto/`nsys` traces, 900s/3600s raw outputs, correctness & GSM8K outputs, `cache/default` |
| Retained logs (`logs/m2.1`) | `149 MiB` | Router & harness logs (gitignored) |
| Committed reports/charts (`reports/m2.1`) | `2.0 MiB` | 10 PNG + 10 SVG charts + Markdown analyses |
| Committed ledgers/patches (`experiments/m2.1`) | `180 KiB` | JSON/JSONL ledgers + 10 source patches |
| Temporary caches removed | Cleaned | Temporary candidate autotune caches `runs/m2.1/cache/{F03_a1,K01_a1,final_val_k01}` (after preserving `autotune_summary.json`) & user-owned `/tmp/aiperf_mmap_*` |
| Forbidden deletions | `0` | Model weights, frozen container images, B1/B1A baselines, M2.0/M2.0B evidence untouched; no global `docker prune` |

---

## 3. Baseline Integrity & Hygiene Verification

- **Frozen `B1` (`baselines/local/`):** `9/9` SHA256 PASS (`git diff baselines/local` empty).
- **Frozen `B1A` (`baselines/aligned/`):** `15/15` SHA256 PASS (`git diff baselines/aligned` empty).
- **Phase 17 Rule:** `baselines/optimized/m2.1/` does **not** exist (`NO_VERIFIED_IMPROVEMENT`, `final_baseline: B1A`).
- **YAML / JSON / JSONL Validation:** All modified YAML, JSON, and JSONL files parsed cleanly.
- **Sensitive-Data & Large-File Scan:** `0` GPU UUIDs, `0` credentials/tokens, `0` tracked/staged files `> 5 MiB`. Two tracked account-name literals were found by the independent pre-publication audit (2026-12-03): `scripts/validate_m0.py:176` (already public since M0) and `scripts/m2_0b_final_checks.sh:40` (M2.0B scanner, self-excluded); both are sanitized at the tip. See `reports/M2_GITHUB_DELIVERY.md`.

---

## 4. Git Commit, Tag & Public Push Status

- **Branch:** `main`
- **Annotated Milestone Tag:** `m2.1-native-vllm-rsi-v0.1.0`
- **Public Remote (`origin`):** `git@github.com:Frankieee111/rsi-inference.git` — **PUBLICATION AUTHORIZED; PUSH PENDING REMOTE VERIFICATION**. Push `main` plus both pending annotated tags: `git push origin main m2.0b-rsipod-qualification-v0.1.0 m2.1-native-vllm-rsi-v0.1.0`. The status is changed to `PUSHED` only after remote verification.
