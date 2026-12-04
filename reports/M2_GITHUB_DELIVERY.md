# M2.0B, M2.1 and M2.2 — GitHub Publication Delivery Record

> **Campaign:** `RSI-001` | **Milestones:** `M2.0B`, `M2.1`, `M2.2`
> **Authorization:** owner directive 2026-12-03; standing policy at `AGENTS.md` §11.1 and `docs/RSI_PROTOCOL.md` §13
> **Status:** M2.0B/M2.1 `PUBLISHED_VERIFIED` (see §5); M2.2 `PUBLISHED_VERIFIED` — Push 1 (`64f17de`) and the annotated tag were remote-verified at `2026-12-04T02:33:25Z`; this is Push 2 (the follow-up delivery update).

---

## 0. M2.2 delivery (2026-12-04)

**Milestone:** `M2.2` — DEP Critical-Path Driven Native vLLM RSI (`VERIFIED_IMPROVEMENT`, final baseline `B1A-RSI1`).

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
| GitHub Release | **None** |

Pre-publication checks are recorded in `reports/m2.2/CLEANUP_AND_GITHUB.md`: sensitive-data scan 0 findings, 0 files > 5 MiB, vLLM/DeepGEMM patch attribution updated, campaign gates complete, `B1` 9/9 and `B1A` 15/15 checksums, and `B1A-RSI1` freeze hashes verified.

---

## 1. Publication scope

| Item | Value |
|---|---|
| Branch | `main` |
| Pending commits at audit start | `fcf196c` (M2.0B artifacts), `cc25f75` (M2.0B delivery record), `5502887` (M2.1 campaign) |
| Pending annotated tags | `m2.0b-rsipod-qualification-v0.1.0` → `cc25f75`; `m2.1-native-vllm-rsi-v0.1.0` → `5502887` |
| Already-public history | `origin/main` = `0942f40`; tags `m0-preparation-v0.1.0`, `m1-baseline-v0.1.0`, `m1.1-baseline-alignment-v0.1.0` |
| Remote | `https://github.com/Frankieee111/rsi-inference` (public) |
| Force push / history rewrite | **None.** The push is a fast-forward; every existing commit and tag is preserved. |

---

## 2. Pre-publication audit

The owner-authorized audit used six independent read-only dimensions (credentials, private infrastructure identifiers, large files, licenses/provenance, release integrity, completeness) followed by adversarial technical and policy verification of every finding. **39 findings were reviewed; 13 required pre-push action.** All 13 were resolved as documented below, except the project-wide license choice, which is an owner decision (§4).

### 2.1 Sensitive information

| Check | Result |
|---|---|
| Credentials, API keys, GitHub tokens, private keys, cloud credentials | **0 findings** |
| GPU UUIDs / serials | **0 findings** |
| Private IPv4 / IPv6 addresses | **0 findings** (scanner regexes only) |
| Model weights / container images / raw traces | **0 tracked** |
| Real local account-path literals | **2 findings**: `scripts/validate_m0.py` (pre-existing, already public since M0) and `scripts/m2_0b_final_checks.sh` (added by M2.0B). Both are sanitized at the tip; the residual historical occurrences are disclosed in §4. The scanning scripts no longer self-exclude. |
| Commit/tag identity emails | Non-routable GitHub `noreply` identities only; no personal email. |
| Project run identifiers (`m21-gpu-NNN-*`, `rsi-001-*`) | Classified as project-scoped run labels, not host/account identifiers; accepted. |

### 2.2 Large files

| Check | Result |
|---|---|
| Unique blobs in all refs | 322 (`5,226,526 B` total) |
| Largest blob | `549,222 B` (`profiles/m2.1/hotspot_inventory.json`) |
| Blobs > 1 MiB / > 5 MiB | **0 / 0** |
| Binary blobs | 10 PNG charts, `94 KB–145 KB`, all referenced by the M2.1 report |
| Pending push size | ≈ `3.30 MiB` (blobs + trees + commits) |
| Raw traces / logs / checkouts | Gitignored (`runs/`, `logs/`, `external/`); none tracked |

### 2.3 Licenses and provenance

| Check | Result |
|---|---|
| Vendored skills (8) | Each keeps an upstream `LICENSE`/`UPSTREAM_LICENSE` and `PROVENANCE.md`; `skills/SOURCES.yaml` and `THIRD_PARTY_NOTICES.md` agree. |
| Derived framework patches | 10 M2.1 patches (vLLM, FlashInfer) and 1 RSIPod compatibility patch are Apache-2.0 derivative works. Attribution added to `THIRD_PARTY_NOTICES.md` §1.1; Apache-2.0 text added at `LICENSES/Apache-2.0.txt`. |
| Staged evaluation files | `baselines/local/quality/tasks/gsm8k.yaml` and `lm_eval_sitecustomize.py` are staged from InferenceX (Apache-2.0); attribution added. Frozen-baseline files were not modified. |
| No-license external resources | Referenced only; none copied. |
| Project-wide outbound license | **Not present.** Default copyright applies; the owner must choose and add a repo-root `LICENSE` before external reuse. See §4. |

### 2.4 Release integrity

| Check | Result |
|---|---|
| All five tags annotated | **PASS** |
| Tag targets reachable from `main` | **PASS** (both new tags are ancestors of `HEAD`) |
| `origin/main` ancestor of `HEAD` | **PASS** |
| Uncommitted / untracked non-ignored changes | **None** at audit start |
| GitHub Releases | None; ordinary milestones do not create releases |
| Branch protection | None configured; fast-forward push authorized |

---

## 3. Remediation applied before push

Non-destructive fixes only; no commit was amended, rebased, or retagged:

| Area | Change |
|---|---|
| Sensitive scanners | `scripts/m2_0b_final_checks.sh` now uses generic home-path matching plus a runtime `$HOME` pass, with no self-exclusion. `scripts/validate_m0.py` now loads host/tenant-specific detector literals from the gitignored `configs/local/sensitive_patterns.local.yaml` overlay and scans itself. |
| Compliance statements | Corrected the M2.0B and M2.1 sensitive-scan claims to state their scope and the disclosed historical occurrences. |
| Licenses | `THIRD_PARTY_NOTICES.md` now attributes the vLLM/FlashInfer/RSIPod patches and InferenceX-staged task files; added `LICENSES/Apache-2.0.txt`; corrected the skill-count audit and the RSIPod skill path. |
| Future auto-commit safety | `.gitignore` now excludes raw profiling directories and trace/CSV/JSON-gzip artifacts under `profiles/`. |
| Publication procedure | Corrected the recorded push command to include both pending tags. |
| Policy | Added the standing publication authorization to `AGENTS.md` §11.1/§13, `docs/RSI_PROTOCOL.md` §13, and `configs/campaigns/RSI-001.yaml`. |

---

## 4. Residual exposure and owner decisions

1. **Historical account-name literals.** The account name appears in the already-public M0 validator (`origin/main` since `e443589`) and in the M2.0B scanner inside `fcf196c`. History rewriting is prohibited by the owner, so the tip is sanitized and the chain is preserved. No credential, host address, token, or key is involved.
2. **Historical private-identifier literals in the M0 validator.** The same M0 file also contains an internal hostname prefix, a foreign container prefix, and a production service name as detection literals. These are **already public** on `origin/main`; the tip now loads them from the gitignored overlay. Removing them from published history would require a prohibited force-push rewrite.
3. **Project-wide license.** No outbound `LICENSE` exists. Publication is legally permissible (the owner holds copyright), but external reuse is not granted. Owner action: choose a license and add a repo-root `LICENSE`, then update `README.md` and `skills/SOURCES.yaml` labels if needed.
4. **M2.0B tag message.** The immutable annotated tag records the pre-publication state ("push pending", "owner selection pending"). It is kept as historical metadata; this record and the current campaign config supersede it. Do not re-tag.
5. **Unreachable local blobs.** Four dangling blobs contain superseded drafts; they are not referenced by any ref and are not transferred by a normal push. No action required.

---

## 5. Remote publication and verification

Push 1 completed successfully and was verified before the delivery gates were changed:

| Item | Value |
|---|---|
| Push 1 (milestone commits + tags) | **PASS** — `0942f40..97555d0 main -> main`; both tags created |
| `origin/main` after Push 1 | `97555d01d76ee74a45777eeb918f37b203dec58e` |
| `m2.0b-rsipod-qualification-v0.1.0` on origin | tag object `c17ba0c3f28d5bbe890a4c7769a6256c96e0cea9`; peeled commit `cc25f75495aaaf1f2e0919a9d0fdd61721042b57` |
| `m2.1-native-vllm-rsi-v0.1.0` on origin | tag object `851948347031e49751276414ef678a6d81b8d590`; peeled commit `5502887a3e238d93924062e8b2713dfe531f2381` |
| Remote content check | 391-path tree at `97555d0`; reports, ledgers, patches, policy files, and license text present |
| Verification time | `2026-12-03T06:12:26Z` |
| Verification method | `git ls-remote origin main` plus peeled tag refs; `gh api` branch, tag-ref, and recursive-tree checks |
| Push 2 (this gate update) | Published after Push 1 verification; the final remote head is reported in the delivery response and can be confirmed with `git ls-remote origin main` |

No force push, no tag overwrite, and no history rewrite occurred.

## 6. Delivery gates

| Gate | Status |
|---|---|
| Sensitive-information check | **PASS with disclosed historical limitation** (§2.1, §4) |
| Large-file check | **PASS** |
| License/provenance check | **PASS for third-party**; project-wide license = **OWNER DECISION REQUIRED** |
| GitHub delivery (M2.0B gate 32) | **PASS** — commit + tag pushed and remote-verified |
| GitHub delivery (M2.1 gate 40) | **PASS** — commit + tag pushed and remote-verified |

## 7. Reproduce the checks

```bash
python3 -I scripts/validate_m0.py                # static validation, including the sensitive scan
bash -n scripts/m2_0b_final_checks.sh            # syntax check; the full M2.0B script also queries GPUs/Docker
git ls-remote origin main 'refs/tags/m2.0b-*' 'refs/tags/m2.1-*'
gh api repos/Frankieee111/rsi-inference/git/ref/tags/m2.1-native-vllm-rsi-v0.1.0
```

`validate_m0.py` exits 1 on four **pre-existing, M0-era** budget-state assertions that still expect the initial "campaign not started / budget not approved" state. They are unrelated to publication and were not modified. The publication-relevant checks (sensitive data, large files, Markdown links, Python/shell syntax, skill manifests, required deliverables) all pass.
