#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/m2_1_candidate.sh — Activate or roll back immutable candidate revs
#
# Usage:
#   scripts/m2_1_candidate.sh status
#   scripts/m2_1_candidate.sh activate <vllm_ref> [flashinfer_ref]
#   scripts/m2_1_candidate.sh rollback [vllm_ref] [flashinfer_ref]  (defaults: b1a-base)
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

VLLM_WT="${REPO_ROOT}/runs/m2.1/src/vllm_worktree"
FI_WT="${REPO_ROOT}/runs/m2.1/src/flashinfer_worktree"

CMD="${1:-status}"
shift || true

show_provenance() {
  for wt in "${VLLM_WT}" "${FI_WT}"; do
    if [[ -d "${wt}/.git" ]]; then
      local head dirty tags
      head=$(git -C "${wt}" rev-parse --short HEAD)
      dirty=$(git -C "${wt}" status --porcelain | wc -l)
      tags=$(git -C "${wt}" tag --points-at HEAD | tr '\n' ',' | sed 's/,$//')
      echo "$(basename "${wt}"): head=${head} tags=[${tags}] dirty=${dirty}"
    fi
  done
}

case "${CMD}" in
  status)
    show_provenance
    ;;
  activate)
    VREF="${1:?Usage: activate <vllm_ref> [flashinfer_ref]}"
    FREF="${2:-b1a-base}"
    git -C "${VLLM_WT}" reset --hard -q "${VREF}"
    git -C "${VLLM_WT}" clean -fd -q
    git -C "${FI_WT}" reset --hard -q "${FREF}"
    git -C "${FI_WT}" clean -fd -q
    echo "Activated candidate:"
    show_provenance
    ;;
  rollback)
    VREF="${1:-b1a-base}"
    FREF="${2:-b1a-base}"
    git -C "${VLLM_WT}" reset --hard -q "${VREF}"
    git -C "${VLLM_WT}" clean -fd -q
    git -C "${FI_WT}" reset --hard -q "${FREF}"
    git -C "${FI_WT}" clean -fd -q
    echo "Rolled back cleanly to:"
    show_provenance
    ;;
  *)
    echo "Unknown command: ${CMD}" >&2
    exit 2
    ;;
esac
