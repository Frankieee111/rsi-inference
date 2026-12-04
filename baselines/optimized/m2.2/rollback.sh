#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# baselines/optimized/m2.2/rollback.sh — restore B1A from B1A-RSI1
#
# Stops the project-owned container (label-checked) and checks the pinned
# worktree back out at b1a-base. Frozen weights, image and baseline records are
# never modified.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

: "${RSI_CONTAINER_NAME:=rsi-001-b1a-rsi1}"
: "${RSI_VLLM_WORKTREE:=${REPO_ROOT}/runs/m2.2/src/vllm_worktree}"

if docker ps -a --filter "label=org.rsi-inference.baseline=B1A-RSI1" --format '{{.Names}}' \
    | grep -qx "${RSI_CONTAINER_NAME}"; then
  docker stop -t 30 "${RSI_CONTAINER_NAME}" >/dev/null 2>&1 || true
  docker rm -f "${RSI_CONTAINER_NAME}" >/dev/null 2>&1 || true
  echo "[PASS] stopped and removed ${RSI_CONTAINER_NAME}"
else
  echo "[INFO] no B1A-RSI1 container named ${RSI_CONTAINER_NAME}"
fi

if git -C "${RSI_VLLM_WORKTREE}" rev-parse --git-dir >/dev/null 2>&1; then
  git -C "${RSI_VLLM_WORKTREE}" checkout -q b1a-base
  git -C "${RSI_VLLM_WORKTREE}" checkout -q -- . 2>/dev/null || true
  echo "[PASS] worktree checked out at b1a-base ($(git -C "${RSI_VLLM_WORKTREE}" rev-parse --short HEAD))"
else
  echo "[WARN] ${RSI_VLLM_WORKTREE} is not a git worktree; restore base from the frozen image extraction." >&2
fi

echo "[INFO] approved GPU memory after rollback (physical indices 0-3):"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n '1,4p'
