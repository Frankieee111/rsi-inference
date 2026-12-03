#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/m2_1_build.sh — Incremental build & static validation controller
#
# Usage:
#   scripts/m2_1_build.sh python      # compileall + import check in container (0 GPU)
#   scripts/m2_1_build.sh flashinfer  # compileall + flashinfer import check (0 GPU)
#   scripts/m2_1_build.sh all         # both
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

SCOPE="${1:-all}"
IMAGE_REF="vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0"
VLLM_WT="${REPO_ROOT}/runs/m2.1/src/vllm_worktree"
FI_WT="${REPO_ROOT}/runs/m2.1/src/flashinfer_worktree"

T0=$(date +%s)

VOLS=(-v "${VLLM_WT}:/usr/local/lib/python3.12/dist-packages/vllm:ro")
if [[ "${SCOPE}" == "flashinfer" || "${SCOPE}" == "all" ]]; then
  VOLS+=(-v "${FI_WT}:/usr/local/lib/python3.12/dist-packages/flashinfer:ro")
fi

# Host-side py_compile on changed files in git worktree
for wt in "${VLLM_WT}" "${FI_WT}"; do
  changed=$(git -C "${wt}" diff --name-only HEAD~1..HEAD 2>/dev/null || true)
  if [[ -n "${changed}" ]]; then
    while IFS= read -r rel; do
      [[ "${rel}" == *.py ]] && [[ -f "${wt}/${rel}" ]] && python3 -m py_compile "${wt}/${rel}"
    done <<< "${changed}"
  fi
  uncommitted=$(git -C "${wt}" status --porcelain | awk '{print $2}' || true)
  if [[ -n "${uncommitted}" ]]; then
    while IFS= read -r rel; do
      [[ "${rel}" == *.py ]] && [[ -f "${wt}/${rel}" ]] && python3 -m py_compile "${wt}/${rel}"
    done <<< "${uncommitted}"
  fi
done

# Container import & provenance check (0 GPU)
docker run --rm --user "$(id -u):$(id -g)" --cap-drop=ALL --security-opt=no-new-privileges \
  "${VOLS[@]}" \
  -e HOME=/tmp -e TMPDIR=/tmp \
  --entrypoint python3 "${IMAGE_REF}" -c "
import vllm
import vllm.v1.worker.gpu.model_runner
import vllm.v1.core.sched.scheduler
import vllm.models.deepseek_v4
import vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe
import flashinfer
import flashinfer.deep_gemm
print('BUILD_CHECK_PASS vllm:', vllm.__file__)
print('BUILD_CHECK_PASS flashinfer:', flashinfer.__file__)
"

T1=$(date +%s)
ELAPSED=$(( T1 - T0 ))
python3 scripts/m2_1_ledger.py record-stage-time --stage build --seconds "${ELAPSED}"
echo "Build/static check (${SCOPE}) passed in ${ELAPSED}s"
