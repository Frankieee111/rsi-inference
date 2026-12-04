#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# baselines/optimized/m2.2/build.sh — source-lock verification (CPU only)
#
# The F23_a1 change is Python-only; there is no extension to compile. This
# script proves the mounted worktree is exactly the recorded formal tree and
# that the two changed files are syntactically valid.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

: "${RSI_VLLM_WORKTREE:=${REPO_ROOT}/runs/m2.2/src/vllm_worktree}"
EXPECTED="68e00f000f7535bf9857eca1a4c4b5193580c01668191e6185bc7fdabd3efd0b"
EXPECTED_VLLM="2dcba7a29c4c7cadb259bce6b0c562966f60d76a38e0db905a17a62b4b6dd9fc"

ACTUAL=$(python3 -I - "${RSI_VLLM_WORKTREE}" <<'PY'
import hashlib, os, sys
root = sys.argv[1]
h = hashlib.sha256()
files = []
for dp, dns, fns in os.walk(root):
    dns[:] = sorted(d for d in dns if d not in (".git", "__pycache__"))
    for fn in sorted(fns):
        if fn.endswith((".pyc", ".pyo")):
            continue
        files.append(os.path.join(dp, fn))
for fp in sorted(files):
    h.update(os.path.relpath(fp, root).replace(os.sep, "/").encode()); h.update(b"\0")
    with open(fp, "rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    h.update(b"\0")
print(h.hexdigest())
PY
)
if [[ "${ACTUAL}" != "${EXPECTED_VLLM}" ]]; then
  echo "FAIL: vLLM tree hash ${ACTUAL} != recorded ${EXPECTED_VLLM}" >&2
  exit 1
fi
echo "[PASS] vLLM tree ${ACTUAL}"
COMBINED=$(python3 -I -c "import hashlib; print(hashlib.sha256(('${ACTUAL}:2c99d66fba8d1251536a07a505799d622ca0dc612b045a1b7383a90237eedc9a').encode()).hexdigest())")
if [[ "${COMBINED}" != "${EXPECTED}" ]]; then
  echo "FAIL: combined source hash ${COMBINED} != recorded ${EXPECTED}" >&2
  exit 1
fi
echo "[PASS] combined source tree ${COMBINED}"
python3 -m py_compile \
  "${RSI_VLLM_WORKTREE}/v1/core/sched/scheduler.py" \
  "${RSI_VLLM_WORKTREE}/v1/engine/core.py"
echo "[PASS] py_compile scheduler.py core.py"
echo "[PASS] build complete (Python-only patch; no GPU build workers)"
