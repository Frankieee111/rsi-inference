#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# baselines/rsipod/install.sh — Isolated RSIPod environment (M2.0B)
#
# Installs the pinned RSIPod source as a project-local, no-network Python
# overlay. It does NOT modify the frozen vLLM image, system Python packages,
# CUDA, the driver, Docker, or any GPU. CPU-only.
#
# The source must already be present at runs/m2.0b/upstream/rsipod (gitignored)
# and match baselines/rsipod/source-manifest.json (Git blob SHA1 verified).
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

: "${RSI_M2_0B_APPROVED:=0}"
: "${RSI_M2_0B_WINDOW_CONFIRMED:=0}"
if [[ "${RSI_M2_0B_APPROVED}" != "1" || "${RSI_M2_0B_WINDOW_CONFIRMED}" != "1" ]]; then
  echo "REFUSED: Set RSI_M2_0B_APPROVED=1 and RSI_M2_0B_WINDOW_CONFIRMED=1." >&2
  exit 99
fi

EXPECTED_COMMIT="bd7ac16d481190080b712659d080427b2d3476f0"
CUTOFF_EPOCH=1796378170
NOW_EPOCH=$(date -u +%s)
if (( NOW_EPOCH >= CUTOFF_EPOCH )); then
  echo "REFUSED: M2.0B mandatory cleanup cutoff (2026-12-04T09:56:10Z) reached." >&2
  exit 98
fi

AVAIL_GIB=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
if (( AVAIL_GIB < 100 )); then
  echo "REFUSED: Root filesystem free space ${AVAIL_GIB} GiB < 100 GiB safety floor." >&2
  exit 97
fi

SRC="runs/m2.0b/upstream/rsipod"
PIN_FILE="${SRC}/SOURCE_PIN.txt"
if [[ ! -f "${PIN_FILE}" ]]; then
  echo "REFUSED: ${PIN_FILE} missing; fetch the pinned RSIPod source first." >&2
  exit 96
fi
if ! grep -q "commit=${EXPECTED_COMMIT}" "${PIN_FILE}"; then
  echo "REFUSED: ${SRC} is not pinned at ${EXPECTED_COMMIT}." >&2
  exit 95
fi

echo "Verifying pinned source against baselines/rsipod/source-manifest.json (documented patch allowed) ..."
python3 -I scripts/verify_rsipod_source.py --root "${SRC}" --allow-patch

VENV=".venv/rsipod"
if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "Creating project-local venv ${VENV} (no pip, no network) ..."
  python3 -m venv --without-pip "${VENV}"
fi
PY_LIB=$("${VENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
printf '%s\n' "${REPO_ROOT}/${SRC}/core/livelab" > "${PY_LIB}/rsipod-src.pth"

mkdir -p runs/m2.0b/logs
echo "Running RSIPod doctor (CPU-only) ..."
"${VENV}/bin/python" -m rsipod doctor | tee runs/m2.0b/logs/rsipod_doctor.log
echo "Running RSIPod toy conformance (CPU-only) ..."
"${VENV}/bin/python" -m rsipod conformance toy | tee runs/m2.0b/logs/rsipod_conformance_toy.log

python3 - <<PY
import json, os, time
src = os.path.abspath("${SRC}")
report = {
    "schema_version": 1,
    "campaign": "RSI-001",
    "milestone": "M2.0B",
    "installed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "rsipod_commit": "${EXPECTED_COMMIT}",
    "rsipod_source": src,
    "source_manifest": "baselines/rsipod/source-manifest.json",
    "compatibility_patch": "baselines/rsipod/compat/0001-dp-engine-core-loop-hook.patch",
    "patch_sha256": "451372fffef9e494e01bf0f296c43892fb0c3515dee5d8826a9d73d79a71afb0",
    "venv": os.path.abspath("${VENV}"),
    "venv_method": "python3 -m venv --without-pip + rsipod-src.pth (stdlib-only package)",
    "network_used": False,
    "system_packages_modified": False,
    "frozen_vllm_image_modified": False,
    "python_version": os.popen("'${VENV}/bin/python' -V").read().strip(),
    "disk_src_bytes": int(os.popen("du -sb '${SRC}'").read().split()[0]),
    "disk_venv_bytes": int(os.popen("du -sb '${VENV}'").read().split()[0]),
}
os.makedirs("runs/m2.0b", exist_ok=True)
json.dump(report, open("runs/m2.0b/install-report.json", "w"), indent=2)
print(json.dumps(report, indent=2))
PY

echo "RSIPod isolated environment installed. No GPU work performed."
