#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# baselines/rsinfer/install.sh — Isolated RSInfer Environment Preparation
#
# Prepares a reproducible RSInfer runtime overlay (--system-site-packages venv
# mounted at /opt/rsinfer-venv inside the pinned base container image) without
# modifying the frozen vLLM base image digest, host Python, or host CUDA.
#
# Requires explicit M2.0 approval: RSI_M2_0_APPROVED=1
# Runs all builds in a 0-GPU CPU-only container (--runtime=runc, no --gpus).
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

: "${RSI_M2_0_APPROVED:=0}"
if [[ "${RSI_M2_0_APPROVED}" != "1" ]]; then
  echo "REFUSED: Set RSI_M2_0_APPROVED=1 after explicit owner M2.0 authorization & budget approval." >&2
  exit 99
fi

# Enforce disk safety floor (>= 105 GiB free on /)
AVAIL_GIB=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
if (( AVAIL_GIB < 105 )); then
  echo "REFUSED: Root filesystem free space ${AVAIL_GIB} GiB < 105 GiB safety threshold." >&2
  exit 97
fi

BASE_IMAGE="vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0"

RSINFER_REPO="https://github.com/open-agent-infra/RSInfer.git"
RSINFER_COMMIT="fd37e72101adf871a2f284c20a73c6be84e196ba"

DEEPINFER_REPO="https://github.com/deepseek-ai/DeepInfer.git"
DEEPINFER_COMMIT="a679bb8"
DEEPGEMM_COMMIT="1fc9c66975ee322d628b3288534ca0e9ce12a64d"
FLASHMLA_COMMIT="2e5429fc5653bab6e081f09477126f731882a6a9"
DEEPSELECT_COMMIT="bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18"

: "${RSI_RSINFER_ROOT:=${REPO_ROOT}/runs/m2.0/upstream/RSInfer}"
: "${RSI_RSINFER_VENV:=${REPO_ROOT}/runs/m2.0/rsinfer-venv}"
: "${RSI_RSINFER_VENDOR_SRC:=${REPO_ROOT}/runs/m2.0/vendor-src}"
: "${RSI_RSINFER_WHEELS:=${REPO_ROOT}/runs/m2.0/wheels}"
: "${RSI_APPLY_DEEPGEMM_PATCHES:=0}"   # 0=stock DeepGEMM@1fc9c669; 1=apply RSInfer ep4-*.patch

mkdir -p "$(dirname "${RSI_RSINFER_ROOT}")" "${RSI_RSINFER_VENV}" "${RSI_RSINFER_VENDOR_SRC}" "${RSI_RSINFER_WHEELS}"

# 1. Fetch & verify pinned RSInfer master commit
if [[ ! -d "${RSI_RSINFER_ROOT}/.git" ]]; then
  git clone "${RSINFER_REPO}" "${RSI_RSINFER_ROOT}"
fi
git -C "${RSI_RSINFER_ROOT}" fetch origin master
git -C "${RSI_RSINFER_ROOT}" checkout --detach "${RSINFER_COMMIT}"
ACTUAL_COMMIT=$(git -C "${RSI_RSINFER_ROOT}" rev-parse HEAD)
if [[ "${ACTUAL_COMMIT}" != "${RSINFER_COMMIT}" ]]; then
  echo "ERROR: RSInfer HEAD ${ACTUAL_COMMIT} != expected ${RSINFER_COMMIT}" >&2
  exit 1
fi

# 2. Fetch pinned DeepInfer kernel submodules (without full DeepInfer build)
fetch_repo() {
  local url="$1" dir="$2" sha="$3"
  if [[ ! -d "${dir}/.git" ]]; then
    git clone --recursive "${url}" "${dir}"
  fi
  git -C "${dir}" fetch --all --tags
  git -C "${dir}" checkout --detach "${sha}"
  git -C "${dir}" submodule update --init --recursive
}

fetch_repo "https://github.com/deepseek-ai/DeepGEMM.git" "${RSI_RSINFER_VENDOR_SRC}/DeepGEMM" "${DEEPGEMM_COMMIT}"
fetch_repo "https://github.com/deepseek-ai/FlashMLA.git" "${RSI_RSINFER_VENDOR_SRC}/FlashMLA" "${FLASHMLA_COMMIT}"
fetch_repo "https://github.com/deepseek-ai/DeepSelect.git" "${RSI_RSINFER_VENDOR_SRC}/DeepSelect" "${DEEPSELECT_COMMIT}"

if [[ "${RSI_APPLY_DEEPGEMM_PATCHES}" == "1" ]]; then
  for p in ep4-dispatch.patch ep4-prefill-tiles.patch; do
    if git -C "${RSI_RSINFER_VENDOR_SRC}/DeepGEMM" apply --check "${RSI_RSINFER_ROOT}/engine/kernels/deepinfer/${p}" 2>/dev/null; then
      git -C "${RSI_RSINFER_VENDOR_SRC}/DeepGEMM" apply "${RSI_RSINFER_ROOT}/engine/kernels/deepinfer/${p}"
    fi
  done
fi

# 3. Create --system-site-packages venv & build missing DS1017 kernel wheels in a 0-GPU container
docker run --rm --runtime=runc -e NVIDIA_VISIBLE_DEVICES=void \
  --user "$(id -u):$(id -g)" \
  --cap-drop=ALL --security-opt=no-new-privileges --restart=no \
  --pids-limit=8192 --memory=128g --memory-swap=128g \
  -v "${RSI_RSINFER_VENV}:/opt/rsinfer-venv:rw" \
  -v "${RSI_RSINFER_VENDOR_SRC}:/src/vendor:rw" \
  -v "${RSI_RSINFER_WHEELS}:/wheels:rw" \
  -e HOME=/tmp -e TMPDIR=/tmp \
  -e TORCH_CUDA_ARCH_LIST="10.0a" \
  -e CUDA_HOME=/usr/local/cuda-13.4 \
  --entrypoint /bin/bash "${BASE_IMAGE}" -euo pipefail -c '
    if ls /dev/nvidia* >/dev/null 2>&1; then
      echo "FATAL: GPU device visible inside 0-GPU build container" >&2
      exit 99
    fi
    if [[ ! -x /opt/rsinfer-venv/bin/python ]]; then
      python3 -m venv --system-site-packages /opt/rsinfer-venv
    fi
    PY=/opt/rsinfer-venv/bin/python
    "${PY}" -m pip install --no-deps --upgrade tile-kernels==2.1.0 tilelang==0.1.15

    # Build DeepSelect, FlashMLA, DeepGEMM wheels against base image Torch 2.16 + CUDA 13.4
    (cd /src/vendor/DeepSelect && DEEP_SELECT_BUILD_TARGET_PLATFORM=CUDA "${PY}" setup.py bdist_wheel --dist-dir /wheels)
    (cd /src/vendor/FlashMLA && FLASH_MLA_BUILD_TARGET_PLATFORM=CUDA FLASH_MLA_SKIP_REG_SPILL_CHECK=1 "${PY}" setup.py bdist_wheel --dist-dir /wheels)
    (cd /src/vendor/DeepGEMM && DG_FORCE_BUILD=1 "${PY}" setup.py bdist_wheel --dist-dir /wheels)

    "${PY}" -m pip install --no-deps --no-index --find-links /wheels --force-reinstall deep_select flash_mla deep_gemm
    "${PY}" -c "import importlib.util; mods=[\"msgspec\",\"zmq\",\"transformers\",\"fastapi\",\"uvicorn\",\"safetensors\",\"torch\",\"triton\",\"tilelang\",\"tile_kernels\",\"deep_ep\",\"deep_gemm\",\"flash_mla\",\"deep_select\"]; print({m: importlib.util.find_spec(m) is not None for m in mods})"
  '

echo "Isolated RSInfer overlay venv prepared at ${RSI_RSINFER_VENV}"
