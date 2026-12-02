#!/usr/bin/env bash
# Install vllm-router==0.1.14 into an isolated project virtualenv (.venv/vllm-router)
# without modifying the frozen vLLM container image.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

VENV_DIR="${RSI_ROUTER_VENV:-${REPO_ROOT}/.venv/vllm-router}"
ROUTER_VERSION="${RSI_ROUTER_VERSION:-0.1.14}"

if [[ -x "${VENV_DIR}/bin/vllm-router" ]]; then
  echo "vllm-router already installed at ${VENV_DIR}/bin/vllm-router"
  "${VENV_DIR}/bin/python" -c "import importlib.metadata; print('vllm-router version:', importlib.metadata.version('vllm-router'))"
  exit 0
fi

mkdir -p "$(dirname "${VENV_DIR}")"
uv venv --python 3.12 "${VENV_DIR}"
uv pip install --python "${VENV_DIR}/bin/python" "vllm-router==${ROUTER_VERSION}"
"${VENV_DIR}/bin/python" -c "import importlib.metadata; print('vllm-router version:', importlib.metadata.version('vllm-router'))"
"${VENV_DIR}/bin/vllm-router" --help | head -n 40
