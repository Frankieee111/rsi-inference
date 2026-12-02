#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# baselines/rsipod/launch.sh — M2.0B B1P/B1A-control worker launcher
#
# Preserves the frozen B1A vLLM configuration exactly. With RSI_RSIPOD_ENABLE=1
# it additionally injects the pinned RSIPod vLLM adapter through a read-only
# source mount + sitecustomize + --worker-extension-cls. With
# RSI_RSIPOD_ENABLE=0 it is the matched native B1A control.
#
# Isolation is the validated B1A mechanism: GPU UUID allowlist devices,
# non-root UID, --cap-drop=ALL, no-new-privileges, --restart=no, project labels,
# loopback-only project ports, cpuset/memory/pids limits.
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

: "${RSI_RSIPOD_ENABLE:=1}"              # 1 = B1P (RSIPod adapter), 0 = B1A control
: "${RSI_SPEC_MODE:=synthetic}"          # block | synthetic
: "${RSI_CONTAINER_NAME:=rsi-001-b1p-vllm}"
: "${RSI_PORT:=30001}"
: "${RSI_CPUSET:=0-31}"
: "${RSI_MEMORY:=256g}"
: "${RSI_SHM_SIZE:=64g}"
: "${RSI_DETACH:=1}"
: "${RSI_CACHE_DIR:=${REPO_ROOT}/runs/m1/cache}"
: "${RSI_RESULTS_DIR:=${REPO_ROOT}/runs/m2.0b/b1p_${RSI_SPEC_MODE}}"
: "${RSI_LOG_FILE:=logs/m2.0b/vllm_b1p_${RSI_SPEC_MODE}.log}"
: "${RSI_RSIPOD_SRC:=${REPO_ROOT}/runs/m2.0b/upstream/rsipod}"
: "${RSI_RSIPOD_CTL:=${REPO_ROOT}/runs/m2.0b/rsipod/ctl_${RSI_SPEC_MODE}}"
: "${RSI_RSIPOD_HOOKS:=${REPO_ROOT}/runs/m2.0b/rsipod/hooks}"

IMAGE_REF="vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0"
CUTOFF_EPOCH=1796378170   # 2026-12-04T09:56:10Z

NOW_EPOCH=$(date -u +%s)
if (( NOW_EPOCH >= CUTOFF_EPOCH )); then
  echo "REFUSED: M2.0B mandatory cleanup cutoff (2026-12-04T09:56:10Z) reached." >&2
  exit 98
fi

AVAIL_GIB=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
if (( AVAIL_GIB < 105 )); then
  echo "REFUSED: Root filesystem free space ${AVAIL_GIB} GiB < 105 GiB safety threshold." >&2
  exit 97
fi

if [[ ! -f runs/m2.0b/watchdog.pid ]] || ! kill -0 "$(cat runs/m2.0b/watchdog.pid)" 2>/dev/null; then
  echo "REFUSED: M2.0B watchdog is not running (runs/m2.0b/watchdog.pid missing or dead)." >&2
  exit 96
fi

bash scripts/preflight-readonly.sh >/dev/null

GPU_UUIDS=$(python3 -c "import yaml; d=yaml.safe_load(open('configs/local/m2_0b_resources.local.yaml')); print(','.join(g['uuid'] for g in d['gpu_allowlist']))")
MODEL_PATH=$(python3 -c "import yaml; d=yaml.safe_load(open('configs/local/models.yaml')); print(d['models'][0]['local_path'])")

if [[ "${RSI_SPEC_MODE}" == "block" ]]; then
  SPEC_CFG='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}'
elif [[ "${RSI_SPEC_MODE}" == "synthetic" ]]; then
  SPEC_CFG='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}'
else
  echo "Invalid RSI_SPEC_MODE=${RSI_SPEC_MODE} (expected block or synthetic)" >&2
  exit 2
fi

mkdir -p "$(dirname "${RSI_LOG_FILE}")" \
  "${RSI_CACHE_DIR}/vllm" "${RSI_CACHE_DIR}/inductor" "${RSI_CACHE_DIR}/triton" "${RSI_CACHE_DIR}/flashinfer" \
  "${RSI_RESULTS_DIR}"

EXTRA_VLLM_ARGS=()
EXTRA_DOCKER_ENV=()
EXTRA_DOCKER_MOUNTS=()
LABEL_RSIPOD="off"
if [[ "${RSI_RSIPOD_ENABLE}" == "1" ]]; then
  if [[ ! -d "${RSI_RSIPOD_SRC}/core/livelab" || ! -d "${RSI_RSIPOD_SRC}/repos/vllm/livelab/adapter" ]]; then
    echo "REFUSED: pinned RSIPod source missing under ${RSI_RSIPOD_SRC}" >&2
    exit 95
  fi
  mkdir -p "${RSI_RSIPOD_HOOKS}" "${RSI_RSIPOD_CTL}" "${RSI_RSIPOD_CTL}/reply"
  cat > "${RSI_RSIPOD_HOOKS}/sitecustomize.py" <<'PY'
import os
import sys

# Self-contained adapter registration: the frozen DP4 Rust-frontend engine
# cores receive a curated environment (no PYTHONPATH / RSIPOD_KERNEL_DIR), so
# add the read-only source paths and default the control dir here.
for _p in ("/opt/rsipod/core/livelab", "/opt/rsipod/repos/vllm/livelab", "/opt/rsipod-site"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if not os.environ.get("RSIPOD_KERNEL_DIR") and os.path.isdir("/rsipod-ctl"):
    os.environ["RSIPOD_KERNEL_DIR"] = "/rsipod-ctl"
if os.environ.get("RSIPOD_KERNEL_DIR"):
    try:
        import adapter.host  # noqa: F401
        try:
            with open(os.path.join(os.environ["RSIPOD_KERNEL_DIR"],
                                   f"hook_loaded.{os.getpid()}.txt"), "w") as _f:
                _f.write("adapter.host imported\n")
        except Exception:
            pass
    except Exception as e:  # never stop the engine from starting
        print(f"RSIPOD_KERNEL: host import failed: {e!r}", file=sys.stderr, flush=True)
PY
  EXTRA_DOCKER_ENV+=(
    -e PYTHONPATH=/opt/rsipod-site:/opt/rsipod/core/livelab:/opt/rsipod/repos/vllm/livelab
    -e RSIPOD_KERNEL_DIR=/rsipod-ctl
    -e RSIPOD_LIVELAB=/opt/rsipod/core/livelab
  )
  EXTRA_DOCKER_MOUNTS+=(
    -v "${RSI_RSIPOD_SRC}:/opt/rsipod:ro"
    -v "${RSI_RSIPOD_HOOKS}:/opt/rsipod-site:ro"
    -v "${RSI_RSIPOD_CTL}:/rsipod-ctl:rw"
  )
  EXTRA_VLLM_ARGS+=(--worker-extension-cls adapter.worker_ext.KernelWorkerExtension)
  LABEL_RSIPOD="on"
fi

DOCKER_MODE=(-i)
if [[ "${RSI_DETACH}" == "1" ]]; then
  DOCKER_MODE=(-d)
fi

echo "Launching container=${RSI_CONTAINER_NAME} rsipod=${LABEL_RSIPOD} spec_mode=${RSI_SPEC_MODE} port=127.0.0.1:${RSI_PORT}"
echo "Results=${RSI_RESULTS_DIR} cache=${RSI_CACHE_DIR} log=${RSI_LOG_FILE}"
if [[ "${RSI_RSIPOD_ENABLE}" == "1" ]]; then
  echo "RSIPod kernel dir=${RSI_RSIPOD_CTL} source=${RSI_RSIPOD_SRC}"
fi

CID=$(docker run "${DOCKER_MODE[@]}" --name "${RSI_CONTAINER_NAME}" \
  --label org.rsi-inference.campaign=RSI-001 \
  --label org.rsi-inference.milestone=M2.0B \
  --label org.rsi-inference.owner="$(id -un)" \
  --label org.rsi-inference.spec_mode="${RSI_SPEC_MODE}" \
  --label org.rsi-inference.rsipod="${LABEL_RSIPOD}" \
  --gpus "\"device=${GPU_UUIDS}\"" \
  --user "$(id -u):$(id -g)" \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --restart=no \
  --pids-limit=8192 \
  --cpuset-cpus="${RSI_CPUSET}" \
  --memory="${RSI_MEMORY}" \
  --memory-swap="${RSI_MEMORY}" \
  --shm-size="${RSI_SHM_SIZE}" \
  -p "127.0.0.1:${RSI_PORT}:8000" \
  -v "${MODEL_PATH}:/models/dsv41flash:ro" \
  -v "${RSI_CACHE_DIR}:/cache:rw" \
  -v "${RSI_RESULTS_DIR}:/results:rw" \
  "${EXTRA_DOCKER_MOUNTS[@]}" \
  "${EXTRA_DOCKER_ENV[@]}" \
  -e HOME=/tmp \
  -e TMPDIR=/tmp \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_CACHE_ROOT=/cache/vllm \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_RPC_TIMEOUT=600000 \
  -e VLLM_LOG_STATS_INTERVAL=1 \
  -e VLLM_SERVER_DEV_MODE=1 \
  -e VLLM_ALLREDUCE_USE_SYMM_MEM=0 \
  -e VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1 \
  -e NCCL_CUMEM_ENABLE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 \
  -e PYTHONUNBUFFERED=1 \
  "${IMAGE_REF}" \
  /models/dsv41flash \
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
    --language-model-only \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v41 \
    --kv-cache-dtype fp8 \
    --speculative-config "${SPEC_CFG}" \
    --max-model-len 1048576 \
    --gpu-memory-utilization 0.93 \
    --disable-uvicorn-access-log \
    --tensor-parallel-size 1 \
    --data-parallel-size 4 \
    --enable-expert-parallel \
    --enable-cumem-allocator \
    --enable-ep-weight-filter \
    --attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true,"sparse_mla_prefill_workspace_factor":4}' \
    --engram-config '{"cpu_offload":false,"embedding_across_dp":true}' \
    --kernel-config '{"enable_flashinfer_autotune":true,"moe_backend":"deep_gemm_mega_moe","sparse_indexer_topk_backend":"deep_select"}' \
    --max-num-seqs 128 \
    --prefill-schedule-interval 96 \
    --max-num-batched-tokens 32768 \
    --kv-cache-memory-bytes 12884901888 \
    --long-prefill-token-threshold 3072 \
    --compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2046,3072,4092,6144,8190],"decoder_replay_cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2048,2304,2560,2816,3072,3328,3584,3840,4096]}' \
    --max-cudagraph-capture-size 8190 \
    "${EXTRA_VLLM_ARGS[@]}" \
    --host 0.0.0.0 --port 8000)

echo "Started container ID: ${CID}"
echo "${CID}" > "${RSI_RESULTS_DIR}/container_id.txt"
