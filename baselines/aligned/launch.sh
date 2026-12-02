#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# baselines/aligned/launch.sh — Aligned Local Baseline (B1A) Worker Launcher
#
# Identical engine configuration to frozen B1 / InferenceX B0, running on
# isolated GPUs 0-3 (UUID allowlist, non-root, --cap-drop=ALL) behind
# external vllm-router==0.1.14 consistent_hash (baselines/aligned/launch-router.sh).
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

: "${RSI_M1_1_APPROVED:=0}"
: "${RSI_M1_1_HARDWARE_WINDOW_CONFIRMED:=0}"
if [[ "${RSI_M1_1_APPROVED}" != "1" || "${RSI_M1_1_HARDWARE_WINDOW_CONFIRMED}" != "1" ]]; then
  echo "REFUSED: Set RSI_M1_1_APPROVED=1 and RSI_M1_1_HARDWARE_WINDOW_CONFIRMED=1." >&2
  exit 99
fi

: "${RSI_SPEC_MODE:=synthetic}"          # block | synthetic
: "${RSI_ENABLE_TORCH_PROFILER:=0}"      # 0 | 1
: "${RSI_CONTAINER_NAME:=rsi-001-b1a-vllm}"
: "${RSI_PORT:=30001}"
: "${RSI_CPUSET:=0-31}"
: "${RSI_MEMORY:=256g}"
: "${RSI_SHM_SIZE:=64g}"
: "${RSI_DETACH:=1}"
: "${RSI_CACHE_DIR:=${REPO_ROOT}/runs/m1/cache}"
: "${RSI_RESULTS_DIR:=${REPO_ROOT}/runs/m1.1}"
: "${RSI_LOG_FILE:=logs/m1.1/vllm_${RSI_SPEC_MODE}.log}"

IMAGE_REF="vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0"

# Enforce deadline before launching (cutoff 2026-12-04T01:31:00Z = epoch 1796347860)
CUTOFF_EPOCH=1796347860
NOW_EPOCH=$(date -u +%s)
if (( NOW_EPOCH >= CUTOFF_EPOCH )); then
  echo "REFUSED: Mandatory M1.1 GPU cutoff (2026-12-04T01:31:00Z) reached." >&2
  exit 98
fi

# Enforce disk safety floor (>= 105 GiB free)
AVAIL_GIB=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
if (( AVAIL_GIB < 105 )); then
  echo "REFUSED: Root filesystem free space ${AVAIL_GIB} GiB < 105 GiB safety threshold." >&2
  exit 97
fi

# Verify watchdog is active
if [[ ! -f runs/m1.1/watchdog.pid ]] || ! kill -0 "$(cat runs/m1.1/watchdog.pid)" 2>/dev/null; then
  echo "REFUSED: Persistent M1.1 watchdog is not running (runs/m1.1/watchdog.pid missing or dead)." >&2
  exit 96
fi

# Run read-only preflight
bash scripts/preflight-readonly.sh >/dev/null

# Extract local GPU UUIDs and model path without printing secrets to tracked files
GPU_UUIDS=$(python3 -c "import yaml; d=yaml.safe_load(open('configs/local/m1_1_resources.local.yaml')); print(','.join(g['uuid'] for g in d['gpu_allowlist']))")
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
  "${RSI_RESULTS_DIR}/profiles/torch_prof"

EXTRA_ARGS=()
if [[ "${RSI_ENABLE_TORCH_PROFILER}" == "1" ]]; then
  EXTRA_ARGS+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/results/profiles/torch_prof","torch_profiler_with_stack":false}')
fi

COMP_CFG='{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2046,3072,4092,6144,8190],"decoder_replay_cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2048,2304,2560,2816,3072,3328,3584,3840,4096]}'

DOCKER_MODE=(-i)
if [[ "${RSI_DETACH}" == "1" ]]; then
  DOCKER_MODE=(-d)
fi

echo "Launching B1A worker container=${RSI_CONTAINER_NAME} spec_mode=${RSI_SPEC_MODE} profiler=${RSI_ENABLE_TORCH_PROFILER} port=127.0.0.1:${RSI_PORT}"

CID=$(docker run "${DOCKER_MODE[@]}" --name "${RSI_CONTAINER_NAME}" \
  --label org.rsi-inference.campaign=RSI-001 \
  --label org.rsi-inference.milestone=M1.1 \
  --label org.rsi-inference.owner="$(id -un)" \
  --label org.rsi-inference.spec_mode="${RSI_SPEC_MODE}" \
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
    --compilation-config "${COMP_CFG}" \
    --max-cudagraph-capture-size 8190 \
    --host 0.0.0.0 --port 8000 \
    "${EXTRA_ARGS[@]}")

echo "Started container ID: ${CID}"
