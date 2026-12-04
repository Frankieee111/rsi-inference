#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# baselines/optimized/m2.2/launch.sh — B1A-RSI1 worker launcher
#
# Frozen optimized baseline: native vLLM frozen image + the F23_a1 framework
# patch (two files) mounted read-only from the pinned worktree. Isolation is
# identical to B1A: UUID allowlist, non-root, cap-drop=ALL, no-new-privileges,
# no restart policy, project CPU/memory limits.
#
# Required environment (no defaults for authorization):
#   RSI_OPTIMIZED_BASELINE_APPROVED=1
#   RSI_CUTOFF_EPOCH=<unix epoch of the authorized cleanup cutoff>
#   RSI_GPU_UUIDS=<comma-separated 4 authorized GPU UUIDs>
# Optional:
#   RSI_VLLM_WORKTREE (default runs/m2.2/src/vllm_worktree)
#   RSI_CONTAINER_NAME, RSI_PORT (30000-30100), RSI_CACHE_DIR, RSI_RESULTS_DIR
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

: "${RSI_OPTIMIZED_BASELINE_APPROVED:=0}"
: "${RSI_CUTOFF_EPOCH:?Set RSI_CUTOFF_EPOCH to the authorized cleanup cutoff}"
: "${RSI_GPU_UUIDS:?Set RSI_GPU_UUIDS to the authorized 4-GPU UUID list}"
: "${RSI_VLLM_WORKTREE:=${REPO_ROOT}/runs/m2.2/src/vllm_worktree}"
: "${RSI_CONTAINER_NAME:=rsi-001-b1a-rsi1}"
: "${RSI_PORT:=30001}"
: "${RSI_SPEC_MODE:=synthetic}"          # synthetic (formal performance) | block (real DSpark correctness)
: "${RSI_CACHE_DIR:=${REPO_ROOT}/runs/m2.2/cache/default}"
: "${RSI_RESULTS_DIR:=${REPO_ROOT}/runs/m2.2/active_run}"
: "${RSI_CPUSET:=0-31}"
: "${RSI_MEMORY:=256g}"
: "${RSI_SHM_SIZE:=64g}"
: "${RSI_HEALTH_TIMEOUT_S:=900}"

IMAGE_REF="vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0"
EXPECTED_VLLM_TREE_SHA256="2dcba7a29c4c7cadb259bce6b0c562966f60d76a38e0db905a17a62b4b6dd9fc"

if [[ "${RSI_OPTIMIZED_BASELINE_APPROVED}" != "1" ]]; then
  echo "REFUSED: set RSI_OPTIMIZED_BASELINE_APPROVED=1 only inside an authorized GPU window." >&2
  exit 99
fi
if (( $(date -u +%s) >= RSI_CUTOFF_EPOCH )); then
  echo "REFUSED: authorized cleanup cutoff reached." >&2
  exit 98
fi
if (( RSI_PORT < 30000 || RSI_PORT > 30100 )); then
  echo "REFUSED: port outside the approved project range." >&2
  exit 97
fi
AVAIL_GIB=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
if (( AVAIL_GIB < 100 )); then
  echo "REFUSED: root filesystem free ${AVAIL_GIB} GiB < 100 GiB floor." >&2
  exit 96
fi

# Source-lock verification: the mounted worktree must be the recorded formal tree.
ACTUAL_SHA=$(python3 -I - "${RSI_VLLM_WORKTREE}" <<'PY'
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
if [[ "${ACTUAL_SHA}" != "${EXPECTED_VLLM_TREE_SHA256}" ]]; then
  echo "REFUSED: worktree vLLM tree hash ${ACTUAL_SHA} != recorded ${EXPECTED_VLLM_TREE_SHA256}." >&2
  exit 95
fi
echo "[PASS] vLLM worktree source hash ${ACTUAL_SHA}"

MODEL_PATH=$(python3 -c "import yaml; d=yaml.safe_load(open('configs/local/models.yaml')); print(d['models'][0]['local_path'])")
IFS=',' read -r -a UUID_ARR <<< "${RSI_GPU_UUIDS}"
if (( ${#UUID_ARR[@]} != 4 )); then
  echo "REFUSED: exactly four authorized GPU UUIDs are required." >&2
  exit 94
fi

if [[ "${RSI_SPEC_MODE}" == "block" ]]; then
  SPEC_CFG='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}'
elif [[ "${RSI_SPEC_MODE}" == "synthetic" ]]; then
  SPEC_CFG='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}'
else
  echo "Invalid RSI_SPEC_MODE=${RSI_SPEC_MODE}" >&2
  exit 2
fi

COMP_CFG='{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2046,3072,4092,6144,8190],"decoder_replay_cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2048,2304,2560,2816,3072,3328,3584,3840,4096]}'

mkdir -p "${RSI_CACHE_DIR}/vllm" "${RSI_CACHE_DIR}/inductor" "${RSI_CACHE_DIR}/triton" \
  "${RSI_CACHE_DIR}/flashinfer" "${RSI_CACHE_DIR}/tilelang/tmp" "${RSI_RESULTS_DIR}"

docker run -d --name "${RSI_CONTAINER_NAME}" \
  --label org.rsi-inference.campaign=RSI-001 \
  --label org.rsi-inference.baseline=B1A-RSI1 \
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
  -v "${RSI_VLLM_WORKTREE}:/usr/local/lib/python3.12/dist-packages/vllm:ro" \
  -e HOME=/tmp -e TMPDIR=/tmp \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_CACHE_ROOT=/cache/vllm -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -e TRITON_CACHE_DIR=/cache/triton -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  -e TILELANG_CACHE_DIR=/cache/tilelang -e TILELANG_TMP_DIR=/cache/tilelang/tmp \
  -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_RPC_TIMEOUT=600000 -e VLLM_LOG_STATS_INTERVAL=1 \
  -e VLLM_SERVER_DEV_MODE=1 -e VLLM_ALLREDUCE_USE_SYMM_MEM=0 \
  -e VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1 -e NCCL_CUMEM_ENABLE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e VLLM_ENGINE_READY_TIMEOUT_S=7200 -e PYTHONUNBUFFERED=1 \
  --gpus "\"device=$(IFS=,; echo "${UUID_ARR[*]}")\"" \
  "${IMAGE_REF}" \
  /models/dsv41flash \
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
    --language-model-only --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 --enable-auto-tool-choice --reasoning-parser deepseek_v41 \
    --kv-cache-dtype fp8 --speculative-config "${SPEC_CFG}" \
    --max-model-len 1048576 --gpu-memory-utilization 0.93 --disable-uvicorn-access-log \
    --tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel \
    --enable-cumem-allocator --enable-ep-weight-filter \
    --attention-config '{"backend":"FLASHMLA_MEGA_ATTN_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true,"sparse_mla_prefill_workspace_factor":4}' \
    --engram-config '{"cpu_offload":false,"embedding_across_dp":true}' \
    --kernel-config '{"enable_flashinfer_autotune":true,"moe_backend":"deep_gemm_mega_moe","sparse_indexer_topk_backend":"deep_select"}' \
    --max-num-seqs 128 --prefill-schedule-interval 96 --max-num-batched-tokens 32768 \
    --kv-cache-memory-bytes 12884901888 --long-prefill-token-threshold 3072 \
    --compilation-config "${COMP_CFG}" --max-cudagraph-capture-size 8190 \
    --host 0.0.0.0 --port 8000

DEV_COUNT=$(docker exec "${RSI_CONTAINER_NAME}" nvidia-smi -L | wc -l)
if [[ "${DEV_COUNT}" != "4" ]]; then
  echo "ISOLATION_FAIL: expected 4 GPUs inside the container, saw ${DEV_COUNT}" >&2
  docker rm -f "${RSI_CONTAINER_NAME}" >/dev/null 2>&1 || true
  exit 93
fi

deadline=$(( $(date +%s) + RSI_HEALTH_TIMEOUT_S ))
while (( $(date +%s) < deadline )); do
  if ! docker ps --format '{{.Names}}' | grep -qx "${RSI_CONTAINER_NAME}"; then
    echo "ERROR: container exited during startup." >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${RSI_PORT}/health" >/dev/null 2>&1; then
    echo "[PASS] B1A-RSI1 worker healthy on 127.0.0.1:${RSI_PORT}"
    exit 0
  fi
  sleep 5
done
echo "TIMEOUT waiting for health after ${RSI_HEALTH_TIMEOUT_S}s" >&2
exit 1
