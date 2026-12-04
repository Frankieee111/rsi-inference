#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/m2_2_launch.sh — Isolated Native vLLM Worker Launcher for RSI-001 M2.2
#
# Preserves exact B1A engine configuration, isolation, and operating point.
# Supports optional read-only source overlays (vllm / flashinfer worktrees),
# PyTorch Kineto profiler, Nsight Systems CUDA-SW tracing, and step/expert probe.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

: "${RSI_PHASE:=phase7_9_candidates}"
: "${RSI_PURPOSE:=candidate}"
: "${RSI_CANDIDATE_ID:=B1A}"
: "${RSI_SPEC_MODE:=synthetic}"          # block | synthetic
: "${RSI_ENABLE_TORCH_PROFILER:=0}"      # 0 | 1
: "${RSI_CONTAINER_NAME:=rsi-001-m22-vllm}"
: "${RSI_PORT:=30001}"
: "${RSI_CPUSET:=0-31}"
: "${RSI_MEMORY:=256g}"
: "${RSI_SHM_SIZE:=64g}"
: "${RSI_MOUNT_VLLM_WT:=0}"              # 0 | 1
: "${RSI_MOUNT_FLASHINFER_WT:=0}"        # 0 | 1
: "${RSI_CACHE_DIR:=${REPO_ROOT}/runs/m2.2/cache/default}"
: "${RSI_RESULTS_DIR:=${REPO_ROOT}/runs/m2.2/active_run}"
: "${RSI_LOG_FILE:=logs/m2.2/vllm_${RSI_CONTAINER_NAME}_${RSI_SPEC_MODE}.log}"
: "${RSI_WAIT_HEALTH:=1}"                # 0 | 1
: "${RSI_HEALTH_TIMEOUT_S:=900}"
: "${RSI_ENABLE_STEP_PROBE:=0}"          # 0 | 1 (Phase 5 profiling only)
: "${RSI_EXTRA_ARGS:=}"

IMAGE_REF="vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0"

if (( RSI_PORT < 30000 || RSI_PORT > 30100 )); then
  echo "REFUSED: Port ${RSI_PORT} outside approved range 30000-30100." >&2
  exit 2
fi

# 1. Enforce M2.2 cutoff
CUTOFF_EPOCH=$(python3 -c "import yaml; print(yaml.safe_load(open('configs/local/m2_2_resources.local.yaml'))['authorization']['cutoff_epoch'])")
NOW_EPOCH=$(date -u +%s)
if (( NOW_EPOCH >= CUTOFF_EPOCH )); then
  echo "REFUSED: Mandatory M2.2 GPU cutoff reached." >&2
  exit 98
fi

# 2. Enforce >= 100 GiB disk floor
AVAIL_GIB=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
if (( AVAIL_GIB < 100 )); then
  echo "REFUSED: Root filesystem free space ${AVAIL_GIB} GiB < 100 GiB floor." >&2
  exit 97
fi

# 3. Verify M2.2 watchdog active
if [[ ! -f runs/m2.2/watchdog.pid ]] || ! kill -0 "$(cat runs/m2.2/watchdog.pid)" 2>/dev/null; then
  echo "REFUSED: M2.2 watchdog is not running (runs/m2.2/watchdog.pid missing or dead)." >&2
  exit 96
fi

# 4. Verify no stale project container on same name or occupied approved GPUs
if docker ps -a --format '{{.Names}}' | grep -qx "${RSI_CONTAINER_NAME}"; then
  echo "REFUSED: Container ${RSI_CONTAINER_NAME} already exists; stop it first." >&2
  exit 95
fi

GPU_UUIDS=$(python3 -c "import yaml; d=yaml.safe_load(open('configs/local/m2_2_resources.local.yaml')); print(','.join(g['uuid'] for g in d['gpu_allowlist']))")
MODEL_PATH=$(python3 -c "import yaml; d=yaml.safe_load(open('configs/local/models.yaml')); print(d['models'][0]['local_path'])")

# Verify approved GPUs are free (<= 1024 MiB) before launch
python3 - "${GPU_UUIDS}" <<'PY'
import subprocess, sys
uuids = set(sys.argv[1].split(","))
out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"], text=True)
for line in out.strip().splitlines():
    idx, uuid, mem = [x.strip() for x in line.split(",")]
    if uuid in uuids and int(mem) > 1024:
        raise SystemExit(f"REFUSED: approved GPU idx={idx} occupied ({mem} MiB)")
PY

if [[ "${RSI_SPEC_MODE}" == "block" ]]; then
  SPEC_CFG='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}'
elif [[ "${RSI_SPEC_MODE}" == "synthetic" ]]; then
  SPEC_CFG='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}'
else
  echo "Invalid RSI_SPEC_MODE=${RSI_SPEC_MODE}" >&2
  exit 2
fi

mkdir -p "$(dirname "${RSI_LOG_FILE}")" \
  "${RSI_CACHE_DIR}/vllm" "${RSI_CACHE_DIR}/inductor" "${RSI_CACHE_DIR}/triton" "${RSI_CACHE_DIR}/flashinfer" "${RSI_CACHE_DIR}/tilelang/tmp" \
  "${RSI_RESULTS_DIR}/profiles/torch_prof"

# Seed JIT caches from validated M1 cache if empty so warmup stays fast
if [[ -d "${REPO_ROOT}/runs/m1/cache/triton" ]] && [[ -z "$(ls -A "${RSI_CACHE_DIR}/triton" 2>/dev/null)" ]]; then
  cp -a "${REPO_ROOT}/runs/m1/cache/triton/." "${RSI_CACHE_DIR}/triton/" 2>/dev/null || true
fi
if [[ -d "${REPO_ROOT}/runs/m1/cache/vllm" ]] && [[ -z "$(ls -A "${RSI_CACHE_DIR}/vllm" 2>/dev/null)" ]]; then
  cp -a "${REPO_ROOT}/runs/m1/cache/vllm/." "${RSI_CACHE_DIR}/vllm/" 2>/dev/null || true
fi
if [[ -d "${REPO_ROOT}/runs/m1/cache/flashinfer" ]] && [[ -z "$(ls -A "${RSI_CACHE_DIR}/flashinfer" 2>/dev/null)" ]]; then
  cp -a "${REPO_ROOT}/runs/m1/cache/flashinfer/." "${RSI_CACHE_DIR}/flashinfer/" 2>/dev/null || true
fi

DOCKER_VOLS=(
  -v "${MODEL_PATH}:/models/dsv41flash:ro"
  -v "${RSI_CACHE_DIR}:/cache:rw"
  -v "${RSI_RESULTS_DIR}:/results:rw"
)

if [[ "${RSI_MOUNT_VLLM_WT}" == "1" ]]; then
  DOCKER_VOLS+=(-v "${REPO_ROOT}/runs/m2.2/src/vllm_worktree:/usr/local/lib/python3.12/dist-packages/vllm:ro")
fi
if [[ "${RSI_MOUNT_FLASHINFER_WT}" == "1" ]]; then
  DOCKER_VOLS+=(-v "${REPO_ROOT}/runs/m2.2/src/flashinfer_worktree:/usr/local/lib/python3.12/dist-packages/flashinfer:ro")
fi

EXTRA_ENV_ARGS=()
if [[ "${RSI_ENABLE_STEP_PROBE}" == "1" ]]; then
  mkdir -p "${RSI_RESULTS_DIR}/profiles/probe_site" "${RSI_RESULTS_DIR}/profiles/step_probe"
  cp -f "${REPO_ROOT}/scripts/m2_2_step_probe.py" "${RSI_RESULTS_DIR}/profiles/probe_site/m2_2_step_probe.py"
  cat > "${RSI_RESULTS_DIR}/profiles/probe_site/sitecustomize.py" <<'PY'
import os
try:
    if os.environ.get("RSI_STEP_PROBE_ACTIVE") == "1":
        import m2_2_step_probe
        m2_2_step_probe.install_probe("/results/profiles/step_probe")
except Exception:
    pass
PY
  EXTRA_ENV_ARGS+=(-e "PYTHONPATH=/results/profiles/probe_site" -e "RSI_STEP_PROBE_ACTIVE=1")
fi

EXTRA_VLLM_ARGS=()
if [[ "${RSI_ENABLE_TORCH_PROFILER}" == "1" ]]; then
  EXTRA_VLLM_ARGS+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/results/profiles/torch_prof","torch_profiler_with_stack":false}')
fi
if [[ -n "${RSI_EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_VLLM_ARGS+=(${RSI_EXTRA_ARGS})
fi

COMP_CFG='{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2046,3072,4092,6144,8190],"decoder_replay_cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2048,2304,2560,2816,3072,3328,3584,3840,4096]}'

T_START=$(date +%s)
SESSION_ID=$(python3 scripts/m2_2_ledger.py start-session \
  --phase "${RSI_PHASE}" \
  --purpose "${RSI_PURPOSE}" \
  --candidate-id "${RSI_CANDIDATE_ID}" \
  --container "${RSI_CONTAINER_NAME}" \
  --gpus 4 \
  --notes "spec=${RSI_SPEC_MODE} vllm_wt=${RSI_MOUNT_VLLM_WT} fi_wt=${RSI_MOUNT_FLASHINFER_WT}")

echo "Launching M2.2 worker container=${RSI_CONTAINER_NAME} session=${SESSION_ID} cand=${RSI_CANDIDATE_ID} spec=${RSI_SPEC_MODE}"

CID=$(docker run -d --name "${RSI_CONTAINER_NAME}" \
  --label org.rsi-inference.campaign=RSI-001 \
  --label org.rsi-inference.milestone=M2.2 \
  --label org.rsi-inference.owner="$(id -un)" \
  --label org.rsi-inference.candidate="${RSI_CANDIDATE_ID}" \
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
  "${DOCKER_VOLS[@]}" \
  -e HOME=/tmp \
  -e TMPDIR=/tmp \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_CACHE_ROOT=/cache/vllm \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  -e TILELANG_CACHE_DIR=/cache/tilelang \
  -e TILELANG_TMP_DIR=/cache/tilelang/tmp \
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
  ${EXTRA_ENV_ARGS[@]+"${EXTRA_ENV_ARGS[@]}"} \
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
    "${EXTRA_VLLM_ARGS[@]}")

echo "Started container=${CID} session=${SESSION_ID}"

# 5. Verify GPU isolation inside container (without printing raw UUIDs)
DEV_COUNT=$(docker exec "${RSI_CONTAINER_NAME}" nvidia-smi -L | wc -l)
if [[ "${DEV_COUNT}" != "4" ]]; then
  echo "ISOLATION_FAIL: expected 4 GPUs inside container, saw ${DEV_COUNT}" >&2
  bash scripts/m2_2_stop.sh "${RSI_CONTAINER_NAME}" "ISOLATION_FAIL" || true
  exit 94
fi
echo "[PASS] Inside-container nvidia-smi -L count=${DEV_COUNT}"

# 6. Verify runtime module & file provenance
docker exec "${RSI_CONTAINER_NAME}" python3 -c "
import vllm, flashinfer, hashlib, pathlib
print('PROVENANCE vllm:', vllm.__version__, vllm.__file__)
print('PROVENANCE flashinfer:', getattr(flashinfer, '__version__', 'n/a'), flashinfer.__file__)
for rel in ['v1/core/sched/scheduler.py', 'v1/engine/core.py', 'v1/worker/gpu/model_runner.py']:
    p = pathlib.Path(vllm.__file__).parent / rel
    if p.exists():
        print('PROVENANCE_SHA256', rel, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
"

# 7. Wait for worker /health
if [[ "${RSI_WAIT_HEALTH}" == "1" ]]; then
  echo "Waiting for http://127.0.0.1:${RSI_PORT}/health (timeout=${RSI_HEALTH_TIMEOUT_S}s)..."
  deadline=$(( $(date +%s) + RSI_HEALTH_TIMEOUT_S ))
  while (( $(date +%s) < deadline )); do
    if ! docker ps --format '{{.Names}}' | grep -qx "${RSI_CONTAINER_NAME}"; then
      docker logs --tail 80 "${RSI_CONTAINER_NAME}" > "${RSI_LOG_FILE}" 2>&1 || true
      echo "ERROR: container ${RSI_CONTAINER_NAME} exited during startup. See ${RSI_LOG_FILE}" >&2
      exit 1
    fi
    if curl -fsS "http://127.0.0.1:${RSI_PORT}/health" >/dev/null 2>&1; then
      T_END=$(date +%s)
      STARTUP_S=$(( T_END - T_START ))
      python3 scripts/m2_2_ledger.py record-stage-time --stage startup --seconds "${STARTUP_S}"
      echo "[PASS] Worker healthy in ${STARTUP_S}s"
      exit 0
    fi
    sleep 5
  done
  docker logs --tail 100 "${RSI_CONTAINER_NAME}" > "${RSI_LOG_FILE}" 2>&1 || true
  echo "TIMEOUT waiting for health after ${RSI_HEALTH_TIMEOUT_S}s" >&2
  exit 1
fi
