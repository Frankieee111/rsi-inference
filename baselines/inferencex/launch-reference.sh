#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# launch-reference.sh — InferenceX B200 4-GPU DeepSeek V4.1 Flash (vLLM)
#
# REFERENCE ONLY. Reconstructed from:
#   inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/b200-fp4-mtp/agentic.yaml
#   inferencex-e2e/configs/nvidia-master.yaml (dsv41flash-fp4-b200-vllm-agentic-dspark)
# at InferenceX commit becc63b53de7eb8e4a68aa226305875ec52aa3d8 (published run 41894132869).
#
# M0 GUARD: this script refuses to run unless M1 is explicitly approved and the
# hardware window is confirmed. M0 has a zero-GPU budget.
# ---------------------------------------------------------------------------
set -euo pipefail

# M0_GUARD: no bypass path; both approval variables are mandatory.
if [[ "${RSI_M1_APPROVED:-0}" != "1" || "${RSI_M1_HARDWARE_WINDOW_CONFIRMED:-0}" != "1" ]]; then
    cat >&2 <<'EOF'
REFUSED: M0/M1 guard is active.
To run this reference in M1, the campaign owner must set:
  RSI_M1_APPROVED=1
  RSI_M1_HARDWARE_WINDOW_CONFIRMED=1
and the approved GPU UUIDs must be free (run scripts/preflight-readonly.sh first).
M0 must not start an inference server or initialize CUDA.
EOF
  exit 99
fi

require() { [[ -n "${!1:-}" ]] || { echo "Missing required env: $1" >&2; exit 2; }; }

require RSI_MODEL_PATH
require RSI_IMAGE_REF            # pin by digest, e.g. vllm/vllm-openai@sha256:...
require RSI_GPU_UUIDS            # comma-separated 4 approved UUIDs
require RSI_RESULTS_DIR
require RSI_PORT

: "${RSI_SERVED_MODEL_NAME:=deepseek-ai/DeepSeek-V4.1-Flash}"
: "${RSI_CPUSET:=0-31}"
: "${RSI_MEMORY:=256g}"
: "${RSI_SHM_SIZE:=64g}"
: "${RSI_KV_CACHE_MEMORY:=12884901888}"

# Throughput reference uses synthetic acceptance length 3.51 (as published).
# For an evaluation run, export RSI_SPEC_CONFIG with rejection_sample_method=block.
if [[ -z "${RSI_SPEC_CONFIG:-}" ]]; then
  RSI_SPEC_CONFIG='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}'
fi

port="${RSI_PORT}"
if (( port < 30000 || port > 30100 )); then
  echo "RSI_PORT must be within the project range 30000-30100 (got $port)" >&2
  exit 2
fi

IFS=',' read -r -a uuids <<<"${RSI_GPU_UUIDS}"
if (( ${#uuids[@]} != 4 )); then
  echo "Exactly 4 approved GPU UUIDs are required (got ${#uuids[@]})" >&2
  exit 2
fi
for u in "${uuids[@]}"; do
  [[ "$u" == GPU-* ]] || { echo "GPU UUID looks invalid: $u" >&2; exit 2; }
done

mkdir -p "$RSI_RESULTS_DIR"
echo "Launching reference baseline (vLLM, 4 GPU, DP4 EP4, conc 66 recipe)"
echo "  image: ${RSI_IMAGE_REF}"
echo "  GPUs:  ${RSI_GPU_UUIDS}"
echo "  port:  ${port} (bound to 127.0.0.1)"
echo "  SPEC:  throughput mode uses synthetic acceptance length 3.51 (published runs);"
echo "         set RSI_SPEC_CONFIG with rejection_sample_method=block for evaluation runs."
echo "  NOTE:  the InferenceX recipe uses a vllm-router 0.1.14 sidecar. This reference"
echo "         uses vLLM's internal DP coordinator as a simplification; M1 must confirm"
echo "         the routing/frontend behaviour against the published recipe."

docker run --rm --name rsi-001-baseline \
  --label org.rsi-inference.campaign=RSI-001 \
  --label org.rsi-inference.owner="$(id -un)" \
  --gpus "device=${RSI_GPU_UUIDS}" \
  --user "$(id -u):$(id -g)" \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --pids-limit=4096 \
  --cpuset-cpus="${RSI_CPUSET}" \
  --memory="${RSI_MEMORY}" \
  --shm-size="${RSI_SHM_SIZE}" \
  -p "127.0.0.1:${port}:8000" \
  -v "${RSI_MODEL_PATH}:/models/dsv41flash:ro" \
  -v "${RSI_RESULTS_DIR}:/results:rw" \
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
  "${RSI_IMAGE_REF}" \
  vllm serve /models/dsv41flash \
    --served-model-name "${RSI_SERVED_MODEL_NAME}" \
    --language-model-only \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v41 \
    --kv-cache-dtype fp8 \
    --speculative-config "${RSI_SPEC_CONFIG}" \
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
    --kv-cache-memory "${RSI_KV_CACHE_MEMORY}" \
    --long-prefill-token-threshold 3072 \
    --compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2046,3072,4092,6144,8190],"decoder_replay_cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,576,768,1020,1536,2048,2304,2560,2816,3072,3328,3584,3840,4096]}' \
    --max-cudagraph-capture-size 8190 \
    --host 0.0.0.0 --port 8000

# Note: the container command above is intentionally a single foreground process.
# For a detached run, add -d and capture the container ID in the campaign ledger.
