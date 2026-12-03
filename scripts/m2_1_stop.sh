#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/m2_1_stop.sh — Clean shutdown of M2.1 worker, router, monitor
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

CONTAINER_NAME="${1:-rsi-001-m21-vllm}"
STATUS_NOTE="${2:-COMPLETED}"
LOG_OUT="${3:-logs/m2.1/${CONTAINER_NAME}_final.log}"

T_START=$(date +%s)

# 1. Stop router if running
if [[ -f runs/m2.1/vllm_router.pid ]]; then
  RPID=$(cat runs/m2.1/vllm_router.pid)
  if kill -0 "${RPID}" 2>/dev/null; then
    kill "${RPID}" 2>/dev/null || true
    sleep 1
    kill -9 "${RPID}" 2>/dev/null || true
  fi
  rm -f runs/m2.1/vllm_router.pid
fi

# 2. Stop resource monitor if running
if [[ -f runs/m2.1/monitor.pid ]]; then
  MPID=$(cat runs/m2.1/monitor.pid)
  if kill -0 "${MPID}" 2>/dev/null; then
    kill "${MPID}" 2>/dev/null || true
  fi
  rm -f runs/m2.1/monitor.pid
fi

# 3. Save logs and stop/remove project container (only if label matches M2.1)
if docker ps -a --filter "label=org.rsi-inference.milestone=M2.1" --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  mkdir -p "$(dirname "${LOG_OUT}")"
  docker logs --tail 2000 "${CONTAINER_NAME}" > "${LOG_OUT}" 2>&1 || true
  docker stop -t 30 "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  echo "Stopped and removed M2.1 container ${CONTAINER_NAME}"
else
  echo "No M2.1 container named ${CONTAINER_NAME} found"
fi

# 4. Verify GPU 0-3 memory released
sleep 2
GPU_UUIDS=$(python3 -c "import yaml; d=yaml.safe_load(open('configs/local/m2_1_resources.local.yaml')); print(','.join(g['uuid'] for g in d['gpu_allowlist']))")
python3 - "${GPU_UUIDS}" <<'PY'
import subprocess, sys
uuids = set(sys.argv[1].split(","))
out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
for line in out.strip().splitlines():
    idx, uuid, mem, util = [x.strip() for x in line.split(",")]
    if uuid in uuids:
        print(f"Approved GPU idx={idx}: mem_used={mem} MiB util={util}%")
        if int(mem) > 1024:
            raise SystemExit(f"WARNING: GPU {idx} memory not released ({mem} MiB)")
PY

AVAIL_GIB=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
python3 scripts/m2_1_ledger.py end-session --session-id latest --status "${STATUS_NOTE}" --min-disk-gib "${AVAIL_GIB}" || true

T_END=$(date +%s)
python3 scripts/m2_1_ledger.py record-stage-time --stage cleanup --seconds "$(( T_END - T_START ))" || true
