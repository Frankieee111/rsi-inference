#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# scripts/m2_2_watchdog.sh — Label-scoped deadline and disk-floor watchdog for M2.2
#
# Safety invariants:
# - Never uses killall, pkill python, or broad pattern matching.
# - Stops/removes ONLY Docker containers matching org.rsi-inference.milestone=M2.2.
# - Never touches protected GPUs (4-7) or foreign/production containers.
# ---------------------------------------------------------------------------
set -euo pipefail

DEADLINE_EPOCH=""
LABEL_FILTERS=("org.rsi-inference.campaign=RSI-001" "org.rsi-inference.milestone=M2.2")
DISK_FLOOR_GIB=100
INTERVAL_S=30
LOG_FILE="logs/m2.2/watchdog.log"
PID_FILE="runs/m2.2/watchdog.pid"
ONCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --deadline-epoch) DEADLINE_EPOCH="$2"; shift 2 ;;
    --label-filter)   LABEL_FILTERS+=("$2"); shift 2 ;;
    --disk-floor-gib) DISK_FLOOR_GIB="$2"; shift 2 ;;
    --interval)       INTERVAL_S="$2"; shift 2 ;;
    --log-file)       LOG_FILE="$2"; shift 2 ;;
    --pid-file)       PID_FILE="$2"; shift 2 ;;
    --once)           ONCE=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${DEADLINE_EPOCH}" ]]; then
  DEADLINE_EPOCH=$(python3 -c "import yaml; print(yaml.safe_load(open('configs/local/m2_2_resources.local.yaml'))['authorization']['cutoff_epoch'])")
fi

mkdir -p "$(dirname "${LOG_FILE}")" "$(dirname "${PID_FILE}")"
echo "$$" > "${PID_FILE}"

log() {
  printf '%s [m2.2-watchdog pid=%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$$" "$*" >> "${LOG_FILE}"
}

cleanup_pid() {
  rm -f "${PID_FILE}" || true
}
trap cleanup_pid EXIT

log "started deadline_epoch=${DEADLINE_EPOCH} ($(date -u -d "@${DEADLINE_EPOCH}" +%Y-%m-%dT%H:%M:%SZ)) disk_floor_gib=${DISK_FLOOR_GIB} filters=${LABEL_FILTERS[*]}"

stop_project_containers() {
  local reason="$1"
  local docker_args=(ps -aq)
  local f
  for f in "${LABEL_FILTERS[@]}"; do
    docker_args+=(--filter "label=${f}")
  done
  local ids
  ids=$(docker "${docker_args[@]}" 2>/dev/null || true)
  if [[ -n "${ids}" ]]; then
    log "trigger=${reason}: stopping M2.2 containers: $(echo "${ids}" | tr '\n' ' ')"
    local cid cname
    while IFS= read -r cid; do
      [[ -n "${cid}" ]] || continue
      cname=$(docker inspect --format '{{.Name}}' "${cid}" 2>/dev/null || echo "unknown")
      log "stopping container id=${cid} name=${cname}"
      docker stop -t 30 "${cid}" >> "${LOG_FILE}" 2>&1 || true
      docker rm -f "${cid}" >> "${LOG_FILE}" 2>&1 || true
      log "removed container id=${cid} name=${cname}"
    done <<< "${ids}"
  fi
  # Stop M2.2 router / monitor PIDs if present
  for pfile in runs/m2.2/vllm_router.pid runs/m2.2/monitor.pid; do
    if [[ -f "${pfile}" ]]; then
      local pid
      pid=$(cat "${pfile}" 2>/dev/null || true)
      if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
        kill "${pid}" 2>/dev/null || true
      fi
      rm -f "${pfile}" || true
    fi
  done
}

while true; do
  now_epoch=$(date -u +%s)
  avail_gib=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
  if (( now_epoch >= DEADLINE_EPOCH )); then
    stop_project_containers "DEADLINE_REACHED"
    log "exiting after deadline enforcement"
    exit 0
  fi
  if [[ -n "${avail_gib}" ]] && (( avail_gib < DISK_FLOOR_GIB )); then
    stop_project_containers "DISK_FLOOR_BREACHED_${avail_gib}GiB"
    log "exiting after disk floor enforcement"
    exit 0
  fi
  if (( ONCE == 1 )); then
    log "single check ok now=${now_epoch} remaining=$((DEADLINE_EPOCH - now_epoch))s avail_gib=${avail_gib}"
    exit 0
  fi
  sleep "${INTERVAL_S}"
done
