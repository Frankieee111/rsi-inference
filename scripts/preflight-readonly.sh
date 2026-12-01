#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# preflight-readonly.sh — RSI resource preflight (READ-ONLY, no GPU compute)
#
# Performs only read-only inspections:
#   - nvidia-smi queries (no CUDA init, no state change)
#   - ss / df / free / pgrep / docker ps (read-only)
#   - stat and cat of small model metadata files
#
# It NEVER launches a GPU process, loads a model, starts a container, signals a
# process, changes clocks/power/MIG, or writes to the filesystem.
#
# Exit codes:
#   0  PASS (all requested checks pass)
#   1  FAIL (a non-GPU check failed, or required tooling missing)
#   2  BLOCKED (an approved GPU is occupied / not isolated)
#   3  CONFIG missing or unreadable
#
# Usage:
#   scripts/preflight-readonly.sh                 # enforce checks (M1+)
#   scripts/preflight-readonly.sh --report-only   # print findings, exit 0
#   scripts/preflight-readonly.sh --help
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESOURCES="${RSI_RESOURCES_CONFIG:-$ROOT/configs/local/resources.yaml}"
MODELS="${RSI_MODELS_CONFIG:-$ROOT/configs/local/models.yaml}"
REPORT_ONLY=0
GPU_IDLE_MEM_MAX_MIB="${RSI_GPU_IDLE_MEM_MAX_MIB:-1024}"

for arg in "$@"; do
  case "$arg" in
    --report-only) REPORT_ONLY=1 ;;
    --help|-h) sed -n '1,32p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; exit 1 ;;
  esac
done

pass=0; fail=0; blocked=0
ok()      { printf '[PASS] %s\n' "$*"; pass=$((pass+1)); }
bad()     { printf '[FAIL] %s\n' "$*"; fail=$((fail+1)); }
blk()     { printf '[BLOCKED] %s\n' "$*"; blocked=$((blocked+1)); }
info()    { printf '[INFO] %s\n' "$*"; }
sec()     { printf '\n== %s ==\n' "$*"; }

finish() {
  sec "Summary"
  printf 'PASS=%d FAIL=%d BLOCKED=%d (report_only=%d)\n' "$pass" "$fail" "$blocked" "$REPORT_ONLY"
  if [[ "$REPORT_ONLY" -eq 1 ]]; then
    info "report-only mode: findings printed, exit 0"
    exit 0
  fi
  if [[ "$blocked" -gt 0 ]]; then exit 2; fi
  if [[ "$fail" -gt 0 ]]; then exit 1; fi
  exit 0
}

sec "Configuration"
if [[ ! -r "$RESOURCES" ]]; then
  echo "[CONFIG] Missing $RESOURCES (copy configs/local/resources.example.yaml)" >&2
  exit 3
fi
if [[ ! -r "$MODELS" ]]; then
  echo "[CONFIG] Missing $MODELS (copy configs/local/models.example.yaml)" >&2
  exit 3
fi
ok "local configs readable (paths not printed)"

yaml_get() { # yaml_get <file> <python-expression on d>
  python3 - "$1" "$2" <<'PY'
import sys, yaml
path, expr = sys.argv[1], sys.argv[2]
with open(path) as f:
    d = yaml.safe_load(f)
try:
    out = eval(expr, {"d": d})
except Exception as e:
    print(f"YAML_EXPR_ERROR: {e}", file=sys.stderr)
    sys.exit(3)
if isinstance(out, (list, tuple)):
    print(" ".join(map(str, out)))
elif out is None:
    print("")
else:
    print(out)
PY
}

APPROVED_UUIDS="$(yaml_get "$RESOURCES" ' " ".join(g["uuid"] for g in d["gpus"] if str(g["role"]).startswith("approved")) ')"
PROTECTED_UUIDS="$(yaml_get "$RESOURCES" ' " ".join(g["uuid"] for g in d["gpus"] if str(g["role"]).startswith("protected")) ')"
PROJECT_CPUSET="$(yaml_get "$RESOURCES" ' d.get("project",{}).get("cpuset_proposed","") ')"
MEM_BUDGET_GIB="$(yaml_get "$RESOURCES" ' d.get("project",{}).get("host_memory_budget_gib_proposed",0) ')"
DISK_BUDGET_GIB="$(yaml_get "$RESOURCES" ' d.get("project",{}).get("disk_budget_gib_proposed",0) ')"
DISK_PATH="$(yaml_get "$RESOURCES" ' d.get("project",{}).get("disk_path_proposed","") ')"
PORT_LO="$(yaml_get "$RESOURCES" ' d.get("project",{}).get("service_port_range_proposed",[0,0])[0] ')"
PORT_HI="$(yaml_get "$RESOURCES" ' d.get("project",{}).get("service_port_range_proposed",[0,0])[1] ')"
CONTAINER_LABEL="$(yaml_get "$RESOURCES" ' d.get("project",{}).get("container_label","") ')"
PROCESS_MARKER="$(yaml_get "$RESOURCES" ' d.get("project",{}).get("process_marker","") ')"
MODEL_PATH="$(yaml_get "$MODELS" ' d["models"][0]["local_path"] ')"

[[ -n "$APPROVED_UUIDS" ]] && ok "approved GPU allowlist loaded (count=$(wc -w <<<"$APPROVED_UUIDS"))" || bad "approved GPU allowlist empty"
[[ -n "$PROTECTED_UUIDS" ]] && ok "protected GPU list loaded (count=$(wc -w <<<"$PROTECTED_UUIDS"))" || bad "protected GPU list empty"

overlap="$(comm -12 <(tr ' ' '\n' <<<"$APPROVED_UUIDS" | sort -u) <(tr ' ' '\n' <<<"$PROTECTED_UUIDS" | sort -u) | tr '\n' ' ')"
[[ -z "${overlap// }" ]] && ok "approved and protected GPU sets are disjoint" || bad "GPU appears in both approved and protected sets"

sec "Tooling"
for t in nvidia-smi python3 ss df free pgrep; do
  command -v "$t" >/dev/null 2>&1 && ok "tool present: $t" || bad "tool missing: $t"
done

sec "GPU inventory (read-only nvidia-smi)"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_CSV="$(nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null || true)"
  APPS_CSV="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)"
  if [[ -z "$GPU_CSV" ]]; then
    bad "nvidia-smi returned no GPU inventory"
  else
    ok "GPU inventory queried ($(wc -l <<<"$GPU_CSV") GPUs)"
    while IFS=, read -r idx uuid mem_used mem_total util; do
      idx="$(xargs <<<"$idx")"; uuid="$(xargs <<<"$uuid")"; mem_used="$(xargs <<<"$mem_used")"; util="$(xargs <<<"$util")"
      role="other"
      grep -qw "$uuid" <<<"$APPROVED_UUIDS" && role="approved"
      grep -qw "$uuid" <<<"$PROTECTED_UUIDS" && role="protected"
      app_count="$(grep -c "$uuid" <<<"${APPS_CSV:-}" || true)"
      if [[ "$role" == "approved" ]]; then
        if [[ "${app_count:-0}" -eq 0 && "${mem_used:-0}" -le "$GPU_IDLE_MEM_MAX_MIB" ]]; then
          ok "approved GPU idx=$idx free (mem_used=${mem_used} MiB, util=${util}%)"
        else
          blk "approved GPU idx=$idx occupied (apps=$app_count, mem_used=${mem_used} MiB, util=${util}%) — M1 cannot start"
        fi
      elif [[ "$role" == "protected" ]]; then
        info "protected GPU idx=$idx observed (apps=$app_count, mem_used=${mem_used} MiB, util=${util}%) — do not modify"
      else
        info "unclassified GPU idx=$idx (role=$role)"
      fi
    done <<<"$GPU_CSV"
  fi
else
  bad "nvidia-smi unavailable; cannot verify GPU state"
fi

sec "Project process / container footprint (read-only)"
if [[ -n "$PROCESS_MARKER" ]]; then
  procs="$(pgrep -af -- "$PROCESS_MARKER" 2>/dev/null | grep -v "preflight-readonly.sh" || true)"
  [[ -z "$procs" ]] && ok "no project-marked processes running" || info "project-marked processes present:\n$procs"
fi
if command -v docker >/dev/null 2>&1; then
  if docker ps --filter "label=$CONTAINER_LABEL" --format '{{.ID}} {{.Names}}' >/dev/null 2>&1; then
    proj_containers="$(docker ps --filter "label=$CONTAINER_LABEL" --format '{{.ID}} {{.Names}}' 2>/dev/null || true)"
    [[ -z "$proj_containers" ]] && ok "no project-labelled containers running" || info "project-labelled containers present:\n$proj_containers"
  else
    info "docker daemon not reachable; container check skipped"
  fi
else
  info "docker client missing; container check skipped"
fi

sec "Ports"
if [[ "${PORT_LO:-0}" -gt 0 && "${PORT_HI:-0}" -ge "${PORT_LO:-0}" ]]; then
  used_ports="$(ss -H -tln 2>/dev/null | awk '{print $4}' | sed 's/.*://' | awk -v lo="$PORT_LO" -v hi="$PORT_HI" '$1>=lo && $1<=hi' | sort -nu | tr '\n' ' ')"
  if [[ -z "${used_ports// }" ]]; then
    ok "project port range ${PORT_LO}-${PORT_HI} has no listeners"
  else
    bad "listeners already present in project port range: $used_ports"
  fi
else
  info "no project port range configured"
fi

sec "CPU / memory / disk budgets"
if [[ -n "$PROJECT_CPUSET" ]]; then
  info "proposed cpuset: $PROJECT_CPUSET (enforcement at container launch, not by this script)"
fi
avail_mem_gib="$(free -g | awk '/^Mem:/{print $7}')"
if [[ -n "${MEM_BUDGET_GIB:-}" && "${MEM_BUDGET_GIB:-0}" -gt 0 ]]; then
  [[ "$avail_mem_gib" -ge "$MEM_BUDGET_GIB" ]] && ok "host MemAvailable ${avail_mem_gib} GiB >= budget ${MEM_BUDGET_GIB} GiB" \
    || bad "host MemAvailable ${avail_mem_gib} GiB < budget ${MEM_BUDGET_GIB} GiB"
fi
check_disk_path="$DISK_PATH"
[[ -d "$check_disk_path" ]] || check_disk_path="$ROOT"
if [[ -n "${DISK_BUDGET_GIB:-}" && "${DISK_BUDGET_GIB:-0}" -gt 0 ]]; then
  avail_disk_gib="$(df -Pk "$check_disk_path" | awk 'NR==2{print int($4/1024/1024)}')"
  [[ "$avail_disk_gib" -ge "$DISK_BUDGET_GIB" ]] && ok "disk free ${avail_disk_gib} GiB >= budget ${DISK_BUDGET_GIB} GiB" \
    || bad "disk free ${avail_disk_gib} GiB < budget ${DISK_BUDGET_GIB} GiB"
fi

sec "Model metadata (stat/read-only; no weight read)"
if [[ -n "$MODEL_PATH" && -d "$MODEL_PATH" ]]; then
  ok "model directory exists"
  for f in config.json model.safetensors.index.json tokenizer.json tokenizer_config.json; do
    [[ -r "$MODEL_PATH/$f" ]] && ok "model metadata readable: $f" || bad "model metadata missing/unreadable: $f"
  done
  shard_count="$(find "$MODEL_PATH" -maxdepth 1 -name 'model-*-of-*.safetensors' 2>/dev/null | wc -l)"
  [[ "$shard_count" -gt 0 ]] && ok "safetensors shards visible: $shard_count" || bad "no safetensors shards found"
else
  bad "model directory missing or unreadable (check configs/local/models.yaml)"
fi

sec "Protected-service guard"
info "this script never signals processes, restarts services, or changes GPU state"
info "protected GPU UUIDs are monitored read-only and must remain untouched"

finish
