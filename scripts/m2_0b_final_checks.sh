#!/usr/bin/env bash
# M2.0B final pre-delivery checks: frozen baseline integrity, isolation, Git hygiene.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

fail=0
echo "== 1. Frozen B1A artifact hashes =="
python3 -I - <<'PY'
import json, hashlib, os
freeze=json.load(open('baselines/aligned/BASELINE_FREEZE.json'))
bad=[]
for path, meta in freeze['frozen_artifacts_sha256'].items():
    if not os.path.exists(path):
        bad.append((path,'MISSING')); continue
    h=hashlib.sha256(open(path,'rb').read()).hexdigest()
    if h!=meta['sha256'] or os.path.getsize(path)!=meta['size_bytes']:
        bad.append((path,'MISMATCH'))
print(f"checked={len(freeze['frozen_artifacts_sha256'])} bad={len(bad)}")
for b in bad: print('BAD', b)
raise SystemExit(1 if bad else 0)
PY
[[ $? -eq 0 ]] || fail=1

echo "== 2. RSIPod source manifest (pristine + documented patch) =="
python3 -I scripts/verify_rsipod_source.py --root runs/m2.0b/upstream/rsipod --allow-patch | tail -3

echo "== 3. Read-only preflight =="
bash scripts/preflight-readonly.sh 2>&1 | tail -4

echo "== 4. Project containers/processes =="
docker ps --filter label=org.rsi-inference.campaign=RSI-001 --format '{{.Names}} {{.Status}}' || true
pgrep -af "rsi-001|vllm-router|agentx|aiperf" | grep -v "pgrep" || true

echo "== 5. GPU state =="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | head -8

echo "== 6. Tracked-file sensitive scan =="
git ls-files -z | grep -zvE '^scripts/m2_0b_final_checks\.sh$' | xargs -0 grep -nIE 'GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|/home/xinyuli/|172\.16\.[0-9]+\.[0-9]+|10\.[0-9]+\.[0-9]+\.[0-9]+' 2>/dev/null | head -20 || true

echo "== 7. Large tracked files (>10 MiB) =="
git ls-files -z | xargs -0 -I{} sh -c 's=$(stat -c%s "{}" 2>/dev/null || echo 0); [ "$s" -gt 10485760 ] && echo {} $s' | head -20 || true

echo "== 8. Git status =="
git status --short | head -60

echo "== 9. Disk =="
df -BG --output=avail / | tail -1

echo "done (inspect output; fail=${fail})"
