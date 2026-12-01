#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# fetch-external.sh — pin-and-fetch audited upstream resources
#
# Reads external/manifests/*.yaml, each containing:
#   resources:
#     - name: <dir-name>
#       repo: https://github.com/owner/name.git
#       commit: <full-sha>
#       sparse_paths: ["path/a", "path/b"]     # optional
#       dest: external/checkouts/<dir-name>    # optional default
#
# Default is a DRY RUN that prints the plan. Add --execute to fetch.
# Never runs upstream code, never installs dependencies, never touches GPUs.
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST_DIR="$ROOT/external/manifests"
EXECUTE=0

for arg in "$@"; do
  case "$arg" in
    --execute) EXECUTE=1 ;;
    --help|-h) sed -n '1,20p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; exit 1 ;;
  esac
done

command -v git >/dev/null || { echo "git is required" >&2; exit 1; }

shopt -s nullglob
manifests=("$MANIFEST_DIR"/*.yaml)
if [[ ${#manifests[@]} -eq 0 ]]; then
  echo "No manifests in $MANIFEST_DIR; nothing to do."
  exit 0
fi

python3 - "$MANIFEST_DIR" <<'PY' > /tmp/rsi_external_plan.tsv
import sys, yaml, pathlib
root = pathlib.Path(sys.argv[1])
for p in sorted(root.glob("*.yaml")):
    d = yaml.safe_load(p.read_text()) or {}
    for r in d.get("resources", []):
        sparse = ",".join(r.get("sparse_paths") or [])
        print("\t".join([r["name"], r["repo"], r["commit"], r.get("dest", f"external/checkouts/{r['name']}"), sparse]))
PY

while IFS=$'\t' read -r name repo commit dest sparse; do
  [[ -z "$name" ]] && continue
  target="$ROOT/$dest"
  echo "== $name =="
  echo "  repo:   $repo"
  echo "  commit: $commit"
  echo "  dest:   $dest"
  echo "  sparse: ${sparse:-<full tree>}"
  if [[ "$EXECUTE" -eq 0 ]]; then
    echo "  [dry-run] not fetching"
    continue
  fi
  if [[ -e "$target/.git" ]]; then
    echo "  [skip] already present (delete manually to re-fetch)"
    continue
  fi
  mkdir -p "$target"
  git -C "$target" init -q
  git -C "$target" remote add origin "$repo"
  if [[ -n "$sparse" ]]; then
    git -C "$target" sparse-checkout init --cone
    IFS=',' read -ra paths <<<"$sparse"
    git -C "$target" sparse-checkout set "${paths[@]}"
  fi
  git -C "$target" fetch --depth 1 --filter=blob:none origin "$commit"
  git -C "$target" checkout -q FETCH_HEAD
  echo "  [ok] checked out $(git -C "$target" rev-parse --short HEAD)"
done < /tmp/rsi_external_plan.tsv

echo "Done. Fetched code is UNTRUSTED until audited; do not execute installers or hooks."
