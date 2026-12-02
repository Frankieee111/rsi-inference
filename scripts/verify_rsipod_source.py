#!/usr/bin/env python3
"""Verify the pinned RSIPod source tree against Git blob SHA1s.

Reads baselines/rsipod/source-manifest.json (commit, tree, files{path: git_blob_sha1})
and checks every listed file under --root. Exit 0 only if every file matches.

Usage: python3 -I scripts/verify_rsipod_source.py [--root DIR] [--manifest FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

PATCH_LIST = "baselines/rsipod/compat/patched-sha256.txt"


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def load_patched() -> dict[str, str]:
    out = {}
    if os.path.isfile(PATCH_LIST):
        for line in open(PATCH_LIST, encoding="utf-8"):
            parts = line.split()
            if len(parts) == 2:
                out[parts[0]] = parts[1]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/m2.0b/upstream/rsipod")
    ap.add_argument("--manifest", default="baselines/rsipod/source-manifest.json")
    ap.add_argument("--allow-patch", action="store_true",
                    help="Allow the documented compatibility patch file(s) to differ, "
                         "verified against baselines/rsipod/compat/patched-sha256.txt.")
    args = ap.parse_args()

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    files = manifest["files"]
    patched_ok = load_patched() if args.allow_patch else {}
    bad, missing, patched = [], [], []
    for rel, expected in sorted(files.items()):
        path = os.path.join(args.root, rel)
        if not os.path.isfile(path):
            missing.append(rel)
            continue
        data = open(path, "rb").read()
        if git_blob_sha1(data) == expected:
            continue
        if rel in patched_ok and hashlib.sha256(data).hexdigest() == patched_ok[rel]:
            patched.append(rel)
            continue
        bad.append((rel, expected, git_blob_sha1(data)))

    print(
        f"commit={manifest.get('commit')} tree={manifest.get('tree')} "
        f"checked={len(files)} missing={len(missing)} bad={len(bad)} patched={len(patched)}"
    )
    for rel in missing[:20]:
        print(f"MISSING {rel}")
    for rel, exp, act in bad[:20]:
        print(f"MISMATCH {rel} expected={exp} actual={act}")
    for rel in patched:
        print(f"PATCHED {rel} (documented compatibility patch)")
    if missing or bad:
        return 1
    if not args.allow_patch and patched:
        print("ERROR: patched files present but --allow-patch was not given")
        return 1

    pin = os.path.join(args.root, "SOURCE_PIN.txt")
    if os.path.isfile(pin):
        text = open(pin, encoding="utf-8").read()
        if manifest.get("commit") not in text:
            print("ERROR: SOURCE_PIN.txt does not name the manifest commit")
            return 1
    print("OK: pinned source verified" + (" (documented patch accepted)" if patched else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
