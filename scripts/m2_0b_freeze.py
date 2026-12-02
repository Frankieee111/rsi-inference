#!/usr/bin/env python3
"""Write baselines/rsipod/BASELINE_FREEZE.json with SHA256/size for M2.0B artifacts."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path

ARTIFACTS = [
    "baselines/rsipod/manifest.yaml",
    "baselines/rsipod/upstream-lock.yaml",
    "baselines/rsipod/environment-lock.yaml",
    "baselines/rsipod/install.sh",
    "baselines/rsipod/launch.sh",
    "baselines/rsipod/benchmark.sh",
    "baselines/rsipod/source-manifest.json",
    "baselines/rsipod/summary.json",
    "baselines/rsipod/README.md",
    "baselines/rsipod/compat/0001-dp-engine-core-loop-hook.patch",
    "baselines/rsipod/compat/patched-sha256.txt",
    "baselines/rsipod/quality/manifest.yaml",
    "reports/M2.0B_RSIPOD_QUALIFICATION_REPORT.md",
    "reports/m2.0b/RSIPOD_UPSTREAM_AUDIT.md",
    "reports/m2.0b/COMPATIBILITY_MATRIX.md",
    "reports/m2.0b/ENVIRONMENT_QUALIFICATION.md",
    "reports/m2.0b/SERVING_COMPATIBILITY.md",
    "reports/m2.0b/DSPARK_QUALIFICATION.md",
    "reports/m2.0b/DS_PARK_QUALIFICATION.md",
    "reports/m2.0b/DP4_PARTICIPANT_MANIFEST.json",
    "reports/m2.0b/LIVE_PATCH_QUALIFICATION.md",
    "reports/m2.0b/KERNEL_HOT_RELOAD_COVERAGE.md",
    "reports/m2.0b/STATE_PRESERVATION_EVIDENCE.md",
    "reports/m2.0b/OVERHEAD_ATTRIBUTION.md",
    "reports/m2.0b/DIAGNOSTIC_BENCHMARK.md",
    "reports/m2.0b/RSI_ITERATION_COST_ANALYSIS.md",
    "reports/m2.0b/CORRECTNESS_REQUALIFICATION.md",
    "reports/m2.0b/COMPATIBILITY_CHANGES.md",
    "reports/m2.0b/INDEPENDENT_AUDIT_VERIFICATION.json",
    "experiments/m2.0b/ledger.json",
    "docs/m2.0b/HANDOFF_M2_1.md",
]

def main():
    out = {
        "schema_version": 1,
        "campaign": "RSI-001",
        "milestone": "M2.0B",
        "baseline_id": "B1P-dsv41flash-1017-vllm-b200-4gpu-dp4-ep4-rsipod-c66",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "campaign_status": "COMPLETED",
        "serving_compatibility": "PARTIAL",
        "performance_qualification": "INCONCLUSIVE",
        "correctness_qualification": "UNQUALIFIED",
        "distributed_hot_patch": "UNSUPPORTED",
        "kernel_hot_patch": "NOT_TESTED",
        "infrastructure_recommendation": "RETAIN_NATIVE_VLLM",
        "infrastructure_selection_status": "PENDING_OWNER_DECISION",
        "parent_baseline": "baselines/aligned/BASELINE_FREEZE.json",
        "rsipod_commit": "bd7ac16d481190080b712659d080427b2d3476f0",
        "compatibility_patch": "baselines/rsipod/compat/0001-dp-engine-core-loop-hook.patch",
        "frozen_artifacts_sha256": {},
    }
    missing = []
    for rel in ARTIFACTS:
        p = Path(rel)
        if not p.is_file():
            missing.append(rel)
            continue
        data = p.read_bytes()
        out["frozen_artifacts_sha256"][rel] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        }
    if missing:
        raise SystemExit("missing artifacts: " + ", ".join(missing))
    Path("baselines/rsipod/BASELINE_FREEZE.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote baselines/rsipod/BASELINE_FREEZE.json ({len(ARTIFACTS)} artifacts)")

if __name__ == "__main__":
    main()
