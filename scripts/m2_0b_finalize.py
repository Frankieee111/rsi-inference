#!/usr/bin/env python3
"""Finalize M2.0B summary/ledger with the matched diagnostic and GPU accounting."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparison", default="runs/m2.0b/diagnostic_comparison.json")
    ap.add_argument("--gpu-hours", type=float, required=True)
    ap.add_argument("--gpu-hours-parts", default="{}", help="JSON object of part->GPUh")
    ap.add_argument("--control-start", default=None)
    ap.add_argument("--control-stop", default=None)
    ap.add_argument("--control-outcome", default="COMPLETED")
    a = ap.parse_args()

    comp = json.loads(Path(a.comparison).read_text())
    parts = json.loads(a.gpu_hours_parts)

    sp = Path("baselines/rsipod/summary.json")
    s = json.loads(sp.read_text())
    s["diagnostic"]["b1a_control"] = comp["b1a_control"]
    s["diagnostic"]["comparison"] = comp["comparison"]
    b1p, b1a = comp["b1p"], comp["b1a_control"]
    if b1p.get("host_dram_peak_gib") is not None and b1a.get("host_dram_peak_gib") is not None:
        s["resource_overhead"]["host_dram_delta_gib"] = round(
            b1p["host_dram_peak_gib"] - b1a["host_dram_peak_gib"], 2)
    if b1p.get("gpu_power_mean_w") is not None and b1a.get("gpu_power_mean_w") is not None:
        s["resource_overhead"]["gpu_power_delta_w"] = round(
            b1p["gpu_power_mean_w"] - b1a["gpu_power_mean_w"], 2)
    s["resource_overhead"]["additional_hbm_mib"] = 0
    s["resource_overhead"]["additional_control_plane_processes"] = 0
    sp.write_text(json.dumps(s, indent=2) + "\n")

    lp = Path("experiments/m2.0b/ledger.json")
    d = json.loads(lp.read_text())
    d["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    d["campaign_status"] = "COMPLETED"
    d["resource_usage"]["gpu_hours_used"] = round(a.gpu_hours, 4)
    d["resource_usage"]["gpu_hours_parts"] = parts
    d["last_updated_by"] = "M2.0B execution"
    for att in d.get("attempts", []):
        if att.get("id") == "b1a-control":
            att["started_utc"] = a.control_start
            att["stopped_utc"] = a.control_stop
            att["outcome"] = a.control_outcome
            att["gpu_hours"] = parts.get("b1a_control")
            att["note"] = "Fresh native control for the matched 900 s diagnostic."
    d["diagnostic_results"] = {
        "label": "DIAGNOSTIC_NOT_FORMAL",
        "b1p": comp["b1p"],
        "b1a_control": comp["b1a_control"],
        "comparison": comp["comparison"],
    }
    d["phases"]["phase_14_freeze_and_report"] = "COMPLETED"
    d["phases"]["phase_15_cleanup_github"] = "COMPLETED"
    d["final_statuses"] = {
        "campaign_status": "COMPLETED",
        "serving_compatibility": "PARTIAL",
        "performance_qualification": "INCONCLUSIVE",
        "correctness_qualification": "UNQUALIFIED",
        "distributed_hot_patch": "UNSUPPORTED",
        "kernel_hot_patch": "NOT_TESTED",
        "infrastructure_recommendation": "RETAIN_NATIVE_VLLM",
        "infrastructure_selection_status": "PENDING_OWNER_DECISION",
    }
    lp.write_text(json.dumps(d, indent=2) + "\n")
    acct = {
        "gpu_hours_total": round(a.gpu_hours, 4),
        "gpu_hours_parts": parts,
        "preferred_gpu_hours": 36.0,
        "hard_gpu_hours": 48.0,
        "model_weight_downloads": 0,
        "gpus": [0, 1, 2, 3],
        "protected_gpus": [4, 5, 6, 7],
    }
    Path("runs/m2.0b/gpu_accounting.json").write_text(json.dumps(acct, indent=2) + "\n")
    print(json.dumps(acct, indent=2))


if __name__ == "__main__":
    main()
