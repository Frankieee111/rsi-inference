#!/usr/bin/env python3
"""Parse AIPerf/AgentX raw artifacts, Prometheus metrics, and GPU/DRAM monitor CSV for Phase 7."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return None if (math.isnan(v) or math.isinf(v)) else float(v)
    return None


def _get_stat(obj: Any, *keys: str) -> float | None:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    if isinstance(cur, dict) and "avg" in cur:
        return _safe_float(cur["avg"])
    return _safe_float(cur)


def parse_aiperf_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    # AIPerf profile_export_aiperf.json structure varies slightly across 1.0.x; inspect both nested and flat keys.
    out: dict[str, Any] = {"raw_path": str(path)}
    for key in (
        "output_token_throughput",
        "total_token_throughput",
        "input_token_throughput",
        "request_throughput",
        "request_latency",
        "time_to_first_token",
        "time_to_output_token",
        "inter_token_latency",
        "output_token_count",
        "input_token_count",
        "request_count",
        "error_request_count",
        "benchmark_duration",
    ):
        if key in data:
            out[key] = data[key]
    return data


def parse_monitor_csv(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    host_mems: list[float] = []
    gpu_mems: list[list[int]] = [[], [], [], []]
    gpu_utils: list[list[int]] = [[], [], [], []]
    gpu_pwrs: list[list[float]] = [[], [], [], []]
    prot_min_max: list[list[int]] = [[], [], [], []]
    with path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if row.get("container_mem_gib"):
                host_mems.append(float(row["container_mem_gib"]))
            for i in range(4):
                if row.get(f"gpu{i}_mem_mib"):
                    gpu_mems[i].append(int(row[f"gpu{i}_mem_mib"]))
                if row.get(f"gpu{i}_util"):
                    gpu_utils[i].append(int(row[f"gpu{i}_util"]))
                if row.get(f"gpu{i}_pwr_w"):
                    gpu_pwrs[i].append(float(row[f"gpu{i}_pwr_w"]))
            for i, p in enumerate(range(4, 8)):
                if row.get(f"prot{p}_mem_mib"):
                    prot_min_max[i].append(int(row[f"prot{p}_mem_mib"]))
    return {
        "samples": len(gpu_mems[0]),
        "host_dram_peak_gib": max(host_mems) if host_mems else None,
        "host_dram_mean_gib": round(statistics.mean(host_mems), 3) if host_mems else None,
        "per_gpu_hbm_peak_mib": [max(m) if m else None for m in gpu_mems],
        "per_gpu_util_mean_pct": [round(statistics.mean(u), 2) if u else None for u in gpu_utils],
        "gpu_power_mean_w": round(statistics.mean(p for sub in gpu_pwrs for p in sub), 2) if any(gpu_pwrs) else None,
        "protected_gpus_mem_range_mib": [
            [min(s), max(s)] if s else None for s in prot_min_max
        ],
    }


def extract_run_metrics(run_dir: Path) -> dict[str, Any]:
    aiperf_dir = run_dir / "aiperf_artifacts"
    json_candidates = sorted(aiperf_dir.glob("*aiperf*.json"))
    if not json_candidates:
        json_candidates = sorted(aiperf_dir.glob("*.json"))
    if not json_candidates:
        raise FileNotFoundError(f"No AIPerf JSON artifact in {aiperf_dir}")
    # Prefer profile_export_aiperf.json if present
    export_json = next((p for p in json_candidates if "profile_export_aiperf" in p.name), json_candidates[0])
    raw = json.loads(export_json.read_text(encoding="utf-8"))
    mon = parse_monitor_csv(run_dir / "monitor.csv")
    return {
        "run_dir": str(run_dir),
        "export_json": str(export_json),
        "raw_keys": sorted(raw.keys()),
        "raw": raw,
        "monitor": mon,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    runs = [extract_run_metrics(d) for d in args.run_dirs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(runs)} run summaries to {args.out}")


if __name__ == "__main__":
    main()
