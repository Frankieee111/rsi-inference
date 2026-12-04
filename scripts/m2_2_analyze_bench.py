#!/usr/bin/env python3
"""Analyze M2.2 AgentX benchmark run(s): InferenceX request_metrics, AIPerf export, error accounting, Prometheus deltas, and telemetry."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

# Reuse immutable M1.1 parsers cleanly without modifying scripts/m1_1_analyze_bench.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from m1_1_analyze_bench import (  # noqa: E402
    _m,
    compute_infx_metrics,
    compute_prom_deltas,
    parse_monitor_csv,
)


def compute_detailed_errors(jsonl_path: Path, aiperf_raw: dict[str, Any]) -> dict[str, Any]:
    warmup_errors = 0
    profiling_errors = 0
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("error"):
                ph = obj.get("metadata", {}).get("benchmark_phase")
                if ph is not None and ph != "profiling":
                    warmup_errors += 1
                else:
                    profiling_errors += 1
    aiperf_err_summary = aiperf_raw.get("error_summary") or []
    aiperf_err_count = sum(int(e.get("count", 0)) for e in aiperf_err_summary if isinstance(e, dict))
    err_rate = _m(aiperf_raw, "request_error_rate", "avg")
    return {
        "profiling_error_count": profiling_errors,
        "warmup_error_count": warmup_errors,
        "aiperf_error_summary_count": aiperf_err_count,
        "aiperf_request_error_rate": err_rate,
    }


def analyze_run(run_dir: Path) -> dict[str, Any]:
    aiperf_dir = run_dir / "aiperf_artifacts"
    export_json = next(aiperf_dir.glob("profile_export_aiperf.json"), None)
    if export_json is None:
        export_json = next(aiperf_dir.glob("*aiperf*.json"))
    raw = json.loads(export_json.read_text(encoding="utf-8"))

    out_tput = _m(raw, "output_token_throughput")
    in_tput = _m(raw, "input_token_throughput")
    tot_tput = _m(raw, "total_token_throughput")
    req_tput = _m(raw, "request_throughput")
    req_ok = int(_m(raw, "request_count") or 0)
    dur_s = _m(raw, "benchmark_duration")

    err_info = compute_detailed_errors(aiperf_dir / "profile_export.jsonl", raw)
    prof_err = err_info["profiling_error_count"]

    user_tput_avg = _m(raw, "output_token_throughput_per_user", "avg")
    user_tput_p50 = _m(raw, "output_token_throughput_per_user", "p50")
    user_tput_p10 = _m(raw, "output_token_throughput_per_user", "p10")
    user_tput_p5 = _m(raw, "output_token_throughput_per_user", "p5")
    user_tput_p1 = _m(raw, "output_token_throughput_per_user", "p1")

    return {
        "run_dir": str(run_dir),
        "duration_s": round(dur_s, 4) if dur_s is not None else None,
        "output_tput_tps": round(out_tput, 4) if out_tput is not None else None,
        "output_tput_per_gpu_tps": round(out_tput / 4.0, 4) if out_tput is not None else None,
        "input_tput_tps": round(in_tput, 4) if in_tput is not None else None,
        "total_tput_tps": round(tot_tput, 4) if tot_tput is not None else None,
        "request_tput_rps": round(req_tput, 4) if req_tput is not None else None,
        "request_success_count": req_ok,
        "request_error_count": prof_err,
        "error_breakdown": err_info,
        "request_success_rate_pct": round(100.0 * req_ok / max(1, req_ok + prof_err), 4),
        "ttft_ms": {s: round(_m(raw, "time_to_first_token", s), 4) for s in ("avg", "p50", "p75", "p90", "p95", "p99") if _m(raw, "time_to_first_token", s) is not None},
        "itl_ms": {s: round(_m(raw, "inter_token_latency", s), 4) for s in ("avg", "p50", "p75", "p90", "p95", "p99") if _m(raw, "inter_token_latency", s) is not None},
        "tpot_approx_from_user_tput_ms": {
            "mean_from_avg_tps": round(1000.0 / user_tput_avg, 4) if user_tput_avg else None,
            "p50_from_p50_tps": round(1000.0 / user_tput_p50, 4) if user_tput_p50 else None,
            "p90_from_p10_tps": round(1000.0 / user_tput_p10, 4) if user_tput_p10 else None,
            "p95_from_p5_tps": round(1000.0 / user_tput_p5, 4) if user_tput_p5 else None,
            "p99_from_p1_tps": round(1000.0 / user_tput_p1, 4) if user_tput_p1 else None,
        },
        "e2e_latency_ms": {s: round(_m(raw, "request_latency", s), 4) for s in ("avg", "p50", "p90", "p95", "p99") if _m(raw, "request_latency", s) is not None},
        "theoretical_prefix_cache_hit_pct": round(_m(raw, "theoretical_prefix_cache_hit"), 4) if _m(raw, "theoretical_prefix_cache_hit") is not None else None,
        "infx_request_metrics": compute_infx_metrics(aiperf_dir / "profile_export.jsonl"),
        "prometheus_deltas": compute_prom_deltas(run_dir / "worker_metrics_pre.txt", run_dir / "worker_metrics_post.txt"),
        "telemetry": parse_monitor_csv(run_dir / "monitor.csv"),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    runs = [analyze_run(d) for d in args.run_dirs]
    payload: dict[str, Any] = {"runs": runs}
    if len(runs) > 1:
        def stats(vals: list[float]) -> dict[str, float]:
            mean = statistics.mean(vals)
            std = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return {
                "mean": round(mean, 4),
                "median": round(statistics.median(vals), 4),
                "std": round(std, 4),
                "cv_pct": round(100.0 * std / mean, 3) if mean > 0 else 0.0,
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
            }
        payload["aggregate_stats"] = {
            "output_tput_tps": stats([r["output_tput_tps"] for r in runs]),
            "infx_output_tput_tps": stats([r["infx_request_metrics"]["infx_output_tput_tps"] for r in runs]),
            "mean_ttft_ms": stats([r["ttft_ms"]["avg"] for r in runs]),
            "mean_itl_ms": stats([r["itl_ms"]["avg"] for r in runs]),
            "mean_tpot_from_user_tput_ms": stats([r["tpot_approx_from_user_tput_ms"]["mean_from_avg_tps"] for r in runs]),
            "observed_server_prefix_cache_hit_pct": stats([r["prometheus_deltas"]["observed_server_prefix_cache_hit_pct"] for r in runs]),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
