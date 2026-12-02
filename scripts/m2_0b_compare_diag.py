#!/usr/bin/env python3
"""Compare the M2.0B B1P and B1A-CONTROL 900 s diagnostics.

Usage:
  python3 scripts/m2_0b_compare_diag.py \
    --b1p runs/m2.0b/b1p_synthetic/bench900/analysis.json \
    --b1a runs/m2.0b/b1a_control_synthetic/bench900/analysis.json \
    --b1p-log logs/m2.0b/vllm_b1p_synthetic3.log \
    --b1a-log logs/m2.0b/vllm_b1a_control.log \
    --out runs/m2.0b/diagnostic_comparison.json
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

FROZEN = {
    "aiperf_output_tput_tps": 3411.4376,
    "infx_output_tput_tps": 3429.5661,
    "output_tput_per_gpu_tps": 852.86,
    "mean_ttft_ms": 1957.6568,
    "p99_ttft_ms": None,
    "mean_itl_ms": 3.6843,
    "p99_itl_ms": None,
    "request_tpot_ms": 3.6042,
    "observed_prefix_cache_hit_pct": 96.4287,
}


def last_srv_hit(log: Path) -> float | None:
    if not log.is_file():
        return None
    hits = re.findall(r"srv\s+prefix_cache_hit=([0-9.]+)%", log.read_text(errors="replace"))
    return float(hits[-1]) if hits else None


def run_metrics(analysis_path: Path, log_path: Path) -> dict:
    r = json.loads(analysis_path.read_text())["runs"][0]
    prom = r.get("prometheus_deltas") or {}
    log_hit = last_srv_hit(log_path)
    # Use the AgentX server metric from the benchmark log for both conditions; it is
    # measured over the profiling window. The Prometheus pre/post delta also includes
    # warmup and is reported separately.
    observed = log_hit if log_hit is not None else prom.get("observed_server_prefix_cache_hit_pct")
    return {
        "duration_s": r.get("duration_s"),
        "aiperf_output_tput_tps": r.get("output_tput_tps"),
        "infx_output_tput_tps": r.get("infx_request_metrics", {}).get("infx_output_tput_tps"),
        "output_tput_per_gpu_tps": r.get("output_tput_per_gpu_tps"),
        "requests": r.get("request_success_count"),
        "errors": r.get("request_error_count"),
        "success_rate_pct": r.get("request_success_rate_pct"),
        "mean_ttft_ms": r.get("ttft_ms", {}).get("avg"),
        "p50_ttft_ms": r.get("ttft_ms", {}).get("p50"),
        "p99_ttft_ms": r.get("ttft_ms", {}).get("p99"),
        "mean_itl_ms": r.get("itl_ms", {}).get("avg"),
        "p50_itl_ms": r.get("itl_ms", {}).get("p50"),
        "p99_itl_ms": r.get("itl_ms", {}).get("p99"),
        "request_tpot_ms": r.get("tpot_approx_from_user_tput_ms", {}).get("mean_from_avg_tps"),
        "theoretical_prefix_cache_hit_pct": r.get("theoretical_prefix_cache_hit_pct"),
        "observed_prefix_cache_hit_pct": observed,
        "prometheus_prefix_cache_hit_pct": prom.get("observed_server_prefix_cache_hit_pct"),
        "host_dram_peak_gib": r.get("telemetry", {}).get("host_dram_peak_gib"),
        "peak_hbm_mib": r.get("telemetry", {}).get("per_gpu_hbm_peak_mib"),
        "gpu_util_mean_pct": r.get("telemetry", {}).get("per_gpu_util_mean_pct"),
        "gpu_power_mean_w": r.get("telemetry", {}).get("gpu_power_mean_w"),
        "total_output_tokens": r.get("infx_request_metrics", {}).get("total_output_tokens_profiled"),
    }


def pct(new, old):
    if new is None or old in (None, 0):
        return None
    return round(100.0 * (new / old - 1.0), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1p", required=True, type=Path)
    ap.add_argument("--b1a", required=True, type=Path)
    ap.add_argument("--b1p-log", required=True, type=Path)
    ap.add_argument("--b1a-log", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    b1p = run_metrics(a.b1p, a.b1p_log)
    b1a = run_metrics(a.b1a, a.b1a_log)
    comp = {}
    for k in ("aiperf_output_tput_tps", "infx_output_tput_tps", "output_tput_per_gpu_tps",
              "mean_ttft_ms", "p99_ttft_ms", "mean_itl_ms", "p99_itl_ms",
              "request_tpot_ms", "observed_prefix_cache_hit_pct"):
        comp[k] = {
            "b1p": b1p.get(k), "b1a_control": b1a.get(k), "frozen_b1a": FROZEN.get(k),
            "b1p_vs_control_pct": pct(b1p.get(k), b1a.get(k)),
            "b1p_vs_frozen_pct": pct(b1p.get(k), FROZEN.get(k)),
        }
    payload = {
        "label": "DIAGNOSTIC_NOT_FORMAL",
        "duration_requested_s": 900,
        "b1p": b1p,
        "b1a_control": b1a,
        "comparison": comp,
        "notes": [
            "Single 900 s diagnostic per condition; not a formal 3,600 s qualification.",
            "Positive throughput delta = B1P higher; positive latency delta = B1P slower.",
            "The B1A control is a fresh run in the current environment, not the frozen formal mean.",
        ],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
