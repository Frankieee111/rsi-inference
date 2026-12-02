#!/usr/bin/env python3
"""Analyze M1.1 AgentX benchmark run(s): AIPerf export, InferenceX request_metrics, Prometheus deltas, and telemetry."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any


def parse_prom_snapshot(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    metrics: dict[str, dict[str, float]] = {}
    pat = re.compile(r"^([a-zA-Z0-9_:]+)\{([^}]*)\}\s+([0-9eE.+\-]+)$")
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        m = pat.match(line.strip())
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2), float(m.group(3))
        metrics.setdefault(name, {})[labels] = val
    return metrics


def _sum_by_engine(snap: dict[str, Any], names: list[str], extra_filter: str | None = None) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in names:
        if name not in snap:
            continue
        for lbl, val in snap[name].items():
            if extra_filter and extra_filter not in lbl:
                continue
            em = re.search(r'engine="([^"]+)"', lbl)
            eng = em.group(1) if em else "all"
            out[eng] = out.get(eng, 0.0) + val
        if out:
            return out
    return out


def compute_prom_deltas(pre_path: Path, post_path: Path) -> dict[str, Any]:
    pre = parse_prom_snapshot(pre_path)
    post = parse_prom_snapshot(post_path)
    if not pre or not post:
        return {}

    hits_pre = _sum_by_engine(pre, ["vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"])
    hits_post = _sum_by_engine(post, ["vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits"])
    q_pre = _sum_by_engine(pre, ["vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries"])
    q_post = _sum_by_engine(post, ["vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries"])

    prompt_pre = _sum_by_engine(pre, ["vllm:prompt_tokens_total", "vllm:prompt_tokens"])
    prompt_post = _sum_by_engine(post, ["vllm:prompt_tokens_total", "vllm:prompt_tokens"])
    gen_pre = _sum_by_engine(pre, ["vllm:generation_tokens_total", "vllm:generation_tokens"])
    gen_post = _sum_by_engine(post, ["vllm:generation_tokens_total", "vllm:generation_tokens"])

    drafts_pre = _sum_by_engine(pre, ["vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"])
    drafts_post = _sum_by_engine(post, ["vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"])
    acc_pre = _sum_by_engine(pre, ["vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens"])
    acc_post = _sum_by_engine(post, ["vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens"])

    engines = sorted(set(q_post.keys()) | set(prompt_post.keys()))
    per_engine = {}
    tot_h, tot_q = 0.0, 0.0
    for e in engines:
        dh = max(0.0, hits_post.get(e, 0.0) - hits_pre.get(e, 0.0))
        dq = max(0.0, q_post.get(e, 0.0) - q_pre.get(e, 0.0))
        dp = max(0.0, prompt_post.get(e, 0.0) - prompt_pre.get(e, 0.0))
        dg = max(0.0, gen_post.get(e, 0.0) - gen_pre.get(e, 0.0))
        tot_h += dh
        tot_q += dq
        per_engine[e] = {
            "prefix_cache_hits_delta": int(dh),
            "prefix_cache_queries_delta": int(dq),
            "prefix_cache_hit_pct": round(100.0 * dh / dq, 4) if dq > 0 else None,
            "uncached_prefill_tokens_approx": int(max(0.0, dq - dh)),
            "prompt_tokens_delta": int(dp),
            "generation_tokens_delta": int(dg),
        }

    tot_drafts = sum(max(0.0, drafts_post.get(e, 0.0) - drafts_pre.get(e, 0.0)) for e in drafts_post)
    tot_acc = sum(max(0.0, acc_post.get(e, 0.0) - acc_pre.get(e, 0.0)) for e in acc_post)

    return {
        "observed_server_prefix_cache_hit_pct": round(100.0 * tot_h / tot_q, 4) if tot_q > 0 else None,
        "total_prefix_cache_hits_delta": int(tot_h),
        "total_prefix_cache_queries_delta": int(tot_q),
        "total_uncached_prefill_tokens": int(max(0.0, tot_q - tot_h)),
        "prometheus_spec_acceptance_length": round(1.0 + tot_acc / tot_drafts, 4) if tot_drafts > 0 else None,
        "per_engine": per_engine,
    }


def compute_infx_metrics(jsonl_path: Path) -> dict[str, Any]:
    if not jsonl_path.is_file():
        return {}
    recs = []
    total_rows = 0
    warmup_dropped = 0
    error_dropped = 0
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total_rows += 1
        obj = json.loads(line)
        ph = obj.get("metadata", {}).get("benchmark_phase")
        is_warmup = ph is not None and ph != "profiling"
        err = obj.get("error")
        if is_warmup:
            warmup_dropped += 1
        if err:
            error_dropped += 1
        if is_warmup or err:
            continue
        recs.append(obj)
    if not recs:
        return {}
    starts = [int(r["metadata"]["request_start_ns"]) for r in recs]
    ends = [int(r["metadata"]["request_end_ns"]) for r in recs]
    dur = (max(ends) - min(starts)) / 1e9
    in_toks = [int(r["metrics"]["input_sequence_length"]["value"]) for r in recs if "input_sequence_length" in r.get("metrics", {})]
    out_toks = [int(r["metrics"]["output_sequence_length"]["value"]) for r in recs if "output_sequence_length" in r.get("metrics", {})]
    return {
        "records_total": total_rows,
        "records_profiled": len(recs),
        "records_warmup_dropped": warmup_dropped,
        "records_error_dropped": error_dropped,
        "span_duration_s": round(dur, 4),
        "infx_output_tput_tps": round(sum(out_toks) / dur, 4) if dur > 0 else None,
        "infx_input_tput_tps": round(sum(in_toks) / dur, 4) if dur > 0 else None,
        "infx_total_tput_tps": round((sum(in_toks) + sum(out_toks)) / dur, 4) if dur > 0 else None,
        "total_input_tokens_profiled": sum(in_toks),
        "total_output_tokens_profiled": sum(out_toks),
    }


def parse_monitor_csv(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    host_mems: list[float] = []
    gpu_mems: list[list[int]] = [[], [], [], []]
    gpu_utils: list[list[int]] = [[], [], [], []]
    gpu_pwrs: list[list[float]] = [[], [], [], []]
    prot_min_max: list[list[int]] = [[], [], [], []]
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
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
        "protected_gpus_mem_range_mib": [[min(s), max(s)] if s else None for s in prot_min_max],
    }


def _m(raw: dict, key: str, stat: str = "avg") -> float | None:
    v = raw.get(key)
    if isinstance(v, dict):
        x = v.get(stat)
        if isinstance(x, (int, float)) and not (math.isnan(x) or math.isinf(x)):
            return float(x)
    return None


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
    req_err = int(_m(raw, "error_request_count") or 0)
    dur_s = _m(raw, "benchmark_duration")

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
        "request_error_count": req_err,
        "request_success_rate_pct": round(100.0 * req_ok / max(1, req_ok + req_err), 4),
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
