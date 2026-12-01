#!/usr/bin/env python3
"""Summarize PyTorch/Kineto Chrome trace (.json / .json.gz) GPU kernels, CPU syncs, and idle gaps."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_trace(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("traceEvents", [])
    if isinstance(data, list):
        return data
    return []


def merge_intervals(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def classify_kernel(name: str) -> str:
    lo = name.lower()
    if "nccl" in lo or "allreduce" in lo or "allgather" in lo or "reducescatter" in lo or "alltoall" in lo or "deep_ep" in lo:
        return "communication_nccl_ep"
    if "flashmla" in lo or "fmha" in lo or "mla" in lo or "attention" in lo or "flash_" in lo:
        return "attention_mla"
    if "deep_select" in lo or "indexer" in lo or "topk" in lo or "candidate" in lo:
        return "sparse_indexer_topk"
    if "gemm" in lo or "cutlass" in lo or "nvjet" in lo or "cublas" in lo or "moe" in lo or "fp4" in lo or "fp8" in lo:
        return "gemm_moe_linear"
    if "engram" in lo or "embedding" in lo or "gather" in lo:
        return "engram_embedding"
    if "norm" in lo or "rope" in lo or "rotary" in lo or "silu" in lo or "swiglu" in lo or "quant" in lo:
        return "elementwise_norm_quant"
    if "memcpy" in lo or "memset" in lo:
        return "memcpy_memset"
    return "other"


def analyze_file(path: Path) -> dict[str, Any]:
    events = load_trace(path)
    kern_stats: dict[str, dict[str, float]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0.0})
    cat_stats: dict[str, float] = defaultdict(float)
    cpu_sync_stats: dict[str, dict[str, float]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0.0})
    gpu_intervals: list[tuple[float, float]] = []
    cuda_graph_launches = 0
    cuda_graph_dur_us = 0.0

    for ev in events:
        if ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur") or 0.0)
        ts = float(ev.get("ts") or 0.0)
        cat = str(ev.get("cat") or "").lower()
        name = str(ev.get("name") or "")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_kernel", "gpu_user_annotation"):
            if cat == "gpu_user_annotation":
                continue
            kern_stats[name]["dur_us"] += dur
            kern_stats[name]["count"] += 1
            cat_stats[classify_kernel(name)] += dur
            gpu_intervals.append((ts, ts + dur))
        elif cat in ("cuda_runtime", "cpu_op", "user_annotation", "runtime"):
            lo = name.lower()
            if "cudagraphlaunch" in lo or "graphlaunch" in lo:
                cuda_graph_launches += 1
                cuda_graph_dur_us += dur
            if "synchronize" in lo or "memcpy" in lo or "cudaLaunch" in name:
                cpu_sync_stats[name]["dur_us"] += dur
                cpu_sync_stats[name]["count"] += 1

    total_kern_us = sum(v["dur_us"] for v in kern_stats.values())
    window_us = (max(e for _, e in gpu_intervals) - min(s for s, _ in gpu_intervals)) if gpu_intervals else 0.0
    gpu_busy_us = merge_intervals(gpu_intervals)
    gpu_idle_us = max(0.0, window_us - gpu_busy_us)

    top_kernels = sorted(
        (
            {
                "name": k,
                "category": classify_kernel(k),
                "total_ms": round(v["dur_us"] / 1000.0, 3),
                "count": int(v["count"]),
                "avg_us": round(v["dur_us"] / max(1.0, v["count"]), 2),
                "pct_gpu_kernel_time": round(100.0 * v["dur_us"] / total_kern_us, 2) if total_kern_us > 0 else 0.0,
            }
            for k, v in kern_stats.items()
        ),
        key=lambda x: x["total_ms"],
        reverse=True,
    )[:30]

    top_cpu = sorted(
        (
            {
                "name": k,
                "total_ms": round(v["dur_us"] / 1000.0, 3),
                "count": int(v["count"]),
                "avg_us": round(v["dur_us"] / max(1.0, v["count"]), 2),
            }
            for k, v in cpu_sync_stats.items()
        ),
        key=lambda x: x["total_ms"],
        reverse=True,
    )[:20]

    return {
        "trace_file": str(path),
        "total_events": len(events),
        "window_ms": round(window_us / 1000.0, 3),
        "gpu_busy_ms": round(gpu_busy_us / 1000.0, 3),
        "gpu_idle_ms": round(gpu_idle_us / 1000.0, 3),
        "gpu_busy_pct": round(100.0 * gpu_busy_us / window_us, 2) if window_us > 0 else 0.0,
        "sum_kernel_ms": round(total_kern_us / 1000.0, 3),
        "cuda_graph_launches": cuda_graph_launches,
        "cuda_graph_cpu_launch_ms": round(cuda_graph_dur_us / 1000.0, 3),
        "category_breakdown_ms": {k: round(v / 1000.0, 3) for k, v in sorted(cat_stats.items(), key=lambda kv: -kv[1])},
        "category_breakdown_pct": {
            k: round(100.0 * v / total_kern_us, 2) if total_kern_us > 0 else 0.0
            for k, v in sorted(cat_stats.items(), key=lambda kv: -kv[1])
        },
        "top_kernels": top_kernels,
        "top_cuda_runtime_events": top_cpu,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    reports = [analyze_file(t) for t in args.traces]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"traces": reports}, indent=2) + "\n", encoding="utf-8")
    print(f"Analyzed {len(reports)} traces -> {args.out}")


if __name__ == "__main__":
    main()
