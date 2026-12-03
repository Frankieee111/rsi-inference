#!/usr/bin/env python3
"""
scripts/m2_1_analyze_profiles.py — Deep Phase 4 Kineto + nsys profile analyzer for M2.1.

Reuses classification semantics from scripts/m1_1_analyze_profiles.py and adds:
- Top-40 kernels with full names, kernel launch attributes (regs/thread, smem, occupancy hints)
- Inter-stream concurrency & per-stream breakdown
- GPU idle gap attribution (top idle intervals + predecessor/successor/CPU-sync overlap)
- Host runtime API & user_annotation critical path breakdown
- Step/context latency distribution by batch signature (execute_context_*(tokens))
- Optional nsys summary CSV ingestion
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from m1_1_analyze_profiles import CATEGORIES_ORDER, classify_kernel_detailed, load_trace, merge_intervals


def pct_val(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def analyze_rank_trace(path: Path) -> dict[str, Any]:
    events = load_trace(path)
    cat_ms: dict[str, float] = defaultdict(float)
    cat_cnt: dict[str, int] = defaultdict(int)
    kern_durs: dict[str, list[float]] = defaultdict(list)
    kern_meta: dict[str, dict[str, Any]] = {}
    stream_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0})
    rt_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0})
    cpu_op_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0})
    user_ann: dict[str, dict[str, Any]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0})
    ctx_gpu_durs: dict[str, list[float]] = defaultdict(list)
    ctx_cpu_durs: dict[str, list[float]] = defaultdict(list)

    gpu_intervals: list[tuple[float, float]] = []
    gpu_events: list[tuple[float, float, str, Any]] = []
    sync_windows: list[tuple[float, float, str]] = []
    cuda_graph_launches = 0
    cuda_graph_cpu_us = 0.0

    for ev in events:
        if ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur") or 0.0)
        ts = float(ev.get("ts") or 0.0)
        cat = str(ev.get("cat") or "").lower()
        name = str(ev.get("name") or "")
        args = ev.get("args") or {}

        if cat in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_kernel"):
            gpu_intervals.append((ts, ts + dur))
            st = args.get("stream")
            gpu_events.append((ts, ts + dur, name, st))
            kcat = classify_kernel_detailed(name)
            cat_ms[kcat] += dur / 1000.0
            cat_cnt[kcat] += 1
            kern_durs[name].append(dur)
            if name not in kern_meta:
                kern_meta[name] = {
                    k: args.get(k)
                    for k in (
                        "stream",
                        "registers per thread",
                        "shared memory",
                        "blocks per SM",
                        "warps per SM",
                        "grid",
                        "block",
                    )
                    if k in args
                }
            st_key = str(st)
            stream_stats[st_key]["dur_us"] += dur
            stream_stats[st_key]["count"] += 1
        elif cat == "gpu_user_annotation":
            if name.startswith("execute_"):
                ctx_gpu_durs[name].append(dur)
        elif cat == "user_annotation":
            user_ann[name]["dur_us"] += dur
            user_ann[name]["count"] += 1
            if name.startswith("execute_"):
                ctx_cpu_durs[name].append(dur)
        elif cat == "cuda_runtime":
            rt_stats[name]["dur_us"] += dur
            rt_stats[name]["count"] += 1
            lo = name.lower()
            if "cudagraphlaunch" in lo or "graphlaunch" in lo:
                cuda_graph_launches += 1
                cuda_graph_cpu_us += dur
            if "synchronize" in lo or "gloo" in lo:
                sync_windows.append((ts, ts + dur, name))
        elif cat == "cpu_op":
            cpu_op_stats[name]["dur_us"] += dur
            cpu_op_stats[name]["count"] += 1

    window_us = (max(e for _, e in gpu_intervals) - min(s for s, _ in gpu_intervals)) if gpu_intervals else 0.0
    busy_us = merge_intervals(list(gpu_intervals))
    idle_us = max(0.0, window_us - busy_us)
    sum_kernel_ms = sum(cat_ms.values())

    # Gap analysis
    gpu_events.sort(key=lambda x: (x[0], x[1]))
    gaps: list[dict[str, Any]] = []
    gap_pair_us: dict[str, dict[str, Any]] = defaultdict(lambda: {"us": 0.0, "count": 0})
    if gpu_events:
        cur_e = gpu_events[0][1]
        prev_name = gpu_events[0][2]
        for s, e, nm, _st in gpu_events[1:]:
            if s > cur_e:
                g_us = s - cur_e
                pair = f"{prev_name[:60]} -> {nm[:60]}"
                gap_pair_us[pair]["us"] += g_us
                gap_pair_us[pair]["count"] += 1
                if g_us >= 50.0:
                    gaps.append({
                        "gap_us": round(g_us, 2),
                        "start_us": cur_e,
                        "end_us": s,
                        "prev_kernel": prev_name[:100],
                        "next_kernel": nm[:100],
                    })
            if e > cur_e:
                cur_e = e
                prev_name = nm
    gaps.sort(key=lambda x: x["gap_us"], reverse=True)

    categories = {}
    for c in CATEGORIES_ORDER:
        ms = cat_ms.get(c, 0.0)
        if cat_cnt.get(c, 0) > 0 or c != "communication_or_memcpy":
            categories[c] = {
                "ms": round(ms, 3),
                "pct": round(100.0 * ms / sum_kernel_ms, 2) if sum_kernel_ms > 0 else 0.0,
                "count": int(cat_cnt.get(c, 0)),
            }

    top_kernels = []
    for k, durs in sorted(kern_durs.items(), key=lambda kv: sum(kv[1]), reverse=True)[:40]:
        ds = sorted(durs)
        tot_us = sum(ds)
        top_kernels.append({
            "name": k,
            "category": classify_kernel_detailed(k),
            "ms": round(tot_us / 1000.0, 3),
            "pct": round(100.0 * (tot_us / 1000.0) / sum_kernel_ms, 2) if sum_kernel_ms > 0 else 0.0,
            "count": len(ds),
            "avg_us": round(tot_us / len(ds), 2),
            "p50_us": round(pct_val(ds, 50), 2),
            "p95_us": round(pct_val(ds, 95), 2),
            "max_us": round(ds[-1], 2),
            "meta": kern_meta.get(k, {}),
        })

    top_cuda_runtime = [
        {"name": k, "ms": round(v["dur_us"] / 1000.0, 3), "count": int(v["count"]), "avg_us": round(v["dur_us"] / max(1, v["count"]), 2)}
        for k, v in sorted(rt_stats.items(), key=lambda kv: kv[1]["dur_us"], reverse=True)[:20]
    ]
    top_cpu_ops = [
        {"name": k, "ms": round(v["dur_us"] / 1000.0, 3), "count": int(v["count"]), "avg_us": round(v["dur_us"] / max(1, v["count"]), 2)}
        for k, v in sorted(cpu_op_stats.items(), key=lambda kv: kv[1]["dur_us"], reverse=True)[:20]
    ]
    top_user_annotations = [
        {"name": k, "ms": round(v["dur_us"] / 1000.0, 3), "count": int(v["count"]), "avg_us": round(v["dur_us"] / max(1, v["count"]), 2)}
        for k, v in sorted(user_ann.items(), key=lambda kv: kv[1]["dur_us"], reverse=True)[:20]
    ]
    top_gap_pairs = [
        {"pair": k, "ms": round(v["us"] / 1000.0, 3), "count": int(v["count"]), "avg_us": round(v["us"] / max(1, v["count"]), 2)}
        for k, v in sorted(gap_pair_us.items(), key=lambda kv: kv[1]["us"], reverse=True)[:15]
    ]

    streams_sorted = sorted(
        (
            {"stream": s, "ms": round(v["dur_us"] / 1000.0, 3), "count": int(v["count"])}
            for s, v in stream_stats.items()
        ),
        key=lambda x: x["ms"],
        reverse=True,
    )

    contexts = {}
    for k, durs in sorted(ctx_gpu_durs.items(), key=lambda kv: sum(kv[1]), reverse=True)[:15]:
        ds = sorted(durs)
        contexts[k] = {
            "gpu_ms": round(sum(ds) / 1000.0, 3),
            "count": len(ds),
            "avg_us": round(sum(ds) / len(ds), 2),
            "p50_us": round(pct_val(ds, 50), 2),
            "cpu_count": len(ctx_cpu_durs.get(k, [])),
            "cpu_ms": round(sum(ctx_cpu_durs.get(k, [])) / 1000.0, 3),
        }

    return {
        "trace_file": str(path),
        "window_ms": round(window_us / 1000.0, 3),
        "gpu_busy_ms": round(busy_us / 1000.0, 3),
        "gpu_busy_pct": round(100.0 * busy_us / window_us, 2) if window_us > 0 else 0.0,
        "gpu_idle_ms": round(idle_us / 1000.0, 3),
        "gpu_idle_pct": round(100.0 * idle_us / window_us, 2) if window_us > 0 else 0.0,
        "sum_kernel_ms": round(sum_kernel_ms, 3),
        "overlap_ratio": round(sum_kernel_ms / (busy_us / 1000.0), 3) if busy_us > 0 else 0.0,
        "total_kernel_count": int(sum(cat_cnt.values())),
        "cuda_graph_launches": int(cuda_graph_launches),
        "cuda_graph_cpu_launch_ms": round(cuda_graph_cpu_us / 1000.0, 3),
        "categories": categories,
        "streams": streams_sorted[:20],
        "top_kernels": top_kernels,
        "top_cuda_runtime": top_cuda_runtime,
        "top_cpu_ops": top_cpu_ops,
        "top_user_annotations": top_user_annotations,
        "top_idle_gaps_gt50us": gaps[:20],
        "top_idle_gap_pairs": top_gap_pairs,
        "contexts": contexts,
    }


def parse_nsys_csv(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.exists():
        return []
    rows = []
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= 40:
                break
            rows.append(dict(row))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--nsys-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    files = sorted(args.trace_dir.glob("*.pt.trace.json.gz"))
    if not files:
        raise SystemExit(f"No traces found in {args.trace_dir}")

    by_rank_ts: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for f in files:
        m = re.match(r"^(dp\d+)_.*\.(\d+)\.pt\.trace\.json\.gz$", f.name)
        if not m:
            continue
        by_rank_ts[m.group(1)].append((int(m.group(2)), f))

    captures: dict[str, dict[str, Any]] = {}
    for dp in sorted(by_rank_ts):
        items = sorted(by_rank_ts[dp], key=lambda x: x[0])
        for idx, (_, path) in enumerate(items, start=1):
            cap_key = f"capture_{idx}"
            captures.setdefault(cap_key, {})[dp] = analyze_rank_trace(path)

    # Aggregate latest capture across ranks
    latest_key = sorted(captures.keys())[-1]
    agg_cat_ms: dict[str, float] = defaultdict(float)
    agg_cat_cnt: dict[str, int] = defaultdict(int)
    agg_kern_ms: dict[str, float] = defaultdict(float)
    agg_kern_cnt: dict[str, int] = defaultdict(int)
    agg_kern_cat: dict[str, str] = {}
    busy_pcts = []
    overlap_ratios = []
    for dp, r in captures[latest_key].items():
        busy_pcts.append(r["gpu_busy_pct"])
        overlap_ratios.append(r["overlap_ratio"])
        for c, cv in r["categories"].items():
            agg_cat_ms[c] += cv["ms"]
            agg_cat_cnt[c] += cv["count"]
        for k in r["top_kernels"]:
            agg_kern_ms[k["name"]] += k["ms"]
            agg_kern_cnt[k["name"]] += k["count"]
            agg_kern_cat[k["name"]] = k["category"]

    tot_agg_ms = sum(agg_cat_ms.values())
    agg_categories = {
        c: {
            "ms_sum_4ranks": round(agg_cat_ms[c], 3),
            "pct": round(100.0 * agg_cat_ms[c] / tot_agg_ms, 2) if tot_agg_ms > 0 else 0.0,
            "count_4ranks": agg_cat_cnt[c],
        }
        for c in CATEGORIES_ORDER
        if agg_cat_cnt.get(c, 0) > 0
    }

    nsys_summary = {}
    if args.nsys_dir and args.nsys_dir.exists():
        for csv_f in sorted(args.nsys_dir.glob("*.csv")):
            nsys_summary[csv_f.stem] = parse_nsys_csv(csv_f)

    payload = {
        "latest_capture": latest_key,
        "rank_summary": {
            "dp_busy_pct": {dp: r["gpu_busy_pct"] for dp, r in sorted(captures[latest_key].items())},
            "mean_gpu_busy_pct": round(statistics.mean(busy_pcts), 2) if busy_pcts else 0.0,
            "mean_overlap_ratio": round(statistics.mean(overlap_ratios), 3) if overlap_ratios else 0.0,
            "categories_4rank_agg": agg_categories,
        },
        "captures": captures,
        "nsys_csv_summaries": nsys_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    print("4-rank latest capture summary:")
    for c, v in agg_categories.items():
        print(f"  {c:30s} {v['pct']:6.2f}%  ({v['ms_sum_4ranks']:9.2f} ms, n={v['count_4ranks']})")
    print(f"Mean GPU busy: {payload['rank_summary']['mean_gpu_busy_pct']}%, overlap_ratio: {payload['rank_summary']['mean_overlap_ratio']}")


if __name__ == "__main__":
    main()
