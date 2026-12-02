#!/usr/bin/env python3
"""Exact 10-category 100%-attribution PyTorch/Kineto trace analyzer for M1.1 vs M1 comparison."""
from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_trace(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("traceEvents", [])
    return data if isinstance(data, list) else []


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


def classify_kernel_detailed(name: str) -> str:
    lo = name.lower()
    # 1. MoE Mega GEMM
    if "mega_moe" in lo or "fp8_fp4_mega_moe" in lo or "grouped_gemm" in lo:
        return "moe_mega_gemm"
    # 2. Sparse MLA Attention (check BEFORE norm_rope_quant because name has fused_norm_rope_attn_rope_cast_fwd)
    if (
        "core_attn" in lo
        or "flashmla" in lo
        or "sparse_mla" in lo
        or "fmha" in lo
        or "fwd_kernel" in lo and "attn" in lo
    ):
        return "sparse_mla_attention"
    # 3. mHC Hyper-Connection
    if "mhc" in lo or "hc_prenorm" in lo:
        return "mhc_hyper_connection"
    # 4. Sparse Indexer & Top-K (before norm_rope_quant / gemm because indexer_k_norm_rope_quant / mqa_logits)
    if (
        "dsv4_topk" in lo
        or "deep_select" in lo
        or "indexer" in lo
        or "sparse_mqa_logits" in lo
        or "rope_quant_insert_nvfp4" in lo
        or "compute_global_topk" in lo
        or "topk" in lo and "prepare" not in lo
    ):
        return "sparse_indexer_and_topk"
    # 5. Dense Linear GEMM & Gate (FlashInfer, DeepGEMM 1d1d, cuBLAS nvjet, CuTeDSL, mega_gate)
    if (
        "gemm" in lo
        or "nvjet" in lo
        or "cutlass" in lo
        or "cublas" in lo
        or "cute_dsl" in lo
        or "mega_gate" in lo
        or "blockscaled" in lo
    ):
        return "dense_linear_gemm_and_gate"
    # 6. Engram Memory
    if "engram" in lo:
        return "engram_memory"
    # 7. Speculative & Sampling
    if (
        "_rejection_kernel" in lo
        or "_expand_candidates" in lo
        or "gumbel" in lo
        or "_resample" in lo
        or "speculative" in lo
        or "prepare_dflash" in lo and False
    ):
        return "speculative_and_sampling"
    # 8. Norm, RoPE & Quantization
    if (
        "rmsnorm" in lo
        or "rms_norm" in lo
        or "qnormrope" in lo
        or "kv_norm_quant" in lo
        or "mxfp8_quant" in lo
        or "rotary" in lo
        or ("norm" in lo and ("quant" in lo or "rope" in lo or "fused" in lo))
        or "quantize" in lo
    ):
        return "norm_rope_quant"
    # 9. PyTorch Elementwise & Memory Ops
    if "at::native" in name and "indexselect" not in lo and "vectorized_gather" not in lo:
        return "pytorch_elementwise_mem_ops"
    if "nccl" in lo or "allreduce" in lo or "allgather" in lo or "reducescatter" in lo or "memcpy" in lo or "memset" in lo:
        if "memcpy32_post" in lo:
            return "other"
        return "communication_or_memcpy" if "nccl" in lo or "allreduce" in lo else "pytorch_elementwise_mem_ops"
    return "other"


CATEGORIES_ORDER = [
    "moe_mega_gemm",
    "dense_linear_gemm_and_gate",
    "mhc_hyper_connection",
    "sparse_mla_attention",
    "norm_rope_quant",
    "sparse_indexer_and_topk",
    "other",
    "pytorch_elementwise_mem_ops",
    "speculative_and_sampling",
    "engram_memory",
    "communication_or_memcpy",
]


def analyze_trace(path: Path) -> dict[str, Any]:
    events = load_trace(path)
    cat_ms: dict[str, float] = defaultdict(float)
    cat_cnt: dict[str, int] = defaultdict(int)
    kern_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0})
    other_stats: dict[str, dict[str, Any]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0})
    cpu_sync: dict[str, dict[str, Any]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0})
    top_contexts: dict[str, dict[str, Any]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0})
    gpu_intervals: list[tuple[float, float]] = []
    cuda_graph_launches = 0
    cuda_graph_cpu_us = 0.0

    for ev in events:
        if ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur") or 0.0)
        ts = float(ev.get("ts") or 0.0)
        cat = str(ev.get("cat") or "").lower()
        name = str(ev.get("name") or "")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_kernel"):
            gpu_intervals.append((ts, ts + dur))
            kcat = classify_kernel_detailed(name)
            cat_ms[kcat] += dur / 1000.0
            cat_cnt[kcat] += 1
            kern_stats[name]["dur_us"] += dur
            kern_stats[name]["count"] += 1
            if kcat == "other":
                other_stats[name]["dur_us"] += dur
                other_stats[name]["count"] += 1
        elif cat == "gpu_user_annotation":
            if name.startswith("execute_"):
                top_contexts[name]["dur_us"] += dur
                top_contexts[name]["count"] += 1
        elif cat in ("cuda_runtime", "cpu_op", "user_annotation", "runtime"):
            lo = name.lower()
            if "cudagraphlaunch" in lo or "graphlaunch" in lo:
                cuda_graph_launches += 1
                cuda_graph_cpu_us += dur
            if "synchronize" in lo or name.startswith("aten::"):
                cpu_sync[name]["dur_us"] += dur
                cpu_sync[name]["count"] += 1

    window_us = (max(e for _, e in gpu_intervals) - min(s for s, _ in gpu_intervals)) if gpu_intervals else 0.0
    busy_us = merge_intervals(gpu_intervals)
    idle_us = max(0.0, window_us - busy_us)
    sum_kernel_ms = sum(cat_ms.values())

    categories = {}
    for c in CATEGORIES_ORDER:
        if cat_cnt.get(c, 0) > 0 or c != "communication_or_memcpy":
            ms = cat_ms.get(c, 0.0)
            categories[c] = {
                "ms": round(ms, 3),
                "pct": round(100.0 * ms / sum_kernel_ms, 2) if sum_kernel_ms > 0 else 0.0,
                "count": int(cat_cnt.get(c, 0)),
            }

    top_kernels = sorted(
        (
            {
                "name": k,
                "category": classify_kernel_detailed(k),
                "ms": round(v["dur_us"] / 1000.0, 3),
                "pct": round(100.0 * (v["dur_us"] / 1000.0) / sum_kernel_ms, 2) if sum_kernel_ms > 0 else 0.0,
                "count": int(v["count"]),
                "avg_us": round(v["dur_us"] / max(1, v["count"]), 2),
            }
            for k, v in kern_stats.items()
        ),
        key=lambda x: x["ms"],
        reverse=True,
    )[:25]

    sync_ev_us = sum(v["dur_us"] for k, v in cpu_sync.items() if "synchronize" in k.lower())
    sync_ev_cnt = sum(v["count"] for k, v in cpu_sync.items() if "synchronize" in k.lower())

    return {
        "trace_file": str(path),
        "window_ms": round(window_us / 1000.0, 3),
        "gpu_busy_ms": round(busy_us / 1000.0, 3),
        "gpu_busy_pct": round(100.0 * busy_us / window_us, 2) if window_us > 0 else 0.0,
        "gpu_idle_ms": round(idle_us / 1000.0, 3),
        "sum_kernel_ms": round(sum_kernel_ms, 3),
        "overlap_ratio": round(sum_kernel_ms / (busy_us / 1000.0), 3) if busy_us > 0 else 0.0,
        "total_kernel_count": int(sum(cat_cnt.values())),
        "cuda_graph_launches": int(cuda_graph_launches),
        "cuda_graph_cpu_launch_ms": round(cuda_graph_cpu_us / 1000.0, 3),
        "cuda_synchronize_cpu_ms": round(sync_ev_us / 1000.0, 3),
        "cuda_synchronize_calls": int(sync_ev_cnt),
        "categories": categories,
        "top_kernels": top_kernels,
        "top_contexts": {
            k: {"ms": round(v["dur_us"] / 1000.0, 3), "count": int(v["count"])}
            for k, v in sorted(top_contexts.items(), key=lambda kv: kv[1]["dur_us"], reverse=True)[:10]
        },
        "_other_raw": other_stats,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--trace-dir", type=Path, default=Path("runs/m1.1/profiles/torch_prof"))
    p.add_argument("--out", type=Path, default=Path("profiles/m1.1/kineto_detailed_breakdown.json"))
    args = p.parse_args()

    files = sorted(args.trace_dir.glob("*.pt.trace.json.gz"))
    if not files:
        raise SystemExit(f"No traces found in {args.trace_dir}")

    # Group by timestamp (capture_1 vs capture_2) and dp rank
    by_rank_ts: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for f in files:
        m = re.match(r"^(dp\d+)_.*\.(\d+)\.pt\.trace\.json\.gz$", f.name)
        if not m:
            continue
        dp, ts = m.group(1), int(m.group(2))
        by_rank_ts[dp].append((ts, f))

    captures: dict[str, dict[str, Any]] = {"capture_1": {}, "capture_2": {}}
    other_agg: dict[str, dict[str, Any]] = defaultdict(lambda: {"dur_us": 0.0, "count": 0})
    for dp in sorted(by_rank_ts):
        items = sorted(by_rank_ts[dp], key=lambda x: x[0])
        for idx, (_, path) in enumerate(items[:2], start=1):
            res = analyze_trace(path)
            raw_other = res.pop("_other_raw")
            for k, v in raw_other.items():
                other_agg[k]["dur_us"] += v["dur_us"]
                other_agg[k]["count"] += v["count"]
            captures[f"capture_{idx}"][dp] = res

    top_other = sorted(
        ({"name": k, "ms": round(v["dur_us"] / 1000.0, 3), "count": int(v["count"])} for k, v in other_agg.items()),
        key=lambda x: x["ms"],
        reverse=True,
    )[:15]

    payload = {"captures": captures, "top_other_kernels_8traces": top_other}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    for cap_name, ranks in captures.items():
        print(f"=== {cap_name} ===")
        for dp, r in sorted(ranks.items()):
            print(
                f"  {dp}: window={r['window_ms']}ms busy={r['gpu_busy_ms']}ms ({r['gpu_busy_pct']}%) "
                f"idle={r['gpu_idle_ms']}ms sum_kern={r['sum_kernel_ms']}ms moe={r['categories']['moe_mega_gemm']['pct']}%"
            )


if __name__ == "__main__":
    main()
