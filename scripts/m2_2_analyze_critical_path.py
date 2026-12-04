#!/usr/bin/env python3
"""
scripts/m2_2_analyze_critical_path.py — 4-Rank Cross-DP Critical-Path & MoE Alignment Analyzer.

Aligns Kineto traces across dp0..dp3 using their shared host monotonic time origin
(baseTimeNanoseconds + ts_us) and correlates cross-rank MoE NVLink barrier waits,
prefill/decode step overlap, CUDA Graph launch overlap, and m2_2_step_probe logs.
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_kineto_raw(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    i = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[i], 3)


def merge_intervals(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    tot = 0.0
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            tot += ce - cs
            cs, ce = s, e
    tot += ce - cs
    return tot


def analyze_4rank_kineto(trace_files: dict[int, Path], out_json: Path | None = None) -> dict[str, Any]:
    """Align 4 DP rank Kineto traces on common host-monotonic microseconds."""
    per_rank_summary: dict[str, Any] = {}
    moe_events: dict[int, list[tuple[float, float, float, str]]] = {}
    gpu_busy_intervals: dict[int, list[tuple[float, float]]] = {}
    cgl_overlap_stats: dict[int, dict[str, Any]] = {}
    base_ns_set: set[int] = set()

    for dp in sorted(trace_files):
        raw = load_kineto_raw(trace_files[dp])
        base_ns = int(raw.get("baseTimeNanoseconds") or 0)
        base_ns_set.add(base_ns)
        base_us = base_ns / 1000.0
        evs = raw.get("traceEvents", [])

        g_ivs: list[tuple[float, float]] = []
        moes: list[tuple[float, float, float, str]] = []
        cgls: list[tuple[float, float]] = []
        cat_us: dict[str, float] = defaultdict(float)
        ctx_durs: dict[str, list[float]] = defaultdict(list)

        for ev in evs:
            if ev.get("ph") != "X":
                continue
            ts = float(ev.get("ts") or 0.0) + base_us
            dur = float(ev.get("dur") or 0.0)
            cat = str(ev.get("cat") or "").lower()
            name = str(ev.get("name") or "")

            if cat in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_kernel"):
                g_ivs.append((ts, ts + dur))
                if "mega_moe" in name:
                    moes.append((ts, ts + dur, dur, name))
                    cat_us["mega_moe"] += dur
                elif "mhc" in name:
                    cat_us["mhc"] += dur
                elif "fwd_kernel" in name or "mla" in name:
                    cat_us["mla"] += dur
                elif "gemm" in name or "nvjet" in name or "warpsplitk" in name.lower() or "mega_gate" in name:
                    cat_us["dense_gemm"] += dur
                else:
                    cat_us["other"] += dur
            elif cat == "cuda_runtime" and "cudagraphlaunch" in name.lower():
                cgls.append((ts, ts + dur))
            elif cat == "gpu_user_annotation" and name.startswith("execute_"):
                ctx_durs[name].append(dur)

        g_ivs_sorted = sorted(g_ivs)
        gpu_busy_intervals[dp] = g_ivs_sorted
        moes.sort(key=lambda x: x[0])
        moe_events[dp] = moes

        w0 = g_ivs_sorted[0][0] if g_ivs_sorted else 0.0
        w1 = max(e for _, e in g_ivs_sorted) if g_ivs_sorted else 0.0
        busy_us = merge_intervals(list(g_ivs_sorted))

        # Check whether GPU is already busy during each cudaGraphLaunch CPU interval
        # Merge GPU intervals first so binary search / pointer sweep is O(N)
        merged_g: list[tuple[float, float]] = []
        for s, e in g_ivs_sorted:
            if merged_g and s <= merged_g[-1][1]:
                if e > merged_g[-1][1]:
                    merged_g[-1] = (merged_g[-1][0], e)
            else:
                merged_g.append((s, e))

        cgls.sort()
        cgl_total_us = sum(e - s for s, e in cgls)
        cgl_exposed_idle_us = 0.0
        gi = 0
        for cs, ce in cgls:
            while gi < len(merged_g) and merged_g[gi][1] <= cs:
                gi += 1
            # Compute intersection of [cs, ce] with merged_g
            cur = cs
            k = gi
            busy_during_cgl = 0.0
            while k < len(merged_g) and merged_g[k][0] < ce:
                os_t = max(cur, merged_g[k][0])
                oe_t = min(ce, merged_g[k][1])
                if oe_t > os_t:
                    busy_during_cgl += oe_t - os_t
                k += 1
            cgl_exposed_idle_us += max(0.0, (ce - cs) - busy_during_cgl)

        cgl_overlap_stats[dp] = {
            "count": len(cgls),
            "cpu_total_ms": round(cgl_total_us / 1000.0, 3),
            "gpu_idle_during_cgl_ms": round(cgl_exposed_idle_us / 1000.0, 3),
            "overlapped_pct": round(100.0 * (1.0 - cgl_exposed_idle_us / max(1e-6, cgl_total_us)), 2),
        }

        per_rank_summary[f"dp{dp}"] = {
            "window_start_us": round(w0, 1),
            "window_end_us": round(w1, 1),
            "window_ms": round((w1 - w0) / 1000.0, 3),
            "gpu_busy_ms": round(busy_us / 1000.0, 3),
            "gpu_idle_ms": round(max(0.0, (w1 - w0) - busy_us) / 1000.0, 3),
            "moe_count": len(moes),
            "moe_total_ms": round(cat_us["mega_moe"] / 1000.0, 3),
            "categories_ms": {k: round(v / 1000.0, 3) for k, v in cat_us.items()},
            "cuda_graph_launch": cgl_overlap_stats[dp],
            "top_contexts": {
                k: {"count": len(v), "total_ms": round(sum(v) / 1000.0, 3), "avg_us": round(statistics.mean(v), 2)}
                for k, v in sorted(ctx_durs.items(), key=lambda kv: sum(kv[1]), reverse=True)[:10]
            },
        }

    # Align common active window across all 4 ranks
    common_start = max(per_rank_summary[f"dp{dp}"]["window_start_us"] for dp in sorted(trace_files))
    common_end = min(per_rank_summary[f"dp{dp}"]["window_end_us"] for dp in sorted(trace_files))
    common_ms = max(0.0, (common_end - common_start) / 1000.0)

    # Pair lockstep MoE kernels across all 4 ranks inside [common_start, common_end]
    # Because MoE layers execute in lockstep across all 4 ranks (NVLink barrier inside every call),
    # find overlapping clusters: take dp0 MoE events in [common_start, common_end] and match
    # overlapping MoE events on dp1..dp3 (e_r > s_0 and s_r < e_0).
    in_win: dict[int, list[tuple[float, float, float, str]]] = {
        dp: [m for m in moe_events[dp] if m[1] >= common_start and m[0] <= common_end]
        for dp in sorted(trace_files)
    }

    # Pointer-based 4-way overlap matching
    idxs = {dp: 0 for dp in sorted(trace_files)}
    paired_layers: list[dict[str, Any]] = []
    anchor = sorted(trace_files)[0]
    peers = [dp for dp in sorted(trace_files) if dp != anchor]

    for s0, e0, d0, nm0 in in_win[anchor]:
        matches = {anchor: (s0, e0, d0, nm0)}
        ok = True
        for p in peers:
            lst = in_win[p]
            while idxs[p] < len(lst) and lst[idxs[p]][1] <= s0:
                idxs[p] += 1
            # Scan small window for overlapping MoE event
            j = idxs[p]
            found = None
            while j < len(lst) and lst[j][0] < e0:
                # Must share significant time overlap (all ranks hit NVLink barrier inside kernel)
                if min(e0, lst[j][1]) > max(s0, lst[j][0]):
                    found = lst[j]
                    break
                j += 1
            if found is None:
                ok = False
                break
            matches[p] = found
            idxs[p] = j + 1
        if ok:
            enters = {dp: matches[dp][0] for dp in matches}
            exits = {dp: matches[dp][1] for dp in matches}
            max_enter = max(enters.values())
            min_enter = min(enters.values())
            max_exit = max(exits.values())
            # Rank that arrived LAST (max_enter) determines when NVLink barrier releases!
            late_rank = max(enters, key=lambda r: enters[r])
            skew_us = max_enter - min_enter
            # Wait per rank = max_enter - enters[r]
            waits_us = {r: max(0.0, max_enter - enters[r]) for r in enters}
            # Critical-path post-arrival execution (after all ranks arrived)
            post_arrival_us = max(0.0, max_exit - max_enter)
            paired_layers.append({
                "max_enter": max_enter,
                "skew_us": skew_us,
                "late_rank": late_rank,
                "late_rank_dur_us": matches[late_rank][2],
                "post_arrival_us": post_arrival_us,
                "mean_wait_us": sum(waits_us.values()) / len(waits_us),
                "waits_us": waits_us,
                "durs_us": {r: matches[r][2] for r in matches},
            })

    # Compute wall-clock critical-path decomposition over the common 4-rank window
    skews = sorted(x["skew_us"] for x in paired_layers)
    post_arrs = sorted(x["post_arrival_us"] for x in paired_layers)
    late_counts = Counter(x["late_rank"] for x in paired_layers)
    total_wall_skew_ms = sum(x["skew_us"] for x in paired_layers) / 1000.0
    total_post_arrival_ms = sum(x["post_arrival_us"] for x in paired_layers) / 1000.0
    total_wait_sum_4rank_ms = sum(sum(x["waits_us"].values()) for x in paired_layers) / 1000.0
    per_rank_wait_ms = {
        f"dp{r}": round(sum(x["waits_us"][r] for x in paired_layers) / 1000.0, 3)
        for r in sorted(trace_files)
    }
    # Skew buckets
    gt500 = [x for x in paired_layers if x["skew_us"] > 500.0]
    gt5000 = [x for x in paired_layers if x["skew_us"] > 5000.0]

    # Non-overlapping 4-rank union busy time across common window
    all_gpu_ivs = [iv for dp in sorted(trace_files) for iv in gpu_busy_intervals[dp] if iv[1] >= common_start and iv[0] <= common_end]
    union_busy_ms = merge_intervals([(max(common_start, s), min(common_end, e)) for s, e in all_gpu_ivs]) / 1000.0

    result = {
        "schema_version": 2,
        "clock_alignment": {
            "unique_baseTimeNanoseconds": sorted(base_ns_set),
            "common_clock_verified": len(base_ns_set) == 1 and 0 not in base_ns_set,
            "common_window_ms": round(common_ms, 3),
            "union_any_gpu_busy_ms": round(union_busy_ms, 3),
            "all_gpu_idle_ms": round(max(0.0, common_ms - union_busy_ms), 3),
        },
        "per_rank": per_rank_summary,
        "aligned_moe_critical_path": {
            "paired_moe_events": len(paired_layers),
            "unpaired_counts_in_common_window": {f"dp{dp}": len(in_win[dp]) - len(paired_layers) for dp in sorted(trace_files)},
            "late_rank_counts": {f"dp{k}": v for k, v in sorted(late_counts.items())},
            "arrival_skew_us": {
                "mean": round(statistics.mean(skews), 2) if skews else 0.0,
                "p50": pct(skews, 50),
                "p90": pct(skews, 90),
                "p95": pct(skews, 95),
                "p99": pct(skews, 99),
                "max": round(max(skews), 2) if skews else 0.0,
            },
            "post_arrival_exec_us": {
                "mean": round(statistics.mean(post_arrs), 2) if post_arrs else 0.0,
                "p50": pct(post_arrs, 50),
                "p90": pct(post_arrs, 90),
                "p99": pct(post_arrs, 99),
                "max": round(max(post_arrs), 2) if post_arrs else 0.0,
            },
            "wall_clock_attribution_ms": {
                "common_window_wall_ms": round(common_ms, 3),
                "sum_max_arrival_skew_ms": round(total_wall_skew_ms, 3),
                "sum_max_arrival_skew_pct_of_wall": round(100.0 * total_wall_skew_ms / max(1e-6, common_ms), 2),
                "sum_post_arrival_moe_ms": round(total_post_arrival_ms, 3),
                "sum_post_arrival_moe_pct_of_wall": round(100.0 * total_post_arrival_ms / max(1e-6, common_ms), 2),
                "four_rank_sum_wait_ms": round(total_wait_sum_4rank_ms, 3),
                "per_rank_remote_arrival_wait_ms": per_rank_wait_ms,
                "skew_gt_500us_events": len(gt500),
                "skew_gt_500us_late_ranks": dict(Counter(f"dp{x['late_rank']}" for x in gt500)),
                "skew_gt_500us_wall_ms": round(sum(x["skew_us"] for x in gt500) / 1000.0, 3),
                "skew_gt_5000us_events": len(gt5000),
                "skew_gt_5000us_wall_ms": round(sum(x["skew_us"] for x in gt5000) / 1000.0, 3),
            },
        },
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def analyze_step_probe(probe_dir: Path) -> dict[str, Any]:
    """Analyze m2_2_step_probe.py JSONLs across dp0..dp3."""
    sched_by_rank: dict[int, list[dict[str, Any]]] = defaultdict(list)
    dp_step_by_rank: dict[int, list[dict[str, Any]]] = defaultdict(list)
    moe_records: list[dict[str, Any]] = []

    for fp in sorted(probe_dir.glob("sched_*.jsonl")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("dp_rank") is not None and int(r["dp_rank"]) >= 0:
                    sched_by_rank[int(r["dp_rank"])].append(r)

    for fp in sorted(probe_dir.glob("exec_*.jsonl")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("kind") == "dp_step" and r.get("dp_rank") is not None and int(r["dp_rank"]) >= 0:
                    dp_step_by_rank[int(r["dp_rank"])].append(r)

    for fp in sorted(probe_dir.glob("moe_*.jsonl")):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                moe_records.append(json.loads(line))

    # Align dp_step by (wave, step_counter)
    steps_index: dict[tuple[int, int], dict[int, dict[str, Any]]] = defaultdict(dict)
    for r_id, rows in dp_step_by_rank.items():
        for r in rows:
            if r["executed"]:
                steps_index[(int(r["wave"]), int(r["step_counter"]))][r_id] = r

    # Align scheduler steps by (dp_rank, step) -> correlate with dp_step using timestamp proximity or step
    sched_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    for r_id, rows in sched_by_rank.items():
        for r in rows:
            sched_by_key[(r_id, int(r["step"]))] = r

    full_4rank_steps = [kv for kv in steps_index.items() if len(kv[1]) == 4]
    step_wall_max = []
    step_wall_min = []
    step_skew_ms = []
    asymmetric_prefill_decode_steps = 0
    large_prefill_gt4096_while_peer_decodes = 0
    prefill_tok_hist = Counter()

    for r_id, rows in sched_by_rank.items():
        for r in rows:
            pt = int(r["prefill_toks"])
            if pt > 0:
                if pt <= 1024:
                    prefill_tok_hist["1..1024"] += 1
                elif pt <= 3072:
                    prefill_tok_hist["1025..3072"] += 1
                elif pt <= 8192:
                    prefill_tok_hist["3073..8192"] += 1
                elif pt <= 16384:
                    prefill_tok_hist["8193..16384"] += 1
                else:
                    prefill_tok_hist["16385..32768"] += 1

    # Match each 4-rank dp_step with nearest-preceding sched record on each rank
    sched_ptr = {r_id: 0 for r_id in sched_by_rank}
    sched_sorted = {r_id: sorted(rows, key=lambda x: x["t0_ns"]) for r_id, rows in sched_by_rank.items()}

    peer_decode_slowdowns: list[dict[str, Any]] = []
    for (_wave, _sc), rmap in sorted(full_4rank_steps):
        walls = [rmap[r]["wall_ms"] for r in range(4)]
        t1s = [rmap[r]["t1_ns"] for r in range(4)]
        t0s = [rmap[r]["t0_ns"] for r in range(4)]
        max_w = max(walls)
        min_w = min(walls)
        step_wall_max.append(max_w)
        step_wall_min.append(min_w)
        step_skew_ms.append((max(t1s) - min(t0s)) / 1e6 - min_w)

        # Look up matching sched records
        rank_sched = {}
        for r in range(4):
            lst = sched_sorted.get(r, [])
            while sched_ptr[r] + 1 < len(lst) and lst[sched_ptr[r] + 1]["t0_ns"] <= rmap[r]["t0_ns"] + 500_000:
                sched_ptr[r] += 1
            if lst and abs(lst[sched_ptr[r]]["t0_ns"] - rmap[r]["t0_ns"]) <= 5_000_000:
                rank_sched[r] = lst[sched_ptr[r]]
        if len(rank_sched) == 4:
            max_pt = max(rank_sched[r]["prefill_toks"] for r in range(4))
            any_pure_decode = any(rank_sched[r]["prefill_toks"] == 0 and rank_sched[r]["n_decode"] > 0 for r in range(4))
            if max_pt > 0 and any_pure_decode:
                asymmetric_prefill_decode_steps += 1
                if max_pt > 4096:
                    large_prefill_gt4096_while_peer_decodes += 1
                    peer_decode_slowdowns.append({
                        "max_prefill_toks": max_pt,
                        "max_wall_ms": max_w,
                        "per_rank_prefill_toks": [rank_sched[r]["prefill_toks"] for r in range(4)],
                        "per_rank_decode_reqs": [rank_sched[r]["n_decode"] for r in range(4)],
                        "per_rank_cap_bound": [rank_sched[r]["prefill_cap_bound"] for r in range(4)],
                        "per_rank_throttle": [rank_sched[r]["throttle_arg"] for r in range(4)],
                    })

    # Expert histogram summary separated by 384E/topk6 vs 128E/topk3
    moe_summary: dict[str, Any] = {}
    for key_name, ne in [("target_384E_topk6", 384), ("draft_128E_topk3", 128)]:
        sub = [m for m in moe_records if int(m.get("num_experts", 0)) == ne]
        if sub:
            moe_summary[key_name] = {
                "samples": len(sub),
                "mean_num_tokens": round(statistics.mean(m["num_tokens"] for m in sub), 2),
                "mean_active_experts": round(statistics.mean(m["active_experts"] for m in sub), 2),
                "max_toks_single_expert_observed": max(m["max_toks_per_expert"] for m in sub),
                "mean_max_toks_per_expert": round(statistics.mean(m["max_toks_per_expert"] for m in sub), 2),
            }

    return {
        "aligned_4rank_steps": len(full_4rank_steps),
        "step_wall_max_ms": {
            "mean": round(statistics.mean(step_wall_max), 3) if step_wall_max else 0.0,
            "p50": pct(sorted(step_wall_max), 50),
            "p90": pct(sorted(step_wall_max), 90),
            "p99": pct(sorted(step_wall_max), 99),
            "max": round(max(step_wall_max), 3) if step_wall_max else 0.0,
        },
        "asymmetric_prefill_decode_steps": asymmetric_prefill_decode_steps,
        "large_prefill_gt4096_while_peer_decodes": large_prefill_gt4096_while_peer_decodes,
        "prefill_chunk_token_histogram": dict(prefill_tok_hist),
        "sample_large_prefill_asymmetry": peer_decode_slowdowns[:15],
        "expert_workload_summary": moe_summary,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--torch-prof-dir", type=Path, required=True)
    p.add_argument("--capture-idx", type=int, default=-1, help="-1 for latest capture per rank, 0 for first")
    p.add_argument("--step-probe-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    trace_files: dict[int, Path] = {}
    for dp in range(4):
        files = sorted(args.torch_prof_dir.glob(f"dp{dp}_*.pt.trace.json*"))
        if not files:
            raise SystemExit(f"Missing Kineto trace for dp{dp} in {args.torch_prof_dir}")
        trace_files[dp] = files[args.capture_idx]

    res = analyze_4rank_kineto(trace_files)
    if args.step_probe_dir and args.step_probe_dir.exists():
        res["step_probe_analysis"] = analyze_step_probe(args.step_probe_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "clock_alignment": res["clock_alignment"],
        "aligned_moe_critical_path": res["aligned_moe_critical_path"],
        "cgl_dp0": res["per_rank"]["dp0"]["cuda_graph_launch"],
        "step_probe_keys": list(res.get("step_probe_analysis", {}).keys()),
    }, indent=2))


if __name__ == "__main__":
    main()
