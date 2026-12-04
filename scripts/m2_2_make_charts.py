#!/usr/bin/env python3
"""Generate the M2.2 report charts (PNG + SVG + chart_data.json).

Run with the chart-capable interpreter, e.g.:
    .venv/agentx/bin/python scripts/m2_2_make_charts.py

Inputs are the committed, sanitized campaign records:
  experiments/m2.2/formal_comparison.json  (l4_formal_3600s)
  experiments/m2.2/budget_ledger.json
  experiments/m2.2/attempt_ledger.jsonl
  experiments/m2.2/candidate_registry.json
No raw traces or host identifiers are read.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("reports/m2.2/charts")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})
COL = {
    "ctrl": "#1f4e79",
    "cand": "#c55a11",
    "pass": "#38761d",
    "fail": "#a61c00",
    "neutral": "#7f7f7f",
    "accent": "#6a1b9a",
}

chart_data: dict = {}


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=170)
    fig.savefig(OUT / f"{name}.svg")
    plt.close(fig)


def load_formal() -> dict | None:
    p = Path("experiments/m2.2/formal_comparison.json")
    if not p.exists():
        return None
    return json.loads(p.read_text()).get("l4_formal_3600s")


def chart_formal_throughput(formal: dict) -> None:
    runs = formal["runs"]
    labels = ["R1", "R2", "R3"]
    ctrl_keys = ["B1A_r1", "B1A_r2", "B1A_r3"]
    cand_keys = ["F23_a1_r1", "F23_a1_r2", "F23_a1_r3"]
    ctrl = [runs[k]["infx_output_tput_tps"] if runs.get(k) else np.nan for k in ctrl_keys]
    cand = [runs[k]["infx_output_tput_tps"] if runs.get(k) else np.nan for k in cand_keys]
    ctrl_a = [runs[k]["aiperf_output_tput_tps"] if runs.get(k) else np.nan for k in ctrl_keys]
    cand_a = [runs[k]["aiperf_output_tput_tps"] if runs.get(k) else np.nan for k in cand_keys]

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(labels))
    w = 0.2
    ax.bar(x - 1.5 * w, ctrl, w, label="B1A InferenceX", color=COL["ctrl"], alpha=0.9)
    ax.bar(x - 0.5 * w, cand, w, label="F23_a1 InferenceX", color=COL["cand"], alpha=0.9)
    ax.bar(x + 0.5 * w, ctrl_a, w, label="B1A AIPerf", color=COL["ctrl"], alpha=0.45)
    ax.bar(x + 1.5 * w, cand_a, w, label="F23_a1 AIPerf", color=COL["cand"], alpha=0.45)
    ax.set_xticks(x, labels)
    ax.set_ylabel("output throughput (tok/s)")
    ax.set_ylim(3300, 3550)
    ax.set_title("M2.2 L4 formal 3600 s runs: B1A vs F23_a1")
    ax.legend(ncol=2, loc="upper center", frameon=False)
    save(fig, "01_formal_3600s_throughput")
    chart_data["formal_throughput"] = {
        "labels": labels,
        "b1a_infx": ctrl,
        "f23_infx": cand,
        "b1a_aiperf": ctrl_a,
        "f23_aiperf": cand_a,
    }


def chart_latency(formal: dict) -> None:
    cs = formal["controls_stats"]
    ks = formal["candidate_stats"]
    metrics = [
        ("ttft_avg_ms", "Mean TTFT", 1.0),
        ("itl_avg_ms", "Mean ITL", 1.0),
        ("tpot_avg_ms", "Mean TPOT", 1.0),
        ("itl_p99_ms", "p99 ITL", 1.0),
        ("ttft_p99_ms", "p99 TTFT", 1.0),
    ]
    names, cvals, kvals = [], [], []
    for key, label, scale in metrics:
        if cs.get(key, {}).get("mean") is None or ks.get(key, {}).get("mean") is None:
            continue
        names.append(label)
        cvals.append(cs[key]["mean"] * scale)
        kvals.append(ks[key]["mean"] * scale)

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, cvals, w, label="B1A", color=COL["ctrl"])
    ax.bar(x + w / 2, kvals, w, label="F23_a1", color=COL["cand"])
    for i, (c, k) in enumerate(zip(cvals, kvals)):
        pct = 100.0 * (k / c - 1.0)
        ax.text(i, max(c, k) * 1.02, f"{pct:+.1f}%", ha="center", fontsize=8,
                color=COL["pass"] if pct <= 0 else COL["fail"])
    ax.set_xticks(x, names, rotation=15)
    ax.set_ylabel("milliseconds (log scale)")
    ax.set_yscale("log")
    ax.set_title("Latency guardrails: means over 3 x 3600 s runs")
    ax.legend(frameon=False)
    save(fig, "02_latency_guardrails")
    chart_data["latency"] = {"metrics": names, "b1a": cvals, "f23": kvals}


def chart_trajectory(formal: dict) -> None:
    p = Path("experiments/m2.2/best_so_far.json")
    if not p.exists():
        return
    bsf = json.loads(p.read_text())
    traj = bsf.get("trajectory", [])
    # Include the formal mean as the last point if available.
    points = []
    for t in traj:
        points.append((float(t.get("gpu_hours_cumulative") or 0.0),
                       float(t.get("infx_output_tput_tps") or 0.0),
                       str(t.get("status"))))
    if formal and formal.get("candidate_stats", {}).get("infx_output_tput_tps", {}).get("mean"):
        if not any("VERIFIED_PROMOTED" in s for _, _, s in points):
            gh = 0.0
            bp = Path("experiments/m2.2/budget_ledger.json")
            if bp.exists():
                gh = float(json.loads(bp.read_text())["usage"].get("gpu_hours_used") or 0.0)
            points.append((gh, formal["candidate_stats"]["infx_output_tput_tps"]["mean"],
                           "VERIFIED_PROMOTED"))
    if not points:
        return
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.step(xs, ys, where="post", color=COL["ctrl"], linewidth=1.0, alpha=0.5)
    colors = [COL["pass"] if "VERIFIED" in s else
              (COL["fail"] if "REJECT" in s else COL["neutral"]) for s in (p[2] for p in points)]
    ax.scatter(xs, ys, c=colors, s=28, zorder=3)
    ax.axhline(3429.5661, color=COL["neutral"], linestyle=":", linewidth=1.0)
    ax.text(xs[-1], 3433, "Frozen B1A 3429.57", ha="right", va="bottom",
            fontsize=8, color=COL["neutral"])
    ax.set_xlabel("cumulative GPU-hours")
    ax.set_ylabel("best verified / provisional InfX tok/s")
    ax.set_title("Best-so-far trajectory vs GPU-hour cost")
    save(fig, "03_best_so_far_vs_gpuh")
    chart_data["trajectory"] = [
        {"gpu_hours": x, "infx_tps": y, "status": s} for x, y, s in points
    ]


def chart_pareto() -> None:
    p = Path("experiments/m2.2/formal_comparison.json")
    if not p.exists():
        return
    d = json.loads(p.read_text())
    rows = []
    for cid, c in d.get("candidates", {}).items():
        for dur in ("bench_900s", "bench_1800s"):
            b = c.get(dur)
            if not b:
                continue
            gain = b.get("delta_infx_pct_vs_matched_ctrl")
            ctl = d.get("controls", {}).get(
                "B1A_M22_900s" if dur == "bench_900s" else "B1A_M22_1800s", {})
            itl = b.get("itl_avg_ms")
            ctl_itl = ctl.get("itl_avg_ms")
            if gain is None or itl is None or ctl_itl is None:
                continue
            rows.append((cid, dur, gain, 100.0 * (itl / ctl_itl - 1.0)))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for cid, dur, gain, itl_pct in rows:
        marker = "o" if dur == "bench_900s" else "s"
        color = COL["pass"] if cid.startswith("F23") else COL["cand"]
        ax.scatter(gain, itl_pct, marker=marker, color=color, s=46, alpha=0.85)
        ax.annotate(f"{cid} {dur.replace('bench_', '')}", (gain, itl_pct),
                    textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.axhline(5.0, color=COL["fail"], linestyle="--", linewidth=1.0)
    ax.text(0.2, 5.25, "hard ITL guardrail +5%", color=COL["fail"], fontsize=8)
    ax.axhline(3.0, color=COL["neutral"], linestyle=":", linewidth=1.0)
    ax.text(0.2, 3.25, "desired +3%", color=COL["neutral"], fontsize=8)
    ax.set_xlabel("InfX throughput gain vs matched control (%)")
    ax.set_ylabel("mean ITL regression (%)")
    ax.set_title("Framework candidate Pareto screen (900 s circles, 1800 s squares)")
    save(fig, "04_candidate_pareto")
    chart_data["pareto"] = [
        {"candidate": c, "duration": d, "gain_pct": g, "itl_pct": i} for c, d, g, i in rows
    ]


def chart_kernel_gate() -> None:
    p = Path("experiments/m2.2/candidate_registry.json")
    if not p.exists():
        return
    reg = json.loads(p.read_text())
    labels, vals = [], []
    for c in reg["candidates"]:
        if c["category"] != "kernel":
            continue
        for a in c.get("attempts", []):
            md = a.get("microbench_delta_pct") or {}
            if not md:
                continue
            # Best (least negative) reported delta for the attempt.
            best = max(md.values())
            labels.append(f"{c['candidate_id']}_a{a['attempt_no']}")
            vals.append(best)
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.bar(labels, vals, color=[COL["pass"] if v >= 2.0 else COL["fail"] for v in vals])
    ax.axhline(2.0, color=COL["neutral"], linestyle="--", linewidth=1.0)
    ax.text(len(labels) - 0.5, 2.15, "2% serving promotion gate", ha="right",
            fontsize=8, color=COL["neutral"])
    ax.set_ylabel("best isolated microbenchmark gain (%)")
    ax.set_title("Kernel candidates vs the 2% E2E promotion gate")
    ax.tick_params(axis="x", rotation=15)
    save(fig, "05_kernel_microbench_gate")
    chart_data["kernel_gate"] = {"labels": labels, "best_gain_pct": vals}


def chart_resources() -> None:
    p = Path("experiments/m2.2/budget_ledger.json")
    if not p.exists():
        return
    u = json.loads(p.read_text())["usage"]
    by = u.get("gpu_hours_by_phase", {})
    if not by:
        return
    labels = list(by.keys())
    vals = [float(by[k]) for k in labels]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(labels, vals, color=[COL["ctrl"], COL["neutral"], COL["cand"], COL["accent"]])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.4, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylabel("GPU-hours")
    ax.set_title(f"M2.2 GPU-hours by phase (total {u.get('gpu_hours_used', 0):.2f} of 120 preferred)")
    ax.tick_params(axis="x", rotation=12)
    save(fig, "06_gpu_hours_by_phase")
    chart_data["resources"] = {"by_phase": by, "total": u.get("gpu_hours_used")}


def chart_rank_steps() -> None:
    p = Path("profiles/m2.2/aligned_step_inventory.json")
    if not p.exists():
        return
    d = json.loads(p.read_text())
    hist = d.get("active_ranks_per_step_histogram") or {}
    dummy = d.get("executed_vs_dummy_by_rank") or {}
    if not hist or not dummy:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    hx = [int(k) for k in hist]
    hy = [int(hist[k]) for k in hist]
    total = sum(hy)
    ax1.bar([str(x) for x in hx], hy, color=[COL["pass"] if x == 4 else COL["fail"] for x in hx])
    for i, v in enumerate(hy):
        ax1.text(i, v * 1.02, f"{100.0 * v / total:.1f}%", ha="center", fontsize=8)
    ax1.set_xlabel("active DP ranks in a step")
    ax1.set_ylabel("step cycles")
    ax1.set_title(f"Active ranks per step ({total:,} cycles)")
    ranks = list(dummy)
    vals = [dummy[r]["dummy_pct"] for r in ranks]
    ax2.bar(ranks, vals, color=COL["cand"])
    for i, v in enumerate(vals):
        ax2.text(i, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8)
    ax2.set_ylim(0, max(vals) * 1.18)
    ax2.set_ylabel("dummy-batch share (%)")
    ax2.set_title("Per-rank dummy-step share")
    save(fig, "07_rank_dummy_steps")
    chart_data["rank_steps"] = {"active_ranks_histogram": hist, "dummy_pct_by_rank": dummy}


def chart_kernel_decomposition() -> None:
    p = Path("profiles/m2.2/critical_path_budget.json")
    if not p.exists():
        return
    d = json.loads(p.read_text())
    w = d.get("windows", {}).get("M2.2_C1_steady", {})
    cats = w.get("dp0_kernel_categories_ms") or {}
    wall = w.get("clock_alignment", {}).get("common_window_ms")
    if not cats or not wall:
        return
    labels = list(cats)
    vals = [float(cats[k]) for k in labels]
    pct = [100.0 * v / wall for v in vals]
    order = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)
    labels = [labels[i] for i in order]
    vals = [vals[i] for i in order]
    pct = [pct[i] for i in order]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.barh(labels, vals, color=COL["ctrl"])
    for i, (v, pc) in enumerate(zip(vals, pct)):
        ax.text(v + 15, i, f"{v:.0f} ms ({pc:.1f}%)", va="center", fontsize=8)
    ax.set_xlabel("dp0 gross kernel time in the 4.02 s steady window (ms)")
    ax.set_title("Steady-state decode kernel decomposition (C1)")
    ax.invert_yaxis()
    save(fig, "08_kernel_decomposition")
    chart_data["kernel_decomposition"] = {"window_ms": wall, "categories_ms": dict(zip(labels, vals))}


def main() -> int:
    formal = load_formal()
    if formal:
        chart_formal_throughput(formal)
        chart_latency(formal)
        chart_trajectory(formal)
    chart_pareto()
    chart_kernel_gate()
    chart_resources()
    chart_rank_steps()
    chart_kernel_decomposition()
    (OUT / "chart_data.json").write_text(json.dumps(chart_data, indent=2) + "\n")
    print(f"wrote {len(list(OUT.glob('*.png')))} PNG and {len(list(OUT.glob('*.svg')))} SVG charts to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
