#!/usr/bin/env python3
"""Generate all 10 M2.1 qualification charts (PNG + SVG + chart_data.json)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("reports/m2.1/charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

PALETTE = {
    "b1a": "#1f4e79",
    "ctrl": "#2e75b6",
    "k01": "#c55a11",
    "pass": "#38761d",
    "fail": "#a61c00",
    "neutral": "#7f7f7f",
    "accent": "#6a1b9a",
}


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fc = json.loads(Path("experiments/m2.1/formal_comparison.json").read_text())
    rl = json.loads(Path("experiments/m2.1/resource_ledger.json").read_text())
    bsf = json.loads(Path("experiments/m2.1/best_so_far.json").read_text())
    gsm = json.loads(Path("runs/m2.1/final_val/gsm8k_sample_diff.json").read_text())

    b1a_s = fc["frozen_b1a_3x3600"]["stats"]
    ctrl_s = fc["fresh_native_control_3x3600"]["stats"]
    k01_s = fc["k01_a1_rejected_3x3600"]["stats"]

    # ------------------------------------------------------------------
    # Chart 1: Frozen B1A vs Final (B1A Restored) & K01_a1 3x3,600s
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    labels = [
        "Frozen B1A\n(3x3,600s Ref)",
        "Fresh Native Control\n(3x3,600s)",
        "Rejected K01_a1\n(3x3,600s)",
        "Final Authoritative\n(B1A Preserved)",
    ]
    infx_means = [
        b1a_s["infx_output_tput_tps"]["mean"],
        ctrl_s["infx_output_tput_tps"]["mean"],
        k01_s["infx_output_tput_tps"]["mean"],
        b1a_s["infx_output_tput_tps"]["mean"],
    ]
    infx_stds = [
        b1a_s["infx_output_tput_tps"]["std"],
        ctrl_s["infx_output_tput_tps"]["std"],
        k01_s["infx_output_tput_tps"]["std"],
        b1a_s["infx_output_tput_tps"]["std"],
    ]
    aiperf_means = [
        b1a_s["output_tput_tps"]["mean"],
        ctrl_s["output_tput_tps"]["mean"],
        k01_s["output_tput_tps"]["mean"],
        b1a_s["output_tput_tps"]["mean"],
    ]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, infx_means, w, yerr=infx_stds, capsize=4, label="InferenceX tok/s", color=PALETTE["b1a"])
    b2 = ax.bar(x + w / 2, aiperf_means, w, label="AIPerf tok/s", color=PALETTE["ctrl"])
    ax.axhline(3772.53, color=PALETTE["accent"], linestyle="--", linewidth=1.4, label="+10% Soft Target (3,772.53)")
    ax.set_ylim(3100, 3860)
    ax.set_ylabel("Output Throughput (tok/s)")
    ax.set_title("Chart 1: Frozen B1A vs Formal 3x3,600s Runs & Final Baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 18, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    ax.legend(loc="upper left")
    save(fig, "01_b1a_vs_final_throughput")

    # ------------------------------------------------------------------
    # Chart 2: Framework & Kernel Candidate Performance Changes (900s / 1-GPU)
    # ------------------------------------------------------------------
    cand_items = [
        ("F01_a1\n(chunk)", +2.1827, PALETTE["fail"]),
        ("F01_a2\n(cadence=16)", +2.2799, PALETTE["fail"]),
        ("F01_a3\n(cadence=32)", +2.5321, PALETTE["fail"]),
        ("F02_a1\n(no overlap)", +0.3404, PALETTE["neutral"]),
        ("F02_a2\n(cap_aux)", -0.4567, PALETTE["neutral"]),
        ("F02_a3\n(cut=32)", -0.2556, PALETTE["neutral"]),
        ("F03_a1\n(buckets)", -0.1170, PALETTE["neutral"]),
        ("F04_a1*\n(host stage)", -0.5910, PALETTE["neutral"]),
        ("K01_a1\n(900s mean)", +0.6659, PALETTE["k01"]),
        ("K01_a1\n(3600s formal)", -0.0734, PALETTE["fail"]),
        ("K04_a1*\n(dflash pad)", -0.3600, PALETTE["neutral"]),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    cx = np.arange(len(cand_items))
    vals = [c[1] for c in cand_items]
    cols = [c[2] for c in cand_items]
    bars = ax.bar(cx, vals, color=cols, width=0.62)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.axhline(1.0, color=PALETTE["pass"], linestyle=":", linewidth=1.1, label="+1.0% Practical Screening Guide")
    ax.set_xticks(cx)
    ax.set_xticklabels([c[0] for c in cand_items], fontsize=8)
    ax.set_ylabel("InferenceX Throughput Delta (%)")
    ax.set_title("Chart 2: Candidate End-to-End Throughput Changes (*vs K01 900s Parent; K02/K03 Gated at 1-GPU)")
    ax.set_ylim(-1.1, 3.1)
    for bar, v in zip(bars, vals):
        y = v + (0.08 if v >= 0 else -0.16)
        ax.text(bar.get_x() + bar.get_width() / 2, y, f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    # Custom legend
    from matplotlib.patches import Patch
    handles = [
        Patch(color=PALETTE["fail"], label="Rejected (ITL >5% / Correctness / Formal Noise)"),
        Patch(color=PALETTE["neutral"], label="Rejected (Within Noise)"),
        Patch(color=PALETTE["k01"], label="Provisional 900s Mean (Later Rejected at 3,600s)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8)
    save(fig, "02_candidate_performance_changes")

    # ------------------------------------------------------------------
    # Chart 3: Verified Best-So-Far vs Attempt Index (0..12 + Phase 14)
    # ------------------------------------------------------------------
    steps = list(range(0, 14))
    x_labels = ["B1A", "F01_a1", "F01_a2", "F01_a3", "F02_a1", "F02_a2", "F02_a3", "K03_a1", "F03_a1", "K01_a1", "F04_a1", "K02_a1", "K04_a1", "Phase14"]
    verified_gain = [0.0] * len(steps)
    provisional_gain = [0.0]*9 + [0.6659]*4 + [0.0]
    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    ax.plot(steps, verified_gain, marker="o", linewidth=2.4, color=PALETTE["b1a"], label="Verified Formal Best-So-Far (B1A = 0.0%)")
    ax.plot(steps, provisional_gain, marker="s", linestyle="--", linewidth=1.8, color=PALETTE["k01"], label="Provisional 900s Trajectory (K01_a1 Reverted at Phase 14)")
    ax.set_xticks(steps)
    ax.set_xticklabels(x_labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Cumulative Verified Gain vs B1A (%)")
    ax.set_ylim(-0.2, 1.1)
    ax.set_title("Chart 3: Best-So-Far Throughput Trajectory vs Attempt Index")
    ax.legend(loc="upper left")
    save(fig, "03_best_so_far_vs_attempt")

    # ------------------------------------------------------------------
    # Chart 4: Best-So-Far vs Cumulative GPU-Hours
    # ------------------------------------------------------------------
    gpuh_pts = [0.0, 8.7797, 10.1353, 11.663, 13.0883, 14.4794, 15.8716, 15.8752, 17.6202, 20.8196, 22.2229, 22.2356, 23.6612, 47.1135]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.step(gpuh_pts, verified_gain, where="post", linewidth=2.4, color=PALETTE["b1a"], label="Verified Formal Best-So-Far (B1A)")
    ax.step(gpuh_pts, provisional_gain, where="post", linestyle="--", linewidth=1.8, color=PALETTE["k01"], label="Provisional 900s Best (Reverted at Phase 14)")
    ax.axvline(23.6612, color=PALETTE["neutral"], linestyle=":", label="Search End (23.66 GPUh)")
    ax.axvline(47.1135, color=PALETTE["pass"], linestyle="-.", label="Campaign End (47.11 / 120.0 GPUh)")
    ax.set_xlabel("Cumulative GPU-Hours (4x B200)")
    ax.set_ylabel("Cumulative Verified Gain vs B1A (%)")
    ax.set_ylim(-0.2, 1.1)
    ax.set_title("Chart 4: Verified Best-So-Far Trajectory vs Cumulative GPU-Hours")
    ax.legend(loc="upper left", fontsize=8.5)
    save(fig, "04_best_so_far_vs_gpuh")

    # ------------------------------------------------------------------
    # Chart 5: Latency Comparison (TTFT, ITL, TPOT)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.5))
    gx = np.arange(2)
    w = 0.25
    # Panel 1: Mean TTFT & P99 TTFT (in seconds for readability)
    m_b1a = [b1a_s["ttft_avg"]["mean"]/1000, b1a_s["ttft_p99"]["mean"]/1000]
    m_ctrl = [ctrl_s["ttft_avg"]["mean"]/1000, ctrl_s["ttft_p99"]["mean"]/1000]
    m_k01 = [k01_s["ttft_avg"]["mean"]/1000, k01_s["ttft_p99"]["mean"]/1000]
    ax1.bar(gx - w, m_b1a, w, label="Frozen B1A", color=PALETTE["b1a"])
    ax1.bar(gx, m_ctrl, w, label="Fresh Control", color=PALETTE["ctrl"])
    ax1.bar(gx + w, m_k01, w, label="K01_a1 (Rejected)", color=PALETTE["k01"])
    ax1.set_xticks(gx)
    ax1.set_xticklabels(["Mean TTFT", "P99 TTFT"])
    ax1.set_ylabel("Latency (seconds)")
    ax1.set_title("TTFT Comparison (3x3,600s)")
    ax1.legend(loc="upper left", fontsize=8)
    for idx, vals_g in enumerate([m_b1a, m_ctrl, m_k01]):
        off = (idx - 1) * w
        for j, v in enumerate(vals_g):
            ax1.text(j + off, v + 0.3, f"{v:.2f}s", ha="center", va="bottom", fontsize=7.5)

    # Panel 2: Mean ITL, P99 ITL, Request TPOT (ms)
    gx2 = np.arange(3)
    l_b1a = [b1a_s["itl_avg"]["mean"], b1a_s["itl_p99"]["mean"], b1a_s["tpot_mean"]["mean"]]
    l_ctrl = [ctrl_s["itl_avg"]["mean"], ctrl_s["itl_p99"]["mean"], ctrl_s["tpot_mean"]["mean"]]
    l_k01 = [k01_s["itl_avg"]["mean"], k01_s["itl_p99"]["mean"], k01_s["tpot_mean"]["mean"]]
    ax2.bar(gx2 - w, l_b1a, w, label="Frozen B1A", color=PALETTE["b1a"])
    ax2.bar(gx2, l_ctrl, w, label="Fresh Control", color=PALETTE["ctrl"])
    ax2.bar(gx2 + w, l_k01, w, label="K01_a1 (Rejected)", color=PALETTE["k01"])
    ax2.set_xticks(gx2)
    ax2.set_xticklabels(["Mean ITL", "P99 ITL", "Req TPOT"])
    ax2.set_ylabel("Latency (ms)")
    ax2.set_title("Chart 5: Decode ITL & TPOT Comparison (3x3,600s)")
    ax2.set_ylim(0, 6.2)
    for idx, vals_g in enumerate([l_b1a, l_ctrl, l_k01]):
        off = (idx - 1) * w
        for j, v in enumerate(vals_g):
            ax2.text(j + off, v + 0.08, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax2.legend(loc="upper left", fontsize=8)
    save(fig, "05_latency_comparison")

    # ------------------------------------------------------------------
    # Chart 6: Kernel-Local Speedup vs End-to-End Benefit
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    knames = ["K01_a1\n(MXFP8 WarpSplitK\nM=18/24, N=1536)", "K02_a1\n(sm100_mega_mhc\n1-GPU Gated)", "K03_a1\n(BF16 lm_head\nM>=12 Gated)", "K04_a1\n(DFlash Pad\n32768->768)"]
    local_pct = [15.32, 0.0, -79.5, 80.6]  # K03 at M=12..24 is 1.8-2.6x slower; represent speedup = (1 - 384.9/211)*100 = -82% (cap visual bar annotation)
    # Wait: use exact (base/new - 1)*100 or time reduction % cleanly!
    # Time reduction %: K01 +15.32% (6.656->5.636 us); K02 0% (not modified, already sync bound); K03 -82.4% at M=12 (210.98 vs 384.90 us); K04 +80.62% (15.872->3.076 us)
    e2e_pct = [-0.0734, 0.0, 0.0, -0.3600]
    kx = np.arange(len(knames))
    w = 0.35
    b_loc = ax.bar(kx - w/2, local_pct, w, label="Isolated 1-GPU Kernel Speedup (%)", color=PALETTE["ctrl"])
    b_e2e = ax.bar(kx + w/2, e2e_pct, w, label="4-GPU E2E InfX Delta (%)", color=PALETTE["k01"])
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(kx)
    ax.set_xticklabels(knames, fontsize=8.5)
    ax.set_ylabel("Speedup / E2E Delta (%)")
    ax.set_title("Chart 6: Kernel-Local Speedup vs Actual 4-GPU End-to-End Benefit")
    ax.set_ylim(-100, 98)
    for bar, v in zip(b_loc, local_pct):
        ax.text(bar.get_x() + bar.get_width()/2, v + (2.5 if v >= 0 else -5.5), f"{v:+.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    for idx, (bar, v) in enumerate(zip(b_e2e, e2e_pct)):
        lbl = "Gated" if idx in (1, 2) else f"{v:+.2f}%"
        ax.text(bar.get_x() + bar.get_width()/2, v + (2.5 if v >= 0 else -5.5), lbl, ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    ax.legend(loc="upper left")
    save(fig, "06_kernel_local_vs_e2e")

    # ------------------------------------------------------------------
    # Chart 7: GPU Hotspot Breakdown (10-Category Steady-State capture_2)
    # ------------------------------------------------------------------
    hotspots = [
        ("MoE Mega GEMM (sm100_fp8_fp4)", 50.29),
        ("Dense Linear GEMM & Gate", 23.11),
        ("mHC Hyper-Connection", 10.79),
        ("Sparse MLA Attention", 7.28),
        ("Norm / RoPE / Quant", 2.29),
        ("Prep / KV / Other", 2.20),
        ("Sparse Indexer & Top-K", 2.11),
        ("PyTorch Elementwise/Mem", 1.35),
        ("Speculative & Sampling", 0.37),
        ("Engram Memory", 0.20),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    hnames = [h[0] for h in reversed(hotspots)]
    hvals = [h[1] for h in reversed(hotspots)]
    bars = ax.barh(hnames, hvals, color=PALETTE["b1a"])
    bars[-2].set_color(PALETTE["k01"])  # Highlight dense linear (K01 target)
    ax.set_xlabel("Share of 4-Rank Steady-State GPU Time (%)")
    ax.set_title("Chart 7: 10-Category GPU Kernel Hotspot Breakdown (B1A Steady State, C=66)")
    ax.set_xlim(0, 58)
    for bar, v in zip(bars, hvals):
        ax.text(v + 0.6, bar.get_y() + bar.get_height()/2, f"{v:.2f}%", va="center", fontsize=8.5)
    save(fig, "07_gpu_hotspot_breakdown")

    # ------------------------------------------------------------------
    # Chart 8: Experiment Time & GPU-Hour Breakdown
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4))
    phases = ["Phase 3\nControl", "Phase 4-5\nProfiling", "Phase 7-13\nSearch", "Phase 14\nFinal Val"]
    p_gpuh = [
        rl["usage"]["gpu_hours_by_phase"]["phase3_control"],
        rl["usage"]["gpu_hours_by_phase"]["phase4_5_profiling"],
        rl["usage"]["gpu_hours_by_phase"]["phase7_9_candidates"],
        rl["usage"]["gpu_hours_by_phase"]["phase14_final_validation"],
    ]
    b_p = ax1.bar(phases, p_gpuh, color=[PALETTE["ctrl"], PALETTE["accent"], PALETTE["k01"], PALETTE["b1a"]])
    ax1.set_ylabel("GPU-Hours Consumed")
    ax1.set_title("GPU-Hours by Campaign Phase (Total 47.11 GPUh)")
    ax1.set_ylim(0, 27)
    for bar, v in zip(b_p, p_gpuh):
        ax1.text(bar.get_x() + bar.get_width()/2, v + 0.4, f"{v:.2f} GPUh\n({v/47.1135*100:.1f}%)", ha="center", va="bottom", fontsize=8)

    sd = rl["stage_durations_s"]
    stages = ["Benchmark", "Startup", "Build (0-GPU)", "Cleanup", "Correctness\n(timed)" ]
    s_vals = [sd["benchmark_s"]/3600, sd["startup_s"]/3600, sd["build_s"]/3600, sd["cleanup_s"]/3600, sd["correctness_s"]/3600]
    b_s = ax2.barh(list(reversed(stages)), list(reversed(s_vals)), color=PALETTE["ctrl"])
    ax2.set_xlabel("Cumulative Stage Time (Hours)")
    ax2.set_title("Chart 8: Recorded Host/GPU Stage Breakdown")
    ax2.set_xlim(0, 12.2)
    for bar, v in zip(b_s, reversed(s_vals)):
        ax2.text(v + 0.15, bar.get_y() + bar.get_height()/2, f"{v:.2f} h ({v*3600:.0f}s)", va="center", fontsize=8)
    save(fig, "08_experiment_time_breakdown")

    # ------------------------------------------------------------------
    # Chart 9: Correctness Comparison
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    suites = ["Functional\n(8 cases)", "Numerical Repeat\n(8 cases)", "Local Suite\n(17 cases)", "GSM8K Strict\n(n=1,319)", "GSM8K Flex\n(n=1,319)"]
    c_b1a_hist = [100.0, 100.0, 100.0, 97.4223, 97.3465]
    c_k01_p14 = [100.0, 100.0, 16/17*100.0, np.nan, np.nan]  # Not run due to local_suite abort
    c_b1a_rest = [100.0, 100.0, 16/17*100.0, gsm["strict_match"]*100.0, gsm["flexible_extract"]*100.0]
    sx = np.arange(len(suites))
    w = 0.26
    ax.bar(sx - w, c_b1a_hist, w, label="Frozen B1A (M1.1 + Phase 3)", color=PALETTE["b1a"])
    ax.bar(sx, [0 if np.isnan(v) else v for v in c_k01_p14], w, label="K01_a1 (Phase 14; GSM8K aborted at 16/17)", color=PALETTE["k01"])
    ax.bar(sx + w, c_b1a_rest, w, label="Restored B1A (Phase 14 Fallback; 1/1 lang_03 probe PASS)", color=PALETTE["pass"])
    ax.axhline(96.0, color=PALETTE["fail"], linestyle="--", linewidth=1.1, label="GSM8K Min Gate (96.0%)")
    ax.set_xticks(sx)
    ax.set_xticklabels(suites)
    ax.set_ylim(85, 103.5)
    ax.set_ylabel("Pass Rate / Accuracy (%)")
    ax.set_title("Chart 9: Correctness Suite Comparison (Block Speculative Mode)")
    for i in range(len(suites)):
        ax.text(sx[i] - w, c_b1a_hist[i] + 0.3, f"{c_b1a_hist[i]:.1f}%", ha="center", va="bottom", fontsize=7.5)
        if not np.isnan(c_k01_p14[i]):
            ax.text(sx[i], c_k01_p14[i] + 0.3, f"{c_k01_p14[i]:.1f}%", ha="center", va="bottom", fontsize=7.5)
        else:
            ax.text(sx[i], 86.2, "N/A", ha="center", va="bottom", fontsize=7.5, color=PALETTE["k01"])
        ax.text(sx[i] + w, c_b1a_rest[i] + 0.3, f"{c_b1a_rest[i]:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "09_correctness_comparison")

    # ------------------------------------------------------------------
    # Chart 10: Resource Overhead Comparison
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.8))
    groups = ["Frozen\nB1A", "Fresh\nControl", "Rejected\nK01_a1"]
    gcols = [PALETTE["b1a"], PALETTE["ctrl"], PALETTE["k01"]]
    metrics_cfg = [
        ("Peak HBM / GPU\n(MiB)", [177754, ctrl_s["hbm_peak_mib"]["max"], k01_s["hbm_peak_mib"]["max"]], (176000, 178500), "{:.0f}"),
        ("Peak Host DRAM\n(GiB)", [28.37, ctrl_s["host_dram_peak_gib"]["max"], k01_s["host_dram_peak_gib"]["max"]], (0, 34), "{:.2f}"),
        ("Mean GPU Util\n(%)", [b1a_s["gpu_util_mean_pct"]["mean"], ctrl_s["gpu_util_mean_pct"]["mean"], k01_s["gpu_util_mean_pct"]["mean"]], (85, 98), "{:.2f}%"),
        ("Mean GPU Power\n(W)", [b1a_s["gpu_power_mean_w"]["mean"], ctrl_s["gpu_power_mean_w"]["mean"], k01_s["gpu_power_mean_w"]["mean"]], (680, 745), "{:.1f}W"),
    ]
    for ax, (title, vals, ylim, fmt) in zip(axes, metrics_cfg):
        bars = ax.bar(groups, vals, color=gcols, width=0.58)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, v + (ylim[1]-ylim[0])*0.02, fmt.format(v), ha="center", va="bottom", fontsize=8)
    fig.suptitle("Chart 10: Resource & Power Overhead Comparison (3x3,600s Formal Runs)", fontsize=12, fontweight="bold")
    save(fig, "10_resource_overhead_comparison")

    chart_data = {
        "formal_comparison": {
            "frozen_b1a_infx": b1a_s["infx_output_tput_tps"],
            "fresh_ctrl_infx": ctrl_s["infx_output_tput_tps"],
            "k01_a1_infx": k01_s["infx_output_tput_tps"],
        },
        "candidate_900s_deltas_pct": [{"name": c[0].replace("\n", " "), "delta_pct": c[1]} for c in cand_items],
        "hotspots_pct": hotspots,
        "phase_gpuh": rl["usage"]["gpu_hours_by_phase"],
        "gsm8k": gsm,
    }
    (OUT_DIR / "chart_data.json").write_text(json.dumps(chart_data, indent=2) + "\n")
    print(f"Generated 10 PNG + 10 SVG charts + chart_data.json in {OUT_DIR}")


if __name__ == "__main__":
    main()
