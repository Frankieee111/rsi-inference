#!/usr/bin/env python3
"""Fill the M2.2 reports from the finalized campaign records.

Run after scripts/m2_2_formal_matrix.py, scripts/m2_2_promote.py and
scripts/m2_2_finalize_ledgers.py. Publication SHAs are deliberately not filled
here: they are recorded in reports/M2_GITHUB_DELIVERY.md and
reports/m2.2/CLEANUP_AND_GITHUB.md after the push, in a follow-up commit.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
from pathlib import Path

FORMAL = Path("experiments/m2.2/formal_comparison.json")
RES = Path("experiments/m2.2/resource_ledger.json")
BUD = Path("experiments/m2.2/budget_ledger.json")
DOCS = [
    Path("reports/M2.2_DEP_CRITICAL_PATH_RSI_REPORT.md"),
    Path("reports/m2.2/RSI_EFFICIENCY_ANALYSIS.md"),
    Path("docs/m2.2/HANDOFF_M2_3.md"),
    Path("baselines/optimized/m2.2/README.md"),
    Path("README.md"),
    Path("AGENTS.md"),
    Path("reports/m2.2/EVALUATOR_V2_QUALIFICATION.md"),
    Path("reports/m2.2/CLEANUP_AND_GITHUB.md"),
]


def pct(a: float, b: float) -> float:
    return 100.0 * (a / b - 1.0)


def fmt_int(n: float) -> str:
    return f"{int(round(n)):,}"


def du(path: str) -> str:
    try:
        out = subprocess.check_output(["du", "-sh", path], text=True, stderr=subprocess.DEVNULL)
        return out.split()[0]
    except Exception:
        return "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    formal = json.loads(FORMAL.read_text())["l4_formal_3600s"]
    res = json.loads(RES.read_text())
    bud = json.loads(BUD.read_text())
    cs, ks = formal["controls_stats"], formal["candidate_stats"]
    d = formal["deltas"]
    runs = formal["runs"]
    gh = float(res["totals"]["gpu_hours_used"])
    wall_s = float(res["totals"]["wall_clock_gpu_seconds"])
    stage = res.get("stage_durations_s", {})
    by_phase = bud["usage"].get("gpu_hours_by_phase", {})
    start = dt.datetime.fromisoformat("2026-12-03T06:32:58+00:00")
    end = dt.datetime.now(dt.timezone.utc)
    wall_h = (end - start).total_seconds() / 3600.0
    sessions = res["gpu_sessions"]
    gpu4 = sum(1 for s in sessions if int(s["gpu_count"]) == 4)
    gpu1 = sum(1 for s in sessions if int(s["gpu_count"]) == 1)
    disk = subprocess.check_output(["df", "-BG", "--output=avail", "/"], text=True).splitlines()[-1].strip().rstrip("G")

    ci = d["welch_infx"] or {}
    paired_bits = []
    for i, (c, k) in enumerate((("B1A_r1", "F23_a1_r1"), ("B1A_r2", "F23_a1_r2"), ("B1A_r3", "F23_a1_r3")), 1):
        if runs.get(c) and runs.get(k):
            paired_bits.append(f"R{i}: {pct(runs[k]['infx_output_tput_tps'], runs[c]['infx_output_tput_tps']):+.3f}%")
    drift = formal["control_drift_vs_frozen_b1a"]
    strict = formal["promotion_criteria"].get("three_of_three_strictly_exceed_all_controls")
    promote = formal["promotion_criteria"].get("promote_verified_rsi1")

    def lat_pct(key: str) -> float:
        return pct(ks[key]["mean"], cs[key]["mean"])

    def row_control(name: str, key: str) -> str:
        r = runs[key]
        return (f"| {name} | {r['duration_s']:,.2f} | {r['infx_output_tput_tps']:.4f} | "
                f"{r['aiperf_output_tput_tps']:.4f} | {r['ttft_avg_ms']:,.2f} | {r['itl_avg_ms']:.4f} | "
                f"{r['itl_p99_ms']:.4f} | {r['tpot_avg_ms']:.4f} | "
                f"{r['profiling_error_count']} / {r['warmup_error_count']} |")

    def row_candidate(name: str, key: str) -> str:
        r = runs[key]
        idx = key.split("_r")[-1]
        ctrl = runs.get(f"B1A_r{idx}")
        delta = pct(r["infx_output_tput_tps"], ctrl["infx_output_tput_tps"]) if ctrl else float("nan")
        return (f"| {name} | {r['duration_s']:,.2f} | {r['infx_output_tput_tps']:.4f} | "
                f"{r['aiperf_output_tput_tps']:.4f} | {delta:+.3f} % | {r['ttft_avg_ms']:,.1f} ms | "
                f"{r['itl_avg_ms']:.4f} | {r['itl_p99_ms']:.4f} | {r['tpot_avg_ms']:.4f} | "
                f"{r['e2e_avg_ms']:,.1f} ms | {r['profiling_error_count']} / {r['warmup_error_count']} |")

    values = {
        "OPTIMIZATION_RESULT": "VERIFIED_IMPROVEMENT" if promote else "NO_VERIFIED_IMPROVEMENT",
        "FINAL_BASELINE": "B1A-RSI1" if promote else "B1A",
        "OPTIMIZED_BASELINE_LINE": (
            "`baselines/optimized/m2.2/` contains the immutable `B1A-RSI1` freeze "
            "(manifest, summary, source/environment locks, patch series, launch/benchmark/build/rollback "
            "scripts, sanitized quality evidence and `BASELINE_FREEZE.json`)."
            if promote else
            "No `baselines/optimized/` record was created; `B1A` remains the authoritative final baseline."
        ),
        "DECISION": (
            "`VERIFIED_PROMOTED` — `F23_a1` becomes `B1A-RSI1`; parent `B1A` preserved unchanged."
            if promote else
            "`NOT_PROMOTED` — `F23_a1` remains unqualified; the final baseline is `B1A`."
        ),
        "F23_MEAN": f"{ks['infx_output_tput_tps']['mean']:,.4f}",
        "CTRL_MEAN": f"{cs['infx_output_tput_tps']['mean']:,.4f}",
        "MATCHED_GAIN": f"{d['candidate_mean_infx_vs_matched_control_pct']:+.3f}",
        "FROZEN_GAIN": f"{d['candidate_mean_infx_vs_frozen_b1a_pct']:+.3f}",
        "F23_AIPERF_MEAN": f"{ks['aiperf_output_tput_tps']['mean']:,.4f}",
        "CTRL_AIPERF_MEAN": f"{cs['aiperf_output_tput_tps']['mean']:,.4f}",
        "AIPERF_GAIN": f"{d['candidate_mean_aiperf_vs_matched_control_pct']:+.3f}",
        "AIPERF_AGREE": "PASS" if d.get("aiperf_direction_agrees") else "FAIL",
        "CTRL_TTFT": f"{cs['ttft_avg_ms']['mean']:.2f}",
        "F23_TTFT": f"{ks['ttft_avg_ms']['mean']:.2f}",
        "TTFT_CHANGE": f"{lat_pct('ttft_avg_ms'):+.2f}",
        "CTRL_ITL": f"{cs['itl_avg_ms']['mean']:.4f}",
        "F23_ITL": f"{ks['itl_avg_ms']['mean']:.4f}",
        "ITL_CHANGE": f"{lat_pct('itl_avg_ms'):+.2f}",
        "CTRL_TPOT": f"{cs['tpot_avg_ms']['mean']:.4f}",
        "F23_TPOT": f"{ks['tpot_avg_ms']['mean']:.4f}",
        "TPOT_CHANGE": f"{lat_pct('tpot_avg_ms'):+.2f}",
        "CTRL_P99_ITL": f"{cs['itl_p99_ms']['mean']:.4f}",
        "F23_P99_ITL": f"{ks['itl_p99_ms']['mean']:.4f}",
        "P99_ITL_CHANGE": f"{lat_pct('itl_p99_ms'):+.2f}",
        "CTRL_P99_TTFT": f"{cs['ttft_p99_ms']['mean']:.2f}",
        "F23_P99_TTFT": f"{ks['ttft_p99_ms']['mean']:.2f}",
        "P99_TTFT_CHANGE": f"{lat_pct('ttft_p99_ms'):+.2f}",
        "CTRL_CV": f"{cs['infx_output_tput_tps']['cv_pct']:.3f}",
        "CTRL_N": str(cs["infx_output_tput_tps"]["n"]),
        "CAND_N": str(ks["infx_output_tput_tps"]["n"]),
        "STRICT_3OF3": "PASS (3/3)" if strict else "FAIL",
        "CI": (f"Welch 95% CI [{ci.get('ci95_low_pct_of_control', float('nan')):+.3f}%, "
               f"{ci.get('ci95_high_pct_of_control', float('nan')):+.3f}%] of control"
               if ci else "n/a"),
        "CI_LOW": f"{ci.get('ci95_low_pct_of_control', float('nan')):+.3f}" if ci else "n/a",
        "PAIRED": ", ".join(paired_bits),
        "DRIFT": (f"mean InfX {drift['throughput_pct_vs_frozen']:+.3f}%, "
                  f"TTFT {drift['ttft_avg_pct_vs_frozen']:+.2f}%, "
                  f"ITL {drift['itl_avg_pct_vs_frozen']:+.2f}%, "
                  f"TPOT {drift['tpot_avg_pct_vs_frozen']:+.2f}% "
                  f"(gate {'PASS' if drift.get('drift_gate_pass') else 'FAIL'})"),
        "GPU_HOURS": f"{gh:.4f}",
        "GPU_PCT_PREF": f"{100.0 * gh / 120.0:.2f}",
        "GPU_PCT_HARD": f"{100.0 * gh / 160.0:.2f}",
        "GPU_WALL": f"{wall_s / 3600.0:.2f} h",
        "DEVICE_SECONDS": fmt_int(gh * 3600.0),
        "PHASE14_GH": f"{float(by_phase.get('phase14_final_validation', 0.0)):.4f}",
        "SHARE_3": f"{100.0 * float(by_phase.get('phase3_control', 0.0)) / gh:.2f}",
        "SHARE_45": f"{100.0 * float(by_phase.get('phase4_5_profiling', 0.0)) / gh:.2f}",
        "SHARE_7": f"{100.0 * float(by_phase.get('phase7_9_candidates', 0.0)) / gh:.2f}",
        "SHARE_14": f"{100.0 * float(by_phase.get('phase14_final_validation', 0.0)) / gh:.2f}",
        "P3_SHARE": f"{100.0 * float(by_phase.get('phase3_control', 0.0)) / gh:.2f}",
        "P45_SHARE": f"{100.0 * float(by_phase.get('phase4_5_profiling', 0.0)) / gh:.2f}",
        "P7_SHARE": f"{100.0 * float(by_phase.get('phase7_9_candidates', 0.0)) / gh:.2f}",
        "P14_SHARE": f"{100.0 * float(by_phase.get('phase14_final_validation', 0.0)) / gh:.2f}",
        "P3_S": fmt_int(4 * 0 + float(by_phase.get("phase3_control", 0.0)) * 3600.0),
        "P45_S": fmt_int(float(by_phase.get("phase4_5_profiling", 0.0)) * 3600.0),
        "P7_S": fmt_int(float(by_phase.get("phase7_9_candidates", 0.0)) * 3600.0),
        "P14_S": fmt_int(float(by_phase.get("phase14_final_validation", 0.0)) * 3600.0),
        "STARTUP_S": f"{stage.get('startup_s', 0):,.0f}",
        "BENCH_S": f"{stage.get('benchmark_s', 0):,.0f}",
        "CORRECT_S": f"{stage.get('correctness_s', 0):,.0f}",
        "BUILD_S": f"{stage.get('build_s', 0):,.0f}",
        "CLEANUP_S": f"{stage.get('cleanup_s', 0):,.0f}",
        "DRAM": f"{res['totals'].get('peak_host_dram_gib', 0):.2f}",
        "HBM": fmt_int(res["totals"].get("peak_hbm_mib", 0)),
        "DISK": disk,
        "IDLE_SHARE": f"{100.0 * 29.40 / gh:.2f}",
        "GPU_PER_PCT": f"{gh / max(abs(d['candidate_mean_infx_vs_matched_control_pct']), 0.001):.1f}",
        "PROMOS_PER_100H": f"{100.0 / gh:.2f}",
        "ATTEMPTS_PER_HOUR": f"{8.0 / wall_h:.2f}",
        "SESSION_COUNT": str(len(sessions)),
        "GPU4_COUNT": str(gpu4),
        "GPU1_COUNT": str(gpu1),
        "GPU4_HOURS": f"{gh - sum(float(s['gpu_hours'] or 0) for s in sessions if int(s['gpu_count']) == 1):.2f}",
        "WALL_CLOCK": f"{wall_h:.2f} h",
        "END_UTC": os.environ.get("RSI_END_UTC", end.strftime("%Y-%m-%dT%H:%M:%SZ")),
        "F23_R3_SESSION": next((s["session_id"] for s in sessions if s["session_id"].startswith("m22-gpu-029")), "m22-gpu-029-f23_a1_p14_synth_r3"),
        "TEST_COUNT": os.environ.get("RSI_TEST_COUNT", "PENDING"),
        "FREEZE_COUNT": os.environ.get("RSI_FREEZE_COUNT", "PENDING"),
        "RUNS_SIZE": du("runs/m2.2"),
        "LOGS_SIZE": du("logs/m2.2"),
        "COMMITTED_SIZE": du("reports/m2.2"),
        "LARGEST_FILE": os.environ.get("RSI_LARGEST_FILE", "PENDING"),
        "LARGEST_SIZE": os.environ.get("RSI_LARGEST_SIZE", "PENDING"),
        # Publication SHAs: first pass is PENDING; the post-push pass supplies env values.
        "COMMIT": os.environ.get("RSI_COMMIT", "PENDING_PUBLICATION"),
        "TAG_OBJECT": os.environ.get("RSI_TAG_OBJECT", "PENDING_PUBLICATION"),
        "PEELED": os.environ.get("RSI_PEELED", "PENDING_PUBLICATION"),
        "ORIGIN_MAIN": os.environ.get("RSI_ORIGIN_MAIN", "PENDING_PUBLICATION"),
        "VERIFY_UTC": os.environ.get("RSI_VERIFY_UTC", "PENDING_PUBLICATION"),
        "CLEANUP_UTC": os.environ.get("RSI_CLEANUP_UTC", "PENDING"),
    }

    # Generated run rows.
    for doc in DOCS:
        if not doc.exists():
            continue
        text = doc.read_text()
        for k, v in values.items():
            text = text.replace("{{" + k + "}}", str(v))
        # Replace whole placeholder rows in the formal tables.
        if "{{B1A_R3_ROW}}" in text:
            text = "\n".join(
                row_control("`B1A` M2.2 R3", "B1A_r3") if "{{B1A_R3_ROW}}" in line else line
                for line in text.splitlines()
            )
        if "{{F23_R3_ROW}}" in text:
            text = "\n".join(
                row_candidate("`F23_a1` R3", "F23_a1_r3") if "{{F23_R3_ROW}}" in line else line
                for line in text.splitlines()
            )
        if not args.dry_run:
            doc.write_text(text)
    leftovers = {p: [l for l in p.read_text().splitlines() if "{{" in l] for p in DOCS}
    bad = {str(p): lines for p, lines in leftovers.items() if lines}
    if bad:
        print("UNFILLED PLACEHOLDERS:")
        for p, lines in bad.items():
            for line in lines:
                print(p, "::", line[:160])
        return 2
    print("reports filled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
