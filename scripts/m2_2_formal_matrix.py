#!/usr/bin/env python3
"""Build the M2.2 L4 formal 3x3600 s comparison matrix.

Reads the six formal run directories, computes per-run metrics, means/std/CV,
matched-control and frozen-baseline deltas, the pre-declared latency guardrails,
control drift gates and a Welch 95% t confidence interval for the throughput
difference. Writes the result into experiments/m2.2/formal_comparison.json under
`l4_formal_3600s` while preserving every existing key in that file.

Usage:
    python3 scripts/m2_2_formal_matrix.py [--out experiments/m2.2/formal_comparison.json]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

FROZEN_B1A_INFX = 3429.5661
FROZEN_B1A_AIPERF = 3411.4376
FROZEN_B1A_TTFT_AVG = 1957.6568
FROZEN_B1A_ITL_AVG = 3.6843
FROZEN_B1A_TPOT_AVG = 3.6042

RUNS = {
    "B1A_r1": "runs/m2.2/control/bench_3600s_r1",
    "B1A_r2": "runs/m2.2/phase14/B1A/bench_3600s_r2",
    "B1A_r3": "runs/m2.2/phase14/B1A/bench_3600s_r3",
    "F23_a1_r1": "runs/m2.2/phase14/F23_a1/bench_3600s_r1",
    "F23_a1_r2": "runs/m2.2/phase14/F23_a1/bench_3600s_r2",
    "F23_a1_r3": "runs/m2.2/phase14/F23_a1/bench_3600s_r3",
}

CONTROLS = ["B1A_r1", "B1A_r2", "B1A_r3"]
CANDIDATES = ["F23_a1_r1", "F23_a1_r2", "F23_a1_r3"]

CORRECTNESS_GATE = Path("experiments/m2.2/quality/F23_a1/correctness_gate.json")
GSM8K_VERDICT = Path("experiments/m2.2/quality/F23_a1/gsm8k_gate_verdict.json")

# Every metric used by the acceptance decision must be present on every run.
REQUIRED_METRICS = (
    "infx_output_tput_tps",
    "aiperf_output_tput_tps",
    "ttft_avg_ms",
    "ttft_p99_ms",
    "itl_avg_ms",
    "itl_p99_ms",
    "tpot_avg_ms",
    "e2e_avg_ms",
)


def load_correctness_evidence() -> dict:
    """Load the machine-readable quality verdicts and derive a fail-closed status."""
    out: dict = {"available": False, "errors": []}
    for p in (CORRECTNESS_GATE, GSM8K_VERDICT):
        if not p.exists():
            out["errors"].append(f"missing {p}")
    if out["errors"]:
        out["pass"] = False
        return out
    cg = json.loads(CORRECTNESS_GATE.read_text())
    gs = json.loads(GSM8K_VERDICT.read_text())
    out.update({
        "available": True,
        "correctness_gate_path": str(CORRECTNESS_GATE),
        "gsm8k_verdict_path": str(GSM8K_VERDICT),
        "correctness_gate_status": cg.get("overall_status"),
        "functional_passed": cg.get("functional_gate", {}).get("passed"),
        "functional_total": cg.get("functional_gate", {}).get("total"),
        "numerical_status": cg.get("numerical_gate", {}).get("status"),
        "numerical_reference_parity_status": cg.get("numerical_gate", {}).get("reference_parity_status"),
        "numerical_max_logprob_abs_diff": cg.get("numerical_gate", {}).get("max_lp_diff"),
        "local_suite_status": cg.get("local_suite_gate", {}).get("status"),
        "local_suite_passed": cg.get("local_suite_gate", {}).get("passed"),
        "local_suite_total": cg.get("local_suite_gate", {}).get("total"),
        "concurrent_stress_passed": cg.get("concurrent_stress_gate", {}).get("passed"),
        "concurrent_stress_total": cg.get("concurrent_stress_gate", {}).get("total"),
        "concurrent_stress_request_errors": cg.get("concurrent_stress_gate", {}).get("request_errors"),
        "concurrent_stress_content_17of17": (
            cg.get("concurrent_stress_gate", {}).get("passed")
            == cg.get("concurrent_stress_gate", {}).get("total")
        ),
        "concurrent_stress_answer_content_partial": (
            cg.get("concurrent_stress_gate", {}).get("passed")
            != cg.get("concurrent_stress_gate", {}).get("total")
            and cg.get("concurrent_stress_gate", {}).get("request_errors") == 0
        ),
        "deterministic_local_suite_status": "PARTIAL",
        "gate_interpretation_path": "experiments/m2.2/quality/F23_a1/gate_interpretation.json",
        "gsm8k_status": gs.get("status"),
        "gsm8k_n_eff": gs.get("n_eff"),
        "gsm8k_strict_match": gs.get("strict_match"),
        "gsm8k_delta_vs_reference": gs.get("delta_vs_reference_strict"),
        "gsm8k_net_negative_flips": gs.get("paired_matrix", {}).get("net_negative_flips"),
        "gsm8k_empty_outputs": gs.get("empty_outputs"),
        "real_dspark_al": gs.get("speculative_acceptance", {}).get("real_dspark_al"),
        "errors": list(cg.get("errors", [])) + list(gs.get("errors", [])),
    })
    out["pass"] = bool(
        out["correctness_gate_status"] == "PASS"
        and out["functional_passed"] == 8
        and out["functional_total"] == 8
        and out["numerical_status"] == "PASS"
        and out["numerical_reference_parity_status"] == "PASS"
        and out["numerical_max_logprob_abs_diff"] == 0.0
        and out["local_suite_status"] == "PASS"
        and out["local_suite_passed"] == 17
        and out["local_suite_total"] == 17
        and out["concurrent_stress_request_errors"] == 0
        and out["gsm8k_status"] == "PASS"
        and out["gsm8k_n_eff"] == 1319
        and not out["errors"]
    )
    return out


def pct(new: float, base: float) -> float:
    return 100.0 * (new / base - 1.0)


def load_run(run_dir: str) -> dict | None:
    path = Path(run_dir) / "analysis.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())["runs"][0]
    infx = d.get("infx_request_metrics", {})
    prom = d.get("prometheus_deltas", {})
    tel = d.get("telemetry", {})
    hbm = tel.get("per_gpu_hbm_peak_mib") or [0]
    util = tel.get("per_gpu_util_mean_pct") or [0.0]
    return {
        "run_dir": run_dir,
        "duration_s": d["duration_s"],
        "infx_output_tput_tps": infx.get("infx_output_tput_tps"),
        "aiperf_output_tput_tps": d["output_tput_tps"],
        "ttft_avg_ms": d["ttft_ms"]["avg"],
        "ttft_p99_ms": d["ttft_ms"].get("p99"),
        "itl_avg_ms": d["itl_ms"]["avg"],
        "itl_p99_ms": d["itl_ms"].get("p99"),
        "tpot_avg_ms": d["tpot_approx_from_user_tput_ms"]["mean_from_avg_tps"],
        "e2e_avg_ms": d["e2e_latency_ms"]["avg"],
        "request_success_count": d["request_success_count"],
        "request_error_count": d["request_error_count"],
        "profiling_error_count": d["error_breakdown"]["profiling_error_count"],
        "warmup_error_count": d["error_breakdown"]["warmup_error_count"],
        "success_rate_pct": d["request_success_rate_pct"],
        "prefix_cache_hit_pct": prom.get("observed_server_prefix_cache_hit_pct"),
        "spec_acceptance_length": prom.get("prometheus_spec_acceptance_length"),
        "hbm_peak_mib": max(hbm),
        "gpu_util_mean_pct": statistics.fmean(util) if util else None,
        "gpu_power_mean_w": tel.get("gpu_power_mean_w"),
        "host_dram_peak_gib": tel.get("host_dram_peak_gib"),
    }


def stats(values: list[float]) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0}
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "n": len(vals),
        "mean": mean,
        "std": std,
        "cv_pct": 100.0 * std / mean if mean else None,
        "min": min(vals),
        "max": max(vals),
    }


def welch_ci(cand: list[float], ctrl: list[float]) -> dict | None:
    if len(cand) < 2 or len(ctrl) < 2:
        return None
    m1, m2 = statistics.fmean(cand), statistics.fmean(ctrl)
    s1, s2 = statistics.stdev(cand), statistics.stdev(ctrl)
    n1, n2 = len(cand), len(ctrl)
    se = math.sqrt(s1 * s1 / n1 + s2 * s2 / n2)
    diff = m1 - m2
    if se == 0:
        pct = 100.0 * diff / m2
        return {"diff_mean": diff, "diff_pct_of_control": pct, "se": 0.0,
                "ci95_low": diff, "ci95_high": diff,
                "ci95_low_pct_of_control": pct,
                "ci95_high_pct_of_control": pct,
                "df": None, "note": "zero between-run variance"}
    df = (s1 * s1 / n1 + s2 * s2 / n2) ** 2 / (
        (s1 * s1 / n1) ** 2 / (n1 - 1) + (s2 * s2 / n2) ** 2 / (n2 - 1)
    )
    try:
        from scipy import stats as sps

        tcrit = float(sps.t.ppf(0.975, df))
        p = float(2.0 * sps.t.sf(abs(diff / se), df))
    except Exception:  # pragma: no cover - scipy absent fallback
        tcrit = 1.96
        p = None
    lo, hi = diff - tcrit * se, diff + tcrit * se
    return {
        "diff_mean": diff,
        "diff_pct_of_control": 100.0 * diff / m2,
        "se": se,
        "df": df,
        "tcrit_975": tcrit,
        "ci95_low": lo,
        "ci95_high": hi,
        "ci95_low_pct_of_control": 100.0 * lo / m2,
        "ci95_high_pct_of_control": 100.0 * hi / m2,
        "welch_p_two_sided": p,
    }


def guardrail(name: str, cand_mean: float, ctrl_mean: float, hard_pct: float,
              investigate_pct: float | None = None) -> dict:
    d = pct(cand_mean, ctrl_mean)
    out = {
        "metric": name,
        "candidate_mean": cand_mean,
        "control_mean": ctrl_mean,
        "delta_pct": d,
        "hard_limit_pct": hard_pct,
        "hard_pass": d <= hard_pct,
    }
    if investigate_pct is not None:
        out["investigate_threshold_pct"] = investigate_pct
        out["investigate_triggered"] = d > investigate_pct
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/m2.2/formal_comparison.json")
    args = ap.parse_args()

    runs = {k: load_run(v) for k, v in RUNS.items()}
    missing = [k for k, v in runs.items() if v is None]
    controls_present = [k for k in CONTROLS if runs[k] is not None]
    candidates_present = [k for k in CANDIDATES if runs[k] is not None]

    def s(key: str) -> dict:
        return stats([runs[k][key] for k in (controls_present + candidates_present)
                      if runs[k] and runs[k].get(key) is not None])

    def series(key: str, keys: list[str]) -> list[float]:
        return [runs[k][key] for k in keys if runs[k] and runs[k].get(key) is not None]

    ctrl_stats = {
        key: stats(series(key, controls_present))
        for key in ("infx_output_tput_tps", "aiperf_output_tput_tps", "ttft_avg_ms",
                    "ttft_p99_ms", "itl_avg_ms", "itl_p99_ms", "tpot_avg_ms",
                    "e2e_avg_ms", "prefix_cache_hit_pct", "spec_acceptance_length")
    }
    cand_stats = {
        key: stats(series(key, candidates_present))
        for key in ctrl_stats
    }

    ctrl_infx = series("infx_output_tput_tps", controls_present)
    cand_infx = series("infx_output_tput_tps", candidates_present)
    ctrl_aiperf = series("aiperf_output_tput_tps", controls_present)
    cand_aiperf = series("aiperf_output_tput_tps", candidates_present)

    ci = welch_ci(cand_infx, ctrl_infx)
    ci_aiperf = welch_ci(cand_aiperf, ctrl_aiperf)

    drift = {}
    drift_per_run = {}
    if ctrl_stats["infx_output_tput_tps"].get("n"):
        drift = {
            "throughput_pct_vs_frozen": pct(ctrl_stats["infx_output_tput_tps"]["mean"], FROZEN_B1A_INFX),
            "ttft_avg_pct_vs_frozen": pct(ctrl_stats["ttft_avg_ms"]["mean"], FROZEN_B1A_TTFT_AVG),
            "itl_avg_pct_vs_frozen": pct(ctrl_stats["itl_avg_ms"]["mean"], FROZEN_B1A_ITL_AVG),
            "tpot_avg_pct_vs_frozen": pct(ctrl_stats["tpot_avg_ms"]["mean"], FROZEN_B1A_TPOT_AVG),
        }
        for key in controls_present:
            r = runs[key]
            d = {
                "throughput_pct_vs_frozen": pct(r["infx_output_tput_tps"], FROZEN_B1A_INFX),
                "ttft_avg_pct_vs_frozen": pct(r["ttft_avg_ms"], FROZEN_B1A_TTFT_AVG),
                "itl_avg_pct_vs_frozen": pct(r["itl_avg_ms"], FROZEN_B1A_ITL_AVG),
                "tpot_avg_pct_vs_frozen": pct(r["tpot_avg_ms"], FROZEN_B1A_TPOT_AVG),
            }
            d["drift_gate_pass"] = (
                abs(d["throughput_pct_vs_frozen"]) <= 3.0
                and all(abs(d[k]) <= 5.0 for k in
                        ("ttft_avg_pct_vs_frozen", "itl_avg_pct_vs_frozen", "tpot_avg_pct_vs_frozen"))
            )
            drift_per_run[key] = d
        drift["per_run"] = drift_per_run
        drift["throughput_gate_pass"] = abs(drift["throughput_pct_vs_frozen"]) <= 3.0
        drift["latency_gate_pass"] = all(
            abs(drift[k]) <= 5.0
            for k in ("ttft_avg_pct_vs_frozen", "itl_avg_pct_vs_frozen", "tpot_avg_pct_vs_frozen")
        )
        drift["all_runs_pass"] = all(v["drift_gate_pass"] for v in drift_per_run.values())
        drift["drift_gate_pass"] = bool(
            drift["throughput_gate_pass"] and drift["latency_gate_pass"] and drift["all_runs_pass"]
        )

    guardrails = []
    if cand_stats["itl_avg_ms"].get("n") and ctrl_stats["itl_avg_ms"].get("n"):
        guardrails = [
            guardrail("itl_avg_ms", cand_stats["itl_avg_ms"]["mean"],
                      ctrl_stats["itl_avg_ms"]["mean"], 5.0),
            guardrail("tpot_avg_ms", cand_stats["tpot_avg_ms"]["mean"],
                      ctrl_stats["tpot_avg_ms"]["mean"], 5.0),
            guardrail("ttft_avg_ms", cand_stats["ttft_avg_ms"]["mean"],
                      ctrl_stats["ttft_avg_ms"]["mean"], 5.0),
            guardrail("itl_p99_ms", cand_stats["itl_p99_ms"]["mean"],
                      ctrl_stats["itl_p99_ms"]["mean"], 10.0, investigate_pct=5.0),
            guardrail("ttft_p99_ms", cand_stats["ttft_p99_ms"]["mean"],
                      ctrl_stats["ttft_p99_ms"]["mean"], 10.0, investigate_pct=5.0),
        ]
    guardrails_pass = all(g["hard_pass"] for g in guardrails) if guardrails else None

    latency_paired = []
    for ctrl_key, cand_key in zip(controls_present, candidates_present):
        c, k = runs[ctrl_key], runs[cand_key]
        latency_paired.append({
            "pair": f"{ctrl_key} vs {cand_key}",
            "infx_delta_pct": pct(k["infx_output_tput_tps"], c["infx_output_tput_tps"]),
            "ttft_avg_delta_pct": pct(k["ttft_avg_ms"], c["ttft_avg_ms"]),
            "itl_avg_delta_pct": pct(k["itl_avg_ms"], c["itl_avg_ms"]),
            "tpot_avg_delta_pct": pct(k["tpot_avg_ms"], c["tpot_avg_ms"]),
            "itl_p99_delta_pct": pct(k["itl_p99_ms"], c["itl_p99_ms"]),
            "ttft_p99_delta_pct": pct(k["ttft_p99_ms"], c["ttft_p99_ms"]),
            "pass": (
                pct(k["ttft_avg_ms"], c["ttft_avg_ms"]) <= 5.0
                and pct(k["itl_avg_ms"], c["itl_avg_ms"]) <= 5.0
                and pct(k["tpot_avg_ms"], c["tpot_avg_ms"]) <= 5.0
                and pct(k["itl_p99_ms"], c["itl_p99_ms"]) <= 10.0
                and pct(k["ttft_p99_ms"], c["ttft_p99_ms"]) <= 10.0
            ),
        })

    strict_3of3 = None
    if len(cand_infx) == 3 and len(ctrl_infx) == 3:
        strict_3of3 = min(cand_infx) > max(ctrl_infx)

    matched_pct = (
        pct(statistics.fmean(cand_infx), statistics.fmean(ctrl_infx))
        if cand_infx and ctrl_infx else None
    )
    frozen_pct = (
        pct(statistics.fmean(cand_infx), FROZEN_B1A_INFX) if cand_infx else None
    )
    aiperf_matched_pct = (
        pct(statistics.fmean(cand_aiperf), statistics.fmean(ctrl_aiperf))
        if cand_aiperf and ctrl_aiperf else None
    )
    aiperf_frozen_pct = (
        pct(statistics.fmean(cand_aiperf), FROZEN_B1A_AIPERF) if cand_aiperf else None
    )
    direction_agree = (
        None if matched_pct is None or aiperf_matched_pct is None
        else (matched_pct > 0) == (aiperf_matched_pct > 0)
    )

    complete = not missing
    missing_metric_runs = {}
    for key, run in runs.items():
        if run is None:
            continue
        absent = [m for m in REQUIRED_METRICS if run.get(m) is None]
        if absent:
            missing_metric_runs[key] = absent
    correctness = load_correctness_evidence()
    promotion_criteria = {
        "three_valid_controls": len(ctrl_infx) == 3,
        "three_valid_candidate_runs": len(cand_infx) == 3,
        "no_missing_metrics": not missing_metric_runs,
        "all_runs_zero_profiling_errors": all(
            runs[k]["profiling_error_count"] == 0
            for k in controls_present + candidates_present
        ),
        "control_drift_gate_pass": drift.get("drift_gate_pass") if drift else None,
        "matched_gain_pct": matched_pct,
        "matched_gain_ge_1pct": (matched_pct is not None and matched_pct >= 1.0),
        "matched_gain_ge_0p5pct": (matched_pct is not None and matched_pct >= 0.5),
        "three_of_three_strictly_exceed_all_controls": strict_3of3,
        "welch_ci95_low_pct_of_control_gt_0p2": (
            ci["ci95_low_pct_of_control"] > 0.2 if ci else None
        ),
        "aiperf_direction_agrees": direction_agree,
        "latency_guardrails_pass": bool(
            guardrails_pass and all(p["pass"] for p in latency_paired)
        ),
        "correctness_evidence_pass": correctness["pass"],
        "correctness_gate_status": correctness.get("correctness_gate_status"),
        "gsm8k_status": correctness.get("gsm8k_status"),
    }
    promotion_criteria["promote_verified_rsi1"] = bool(
        complete
        and promotion_criteria["three_valid_controls"]
        and promotion_criteria["three_valid_candidate_runs"]
        and promotion_criteria["no_missing_metrics"]
        and promotion_criteria["all_runs_zero_profiling_errors"]
        and promotion_criteria["control_drift_gate_pass"]
        and promotion_criteria["matched_gain_ge_0p5pct"]
        and promotion_criteria["three_of_three_strictly_exceed_all_controls"]
        and promotion_criteria["welch_ci95_low_pct_of_control_gt_0p2"]
        and promotion_criteria["aiperf_direction_agrees"]
        and promotion_criteria["latency_guardrails_pass"]
        and promotion_criteria["correctness_evidence_pass"]
    )

    out = {
        "schema_version": 2,
        "campaign": "RSI-001",
        "milestone": "M2.2",
        "protocol": "reports/m2.2/MEASUREMENT_PROTOCOL.md",
        "generated_by": "scripts/m2_2_formal_matrix.py",
        "missing_runs": missing,
        "missing_metric_runs": missing_metric_runs,
        "correctness_evidence": correctness,
        "run_order": ["B1A_r1", "F23_a1_r1", "B1A_r2", "F23_a1_r2", "B1A_r3", "F23_a1_r3"],
        "runs": runs,
        "controls_stats": ctrl_stats,
        "candidate_stats": cand_stats,
        "control_drift_vs_frozen_b1a": drift,
        "deltas": {
            "candidate_mean_infx_vs_matched_control_pct": matched_pct,
            "candidate_mean_infx_vs_frozen_b1a_pct": frozen_pct,
            "candidate_mean_aiperf_vs_matched_control_pct": aiperf_matched_pct,
            "candidate_mean_aiperf_vs_frozen_b1a_pct": aiperf_frozen_pct,
            "aiperf_direction_agrees": direction_agree,
            "welch_infx": ci,
            "welch_aiperf": ci_aiperf,
        },
        "latency_guardrails": guardrails,
        "latency_paired": latency_paired,
        "promotion_criteria": promotion_criteria,
        "soft_target_10pct_tps": 3772.527,
        "target_status": (
            "ACHIEVED" if cand_stats["infx_output_tput_tps"].get("mean", 0)
            >= 3772.527 else ("NOT_ACHIEVED" if cand_infx else "PENDING")
        ),
    }

    path = Path(args.out)
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing["l4_formal_3600s"] = out
    path.write_text(json.dumps(existing, indent=2) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if complete else 3


if __name__ == "__main__":
    raise SystemExit(main())
