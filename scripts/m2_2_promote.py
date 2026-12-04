#!/usr/bin/env python3
"""Fail-closed M2.2 promotion gate and ledger writer.

Reads the L4 formal matrix and the machine-readable correctness verdicts. The
candidate may be promoted only if every pre-declared gate in
`formal_comparison.json#l4_formal_3600s.promotion_criteria` is true, including
the correctness/GSM8K evidence. On success it writes best_so_far.json,
updates candidate_registry.json, and emits promotion_decision.json.

Usage:
    python3 scripts/m2_2_promote.py [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

FORMAL = Path("experiments/m2.2/formal_comparison.json")
REGISTRY = Path("experiments/m2.2/candidate_registry.json")
BEST = Path("experiments/m2.2/best_so_far.json")
DECISION = Path("experiments/m2.2/promotion_decision.json")
ATTEMPTS = Path("experiments/m2.2/attempt_ledger.jsonl")

FROZEN = {
    "baseline_id": "B1A-dsv41flash-1017-vllm-b200-4gpu-dp4-ep4-router-c66",
    "infx_output_tput_tps": 3429.5661,
    "aiperf_output_tput_tps": 3411.4376,
    "mean_ttft_ms": 1957.6568,
    "mean_itl_ms": 3.6843,
    "mean_tpot_ms": 3.6042,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def load_attempts() -> list[dict]:
    rows = []
    for line in ATTEMPTS.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    formal = json.loads(FORMAL.read_text()).get("l4_formal_3600s", {})
    crit = formal.get("promotion_criteria", {})
    ce = formal.get("correctness_evidence", {})
    if not crit.get("promote_verified_rsi1") or not ce.get("pass"):
        print("REFUSED_PROMOTION: pre-declared gates did not all pass")
        print(json.dumps({"promotion_criteria": crit, "correctness_evidence_pass": ce.get("pass")}, indent=2))
        return 1
    if formal.get("missing_runs"):
        print(f"REFUSED_PROMOTION: missing formal runs {formal['missing_runs']}")
        return 1

    cand_stats = formal["candidate_stats"]
    ctrl_stats = formal["controls_stats"]
    mean_infx = cand_stats["infx_output_tput_tps"]["mean"]
    mean_aiperf = cand_stats["aiperf_output_tput_tps"]["mean"]
    cumulative = 100.0 * (mean_infx / FROZEN["infx_output_tput_tps"] - 1.0)
    matched = formal["deltas"]["candidate_mean_infx_vs_matched_control_pct"]

    registry = json.loads(REGISTRY.read_text())
    f23 = next(c for c in registry["candidates"] if c["candidate_id"] == "F23")
    deploy = f23["formal_deployment"]
    patch = Path(f23["attempts"][0]["patch_path"])

    # Cross-check provenance: the formal tree hash must equal the recorded attempt hash.
    attempt_rows = load_attempts()
    f23_attempt = next(r for r in attempt_rows if r["candidate_id"] == "F23" and r["attempt_no"] == 1)
    if f23_attempt["source_tree_sha256"] != deploy["source_tree_sha256"]:
        print("REFUSED_PROMOTION: formal source tree hash != attempt source tree hash")
        return 1

    gpu_hours_total = None
    budget = Path("experiments/m2.2/budget_ledger.json")
    if budget.exists():
        gpu_hours_total = json.loads(budget.read_text())["usage"].get("gpu_hours_used")

    decision = {
        "schema_version": 1,
        "campaign": "RSI-001",
        "milestone": "M2.2",
        "candidate_id": "F23_a1",
        "decision": "VERIFIED_PROMOTED",
        "new_baseline_label": "B1A-RSI1",
        "parent": "B1A",
        "formal_3600s_mean_infx_tps": mean_infx,
        "formal_3600s_mean_aiperf_tps": mean_aiperf,
        "matched_control_mean_infx_tps": ctrl_stats["infx_output_tput_tps"]["mean"],
        "gain_vs_matched_control_pct": matched,
        "gain_vs_frozen_b1a_pct": cumulative,
        "soft_target_10pct_tps": 3772.527,
        "target_10pct_status": "ACHIEVED" if mean_infx >= 3772.527 else "NOT_ACHIEVED",
        "runs": {k: v["run_dir"] for k, v in formal["runs"].items() if v},
        "correctness_evidence": ce,
        "promotion_criteria": crit,
        "source_tree_sha256": deploy["source_tree_sha256"],
        "binary_provenance_sha256": deploy["binary_provenance_sha256"],
        "patch_path": str(patch),
        "patch_sha256": sha256(patch),
        "gpu_hours_total_at_promotion": gpu_hours_total,
        "inputs": {
            "formal_comparison_sha256": sha256(FORMAL),
            "candidate_registry_sha256": sha256(REGISTRY),
        },
    }
    if args.dry_run:
        print(json.dumps(decision, indent=2))
        return 0

    DECISION.write_text(json.dumps(decision, indent=2) + "\n")

    f23["final_status"] = "VERIFIED_PROMOTED"
    f23["attempts"][0]["final_status"] = "VERIFIED_PROMOTED"
    f23["attempts"][0]["decision"] = "ACCEPT"
    f23["attempts"][0]["formal_tps"] = mean_infx
    f23["attempts"][0]["formal_aiperf_tps"] = mean_aiperf
    f23["attempts"][0]["formal_gain_vs_matched_control_pct"] = matched
    REGISTRY.write_text(json.dumps(registry, indent=2) + "\n")

    best = json.loads(BEST.read_text())
    best["verified_parents"]["F23_a1"] = {
        "id": "F23_a1",
        "revision": "f23-a1-formal",
        "status": "VERIFIED_PROMOTED",
        "eligible_as_parent": True,
        "parent_id": "B1A",
        "source_tree_sha256": deploy["source_tree_sha256"],
        "binary_provenance_sha256": deploy["binary_provenance_sha256"],
        "formal_deployment_commit": deploy["git_commit"],
        "correctness_gate": "PASS",
        "formal_3x3600_gate": "PASS",
        "infx_output_tput_tps": mean_infx,
        "aiperf_output_tput_tps": mean_aiperf,
        "cumulative_gain_pct": cumulative,
        "matched_control_gain_pct": matched,
        "patch_series": [str(patch)],
    }
    best["current_verified_best"] = {
        "id": "F23_a1",
        "baseline_label": "B1A-RSI1",
        "revision": "f23-a1-formal",
        "status": "VERIFIED_PROMOTED",
        "source_tree_sha256": deploy["source_tree_sha256"],
        "binary_provenance_sha256": deploy["binary_provenance_sha256"],
        "infx_output_tput_tps": mean_infx,
        "aiperf_output_tput_tps": mean_aiperf,
        "cumulative_gain_pct": cumulative,
        "matched_control_gain_pct": matched,
        "patch_series": [str(patch)],
    }
    best["provisional_best"] = None

    # Rebuild the diagnostic trajectory from the attempt ledger (never mix durations
    # against the frozen 3600 s denominator).
    diag = []
    for row in attempt_rows:
        step = {
            "attempt_index": row["attempt_index"],
            "candidate_id": row["candidate_id"],
            "attempt_no": row["attempt_no"],
            "revision": row.get("candidate_revision"),
            "decision": row.get("decision"),
            "screen_900s_infx_tps": row.get("screen_tps"),
            "diag_1800s_infx_tps": row.get("diag_tps"),
            "delta_1800s_pct_vs_matched_control": row.get("delta_vs_parent_pct"),
            "gpu_hours_cumulative": row.get("gpu_hours_cumulative"),
        }
        diag.append(step)
    best["diagnostic_trajectory"] = diag
    best["verified_trajectory"] = [
        {
            "step": 0,
            "id": "B1A",
            "infx_output_tput_tps": FROZEN["infx_output_tput_tps"],
            "gpu_hours_cumulative": 0.0,
            "status": "VERIFIED_BASELINE",
        },
        {
            "step": 1,
            "id": "F23_a1",
            "infx_output_tput_tps": mean_infx,
            "matched_control_infx_tps": ctrl_stats["infx_output_tput_tps"]["mean"],
            "gain_vs_matched_control_pct": matched,
            "cumulative_gain_pct": cumulative,
            "gpu_hours_cumulative": gpu_hours_total,
            "status": "VERIFIED_PROMOTED",
        },
    ]
    best["trajectory"] = best["verified_trajectory"]
    BEST.write_text(json.dumps(best, indent=2) + "\n")

    # Fill the formal result into the attempt ledger row (append-preserving: same row).
    lines = ATTEMPTS.read_text().splitlines()
    out_lines = []
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        if row["candidate_id"] == "F23" and row["attempt_no"] == 1:
            row["formal_tps"] = mean_infx
            row["formal_aiperf_tps"] = mean_aiperf
            row["decision"] = "ACCEPT_VERIFIED_PROMOTED"
            row["formal_delta_vs_matched_control_pct"] = matched
            row["formal_run_dirs"] = decision["runs"]
            row["formal_correctness_status"] = "PASS_WITH_DISCLOSED_STRESS_CONTENT_16_OF_17"
            stale = "17/17 session_header & concurrent_stress"
            if stale in (row.get("notes") or ""):
                row["notes"] = row["notes"].replace(
                    stale,
                    "pre-formal screen: 17/17 session_header and 17/17 stress; formal correctness_full "
                    "supersedes it: functional 8/8, numerical 8/8 at 0.0, local suite 17/17, "
                    "stress content 16/17 with 0 request errors, GSM8K 0.9727066, real AL 2.998",
                )
            line = json.dumps(row)
        out_lines.append(line)
    ATTEMPTS.write_text("\n".join(out_lines) + "\n")

    print("PROMOTED F23_a1 -> B1A-RSI1")
    print(json.dumps({k: decision[k] for k in (
        "formal_3600s_mean_infx_tps", "matched_control_mean_infx_tps",
        "gain_vs_matched_control_pct", "gain_vs_frozen_b1a_pct",
        "target_10pct_status")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
