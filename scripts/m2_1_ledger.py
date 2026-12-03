#!/usr/bin/env python3
"""Atomic ledger, budget, attempt, and knowledge-base manager for RSI-001 M2.1."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

BUDGET_PATH = Path("experiments/m2.1/budget_ledger.json")
ATTEMPT_PATH = Path("experiments/m2.1/attempt_ledger.jsonl")
BEST_PATH = Path("experiments/m2.1/best_so_far.json")
RESOURCE_PATH = Path("experiments/m2.1/resource_ledger.json")
REGISTRY_PATH = Path("experiments/m2.1/candidate_registry.json")
KNOWLEDGE_PATH = Path("knowledge/optimization_history/m2.1.jsonl")


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def cmd_start_session(args: argparse.Namespace) -> None:
    budget = read_json(BUDGET_PATH)
    res = read_json(RESOURCE_PATH)
    hard_limit = float(budget["limits"]["hard_gpu_hours"])
    used = float(budget["usage"]["gpu_hours_used"])
    if used >= hard_limit:
        raise SystemExit(f"REFUSED: hard GPU-hour ceiling reached ({used:.4f} >= {hard_limit})")

    sid = f"m21-gpu-{len(budget['gpu_sessions']) + 1:03d}-{args.purpose}"
    entry = {
        "session_id": sid,
        "phase": args.phase,
        "purpose": args.purpose,
        "candidate_id": args.candidate_id,
        "container": args.container,
        "gpu_count": args.gpus,
        "start_utc": now_utc(),
        "end_utc": None,
        "duration_s": None,
        "gpu_hours": None,
        "status": "ACTIVE",
        "notes": args.notes or "",
    }
    budget["gpu_sessions"].append(entry)
    res["gpu_sessions"].append(dict(entry))
    write_json(BUDGET_PATH, budget)
    write_json(RESOURCE_PATH, res)
    print(sid)


def cmd_end_session(args: argparse.Namespace) -> None:
    budget = read_json(BUDGET_PATH)
    res = read_json(RESOURCE_PATH)
    end = now_utc()
    end_dt = dt.datetime.strptime(end, "%Y-%m-%dT%H:%M:%SZ")

    target = None
    for s in reversed(budget["gpu_sessions"]):
        if s["session_id"] == args.session_id or (args.session_id == "latest" and s["status"] == "ACTIVE"):
            target = s
            break
    if target is None:
        raise SystemExit(f"Session not found: {args.session_id}")

    start_dt = dt.datetime.strptime(target["start_utc"], "%Y-%m-%dT%H:%M:%SZ")
    dur = max(1.0, (end_dt - start_dt).total_seconds())
    gh = round((dur / 3600.0) * int(target["gpu_count"]), 4)
    target["end_utc"] = end
    target["duration_s"] = round(dur, 1)
    target["gpu_hours"] = gh
    target["status"] = args.status
    if args.notes:
        target["notes"] = (target["notes"] + " | " if target["notes"] else "") + args.notes

    for s in res["gpu_sessions"]:
        if s["session_id"] == target["session_id"]:
            s.update(target)
            break

    total_sec = sum(float(s["duration_s"] or 0.0) for s in budget["gpu_sessions"])
    total_gh = round(sum(float(s["gpu_hours"] or 0.0) for s in budget["gpu_sessions"]), 4)
    by_phase: dict[str, float] = {
        "phase3_control": 0.0,
        "phase4_5_profiling": 0.0,
        "phase7_9_candidates": 0.0,
        "phase14_final_validation": 0.0,
    }
    for s in budget["gpu_sessions"]:
        ph = s.get("phase") or "phase7_9_candidates"
        by_phase[ph] = round(by_phase.get(ph, 0.0) + float(s["gpu_hours"] or 0.0), 4)

    budget["usage"]["wall_clock_gpu_seconds"] = round(total_sec, 1)
    budget["usage"]["gpu_hours_used"] = total_gh
    budget["usage"]["gpu_hours_by_phase"] = by_phase

    res["totals"]["wall_clock_gpu_seconds"] = round(total_sec, 1)
    res["totals"]["gpu_hours_used"] = total_gh
    if args.peak_dram_gib is not None:
        res["totals"]["peak_host_dram_gib"] = max(float(res["totals"]["peak_host_dram_gib"]), args.peak_dram_gib)
    if args.peak_hbm_mib is not None:
        res["totals"]["peak_hbm_mib"] = max(int(res["totals"]["peak_hbm_mib"]), args.peak_hbm_mib)
    if args.min_disk_gib is not None:
        res["totals"]["min_disk_free_gib_observed"] = min(int(res["totals"]["min_disk_free_gib_observed"]), args.min_disk_gib)

    write_json(BUDGET_PATH, budget)
    write_json(RESOURCE_PATH, res)
    print(f"Closed {target['session_id']}: {dur:.1f}s ({gh:.4f} GPUh), total={total_gh:.4f} GPUh")


def cmd_record_stage_time(args: argparse.Namespace) -> None:
    res = read_json(RESOURCE_PATH)
    key = f"{args.stage}_s"
    if key not in res["stage_durations_s"]:
        raise SystemExit(f"Unknown stage {args.stage}; expected one of {list(res['stage_durations_s'].keys())}")
    res["stage_durations_s"][key] = round(float(res["stage_durations_s"][key]) + args.seconds, 2)
    write_json(RESOURCE_PATH, res)
    print(f"Added {args.seconds:.2f}s to {key} -> {res['stage_durations_s'][key]:.2f}s")


def cmd_record_attempt(args: argparse.Namespace) -> None:
    budget = read_json(BUDGET_PATH)
    limits = budget["limits"]
    usage = budget["usage"]

    cid = args.candidate_id
    counts_attempt = not args.infra_invalid
    by_cand = usage["attempts_by_candidate"]
    cur_cand_attempts = int(by_cand.get(cid, 0))

    if counts_attempt:
        if cur_cand_attempts >= int(limits["attempts_per_candidate_max"]):
            raise SystemExit(f"REFUSED: {cid} already reached max attempts ({cur_cand_attempts})")
        if int(usage["total_attempts_used"]) >= int(limits["total_attempts_max"]):
            raise SystemExit(f"REFUSED: total attempts reached max ({usage['total_attempts_used']})")
        is_new_cand = cid not in by_cand
        if is_new_cand:
            if args.category == "framework":
                if usage["framework_candidates_used"] >= limits["framework_candidates_max"]:
                    raise SystemExit("REFUSED: framework candidate limit (4) reached")
                usage["framework_candidates_used"] += 1
            elif args.category == "kernel":
                if usage["kernel_candidates_used"] >= limits["kernel_candidates_max"]:
                    raise SystemExit("REFUSED: kernel candidate limit (4) reached")
                usage["kernel_candidates_used"] += 1
            else:
                raise SystemExit(f"Unknown category: {args.category}")
            usage["total_candidates_used"] += 1
        by_cand[cid] = cur_cand_attempts + 1
        usage["total_attempts_used"] += 1
        attempt_no = by_cand[cid]
        global_idx = usage["total_attempts_used"]
    else:
        attempt_no = cur_cand_attempts
        global_idx = usage["total_attempts_used"]

    write_json(BUDGET_PATH, budget)

    row: dict[str, Any] = {
        "timestamp_utc": now_utc(),
        "attempt_index": global_idx,
        "candidate_id": cid,
        "category": args.category,
        "attempt_no": attempt_no,
        "counts_toward_budget": counts_attempt,
        "parent_revision": args.parent_revision,
        "candidate_revision": args.candidate_revision,
        "patch_path": args.patch_path,
        "build_ok": args.build_ok,
        "correctness_status": args.correctness_status,
        "dispatch_proven": args.dispatch_proven,
        "screen_tps": args.screen_tps,
        "diag_tps": args.diag_tps,
        "formal_tps": args.formal_tps,
        "delta_vs_parent_pct": args.delta_vs_parent_pct,
        "decision": args.decision,
        "failure_mechanism": args.failure_mechanism,
        "gpu_hours_cumulative": usage["gpu_hours_used"],
        "notes": args.notes or "",
    }
    if args.extra_json:
        row["extra"] = json.loads(args.extra_json)
    append_jsonl(ATTEMPT_PATH, row)

    best = read_json(BEST_PATH)
    cur_best = best["current_verified_best"]
    best["trajectory"].append({
        "step": len(best["trajectory"]),
        "attempt_index": global_idx,
        "id": cid if args.decision == "VERIFIED_PROMOTED" else cur_best["id"],
        "candidate_id": cid,
        "attempt_no": attempt_no,
        "parent_id": args.parent_revision,
        "status": args.decision,
        "infx_output_tput_tps": cur_best["infx_output_tput_tps"],
        "cumulative_gain_pct": cur_best["cumulative_gain_pct"],
        "gpu_hours_cumulative": usage["gpu_hours_used"],
    })
    write_json(BEST_PATH, best)
    print(f"Recorded {cid} attempt={attempt_no} (global={global_idx}/24) decision={args.decision}")


def cmd_update_best(args: argparse.Namespace) -> None:
    best = read_json(BEST_PATH)
    denom = float(best["baseline_denominator"]["infx_output_tput_tps"])
    gain_pct = round(100.0 * (args.infx_tps / denom - 1.0), 4)
    entry = {
        "id": args.candidate_id,
        "revision": args.revision,
        "status": args.status,
        "infx_output_tput_tps": round(args.infx_tps, 4),
        "aiperf_output_tput_tps": round(args.aiperf_tps, 4) if args.aiperf_tps is not None else None,
        "cumulative_gain_pct": gain_pct,
        "patch_series": json.loads(args.patch_series),
    }
    if args.provisional:
        best["provisional_best"] = entry
    else:
        best["current_verified_best"] = entry
        if best["trajectory"]:
            best["trajectory"][-1]["id"] = args.candidate_id
            best["trajectory"][-1]["infx_output_tput_tps"] = round(args.infx_tps, 4)
            best["trajectory"][-1]["cumulative_gain_pct"] = gain_pct
    write_json(BEST_PATH, best)
    print(f"Updated {'provisional' if args.provisional else 'verified'} best -> {args.candidate_id} ({args.infx_tps:.2f} tok/s, {gain_pct:+.2f}%)")


def cmd_add_knowledge(args: argparse.Namespace) -> None:
    row = json.loads(args.json_str)
    row.setdefault("timestamp_utc", now_utc())
    append_jsonl(KNOWLEDGE_PATH, row)
    print(f"Appended knowledge entry for {row.get('candidate_id', 'unknown')}")


def cmd_status(_: argparse.Namespace) -> None:
    budget = read_json(BUDGET_PATH)
    best = read_json(BEST_PATH)
    res = read_json(RESOURCE_PATH)
    print(json.dumps({
        "usage": budget["usage"],
        "limits": {
            "preferred_gpu_hours": budget["limits"]["preferred_gpu_hours"],
            "hard_gpu_hours": budget["limits"]["hard_gpu_hours"],
            "reserved_final_validation_gpu_hours": budget["limits"]["reserved_final_validation_gpu_hours"],
            "total_attempts_max": budget["limits"]["total_attempts_max"],
        },
        "current_verified_best": best["current_verified_best"],
        "provisional_best": best["provisional_best"],
        "active_sessions": [s for s in budget["gpu_sessions"] if s["status"] == "ACTIVE"],
        "stage_durations_s": res["stage_durations_s"],
    }, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("start-session")
    ps.add_argument("--phase", required=True, choices=["phase3_control", "phase4_5_profiling", "phase7_9_candidates", "phase14_final_validation"])
    ps.add_argument("--purpose", required=True)
    ps.add_argument("--candidate-id", default="B1A")
    ps.add_argument("--container", required=True)
    ps.add_argument("--gpus", type=int, default=4)
    ps.add_argument("--notes", default="")
    ps.set_defaults(func=cmd_start_session)

    pe = sub.add_parser("end-session")
    pe.add_argument("--session-id", default="latest")
    pe.add_argument("--status", default="COMPLETED")
    pe.add_argument("--notes", default="")
    pe.add_argument("--peak-dram-gib", type=float, default=None)
    pe.add_argument("--peak-hbm-mib", type=int, default=None)
    pe.add_argument("--min-disk-gib", type=int, default=None)
    pe.set_defaults(func=cmd_end_session)

    pt = sub.add_parser("record-stage-time")
    pt.add_argument("--stage", required=True)
    pt.add_argument("--seconds", type=float, required=True)
    pt.set_defaults(func=cmd_record_stage_time)

    pa = sub.add_parser("record-attempt")
    pa.add_argument("--candidate-id", required=True)
    pa.add_argument("--category", required=True, choices=["framework", "kernel"])
    pa.add_argument("--parent-revision", required=True)
    pa.add_argument("--candidate-revision", required=True)
    pa.add_argument("--patch-path", default="")
    pa.add_argument("--build-ok", action="store_true")
    pa.add_argument("--correctness-status", default="NOT_TESTED")
    pa.add_argument("--dispatch-proven", action="store_true")
    pa.add_argument("--screen-tps", type=float, default=None)
    pa.add_argument("--diag-tps", type=float, default=None)
    pa.add_argument("--formal-tps", type=float, default=None)
    pa.add_argument("--delta-vs-parent-pct", type=float, default=None)
    pa.add_argument("--decision", required=True)
    pa.add_argument("--failure-mechanism", default=None)
    pa.add_argument("--infra-invalid", action="store_true")
    pa.add_argument("--notes", default="")
    pa.add_argument("--extra-json", default="")
    pa.set_defaults(func=cmd_record_attempt)

    pb = sub.add_parser("update-best")
    pb.add_argument("--candidate-id", required=True)
    pb.add_argument("--revision", required=True)
    pb.add_argument("--status", default="VERIFIED_PROMOTED")
    pb.add_argument("--infx-tps", type=float, required=True)
    pb.add_argument("--aiperf-tps", type=float, default=None)
    pb.add_argument("--patch-series", default="[]")
    pb.add_argument("--provisional", action="store_true")
    pb.set_defaults(func=cmd_update_best)

    pk = sub.add_parser("add-knowledge")
    pk.add_argument("--json-str", required=True)
    pk.set_defaults(func=cmd_add_knowledge)

    pst = sub.add_parser("status")
    pst.set_defaults(func=cmd_status)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
