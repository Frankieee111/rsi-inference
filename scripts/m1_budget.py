#!/usr/bin/env python3
"""Persistent budget and retry ledger manager for RSI-001 M1 (writes to gitignored runs/m1/budget_ledger.json)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

LEDGER_PATH = Path("runs/m1/budget_ledger.json")

RETRY_LIMITS = {
    "recipe_retrieval": 3,
    "image_retrieval": 3,
    "dependency_repair": 3,
    "tokenizer_repair": 3,
    "model_launch": 3,
    "formal_benchmark": 5,
    "diagnostic_benchmark": 2,
    "system_profiling": 2,
    "kernel_profiling": 3,
    "final_validation_repair": 3,
}


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_ledger(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_ledger(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def cmd_init(args: argparse.Namespace) -> None:
    if LEDGER_PATH.exists() and not args.force:
        print(f"Ledger already exists at {LEDGER_PATH}")
        return
    data = {
        "campaign": "RSI-001",
        "milestone": "M1",
        "authorization": {
            "approved_gpus": [0, 1, 2, 3],
            "gpu_count": 4,
            "start_utc": now_utc(),
            "hard_deadline_utc": "2026-12-02T01:15:00Z",
            "mandatory_cutoff_utc": "2026-12-02T00:45:00Z",
            "preferred_gpu_hours": 28.0,
            "ceiling_gpu_hours": 48.0,
        },
        "retry_limits": RETRY_LIMITS,
        "attempts_used": {k: 0 for k in RETRY_LIMITS},
        "attempt_records": [],
        "gpu_sessions": [],
        "totals": {
            "gpu_hours_used": 0.0,
            "wall_clock_gpu_seconds": 0.0,
            "model_weight_downloads": 0,
        },
    }
    save_ledger(LEDGER_PATH, data)
    print(f"Initialized {LEDGER_PATH}")


def cmd_start_session(args: argparse.Namespace) -> None:
    data = load_ledger(LEDGER_PATH)
    sid = f"gpu-{len(data['gpu_sessions']) + 1:03d}-{args.purpose}"
    data["gpu_sessions"].append({
        "session_id": sid,
        "purpose": args.purpose,
        "container": args.container,
        "gpu_count": args.gpus,
        "start_utc": now_utc(),
        "end_utc": None,
        "duration_s": None,
        "gpu_hours": None,
        "status": "ACTIVE",
        "notes": args.notes or "",
    })
    save_ledger(LEDGER_PATH, data)
    print(sid)


def cmd_end_session(args: argparse.Namespace) -> None:
    data = load_ledger(LEDGER_PATH)
    end = now_utc()
    end_dt = dt.datetime.strptime(end, "%Y-%m-%dT%H:%M:%SZ")
    for s in reversed(data["gpu_sessions"]):
        if s["session_id"] == args.session_id or (args.session_id == "latest" and s["status"] == "ACTIVE"):
            start_dt = dt.datetime.strptime(s["start_utc"], "%Y-%m-%dT%H:%M:%SZ")
            dur = max(1.0, (end_dt - start_dt).total_seconds())
            gh = round((dur / 3600.0) * s["gpu_count"], 4)
            s["end_utc"] = end
            s["duration_s"] = round(dur, 1)
            s["gpu_hours"] = gh
            s["status"] = args.status
            if args.notes:
                s["notes"] = (s["notes"] + " | " if s["notes"] else "") + args.notes
            break
    else:
        raise SystemExit(f"Session not found: {args.session_id}")
    total_sec = sum(s["duration_s"] or 0.0 for s in data["gpu_sessions"])
    total_gh = round(sum(s["gpu_hours"] or 0.0 for s in data["gpu_sessions"]), 4)
    data["totals"]["wall_clock_gpu_seconds"] = round(total_sec, 1)
    data["totals"]["gpu_hours_used"] = total_gh
    save_ledger(LEDGER_PATH, data)
    print(f"Closed {s['session_id']}: {dur:.1f}s ({gh:.4f} GPUh), total={total_gh:.4f} GPUh")


def cmd_attempt(args: argparse.Namespace) -> None:
    data = load_ledger(LEDGER_PATH)
    cat = args.category
    if cat not in data["attempts_used"]:
        raise SystemExit(f"Unknown category: {cat}")
    data["attempts_used"][cat] += 1
    count = data["attempts_used"][cat]
    limit = data["retry_limits"][cat]
    data["attempt_records"].append({
        "timestamp_utc": now_utc(),
        "category": cat,
        "attempt_no": count,
        "limit": limit,
        "outcome": args.outcome,
        "detail": args.detail,
    })
    save_ledger(LEDGER_PATH, data)
    print(f"Recorded {cat} attempt {count}/{limit}: {args.outcome}")


def cmd_status(_: argparse.Namespace) -> None:
    data = load_ledger(LEDGER_PATH)
    print(json.dumps({
        "totals": data["totals"],
        "attempts_used": data["attempts_used"],
        "active_sessions": [s for s in data["gpu_sessions"] if s["status"] == "ACTIVE"],
    }, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    p_init = sub.add_parser("init")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    p_s = sub.add_parser("start-session")
    p_s.add_argument("--purpose", required=True)
    p_s.add_argument("--container", required=True)
    p_s.add_argument("--gpus", type=int, default=4)
    p_s.add_argument("--notes", default="")
    p_s.set_defaults(func=cmd_start_session)

    p_e = sub.add_parser("end-session")
    p_e.add_argument("--session-id", default="latest")
    p_e.add_argument("--status", default="COMPLETED")
    p_e.add_argument("--notes", default="")
    p_e.set_defaults(func=cmd_end_session)

    p_a = sub.add_parser("attempt")
    p_a.add_argument("--category", required=True)
    p_a.add_argument("--outcome", required=True)
    p_a.add_argument("--detail", required=True)
    p_a.set_defaults(func=cmd_attempt)

    p_st = sub.add_parser("status")
    p_st.set_defaults(func=cmd_status)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
