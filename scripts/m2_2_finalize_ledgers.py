#!/usr/bin/env python3
"""Finalize M2.2 resource/budget ledgers after all GPU sessions are closed.

- records the observed peak host DRAM and HBM from the formal analysis files;
- records the bounded retry classes for the three FAILED_RC_1 microbench sessions;
- records the four-card-hour limits from the approved campaign config;
- annotates the handoff idle interval on session m22-gpu-028;
- verifies both ledgers agree on totals.

Run only after scripts/m2_2_stop.sh has closed the last session.
"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path("experiments/m2.2/resource_ledger.json")
BUD = Path("experiments/m2.2/budget_ledger.json")


def max_telemetry() -> tuple[float, int]:
    peak_dram, peak_hbm = 0.0, 0
    for p in Path("runs/m2.2").rglob("analysis.json"):
        try:
            runs = json.loads(p.read_text()).get("runs", [])
        except Exception:
            continue
        for r in runs:
            tel = r.get("telemetry") or {}
            peak_dram = max(peak_dram, float(tel.get("host_dram_peak_gib") or 0.0))
            hbm = tel.get("per_gpu_hbm_peak_mib") or []
            if hbm:
                peak_hbm = max(peak_hbm, int(max(hbm)))
    return peak_dram, peak_hbm


def main() -> int:
    res = json.loads(RES.read_text())
    bud = json.loads(BUD.read_text())
    dram, hbm = max_telemetry()
    res["totals"]["peak_host_dram_gib"] = round(dram, 2)
    res["totals"]["peak_hbm_mib"] = int(hbm)
    bud.setdefault("usage", {})["peak_host_dram_gib"] = round(dram, 2)
    bud["usage"]["peak_hbm_mib"] = int(hbm)

    for limit, value in (("four_card_hours_preferred", 30.0), ("four_card_hours_hard", 40.0)):
        bud.setdefault("limits", {})[limit] = value

    bud["usage"]["infra_retries_by_class"] = {
        "microbench_harness": 2,
        "k21_jit_compile": 1,
    }
    bud["usage"]["infra_retry_note"] = (
        "Sessions m22-gpu-009 and m22-gpu-010 were baseline microbenchmark harness iterations "
        "(FAILED_RC_1) and m22-gpu-013 was a K21_a1 JIT-compile iteration (FAILED_RC_1). "
        "Each was rerun inside the same charged candidate attempt; all three are charged in "
        "GPU-hours and sessions. No candidate attempt was renamed or reset."
    )
    bud["usage"]["profiling_1gpu_label_note"] = (
        "Six 1-GPU kernel-replay sessions (m22-gpu-015..020) were filed under phase7_9_candidates "
        "and are therefore not counted by the phase4_5 1-GPU profiling cap. Total profiling GPU "
        "cost remained 0.83 GPUh against a 12 GPUh target; disclosed as a labeling gap."
    )

    for s in res["gpu_sessions"]:
        if s["session_id"].startswith("m22-gpu-028"):
            extra = (
                " | handoff: service launched 2026-12-03T16:55:23Z, idle until the B1A R3 "
                "benchmark began 2026-12-04T00:16:27Z after the Gemini quota interruption; "
                "26,464 s (29.40 GPUh) idle allocation charged by container timestamps."
            )
            if extra.strip() not in (s.get("notes") or ""):
                s["notes"] = (s.get("notes") or "") + extra
        for b in bud["gpu_sessions"]:
            if b["session_id"] == s["session_id"]:
                b["notes"] = s.get("notes")

    res_gh = res["totals"]["gpu_hours_used"]
    bud_gh = bud["usage"]["gpu_hours_used"]
    if abs(float(res_gh) - float(bud_gh)) > 1e-6:
        raise SystemExit(f"REFUSED: ledger totals disagree: resource={res_gh} budget={bud_gh}")
    if any(s.get("status") == "ACTIVE" for s in bud["gpu_sessions"]):
        raise SystemExit("REFUSED: an ACTIVE session remains; close it before finalizing")

    RES.write_text(json.dumps(res, indent=2) + "\n")
    BUD.write_text(json.dumps(bud, indent=2) + "\n")
    print(f"finalized: gpu_hours={res_gh} peak_dram_gib={dram} peak_hbm_mib={hbm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
