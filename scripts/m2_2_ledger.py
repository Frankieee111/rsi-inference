#!/usr/bin/env python3
"""Strict atomic ledger, lineage, provenance, and budget controller for RSI-001 M2.2."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_BASE = Path("experiments/m2.2")
DEFAULT_LOCAL_CFG = Path("configs/local/m2_2_resources.local.yaml")
DEFAULT_KNOWLEDGE = Path("knowledge/optimization_history/m2.2.jsonl")

IMAGE_DIGEST = "vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0"
UPSTREAM_VLLM_SHA = "40941f2c4ba96fba0a7e282a5355e89cd74d9ac5"
FROZEN_B1A_INFX_TPS = 3429.5661
FROZEN_B1A_AIPERF_TPS = 3411.4376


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


def compute_tree_sha256(root: Path, exclude_dirs: tuple[str, ...] = (".git", "__pycache__")) -> str:
    if not root.exists():
        raise FileNotFoundError(f"Missing tree path: {root}")
    h = hashlib.sha256()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in exclude_dirs)
        for fn in sorted(filenames):
            if fn.endswith((".pyc", ".pyo")):
                continue
            files.append(Path(dirpath) / fn)
    for fp in sorted(files):
        rel = fp.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        with fp.open("rb") as f:
            while chunk := f.read(1 << 16):
                h.update(chunk)
        h.update(b"\0")
    return h.hexdigest()


def compute_combined_provenance(
    vllm_wt: Path | None,
    flashinfer_wt: Path | None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    vllm_sha = compute_tree_sha256(vllm_wt) if vllm_wt and vllm_wt.exists() else "IMAGE_FROZEN"
    fi_sha = compute_tree_sha256(flashinfer_wt) if flashinfer_wt and flashinfer_wt.exists() else "IMAGE_FROZEN"
    # Hash JIT/autotune binary cache file names & sizes if present
    bin_h = hashlib.sha256()
    bin_h.update(IMAGE_DIGEST.encode("utf-8"))
    bin_h.update(vllm_sha.encode("utf-8"))
    bin_h.update(fi_sha.encode("utf-8"))
    if cache_dir and cache_dir.exists():
        for fp in sorted(cache_dir.rglob("*")):
            if fp.is_file() and fp.suffix in (".so", ".cubin", ".ptx", ".json"):
                rel = fp.relative_to(cache_dir).as_posix()
                bin_h.update(f"{rel}:{fp.stat().st_size}".encode("utf-8"))
    return {
        "image_digest": IMAGE_DIGEST,
        "upstream_vllm_sha": UPSTREAM_VLLM_SHA,
        "vllm_tree_sha256": vllm_sha,
        "flashinfer_tree_sha256": fi_sha,
        "source_tree_sha256": hashlib.sha256(f"{vllm_sha}:{fi_sha}".encode()).hexdigest(),
        "binary_provenance_sha256": bin_h.hexdigest(),
    }


def ledger_paths(base_dir: Path) -> dict[str, Path]:
    return {
        "campaign": base_dir / "campaign.json",
        "budget": base_dir / "budget_ledger.json",
        "registry": base_dir / "candidate_registry.json",
        "attempt": base_dir / "attempt_ledger.jsonl",
        "best": base_dir / "best_so_far.json",
        "resource": base_dir / "resource_ledger.json",
        "formal": base_dir / "formal_comparison.json",
    }


def init_ledgers(
    base_dir: Path,
    local_cfg_path: Path,
    vllm_wt: Path | None,
    flashinfer_wt: Path | None,
) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    paths = ledger_paths(base_dir)
    lcfg = yaml.safe_load(local_cfg_path.read_text(encoding="utf-8"))
    auth = lcfg["authorization"]
    bud = lcfg["budgets"]
    prov = compute_combined_provenance(vllm_wt, flashinfer_wt, None)

    campaign = {
        "schema_version": 2,
        "campaign_id": "RSI-001",
        "milestone": "M2.2",
        "title": "DEP Critical-Path Driven Autonomous RSI",
        "infrastructure_selection": "RETAIN_NATIVE_VLLM",
        "status": "IN_PROGRESS",
        "started_utc": auth["start_utc"],
        "authorization": auth,
        "base_provenance": prov,
    }
    write_json(paths["campaign"], campaign)

    budget = {
        "schema_version": 2,
        "campaign": "RSI-001",
        "milestone": "M2.2",
        "approval_status": bud["approval_status"],
        "limits": {
            "framework_candidates_max": bud["framework_candidates_max"],
            "kernel_candidates_max": bud["kernel_candidates_max"],
            "total_candidates_max": bud["total_candidates_max"],
            "attempts_per_candidate_max": bud["attempts_per_candidate_max"],
            "total_attempts_max": bud["total_attempts_max"],
            "preferred_gpu_hours": bud["preferred_gpu_hours"],
            "hard_gpu_hours": bud["hard_gpu_hours"],
            "reserved_final_validation_gpu_hours": bud["reserved_final_validation_gpu_hours"],
            "profiling_target_gpu_hours": bud["profiling_target_gpu_hours"],
            "profiling_max_4rank_sessions": bud["profiling_max_4rank_sessions"],
            "profiling_max_1gpu_sessions": bud["profiling_max_1gpu_sessions"],
            "diag_reps_max": bud["diag_reps_max"],
            "intermediate_confirm_max": bud["intermediate_confirm_max"],
            "formal_attempts_per_condition_max": bud["formal_attempts_per_condition_max"],
            "infra_retry_per_class_max": bud["infra_retry_per_class_max"],
            "host_dram_gib": bud["host_dram_gib"],
            "min_root_fs_free_gib": bud["min_root_fs_free_gib"],
            "planning_warning_disk_free_gib": bud["planning_warning_disk_free_gib"],
        },
        "usage": {
            "framework_candidates_used": 0,
            "kernel_candidates_used": 0,
            "total_candidates_used": 0,
            "total_attempts_used": 0,
            "attempts_by_candidate": {},
            "infra_retries_by_class": {},
            "profiling_4rank_sessions_used": 0,
            "profiling_1gpu_sessions_used": 0,
            "gpu_hours_used": 0.0,
            "gpu_hours_by_phase": {
                "phase3_control": 0.0,
                "phase4_5_profiling": 0.0,
                "phase7_9_candidates": 0.0,
                "phase14_final_validation": 0.0,
            },
            "wall_clock_gpu_seconds": 0.0,
            "model_weight_downloads": 0,
        },
        "gpu_sessions": [],
    }
    write_json(paths["budget"], budget)

    registry = {
        "schema_version": 2,
        "campaign_id": "RSI-001",
        "milestone": "M2.2",
        "baseline_parent": "B1A",
        "limits": {
            "max_framework_candidates": bud["framework_candidates_max"],
            "max_kernel_candidates": bud["kernel_candidates_max"],
            "max_attempts_per_candidate": bud["attempts_per_candidate_max"],
            "max_total_attempts": bud["total_attempts_max"],
        },
        "candidates": [],
    }
    write_json(paths["registry"], registry)

    best = {
        "schema_version": 2,
        "campaign": "RSI-001",
        "milestone": "M2.2",
        "baseline_denominator": {
            "baseline_id": "B1A-dsv41flash-1017-vllm-b200-4gpu-dp4-ep4-router-c66",
            "infx_output_tput_tps": FROZEN_B1A_INFX_TPS,
            "aiperf_output_tput_tps": FROZEN_B1A_AIPERF_TPS,
            "mean_ttft_ms": 1957.6568,
            "mean_itl_ms": 3.6843,
            "mean_tpot_ms": 3.6042,
        },
        "verified_parents": {
            "B1A": {
                "id": "B1A",
                "revision": "b1a-base",
                "status": "VERIFIED_BASELINE",
                "eligible_as_parent": True,
                "source_tree_sha256": prov["source_tree_sha256"],
                "binary_provenance_sha256": prov["binary_provenance_sha256"],
                "vllm_tree_sha256": prov["vllm_tree_sha256"],
                "flashinfer_tree_sha256": prov["flashinfer_tree_sha256"],
                "correctness_gate": "PASS",
                "formal_3x3600_gate": "PASS",
                "infx_output_tput_tps": FROZEN_B1A_INFX_TPS,
                "aiperf_output_tput_tps": FROZEN_B1A_AIPERF_TPS,
                "cumulative_gain_pct": 0.0,
                "patch_series": [],
            }
        },
        "current_verified_best": {
            "id": "B1A",
            "revision": "b1a-base",
            "status": "VERIFIED_BASELINE",
            "source_tree_sha256": prov["source_tree_sha256"],
            "binary_provenance_sha256": prov["binary_provenance_sha256"],
            "infx_output_tput_tps": FROZEN_B1A_INFX_TPS,
            "aiperf_output_tput_tps": FROZEN_B1A_AIPERF_TPS,
            "cumulative_gain_pct": 0.0,
            "patch_series": [],
        },
        "provisional_best": None,
        "trajectory": [
            {
                "step": 0,
                "attempt_index": 0,
                "id": "B1A",
                "parent_id": None,
                "status": "VERIFIED_BASELINE",
                "infx_output_tput_tps": FROZEN_B1A_INFX_TPS,
                "cumulative_gain_pct": 0.0,
                "gpu_hours_cumulative": 0.0,
            }
        ],
    }
    write_json(paths["best"], best)

    resource = {
        "schema_version": 2,
        "campaign": "RSI-001",
        "milestone": "M2.2",
        "stage_durations_s": {
            "build_s": 0.0,
            "startup_s": 0.0,
            "warmup_s": 0.0,
            "benchmark_s": 0.0,
            "correctness_s": 0.0,
            "profiling_s": 0.0,
            "cleanup_s": 0.0,
        },
        "totals": {
            "wall_clock_gpu_seconds": 0.0,
            "gpu_hours_used": 0.0,
            "peak_host_dram_gib": 0.0,
            "peak_hbm_mib": 0,
            "min_disk_free_gib_observed": lcfg["limits"]["disk_before_free_gib"],
            "disk_planning_warning_triggered": lcfg["limits"]["disk_before_free_gib"] < bud["planning_warning_disk_free_gib"],
        },
        "gpu_sessions": [],
    }
    write_json(paths["resource"], resource)

    if not paths["attempt"].exists():
        paths["attempt"].write_text("", encoding="utf-8")


def validate_parent_eligibility(
    best: dict[str, Any],
    parent_id: str,
    expected_source_sha: str | None = None,
    expected_binary_sha: str | None = None,
) -> dict[str, Any]:
    """Fail-closed parent qualification check. Only B1A or VERIFIED_PROMOTED parents pass."""
    provisional = best.get("provisional_best")
    if provisional and provisional.get("id") == parent_id:
        raise ValueError(f"REFUSED_PARENT_PROVISIONAL: {parent_id} is PROVISIONAL and cannot be a parent")

    verified = best.get("verified_parents", {})
    if parent_id not in verified:
        raise ValueError(f"REFUSED_PARENT_UNQUALIFIED: {parent_id} is not in verified_parents")

    p = verified[parent_id]
    if not p.get("eligible_as_parent", False):
        raise ValueError(f"REFUSED_PARENT_INELIGIBLE: {parent_id} eligible_as_parent=False")
    if p.get("status") not in ("VERIFIED_BASELINE", "VERIFIED_PROMOTED"):
        raise ValueError(f"REFUSED_PARENT_STATUS: {parent_id} has invalid status {p.get('status')}")
    if p.get("correctness_gate") != "PASS":
        raise ValueError(f"REFUSED_PARENT_CORRECTNESS: {parent_id} correctness_gate={p.get('correctness_gate')}")
    if p.get("formal_3x3600_gate") != "PASS":
        raise ValueError(f"REFUSED_PARENT_FORMAL: {parent_id} formal_3x3600_gate={p.get('formal_3x3600_gate')}")
    if expected_source_sha and p.get("source_tree_sha256") != expected_source_sha:
        raise ValueError(
            f"REFUSED_STALE_SOURCE: parent {parent_id} source_sha={p.get('source_tree_sha256')} != live={expected_source_sha}"
        )
    if expected_binary_sha and p.get("binary_provenance_sha256") != expected_binary_sha:
        raise ValueError(
            f"REFUSED_STALE_BINARY: parent {parent_id} binary_sha={p.get('binary_provenance_sha256')} != live={expected_binary_sha}"
        )
    return p


def register_candidate(
    base_dir: Path,
    candidate: dict[str, Any],
    expected_parent_source_sha: str | None = None,
    expected_parent_binary_sha: str | None = None,
) -> dict[str, Any]:
    paths = ledger_paths(base_dir)
    budget = read_json(paths["budget"])
    registry = read_json(paths["registry"])
    best = read_json(paths["best"])

    cid = candidate["candidate_id"]
    cat = candidate["category"]
    parent_id = candidate["parent_id"]

    if any(c["candidate_id"] == cid for c in registry["candidates"]):
        raise ValueError(f"REFUSED_DUPLICATE_CANDIDATE: {cid} already registered")

    if cat == "framework":
        used = sum(1 for c in registry["candidates"] if c["category"] == "framework")
        if used >= int(budget["limits"]["framework_candidates_max"]):
            raise ValueError(f"REFUSED_FRAMEWORK_LIMIT: {used} >= {budget['limits']['framework_candidates_max']}")
    elif cat == "kernel":
        used = sum(1 for c in registry["candidates"] if c["category"] == "kernel")
        if used >= int(budget["limits"]["kernel_candidates_max"]):
            raise ValueError(f"REFUSED_KERNEL_LIMIT: {used} >= {budget['limits']['kernel_candidates_max']}")
    else:
        raise ValueError(f"REFUSED_CATEGORY: invalid category {cat}")

    # Reserve check before starting a new candidate
    remaining = float(budget["limits"]["hard_gpu_hours"]) - float(budget["usage"]["gpu_hours_used"])
    reserve = float(budget["limits"]["reserved_final_validation_gpu_hours"])
    if remaining <= reserve:
        raise ValueError(
            f"REFUSED_FINAL_RESERVE: remaining GPUh {remaining:.2f} <= reserved {reserve:.2f}"
        )

    parent_rec = validate_parent_eligibility(
        best,
        parent_id,
        expected_source_sha=expected_parent_source_sha,
        expected_binary_sha=expected_parent_binary_sha,
    )

    required_fields = [
        "candidate_id",
        "category",
        "parent_id",
        "title",
        "target_files",
        "falsifiable_mechanism",
        "supporting_evidence",
        "expected_critical_path_impact",
    ]
    missing = [f for f in required_fields if not candidate.get(f)]
    if missing:
        raise ValueError(f"REFUSED_INCOMPLETE_SPEC: missing {missing}")

    entry = dict(candidate)
    entry["parent_source_tree_sha256"] = parent_rec["source_tree_sha256"]
    entry["parent_binary_provenance_sha256"] = parent_rec["binary_provenance_sha256"]
    entry["attempts_used"] = 0
    entry["status"] = "REGISTERED"
    entry["registered_utc"] = now_utc()
    registry["candidates"].append(entry)
    write_json(paths["registry"], registry)
    return entry


def start_session(
    base_dir: Path,
    phase: str,
    purpose: str,
    candidate_id: str,
    container: str,
    gpus: int,
    notes: str = "",
    local_cfg_path: Path | None = None,
) -> str:
    paths = ledger_paths(base_dir)
    budget = read_json(paths["budget"])
    res = read_json(paths["resource"])
    limits = budget["limits"]
    usage = budget["usage"]

    if local_cfg_path and local_cfg_path.exists():
        lcfg = yaml.safe_load(local_cfg_path.read_text(encoding="utf-8"))
        cutoff_epoch = int(lcfg["authorization"]["cutoff_epoch"])
        if int(dt.datetime.now(dt.timezone.utc).timestamp()) >= cutoff_epoch:
            raise ValueError("REFUSED_DEADLINE: mandatory GPU cutoff reached")

    hard_limit = float(limits["hard_gpu_hours"])
    used = float(usage["gpu_hours_used"])
    if used >= hard_limit:
        raise ValueError(f"REFUSED_BUDGET_CEILING: {used:.4f} >= {hard_limit}")

    reserve = float(limits["reserved_final_validation_gpu_hours"])
    if phase == "phase7_9_candidates" and (hard_limit - used) <= reserve:
        raise ValueError(f"REFUSED_RESERVE_PROTECTED: remaining {(hard_limit - used):.2f} <= {reserve:.2f}")

    if phase == "phase4_5_profiling":
        prof_used = float(usage["gpu_hours_by_phase"].get("phase4_5_profiling", 0.0))
        if prof_used >= float(limits["profiling_target_gpu_hours"]):
            raise ValueError(
                f"REFUSED_PROFILING_BUDGET: {prof_used:.4f} >= {limits['profiling_target_gpu_hours']}"
            )
        if gpus == 4:
            if usage["profiling_4rank_sessions_used"] >= int(limits["profiling_max_4rank_sessions"]):
                raise ValueError("REFUSED_PROFILING_4RANK_SESSIONS: max 6 reached")
            usage["profiling_4rank_sessions_used"] += 1
        elif gpus == 1:
            if usage["profiling_1gpu_sessions_used"] >= int(limits["profiling_max_1gpu_sessions"]):
                raise ValueError("REFUSED_PROFILING_1GPU_SESSIONS: max 4 reached")
            usage["profiling_1gpu_sessions_used"] += 1

    sid = f"m22-gpu-{len(budget['gpu_sessions']) + 1:03d}-{purpose}"
    entry = {
        "session_id": sid,
        "phase": phase,
        "purpose": purpose,
        "candidate_id": candidate_id,
        "container": container,
        "gpu_count": gpus,
        "start_utc": now_utc(),
        "end_utc": None,
        "duration_s": None,
        "gpu_hours": None,
        "status": "ACTIVE",
        "notes": notes,
    }
    budget["gpu_sessions"].append(entry)
    res["gpu_sessions"].append(dict(entry))
    write_json(paths["budget"], budget)
    write_json(paths["resource"], res)
    return sid


def end_session(
    base_dir: Path,
    session_id: str = "latest",
    status: str = "COMPLETED",
    notes: str = "",
    peak_dram_gib: float | None = None,
    peak_hbm_mib: int | None = None,
    min_disk_gib: int | None = None,
) -> dict[str, Any]:
    paths = ledger_paths(base_dir)
    budget = read_json(paths["budget"])
    res = read_json(paths["resource"])
    end = now_utc()
    end_dt = dt.datetime.strptime(end, "%Y-%m-%dT%H:%M:%SZ")

    target = None
    for s in reversed(budget["gpu_sessions"]):
        if s["session_id"] == session_id or (session_id == "latest" and s["status"] == "ACTIVE"):
            target = s
            break
    if target is None:
        raise ValueError(f"Session not found: {session_id}")

    start_dt = dt.datetime.strptime(target["start_utc"], "%Y-%m-%dT%H:%M:%SZ")
    dur = max(1.0, (end_dt - start_dt).total_seconds())
    gh = round((dur / 3600.0) * int(target["gpu_count"]), 4)
    target["end_utc"] = end
    target["duration_s"] = round(dur, 1)
    target["gpu_hours"] = gh
    target["status"] = status
    if notes:
        target["notes"] = (target["notes"] + " | " if target["notes"] else "") + notes

    for s in res["gpu_sessions"]:
        if s["session_id"] == target["session_id"]:
            s.update(target)
            break

    total_sec = sum(float(s["duration_s"] or 0.0) for s in budget["gpu_sessions"])
    total_gh = round(sum(float(s["gpu_hours"] or 0.0) for s in budget["gpu_sessions"]), 4)
    by_phase = {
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
    if peak_dram_gib is not None:
        res["totals"]["peak_host_dram_gib"] = max(float(res["totals"]["peak_host_dram_gib"]), peak_dram_gib)
    if peak_hbm_mib is not None:
        res["totals"]["peak_hbm_mib"] = max(int(res["totals"]["peak_hbm_mib"]), peak_hbm_mib)
    if min_disk_gib is not None:
        res["totals"]["min_disk_free_gib_observed"] = min(int(res["totals"]["min_disk_free_gib_observed"]), min_disk_gib)

    write_json(paths["budget"], budget)
    write_json(paths["resource"], res)
    return target


def record_attempt(
    base_dir: Path,
    candidate_id: str,
    category: str,
    parent_id: str,
    candidate_revision: str,
    patch_path: str,
    build_ok: bool,
    correctness_status: str,
    dispatch_proven: bool,
    decision: str,
    source_tree_sha256: str = "",
    binary_provenance_sha256: str = "",
    screen_tps: float | None = None,
    diag_tps: float | None = None,
    formal_tps: float | None = None,
    delta_vs_parent_pct: float | None = None,
    failure_mechanism: str | None = None,
    infra_invalid: bool = False,
    infra_failure_class: str = "",
    notes: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    paths = ledger_paths(base_dir)
    budget = read_json(paths["budget"])
    best = read_json(paths["best"])
    registry = read_json(paths["registry"])
    limits = budget["limits"]
    usage = budget["usage"]

    validate_parent_eligibility(best, parent_id)

    by_cand = usage["attempts_by_candidate"]
    cur_cand_attempts = int(by_cand.get(candidate_id, 0))
    counts_attempt = not infra_invalid

    if counts_attempt:
        if cur_cand_attempts >= int(limits["attempts_per_candidate_max"]):
            raise ValueError(f"REFUSED_CANDIDATE_ATTEMPTS: {candidate_id} reached max ({cur_cand_attempts})")
        if int(usage["total_attempts_used"]) >= int(limits["total_attempts_max"]):
            raise ValueError(f"REFUSED_TOTAL_ATTEMPTS: reached max ({usage['total_attempts_used']})")
        is_new = candidate_id not in by_cand
        if is_new:
            if category == "framework":
                if usage["framework_candidates_used"] >= int(limits["framework_candidates_max"]):
                    raise ValueError("REFUSED_FRAMEWORK_CANDIDATE_LIMIT")
                usage["framework_candidates_used"] += 1
            elif category == "kernel":
                if usage["kernel_candidates_used"] >= int(limits["kernel_candidates_max"]):
                    raise ValueError("REFUSED_KERNEL_CANDIDATE_LIMIT")
                usage["kernel_candidates_used"] += 1
            else:
                raise ValueError(f"REFUSED_CATEGORY: {category}")
            usage["total_candidates_used"] += 1
        by_cand[candidate_id] = cur_cand_attempts + 1
        usage["total_attempts_used"] += 1
        attempt_no = by_cand[candidate_id]
        global_idx = usage["total_attempts_used"]
    else:
        cls = infra_failure_class or "unspecified"
        cls_used = int(usage["infra_retries_by_class"].get(cls, 0))
        if cls_used >= int(limits["infra_retry_per_class_max"]):
            raise ValueError(f"REFUSED_INFRA_RETRY_LIMIT: class={cls} reached {cls_used}")
        usage["infra_retries_by_class"][cls] = cls_used + 1
        attempt_no = cur_cand_attempts
        global_idx = usage["total_attempts_used"]

    # Update registry if candidate is registered
    for c in registry["candidates"]:
        if c["candidate_id"] == candidate_id:
            if counts_attempt:
                c["attempts_used"] = attempt_no
            c["status"] = decision
            break
    write_json(paths["budget"], budget)
    write_json(paths["registry"], registry)

    row: dict[str, Any] = {
        "timestamp_utc": now_utc(),
        "attempt_index": global_idx,
        "candidate_id": candidate_id,
        "category": category,
        "attempt_no": attempt_no,
        "counts_toward_budget": counts_attempt,
        "infra_failure_class": infra_failure_class if infra_invalid else None,
        "parent_id": parent_id,
        "candidate_revision": candidate_revision,
        "patch_path": patch_path,
        "source_tree_sha256": source_tree_sha256,
        "binary_provenance_sha256": binary_provenance_sha256,
        "build_ok": build_ok,
        "correctness_status": correctness_status,
        "dispatch_proven": dispatch_proven,
        "screen_tps": screen_tps,
        "diag_tps": diag_tps,
        "formal_tps": formal_tps,
        "delta_vs_parent_pct": delta_vs_parent_pct,
        "decision": decision,
        "failure_mechanism": failure_mechanism,
        "gpu_hours_cumulative": usage["gpu_hours_used"],
        "notes": notes,
    }
    if extra:
        row["extra"] = extra
    append_jsonl(paths["attempt"], row)

    cur_best = best["current_verified_best"]
    best["trajectory"].append({
        "step": len(best["trajectory"]),
        "attempt_index": global_idx,
        "id": candidate_id if decision == "VERIFIED_PROMOTED" else cur_best["id"],
        "candidate_id": candidate_id,
        "attempt_no": attempt_no,
        "parent_id": parent_id,
        "status": decision,
        "infx_output_tput_tps": cur_best["infx_output_tput_tps"],
        "cumulative_gain_pct": cur_best["cumulative_gain_pct"],
        "gpu_hours_cumulative": usage["gpu_hours_used"],
    })
    write_json(paths["best"], best)
    return row


def promote_candidate(
    base_dir: Path,
    candidate_id: str,
    revision: str,
    infx_tps: float,
    aiperf_tps: float | None,
    patch_series: list[str],
    source_tree_sha256: str,
    binary_provenance_sha256: str,
    provisional: bool = False,
    correctness_report_path: Path | None = None,
    formal_comparison_path: Path | None = None,
    dispatch_proven: bool = False,
) -> dict[str, Any]:
    paths = ledger_paths(base_dir)
    best = read_json(paths["best"])
    denom = float(best["baseline_denominator"]["infx_output_tput_tps"])
    gain_pct = round(100.0 * (infx_tps / denom - 1.0), 4)

    if provisional:
        entry = {
            "id": candidate_id,
            "revision": revision,
            "status": "PROVISIONAL",
            "eligible_as_parent": False,
            "source_tree_sha256": source_tree_sha256,
            "binary_provenance_sha256": binary_provenance_sha256,
            "infx_output_tput_tps": round(infx_tps, 4),
            "aiperf_output_tput_tps": round(aiperf_tps, 4) if aiperf_tps is not None else None,
            "cumulative_gain_pct": gain_pct,
            "patch_series": patch_series,
        }
        best["provisional_best"] = entry
        write_json(paths["best"], best)
        return entry

    # Fail-closed verified promotion checks
    if not source_tree_sha256 or not binary_provenance_sha256:
        raise ValueError("REFUSED_PROMOTION_NO_PROVENANCE: missing source/binary SHA256")
    if not dispatch_proven:
        raise ValueError("REFUSED_PROMOTION_DISPATCH: dispatch_proven=False")
    if correctness_report_path is None or not correctness_report_path.is_file():
        raise ValueError("REFUSED_PROMOTION_NO_CORRECTNESS: missing correctness report")
    corr = read_json(correctness_report_path)
    if corr.get("overall_status") != "PASS":
        raise ValueError(f"REFUSED_PROMOTION_CORRECTNESS: overall_status={corr.get('overall_status')}")
    for req_gate in ("functional_gate", "numerical_gate", "local_suite_gate", "concurrent_stress_gate", "gsm8k_gate"):
        if corr.get(req_gate, {}).get("status") != "PASS":
            raise ValueError(f"REFUSED_PROMOTION_GATE_{req_gate.upper()}: {corr.get(req_gate)}")

    if formal_comparison_path is None or not formal_comparison_path.is_file():
        raise ValueError("REFUSED_PROMOTION_NO_FORMAL: missing formal comparison JSON")
    fc = read_json(formal_comparison_path)
    if fc.get("candidate_id") != candidate_id:
        raise ValueError(f"REFUSED_PROMOTION_ID_MISMATCH: {fc.get('candidate_id')} != {candidate_id}")
    if int(fc.get("formal_valid_runs_count", 0)) < 3:
        raise ValueError(f"REFUSED_PROMOTION_REPS: {fc.get('formal_valid_runs_count')} < 3")
    if fc.get("decision") != "ACCEPT":
        raise ValueError(f"REFUSED_PROMOTION_FORMAL_DECISION: {fc.get('decision')}")

    entry = {
        "id": candidate_id,
        "revision": revision,
        "status": "VERIFIED_PROMOTED",
        "eligible_as_parent": True,
        "source_tree_sha256": source_tree_sha256,
        "binary_provenance_sha256": binary_provenance_sha256,
        "correctness_gate": "PASS",
        "formal_3x3600_gate": "PASS",
        "infx_output_tput_tps": round(infx_tps, 4),
        "aiperf_output_tput_tps": round(aiperf_tps, 4) if aiperf_tps is not None else None,
        "cumulative_gain_pct": gain_pct,
        "patch_series": patch_series,
        "correctness_report": str(correctness_report_path),
        "formal_comparison": str(formal_comparison_path),
    }
    best["verified_parents"][candidate_id] = entry
    best["current_verified_best"] = entry
    if best.get("provisional_best") and best["provisional_best"].get("id") == candidate_id:
        best["provisional_best"] = None
    if best["trajectory"]:
        best["trajectory"][-1]["id"] = candidate_id
        best["trajectory"][-1]["infx_output_tput_tps"] = round(infx_tps, 4)
        best["trajectory"][-1]["cumulative_gain_pct"] = gain_pct
    write_json(paths["best"], best)
    return entry


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("init")
    pi.add_argument("--local-cfg", type=Path, default=DEFAULT_LOCAL_CFG)
    pi.add_argument("--vllm-wt", type=Path, default=Path("runs/m2.2/src/vllm_worktree"))
    pi.add_argument("--flashinfer-wt", type=Path, default=Path("runs/m2.2/src/flashinfer_worktree"))

    pp = sub.add_parser("provenance")
    pp.add_argument("--vllm-wt", type=Path, default=Path("runs/m2.2/src/vllm_worktree"))
    pp.add_argument("--flashinfer-wt", type=Path, default=Path("runs/m2.2/src/flashinfer_worktree"))
    pp.add_argument("--cache-dir", type=Path, default=None)

    ps = sub.add_parser("start-session")
    ps.add_argument("--phase", required=True, choices=["phase3_control", "phase4_5_profiling", "phase7_9_candidates", "phase14_final_validation"])
    ps.add_argument("--purpose", required=True)
    ps.add_argument("--candidate-id", default="B1A")
    ps.add_argument("--container", required=True)
    ps.add_argument("--gpus", type=int, default=4)
    ps.add_argument("--notes", default="")
    ps.add_argument("--local-cfg", type=Path, default=DEFAULT_LOCAL_CFG)

    pe = sub.add_parser("end-session")
    pe.add_argument("--session-id", default="latest")
    pe.add_argument("--status", default="COMPLETED")
    pe.add_argument("--notes", default="")
    pe.add_argument("--peak-dram-gib", type=float, default=None)
    pe.add_argument("--peak-hbm-mib", type=int, default=None)
    pe.add_argument("--min-disk-gib", type=int, default=None)

    pt = sub.add_parser("record-stage-time")
    pt.add_argument("--stage", required=True)
    pt.add_argument("--seconds", type=float, required=True)

    pa = sub.add_parser("record-attempt")
    pa.add_argument("--candidate-id", required=True)
    pa.add_argument("--category", required=True, choices=["framework", "kernel"])
    pa.add_argument("--parent-id", required=True)
    pa.add_argument("--candidate-revision", required=True)
    pa.add_argument("--patch-path", default="")
    pa.add_argument("--source-sha", default="")
    pa.add_argument("--binary-sha", default="")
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
    pa.add_argument("--infra-failure-class", default="")
    pa.add_argument("--notes", default="")
    pa.add_argument("--extra-json", default="")

    pk = sub.add_parser("add-knowledge")
    pk.add_argument("--json-str", required=True)
    pk.add_argument("--knowledge-path", type=Path, default=DEFAULT_KNOWLEDGE)

    sub.add_parser("status")

    args = p.parse_args()
    if args.cmd == "init":
        init_ledgers(args.base_dir, args.local_cfg, args.vllm_wt, args.flashinfer_wt)
        print("Initialized M2.2 ledgers in", args.base_dir)
    elif args.cmd == "provenance":
        print(json.dumps(compute_combined_provenance(args.vllm_wt, args.flashinfer_wt, args.cache_dir), indent=2))
    elif args.cmd == "start-session":
        print(start_session(args.base_dir, args.phase, args.purpose, args.candidate_id, args.container, args.gpus, args.notes, args.local_cfg))
    elif args.cmd == "end-session":
        t = end_session(args.base_dir, args.session_id, args.status, args.notes, args.peak_dram_gib, args.peak_hbm_mib, args.min_disk_gib)
        print(f"Closed {t['session_id']}: {t['duration_s']}s ({t['gpu_hours']} GPUh)")
    elif args.cmd == "record-stage-time":
        res_p = ledger_paths(args.base_dir)["resource"]
        res = read_json(res_p)
        key = f"{args.stage}_s"
        if key not in res["stage_durations_s"]:
            raise SystemExit(f"Unknown stage {args.stage}")
        res["stage_durations_s"][key] = round(float(res["stage_durations_s"][key]) + args.seconds, 2)
        write_json(res_p, res)
        print(f"Added {args.seconds:.2f}s to {key}")
    elif args.cmd == "record-attempt":
        row = record_attempt(
            args.base_dir,
            args.candidate_id,
            args.category,
            args.parent_id,
            args.candidate_revision,
            args.patch_path,
            args.build_ok,
            args.correctness_status,
            args.dispatch_proven,
            args.decision,
            args.source_sha,
            args.binary_sha,
            args.screen_tps,
            args.diag_tps,
            args.formal_tps,
            args.delta_vs_parent_pct,
            args.failure_mechanism,
            args.infra_invalid,
            args.infra_failure_class,
            args.notes,
            json.loads(args.extra_json) if args.extra_json else None,
        )
        print(f"Recorded {row['candidate_id']} attempt={row['attempt_no']} decision={row['decision']}")
    elif args.cmd == "add-knowledge":
        row = json.loads(args.json_str)
        row.setdefault("timestamp_utc", now_utc())
        append_jsonl(args.knowledge_path, row)
        print("Appended knowledge entry")
    elif args.cmd == "status":
        paths = ledger_paths(args.base_dir)
        b = read_json(paths["budget"])
        best = read_json(paths["best"])
        res = read_json(paths["resource"])
        print(json.dumps({
            "usage": b["usage"],
            "limits": b["limits"],
            "current_verified_best": best["current_verified_best"],
            "provisional_best": best["provisional_best"],
            "active_sessions": [s for s in b["gpu_sessions"] if s["status"] == "ACTIVE"],
            "totals": res["totals"],
        }, indent=2))


if __name__ == "__main__":
    main()
