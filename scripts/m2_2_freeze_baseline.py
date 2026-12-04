#!/usr/bin/env python3
"""Freeze the B1A-RSI1 optimized baseline from finalized campaign records.

Reads experiments/m2.2/formal_comparison.json#l4_formal_3600s, the sanitized
quality verdicts, the patch and the source tree, and writes the immutable
baseline metadata plus BASELINE_FREEZE.json (SHA-256 of every file in this
directory). Run only after scripts/m2_2_formal_matrix.py and
scripts/m2_2_promote.py have succeeded.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import yaml

OUT = Path("baselines/optimized/m2.2")
FORMAL = Path("experiments/m2.2/formal_comparison.json")
PATCH = OUT / "patches/F23_a1.patch"
MODEL_REV = "1bae0e1088993b9b82de08f59de5be5a34e42170"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    formal = json.loads(FORMAL.read_text())["l4_formal_3600s"]
    if not formal["promotion_criteria"].get("promote_verified_rsi1"):
        raise SystemExit("REFUSED: promotion gates are not all green")
    cs, ks = formal["controls_stats"], formal["candidate_stats"]
    deltas = formal["deltas"]
    runs = {k: v for k, v in formal["runs"].items() if v}
    ce = formal["correctness_evidence"]

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {
        "schema_version": 1,
        "baseline_id": "B1A-RSI1-dsv41flash-1017-vllm-b200-4gpu-dp4-ep4-router-c66-f23a1",
        "parent_baseline": "B1A",
        "campaign": "RSI-001",
        "milestone": "M2.2",
        "frozen_utc": now,
        "classification": "VERIFIED_IMPROVEMENT",
        "formal_protocol": "3 x 3600 s AgentX C=66, synthetic DSpark AL=3.51, alternating with 3 x 3600 s B1A controls",
        "inferencex_tput": {
            "control": cs["infx_output_tput_tps"],
            "candidate": ks["infx_output_tput_tps"],
            "delta_pct_vs_matched_control": deltas["candidate_mean_infx_vs_matched_control_pct"],
            "delta_pct_vs_frozen_b1a": deltas["candidate_mean_infx_vs_frozen_b1a_pct"],
            "welch_ci95": deltas["welch_infx"],
        },
        "aiperf_tput": {
            "control": cs["aiperf_output_tput_tps"],
            "candidate": ks["aiperf_output_tput_tps"],
            "delta_pct_vs_matched_control": deltas["candidate_mean_aiperf_vs_matched_control_pct"],
            "delta_pct_vs_frozen_b1a": deltas["candidate_mean_aiperf_vs_frozen_b1a_pct"],
        },
        "latency": {
            "ttft_avg_ms": {"control": cs["ttft_avg_ms"], "candidate": ks["ttft_avg_ms"]},
            "itl_avg_ms": {"control": cs["itl_avg_ms"], "candidate": ks["itl_avg_ms"]},
            "tpot_avg_ms": {"control": cs["tpot_avg_ms"], "candidate": ks["tpot_avg_ms"]},
            "itl_p99_ms": {"control": cs["itl_p99_ms"], "candidate": ks["itl_p99_ms"]},
            "ttft_p99_ms": {"control": cs["ttft_p99_ms"], "candidate": ks["ttft_p99_ms"]},
            "guardrails": formal["latency_guardrails"],
        },
        "correctness": ce,
        "soft_target_10pct_tps": formal["soft_target_10pct_tps"],
        "target_status": formal["target_status"],
        "runs": runs,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    source_lock = {
        "schema_version": 1,
        "baseline_id": summary["baseline_id"],
        "image_digest": "vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0",
        "upstream_vllm_sha": "40941f2c4ba96fba0a7e282a5355e89cd74d9ac5",
        "formal_deployment": {
            "branch": "f23-a1-formal",
            "commit": "67a1117bfde11414bd303de35dddf773226d1df3",
            "base_commit": "fcaeb8d907263fd0e5110d1182d64082cc5573ff",
        },
        "vllm_tree_sha256": "2dcba7a29c4c7cadb259bce6b0c562966f60d76a38e0db905a17a62b4b6dd9fc",
        "flashinfer_tree_sha256": "2c99d66fba8d1251536a07a505799d622ca0dc612b045a1b7383a90237eedc9a",
        "source_tree_sha256": "68e00f000f7535bf9857eca1a4c4b5193580c01668191e6185bc7fdabd3efd0b",
        "binary_provenance_sha256": "02292fbb8c0f776c403b73c5c79cb4b3c205683e9ae44fe66f2c9673b7745f89",
        "patch": {"path": "patches/F23_a1.patch", "sha256": sha256(PATCH)},
        "files_changed": ["v1/core/sched/scheduler.py", "v1/engine/core.py"],
        "kernel_or_flashinfer_changes": False,
    }
    (OUT / "source-lock.json").write_text(json.dumps(source_lock, indent=2) + "\n")

    environment_lock = {
        "schema_version": 1,
        "baseline_id": summary["baseline_id"],
        "hardware": {
            "gpu": "NVIDIA B200 SXM",
            "approved_physical_indices": [0, 1, 2, 3],
            "protected_physical_indices": [4, 5, 6, 7],
            "host_driver": "580.159.03",
            "host_kernel": "6.8.0-100-generic",
        },
        "container": {
            "image_digest": source_lock["image_digest"],
            "vllm_version": "0.33.0rc1.dev573+g40941f2c4.d20261103.cu134",
            "python_version": "3.12.3",
            "torch_version": "2.16.0.dev20261009+cu134",
            "cuda_version": "13.4",
            "nccl_version": "2.30.7",
            "flashinfer_version": "0.7.2.post1",
        },
        "model": {
            "hf_repo": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "revision": MODEL_REV,
            "local_reuse_only": True,
            "model_weight_downloads": 0,
        },
        "isolation": {
            "mechanism": "docker --gpus '\"device=<four authorized UUIDs>\"' + non-root uid/gid + cap-drop=ALL + no-new-privileges + no restart policy",
            "cpuset_cpus": "0-31",
            "memory_limit": "256g",
            "shm_size": "64g",
            "worker_bind_address": "127.0.0.1:30001",
            "router_bind_address": "127.0.0.1:30000",
        },
        "router": {
            "package": "vllm-router==0.1.14",
            "policy": "consistent_hash",
            "intra_node_data_parallel_size": 4,
            "disable_retries": True,
        },
        "benchmark": {
            "harness": "agentx-harness",
            "dataset": "semianalysis_cc_traces_weka_062126",
            "concurrency": 66,
            "duration_s": 3600,
            "speculative_mode": "dspark synthetic AL=3.51",
        },
    }
    (OUT / "environment-lock.json").write_text(json.dumps(environment_lock, indent=2) + "\n")

    manifest = {
        "schema_version": 1,
        "baseline_id": summary["baseline_id"],
        "label": "B1A-RSI1",
        "parent_baseline": "B1A",
        "parent_record": "baselines/aligned/BASELINE_FREEZE.json",
        "campaign": "RSI-001",
        "milestone": "M2.2",
        "created_utc": now,
        "classification": "VERIFIED_IMPROVEMENT",
        "mechanism": {
            "name": "F23_a1 global cross-DP prefill/decode coordination",
            "files": ["v1/core/sched/scheduler.py", "v1/engine/core.py"],
            "summary": "Peer-aware prefill deferral and threshold enforcement on the existing per-step CPU all-reduce; local prefill cadence capped at 48 = 3 x dp_sync_interval(16); prefill chunk fitted to the 4092 CUDA-graph bucket after reserving decode tokens.",
            "patch": "patches/F23_a1.patch",
            "patch_sha256": sha256(PATCH),
        },
        "source_lock": "source-lock.json",
        "environment_lock": "environment-lock.json",
        "performance_summary": "summary.json",
        "quality_evidence": "quality/",
        "launch_script": "launch.sh",
        "benchmark_script": "benchmark.sh",
        "build_script": "build.sh",
        "rollback_script": "rollback.sh",
        "formal_inferencex_mean_tps": ks["infx_output_tput_tps"]["mean"],
        "formal_aiperf_mean_tps": ks["aiperf_output_tput_tps"]["mean"],
        "matched_control_inferencex_mean_tps": cs["infx_output_tput_tps"]["mean"],
        "matched_gain_pct": deltas["candidate_mean_infx_vs_matched_control_pct"],
        "cumulative_gain_vs_frozen_b1a_pct": deltas["candidate_mean_infx_vs_frozen_b1a_pct"],
        "target_10pct_status": formal["target_status"],
        "correctness_status": "QUALIFIED",
        "performance_status": "QUALIFIED",
        "publication_tag": "m2.2-dep-critical-path-rsi-v0.1.0",
        "limitations": [
            "Mean ITL/TPOT increase inside the pre-declared guardrails; p99 ITL improves.",
            "NCU hardware counters unavailable on the host (ERR_NVGPUCTRPERM).",
            "binary_provenance_sha256 attests source/image identity, not compiled-kernel identity.",
            "Concurrent-stress answer content is 16/17 with 0 request errors (known clean-B1A batch sensitivity); deterministic local suite is PARTIAL.",
        ],
    }
    (OUT / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False) + "\n")

    frozen = {}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "BASELINE_FREEZE.json":
            frozen[str(p.relative_to(OUT))] = {
                "sha256": sha256(p),
                "size_bytes": p.stat().st_size,
            }
    freeze = {
        "schema_version": 1,
        "baseline_id": summary["baseline_id"],
        "label": "B1A-RSI1",
        "frozen_utc": now,
        "campaign": "RSI-001",
        "milestone": "M2.2",
        "files": frozen,
    }
    (OUT / "BASELINE_FREEZE.json").write_text(json.dumps(freeze, indent=2) + "\n")
    print(f"froze {len(frozen)} files under {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
