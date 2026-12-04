#!/usr/bin/env python3
"""Fail-closed M2.2 GSM8K 5-shot (n=1319) + Paired Sample-Level & Real DSpark AL Gate."""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

EXPECTED_GEN_KWARGS = {
    "do_sample": False,
    "temperature": 0,
    "max_tokens": 12288,
    "top_p": 1,
}
EXPECTED_N_EFF = 1319
EXPECTED_NUM_FEWSHOT = 5
HARD_STRICT_MIN = 0.9600


def parse_prometheus_al(pre_txt: str, post_txt: str) -> dict[str, Any]:
    def sum_metric(txt: str, names: list[str]) -> float:
        for n in names:
            vals = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(n)}\{{[^}}]*\}}\s+([0-9eE.+\-]+)$", txt, re.M)]
            if vals:
                return sum(vals)
        return 0.0

    d_drafts = sum_metric(post_txt, ["vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"]) - sum_metric(
        pre_txt, ["vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"]
    )
    d_acc = sum_metric(
        post_txt, ["vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens"]
    ) - sum_metric(pre_txt, ["vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens"])
    real_al = (1.0 + d_acc / d_drafts) if d_drafts > 0 else None
    return {
        "delta_drafts": int(d_drafts),
        "delta_accepted_tokens": int(d_acc),
        "real_dspark_al": round(real_al, 4) if real_al is not None else None,
    }


def _load_samples_by_doc(samples_jsonl: Path) -> dict[int, dict[str, Any]]:
    by_doc: dict[int, dict[str, Any]] = {}
    with samples_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = int(row["doc_id"])
            if doc_id in by_doc:
                raise ValueError(f"Duplicate doc_id {doc_id} in {samples_jsonl}")
            by_doc[doc_id] = row
    return by_doc


def _sample_strict_ok(row: dict[str, Any]) -> bool:
    return float(row.get("exact_match", 0.0)) == 1.0 or (
        row.get("filter") == "strict-match" and float(row.get("exact_match", 0.0)) == 1.0
    )


def evaluate_gsm8k_gate(
    results_json_path: Path,
    samples_jsonl_path: Path,
    ref_samples_jsonl_path: Path,
    pre_metrics_path: Path | None = None,
    post_metrics_path: Path | None = None,
    max_strict_regression: float = 0.0060,
    max_net_negative_flips: int = 8,
    max_empty_or_truncated: int = 5,
    min_real_al: float = 2.50,
    require_real_al: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    raw = json.loads(results_json_path.read_text(encoding="utf-8"))

    g = raw.get("results", {}).get("gsm8k", {})
    strict = g.get("exact_match,strict-match")
    flex = g.get("exact_match,flexible-extract")
    n_eff = raw.get("n-samples", {}).get("gsm8k", {}).get("effective")
    cfg = raw.get("configs", {}).get("gsm8k", {})
    gen_kwargs = cfg.get("generation_kwargs", {})
    num_fewshot = raw.get("n-shot", {}).get("gsm8k", cfg.get("num_fewshot"))
    meta = cfg.get("metadata", {})

    if n_eff != EXPECTED_N_EFF:
        errors.append(f"n_eff={n_eff} != {EXPECTED_N_EFF}")
    if num_fewshot != EXPECTED_NUM_FEWSHOT:
        errors.append(f"num_fewshot={num_fewshot} != {EXPECTED_NUM_FEWSHOT}")
    for k, v in EXPECTED_GEN_KWARGS.items():
        if gen_kwargs.get(k) != v:
            errors.append(f"generation_kwargs.{k}={gen_kwargs.get(k)!r} != {v!r}")
    if meta.get("model") != "deepseek-ai/DeepSeek-V4.1-Flash":
        errors.append(f"model={meta.get('model')!r} mismatch")

    if strict is None or float(strict) < HARD_STRICT_MIN:
        errors.append(f"strict_match={strict} < hard minimum {HARD_STRICT_MIN}")

    # Load strict-match samples (lm_eval writes strict-match and flexible-extract or one row per doc)
    def load_strict_map(p: Path) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                flt = r.get("filter")
                if flt is not None and flt != "strict-match":
                    continue
                did = int(r["doc_id"])
                if did in out:
                    raise ValueError(f"Duplicate strict-match doc_id {did} in {p}")
                out[did] = r
        return out

    cur_samples = load_strict_map(samples_jsonl_path)
    ref_samples = load_strict_map(ref_samples_jsonl_path)
    if len(cur_samples) != EXPECTED_N_EFF:
        errors.append(f"cur_samples count={len(cur_samples)} != {EXPECTED_N_EFF}")
    if len(ref_samples) != EXPECTED_N_EFF:
        errors.append(f"ref_samples count={len(ref_samples)} != {EXPECTED_N_EFF}")

    # Never compare a truncated intersection: both maps must align on every expected doc.
    paired_ids = sorted(set(cur_samples) & set(ref_samples))
    if len(paired_ids) != EXPECTED_N_EFF:
        errors.append(
            f"paired doc intersection={len(paired_ids)} != {EXPECTED_N_EFF}; "
            "candidate and reference samples do not cover the same case set"
        )

    both_correct = 0
    both_incorrect = 0
    c_to_i: list[int] = []
    i_to_c: list[int] = []
    identical = 0
    empty_outputs = 0

    for did in paired_ids:
        cr = cur_samples[did]
        rr = ref_samples[did]
        c_ok = float(cr.get("exact_match", 0.0)) == 1.0
        r_ok = float(rr.get("exact_match", 0.0)) == 1.0
        c_txt = (cr.get("resps") or [[""]])[0][0] if cr.get("resps") else ""
        r_txt = (rr.get("resps") or [[""]])[0][0] if rr.get("resps") else ""
        if not str(c_txt).strip():
            empty_outputs += 1
        if c_txt == r_txt:
            identical += 1
        if r_ok and c_ok:
            both_correct += 1
        elif (not r_ok) and (not c_ok):
            both_incorrect += 1
        elif r_ok and (not c_ok):
            c_to_i.append(did)
        else:
            i_to_c.append(did)

    ref_strict = sum(1 for r in ref_samples.values() if float(r.get("exact_match", 0.0)) == 1.0) / max(1, len(ref_samples))
    delta_strict = (float(strict) - ref_strict) if strict is not None else -1.0
    net_neg_flips = len(c_to_i) - len(i_to_c)
    discordant = len(c_to_i) + len(i_to_c)
    # Exact McNemar z-statistic (continuity corrected)
    mcnemar_chi2 = ((abs(len(c_to_i) - len(i_to_c)) - 1.0) ** 2 / discordant) if discordant > 0 else 0.0

    if delta_strict < -max_strict_regression:
        errors.append(f"paired strict regression {delta_strict:+.4f} exceeds -{max_strict_regression:.4f}")
    if net_neg_flips > max_net_negative_flips:
        errors.append(f"net negative flips {net_neg_flips} > max {max_net_negative_flips}")
    if empty_outputs > max_empty_or_truncated:
        errors.append(f"empty outputs {empty_outputs} > max {max_empty_or_truncated}")

    al_info: dict[str, Any] = {"delta_drafts": None, "delta_accepted_tokens": None, "real_dspark_al": None}
    have_metrics = bool(
        pre_metrics_path and post_metrics_path
        and pre_metrics_path.is_file() and post_metrics_path.is_file()
    )
    if have_metrics:
        al_info = parse_prometheus_al(
            pre_metrics_path.read_text(encoding="utf-8", errors="replace"),
            post_metrics_path.read_text(encoding="utf-8", errors="replace"),
        )
        if al_info["real_dspark_al"] is None or al_info["real_dspark_al"] < min_real_al:
            errors.append(f"real_dspark_al={al_info['real_dspark_al']} < {min_real_al}")
    elif require_real_al:
        errors.append(
            "real DSpark acceptance cannot be verified: missing pre/post Prometheus metrics snapshots"
        )

    return {
        "schema_version": 2,
        "status": "PASS" if not errors else "FAIL",
        "source_results": str(results_json_path),
        "source_samples": str(samples_jsonl_path),
        "reference_samples": str(ref_samples_jsonl_path),
        "n_eff": n_eff,
        "strict_match": strict,
        "flexible_extract": flex,
        "reference_strict_match": round(ref_strict, 6),
        "delta_vs_reference_strict": round(delta_strict, 6),
        "identical_responses": identical,
        "paired_docs": len(paired_ids),
        "empty_outputs": empty_outputs,
        "paired_matrix": {
            "both_correct": both_correct,
            "both_incorrect": both_incorrect,
            "correct_to_incorrect_count": len(c_to_i),
            "incorrect_to_correct_count": len(i_to_c),
            "net_negative_flips": net_neg_flips,
            "mcnemar_chi2_cc": round(mcnemar_chi2, 4),
            "correct_to_incorrect_ids": c_to_i[:50],
            "incorrect_to_correct_ids": i_to_c[:50],
        },
        "speculative_acceptance": al_info,
        "real_al_required": require_real_al,
        "thresholds": {
            "hard_strict_min": HARD_STRICT_MIN,
            "max_strict_regression": max_strict_regression,
            "max_net_negative_flips": max_net_negative_flips,
            "max_empty_or_truncated": max_empty_or_truncated,
            "min_real_al": min_real_al,
        },
        "errors": errors,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gsm8k-dir", type=Path, required=True, help="Directory containing gsm8k_raw/ and metrics")
    p.add_argument("--ref-samples", type=Path, default=Path("runs/m1.1/gsm8k_raw/samples_gsm8k_2026-12-02T02-18-14.497131.jsonl"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-strict-regression", type=float, default=0.0060)
    p.add_argument("--max-net-negative-flips", type=int, default=8)
    p.add_argument("--min-real-al", type=float, default=2.50)
    args = p.parse_args()

    raw_dir = args.gsm8k_dir / "gsm8k_raw"
    res_candidates = sorted(raw_dir.glob("**/results_*.json"))
    samp_candidates = sorted(raw_dir.glob("**/samples_gsm8k_*.jsonl"))
    if len(res_candidates) != 1 or len(samp_candidates) != 1:
        raise SystemExit(
            f"REFUSED: expected exactly one results/samples pair under {raw_dir}, "
            f"found {len(res_candidates)} results and {len(samp_candidates)} samples"
        )
    res_file = res_candidates[0]
    samp_file = samp_candidates[0]
    res_stamp = res_file.stem.replace("results_", "")
    samp_stamp = samp_file.stem.replace("samples_gsm8k_", "")
    if res_stamp != samp_stamp:
        raise SystemExit(
            f"REFUSED: results stamp {res_stamp} != samples stamp {samp_stamp}"
        )
    verdict = evaluate_gsm8k_gate(
        res_file,
        samp_file,
        args.ref_samples,
        args.gsm8k_dir / "gsm8k_worker_metrics_pre.txt",
        args.gsm8k_dir / "gsm8k_worker_metrics_post.txt",
        max_strict_regression=args.max_strict_regression,
        max_net_negative_flips=args.max_net_negative_flips,
        min_real_al=args.min_real_al,
        require_real_al=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    if verdict["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
