#!/usr/bin/env python3
"""Fail-closed M2.2 Numerical Correctness, Repeatability & Reference Parity Gate."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
EXPECTED_DECODING = {"temperature": 0.0, "seed": 42, "max_tokens": 64, "logprobs": 5}
PROMPTS = [
    "In mathematics, the fundamental theorem of arithmetic states that",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n",
    "The three laws of thermodynamics are: 1.",
    "Solve step by step: If 3x + 7 = 22, then x =",
    "Explain in one concise sentence why KV cache quantization reduces memory bandwidth:",
    "Translate 'Good morning, how are you?' to French:",
    "List the first five prime numbers separated by commas:",
    "In CUDA programming, shared memory bank conflicts occur when",
]
EXPECTED_IDS = [f"num_{i:02d}" for i in range(len(PROMPTS))]


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _validate_run_payload(
    run: Any,
    label: str,
    allow_null_indices: tuple[int, ...] = (),
) -> list[str]:
    errs: list[str] = []
    if not isinstance(run, dict):
        return [f"{label}: missing or invalid run object"]

    fr = run.get("finish_reason")
    if fr not in ("stop", "length"):
        errs.append(f"{label}: invalid finish_reason={fr!r}")

    text = run.get("text")
    if not isinstance(text, str):
        errs.append(f"{label}: missing text string")

    tokens = run.get("tokens")
    token_lps = run.get("token_logprobs")
    if not isinstance(tokens, list) or not isinstance(token_lps, list):
        errs.append(f"{label}: tokens/token_logprobs must be lists")
        return errs
    if len(tokens) == 0 or len(token_lps) == 0:
        errs.append(f"{label}: empty tokens or token_logprobs array")
        return errs
    if len(tokens) != len(token_lps):
        errs.append(f"{label}: len(tokens)={len(tokens)} != len(token_logprobs)={len(token_lps)}")

    for idx, val in enumerate(token_lps):
        if val is None:
            if idx not in allow_null_indices:
                errs.append(f"{label}: unexpected null token_logprob at index {idx}")
        elif not _is_finite_number(val):
            errs.append(f"{label}: non-finite token_logprob at index {idx}: {val!r}")

    top_lps = run.get("top_logprobs_first_8")
    if top_lps is not None:
        if not isinstance(top_lps, list):
            errs.append(f"{label}: top_logprobs_first_8 is not a list")
        else:
            for i, d in enumerate(top_lps):
                if not isinstance(d, dict):
                    errs.append(f"{label}: top_logprobs_first_8[{i}] not a dict")
                    continue
                for tok_k, lp_v in d.items():
                    if not _is_finite_number(lp_v):
                        errs.append(f"{label}: non-finite top_logprob[{i}][{tok_k!r}]={lp_v!r}")

    if run.get("nan_or_inf") is True:
        errs.append(f"{label}: nan_or_inf flag is True")

    return errs


def _exact_diff_logprobs(
    lps_a: list[Any],
    lps_b: list[Any],
    label: str,
    allow_null_indices: tuple[int, ...] = (),
) -> tuple[float, list[str]]:
    errs: list[str] = []
    if len(lps_a) != len(lps_b):
        errs.append(f"{label}: logprob array length mismatch {len(lps_a)} != {len(lps_b)}")
        return math.inf, errs
    if len(lps_a) == 0:
        errs.append(f"{label}: empty logprob arrays")
        return math.inf, errs
    max_diff = 0.0
    for idx, (x, y) in enumerate(zip(lps_a, lps_b)):
        if x is None or y is None:
            if idx in allow_null_indices and x is None and y is None:
                continue
            errs.append(f"{label}: null logprob mismatch at index {idx}: {x!r} vs {y!r}")
            return math.inf, errs
        if not (_is_finite_number(x) and _is_finite_number(y)):
            errs.append(f"{label}: non-finite logprob at index {idx}: {x!r} vs {y!r}")
            return math.inf, errs
        max_diff = max(max_diff, abs(float(x) - float(y)))
    return max_diff, errs


def validate_numerical_gate(
    cur: dict[str, Any],
    ref: dict[str, Any] | None,
    tolerance: float = 0.0,
    allow_null_indices: tuple[int, ...] = (),
    require_reference: bool = True,
    owner_approved_tolerance: bool = False,
) -> dict[str, Any]:
    """Fail-closed validator separating within-candidate repeatability and frozen-B1A reference parity."""
    repeat_errors: list[str] = []
    ref_errors: list[str] = []
    schema_errors: list[str] = []

    if tolerance < 0.0:
        schema_errors.append(f"negative tolerance {tolerance} invalid")
    if tolerance > 0.0 and not owner_approved_tolerance:
        schema_errors.append(
            f"tolerance={tolerance} > 0.0 requires pre-registered owner_approved_tolerance=True"
        )

    if cur.get("model") != MODEL:
        schema_errors.append(f"model mismatch: {cur.get('model')!r} != {MODEL!r}")
    if cur.get("decoding") != EXPECTED_DECODING:
        schema_errors.append(f"decoding mismatch: {cur.get('decoding')!r} != {EXPECTED_DECODING!r}")

    records = cur.get("records")
    if not isinstance(records, list):
        schema_errors.append("cur.records missing or not a list")
        records = []

    cur_by_id: dict[str, dict[str, Any]] = {}
    for rec in records:
        cid = rec.get("id") if isinstance(rec, dict) else None
        if not isinstance(cid, str):
            schema_errors.append("record missing string id")
            continue
        if cid in cur_by_id:
            schema_errors.append(f"duplicate case id: {cid}")
            continue
        cur_by_id[cid] = rec

    missing_ids = [cid for cid in EXPECTED_IDS if cid not in cur_by_id]
    extra_ids = [cid for cid in cur_by_id if cid not in EXPECTED_IDS]
    if missing_ids:
        schema_errors.append(f"missing expected case IDs: {missing_ids}")
    if extra_ids:
        schema_errors.append(f"unexpected extra case IDs: {extra_ids}")

    repeat_text_matches = 0
    repeat_token_matches = 0
    repeat_max_lp_diff = 0.0

    for idx, cid in enumerate(EXPECTED_IDS):
        rec = cur_by_id.get(cid)
        if rec is None:
            continue
        if rec.get("prompt") != PROMPTS[idx]:
            schema_errors.append(f"{cid}: prompt mismatch")
        r1 = rec.get("run1")
        r2 = rec.get("run2")
        schema_errors.extend(_validate_run_payload(r1, f"{cid}.run1", allow_null_indices))
        schema_errors.extend(_validate_run_payload(r2, f"{cid}.run2", allow_null_indices))

        if isinstance(r1, dict) and isinstance(r2, dict) and isinstance(r1.get("tokens"), list) and isinstance(r2.get("tokens"), list):
            if r1.get("finish_reason") != r2.get("finish_reason"):
                repeat_errors.append(f"{cid}: repeat finish_reason mismatch {r1.get('finish_reason')} != {r2.get('finish_reason')}")
            if len(r1["tokens"]) != len(r2["tokens"]):
                repeat_errors.append(f"{cid}: repeat token length mismatch {len(r1['tokens'])} != {len(r2['tokens'])}")
            if r1.get("text") == r2.get("text"):
                repeat_text_matches += 1
            else:
                repeat_errors.append(f"{cid}: repeat text mismatch")
            if r1.get("tokens") == r2.get("tokens"):
                repeat_token_matches += 1
            else:
                repeat_errors.append(f"{cid}: repeat tokens mismatch")
            if isinstance(r1.get("token_logprobs"), list) and isinstance(r2.get("token_logprobs"), list):
                lp_diff, lp_errs = _exact_diff_logprobs(
                    r1["token_logprobs"],
                    r2["token_logprobs"],
                    f"{cid}.repeat",
                    allow_null_indices,
                )
                repeat_errors.extend(lp_errs)
                if math.isfinite(lp_diff):
                    repeat_max_lp_diff = max(repeat_max_lp_diff, lp_diff)
                    if lp_diff > 0.0:
                        repeat_errors.append(f"{cid}: repeat logprob diff {lp_diff} > 0.0")
            else:
                repeat_errors.append(f"{cid}: repeat token_logprobs missing or not a list")

    ref_text_matches = 0
    ref_token_matches = 0
    ref_max_lp_diff = 0.0
    per_case_ref: list[dict[str, Any]] = []

    if require_reference:
        if ref is None or not isinstance(ref.get("records"), list):
            ref_errors.append("reference missing or invalid records")
        else:
            ref_by_id: dict[str, dict[str, Any]] = {}
            for r in ref["records"]:
                rid = r.get("id")
                if rid in ref_by_id:
                    ref_errors.append(f"reference duplicate id {rid}")
                elif isinstance(rid, str):
                    ref_by_id[rid] = r
            for idx, cid in enumerate(EXPECTED_IDS):
                rec = cur_by_id.get(cid)
                rrec = ref_by_id.get(cid)
                if rrec is None:
                    ref_errors.append(f"reference missing {cid}")
                    continue
                if rec is None:
                    continue
                if rrec.get("prompt") != PROMPTS[idx]:
                    ref_errors.append(f"reference {cid}: prompt mismatch")
                cr1 = rec.get("run1")
                rr1 = rrec.get("run1")
                ref_errors.extend(_validate_run_payload(rr1, f"ref.{cid}.run1", allow_null_indices))
                if not (isinstance(cr1, dict) and isinstance(rr1, dict)):
                    continue
                fr_eq = cr1.get("finish_reason") == rr1.get("finish_reason")
                if not fr_eq:
                    ref_errors.append(f"{cid}: ref finish_reason {cr1.get('finish_reason')} != {rr1.get('finish_reason')}")
                c_toks = cr1.get("tokens") or []
                r_toks = rr1.get("tokens") or []
                len_eq = len(c_toks) == len(r_toks)
                if not len_eq:
                    ref_errors.append(f"{cid}: ref token count {len(c_toks)} != {len(r_toks)}")
                txt_eq = cr1.get("text") == rr1.get("text")
                tok_eq = len_eq and (c_toks == r_toks)
                if txt_eq:
                    ref_text_matches += 1
                else:
                    ref_errors.append(f"{cid}: ref text mismatch")
                if tok_eq:
                    ref_token_matches += 1
                else:
                    ref_errors.append(f"{cid}: ref token sequence mismatch")
                c_lps = cr1.get("token_logprobs")
                r_lps = rr1.get("token_logprobs")
                if isinstance(c_lps, list) and isinstance(r_lps, list):
                    lp_diff, lp_errs = _exact_diff_logprobs(
                        c_lps,
                        r_lps,
                        f"{cid}.ref",
                        allow_null_indices,
                    )
                    ref_errors.extend(lp_errs)
                    if math.isfinite(lp_diff):
                        ref_max_lp_diff = max(ref_max_lp_diff, lp_diff)
                        if lp_diff > tolerance:
                            ref_errors.append(f"{cid}: ref max_lp_diff={lp_diff:.6f} > tolerance={tolerance}")
                else:
                    ref_errors.append(f"{cid}: ref token_logprobs missing or not a list")
                    lp_diff = math.inf
                per_case_ref.append({
                    "id": cid,
                    "len_cur": len(c_toks),
                    "len_ref": len(r_toks),
                    "text_match": txt_eq,
                    "token_match": tok_eq,
                    "finish_reason_match": fr_eq,
                    "max_lp_diff": None if not math.isfinite(lp_diff) else round(lp_diff, 8),
                })

    repeat_pass = (
        len(schema_errors) == 0
        and len(repeat_errors) == 0
        and repeat_text_matches == len(EXPECTED_IDS)
        and repeat_token_matches == len(EXPECTED_IDS)
    )
    ref_pass = (
        (not require_reference)
        or (
            len(schema_errors) == 0
            and len(ref_errors) == 0
            and ref_text_matches == len(EXPECTED_IDS)
            and ref_token_matches == len(EXPECTED_IDS)
        )
    )
    overall_pass = repeat_pass and ref_pass

    return {
        "schema_version": 2,
        "status": "PASS" if overall_pass else "FAIL",
        "policy": {
            "tolerance": tolerance,
            "owner_approved_tolerance": owner_approved_tolerance,
            "allow_null_indices": list(allow_null_indices),
            "require_reference": require_reference,
        },
        "repeatability_gate": {
            "status": "PASS" if repeat_pass else "FAIL",
            "text_matches": repeat_text_matches,
            "token_matches": repeat_token_matches,
            "total": len(EXPECTED_IDS),
            "max_logprob_abs_diff": round(repeat_max_lp_diff, 8),
            "errors": repeat_errors,
        },
        "reference_parity_gate": {
            "status": "PASS" if ref_pass else "FAIL",
            "text_matches": ref_text_matches,
            "token_matches": ref_token_matches,
            "total": len(EXPECTED_IDS),
            "max_logprob_abs_diff": None if any("length mismatch" in e or "empty" in e for e in ref_errors) else round(ref_max_lp_diff, 8),
            "per_case": per_case_ref,
            "errors": ref_errors,
        },
        "schema_errors": schema_errors,
    }


def query_one(client: Any, url: str, prompt: str, session_id: str) -> dict[str, Any]:
    headers = {"X-Session-ID": session_id, "X-Request-ID": session_id}
    r = client.post(
        f"{url}/v1/completions",
        headers=headers,
        json={
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": 64,
            "temperature": 0.0,
            "seed": 42,
            "logprobs": 5,
        },
        timeout=120.0,
    )
    r.raise_for_status()
    data = r.json()
    ch = data["choices"][0]
    lp = ch.get("logprobs") or {}
    token_lps = lp.get("token_logprobs") or []
    top_lps = lp.get("top_logprobs") or []
    tokens = lp.get("tokens") or []
    nan_inf = any(
        (v is not None and (math.isnan(v) or math.isinf(v)))
        for v in token_lps
    ) or any(
        any((vv is None or math.isnan(vv) or math.isinf(vv)) for vv in d.values())
        for d in top_lps if isinstance(d, dict)
    )
    # Optionally capture integer token IDs via /tokenize for generated text without altering /v1/completions payload
    token_ids = None
    try:
        tr = client.post(
            f"{url}/tokenize",
            headers=headers,
            json={"model": MODEL, "prompt": ch["text"], "add_special_tokens": False},
            timeout=30.0,
        )
        if tr.status_code == 200:
            token_ids = tr.json().get("tokens")
    except Exception:
        token_ids = None

    return {
        "text": ch["text"],
        "finish_reason": ch.get("finish_reason"),
        "tokens": tokens,
        "token_strings_note": "OpenAI completions logprobs.tokens are decoded strings",
        "retokenized_text_ids": token_ids,
        "token_logprobs": token_lps,
        "top_logprobs_first_8": top_lps[:8],
        "nan_or_inf": nan_inf,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gate-out", type=Path, default=None)
    p.add_argument("--ref", type=Path, default=Path("baselines/aligned/quality/numerical_reference.json"))
    p.add_argument("--from-json", type=Path, default=None, help="Validate existing numerical_results.json offline")
    p.add_argument("--tolerance", type=float, default=0.0)
    p.add_argument("--owner-approved-tolerance", action="store_true")
    p.add_argument("--no-ref", action="store_true")
    args = p.parse_args()

    if args.from_json:
        summary = json.loads(args.from_json.read_text(encoding="utf-8"))
    else:
        import httpx

        records = []
        with httpx.Client() as client:
            for i, prompt in enumerate(PROMPTS):
                cid = f"num_{i:02d}"
                r1 = query_one(client, args.url, prompt, f"m22-num-{cid}")
                r2 = query_one(client, args.url, prompt, f"m22-num-{cid}")
                max_lp_diff = 0.0
                if len(r1["token_logprobs"]) == len(r2["token_logprobs"]):
                    for a, b in zip(r1["token_logprobs"], r2["token_logprobs"]):
                        if a is not None and b is not None:
                            max_lp_diff = max(max_lp_diff, abs(a - b))
                else:
                    max_lp_diff = math.inf
                records.append({
                    "id": cid,
                    "prompt": prompt,
                    "run1": r1,
                    "run2": r2,
                    "run2_text_match": r1["text"] == r2["text"],
                    "run2_tokens_match": r1["tokens"] == r2["tokens"],
                    "max_logprob_abs_diff": max_lp_diff if math.isfinite(max_lp_diff) else None,
                })

        summary = {
            "model": MODEL,
            "decoding": EXPECTED_DECODING,
            "total_prompts": len(records),
            "any_nan_or_inf": any(r["run1"]["nan_or_inf"] or r["run2"]["nan_or_inf"] for r in records),
            "exact_text_repeat_matches": sum(1 for r in records if r["run2_text_match"]),
            "exact_token_repeat_matches": sum(1 for r in records if r["run2_tokens_match"]),
            "max_logprob_abs_diff": max((r["max_logprob_abs_diff"] for r in records if r["max_logprob_abs_diff"] is not None), default=0.0),
            "records": records,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    ref_data = None if args.no_ref else json.loads(args.ref.read_text(encoding="utf-8"))
    try:
        verdict = validate_numerical_gate(
            summary,
            ref_data,
            tolerance=args.tolerance,
            allow_null_indices=(),
            require_reference=not args.no_ref,
            owner_approved_tolerance=args.owner_approved_tolerance,
        )
    except Exception as exc:  # fail closed: always write a FAIL verdict
        verdict = {
            "schema_version": 2,
            "status": "FAIL",
            "policy": {
                "tolerance": args.tolerance,
                "owner_approved_tolerance": args.owner_approved_tolerance,
                "allow_null_indices": [],
                "require_reference": not args.no_ref,
            },
            "repeatability_gate": {"status": "FAIL", "errors": [f"validator exception: {exc!r}"]},
            "reference_parity_gate": {"status": "FAIL", "errors": [f"validator exception: {exc!r}"]},
            "schema_errors": [f"validator exception: {exc!r}"],
        }
    gate_out = args.gate_out or args.out.with_name("numerical_gate_verdict.json")
    gate_out.parent.mkdir(parents=True, exist_ok=True)
    gate_out.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in verdict.items() if k != "reference_parity_gate"} | {
        "reference_parity_gate": {k: v for k, v in verdict["reference_parity_gate"].items() if k != "per_case"}
    }, indent=2))
    if verdict["status"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
