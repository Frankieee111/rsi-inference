#!/usr/bin/env python3
"""Phase 6.2 Numerical Correctness & determinism check against frozen B1 server."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import httpx

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"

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


def query_one(client: httpx.Client, url: str, prompt: str) -> dict:
    r = client.post(
        f"{url}/v1/completions",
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
        any(math.isnan(vv) or math.isinf(vv) for vv in d.values())
        for d in top_lps if isinstance(d, dict)
    )
    return {
        "text": ch["text"],
        "finish_reason": ch.get("finish_reason"),
        "tokens": tokens,
        "token_logprobs": token_lps,
        "top_logprobs_first_8": top_lps[:8],
        "nan_or_inf": nan_inf,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30001")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    records = []
    with httpx.Client() as client:
        for i, prompt in enumerate(PROMPTS):
            r1 = query_one(client, args.url, prompt)
            r2 = query_one(client, args.url, prompt)
            max_lp_diff = 0.0
            for a, b in zip(r1["token_logprobs"], r2["token_logprobs"]):
                if a is not None and b is not None:
                    max_lp_diff = max(max_lp_diff, abs(a - b))
            records.append({
                "id": f"num_{i:02d}",
                "prompt": prompt,
                "run1": r1,
                "run2_text_match": r1["text"] == r2["text"],
                "run2_tokens_match": r1["tokens"] == r2["tokens"],
                "max_logprob_abs_diff": max_lp_diff,
            })

    summary = {
        "model": MODEL,
        "decoding": {"temperature": 0.0, "seed": 42, "max_tokens": 64, "logprobs": 5},
        "total_prompts": len(records),
        "any_nan_or_inf": any(r["run1"]["nan_or_inf"] for r in records),
        "exact_text_repeat_matches": sum(1 for r in records if r["run2_text_match"]),
        "exact_token_repeat_matches": sum(1 for r in records if r["run2_tokens_match"]),
        "max_logprob_abs_diff": max((r["max_logprob_abs_diff"] for r in records), default=0.0),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
