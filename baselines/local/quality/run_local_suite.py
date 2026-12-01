#!/usr/bin/env python3
"""Run the frozen multi-domain local evaluation suite (Phase 6.3 secondary)."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
from pathlib import Path

import httpx

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def expand_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        c = m["content"]
        if c == "__LONG_16K_CONTEXT__":
            pad = ("Distributed MoE dispatch and sparse MLA indexing benchmark context block. " * 1100)
            c = pad[: len(pad) // 2] + "\nKEY_16K=COBALT-7741\n" + pad[len(pad) // 2 :] + "\nWhat is KEY_16K? Reply with just the value."
        elif c == "__LONG_32K_CONTEXT__":
            pad = ("Blackwell SM100 warp-specialized TMA pipeline execution trace segment. " * 2200)
            c = pad[: len(pad) // 2] + "\nKEY_32K=QUARTZ-4490\n" + pad[len(pad) // 2 :] + "\nWhat is KEY_32K? Reply with just the value."
        out.append({"role": m["role"], "content": c})
    return out


def score_case(case: dict, content: str) -> tuple[bool, str]:
    et = case["eval_type"]
    txt = content.strip()
    if et == "hash_int":
        m = re.findall(r"####\s*(-?\d+)", txt)
        ans = m[-1] if m else ""
        return ans == str(case["expected"]), f"extracted={ans!r}"
    if et == "exact_token":
        tok = txt.strip().strip(".").upper()
        ok = (tok == str(case["expected"]).upper()) or txt.upper().startswith(str(case["expected"]).upper())
        return ok, f"got={txt[:40]!r}"
    if et == "substring":
        return str(case["expected"]) in txt, f"got={txt[:80]!r}"
    if et == "json_kv":
        try:
            clean = re.sub(r"^```(?:json)?|```$", "", txt, flags=re.M).strip()
            obj = json.loads(clean)
            ok = all(str(obj.get(k)).lower() == str(v).lower() for k, v in case["expected"].items())
            return ok, f"parsed={obj}"
        except Exception as e:
            return False, f"json_err={e}"
    if et == "python_test":
        m = re.findall(r"```python\s*(.*?)```", txt, flags=re.S)
        code = m[-1] if m else txt
        ns: dict = {}
        try:
            exec(code, ns)  # noqa: S102
            exec(case["test_code"], ns)  # noqa: S102
            return True, "tests_passed"
        except Exception as e:
            return False, f"exec_err={e}"
    return False, "unknown_eval_type"


def eval_one(url: str, case: dict) -> dict:
    msgs = expand_messages(case["messages"])
    with httpx.Client(timeout=300.0) as client:
        r = client.post(
            f"{url}/v1/chat/completions",
            json={"model": MODEL, "messages": msgs, "max_tokens": case["max_tokens"], "temperature": 0.0, "seed": 42},
        )
        r.raise_for_status()
        data = r.json()
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    passed, detail = score_case(case, content)
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": passed,
        "detail": detail,
        "usage": data.get("usage"),
        "content_preview": content[:160],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30001")
    p.add_argument("--suite", default="baselines/local/quality/local_suite.jsonl", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    cases = [json.loads(line) for line in args.suite.read_text(encoding="utf-8").splitlines() if line.strip()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda c: eval_one(args.url, c), cases))

    by_cat: dict[str, dict[str, int]] = {}
    for r in results:
        b = by_cat.setdefault(r["category"], {"passed": 0, "total": 0})
        b["total"] += 1
        if r["passed"]:
            b["passed"] += 1

    summary = {
        "total_passed": sum(1 for r in results if r["passed"]),
        "total_cases": len(results),
        "pass_rate": round(sum(1 for r in results if r["passed"]) / len(results), 4),
        "by_category": by_cat,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    if summary["total_passed"] != summary["total_cases"]:
        print("FAILED CASES:", [r for r in results if not r["passed"]])


if __name__ == "__main__":
    main()
