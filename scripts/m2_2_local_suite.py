#!/usr/bin/env python3
"""M2.2 Local Multi-Domain Suite Runner v2 with Sandboxed Coding Execution.

Preserves exact frozen prompts, decoding parameters, scorer, and 17/17 pass requirement
from baselines/local/quality/local_suite.jsonl without mutating frozen baseline files.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
IMAGE_REF = "vllm/vllm-openai@sha256:13e92fcd97268013d13d07fb97d80803227cf0beae0161f8dce95a8200eaafb0"


def expand_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        c = m["content"]
        if c == "__LONG_16K_CONTEXT__":
            pad = "Distributed MoE dispatch and sparse MLA indexing benchmark context block. " * 1100
            c = pad[: len(pad) // 2] + "\nKEY_16K=COBALT-7741\n" + pad[len(pad) // 2 :] + "\nWhat is KEY_16K? Reply with just the value."
        elif c == "__LONG_32K_CONTEXT__":
            pad = "Blackwell SM100 warp-specialized TMA pipeline execution trace segment. " * 2200
            c = pad[: len(pad) // 2] + "\nKEY_32K=QUARTZ-4490\n" + pad[len(pad) // 2 :] + "\nWhat is KEY_32K? Reply with just the value."
        out.append({"role": m["role"], "content": c})
    return out


def run_python_test_sandboxed(code: str, test_code: str, timeout_s: int = 10) -> tuple[bool, str]:
    """Execute model-generated Python inside an isolated non-root, network=none, read-only container."""
    harness = (
        "import json, resource, sys\n"
        "resource.setrlimit(resource.RLIMIT_CPU, (5, 5))\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))\n"
        "resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))\n"
        "payload = json.loads(sys.stdin.read())\n"
        "ns = {}\n"
        "exec(payload['code'], ns)\n"
        "exec(payload['test_code'], ns)\n"
        "print('SANDBOX_TESTS_PASSED')\n"
    )
    cmd = [
        "docker", "run", "--rm", "-i",
        "--runtime=runc",
        "--network=none",
        "--read-only",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--memory=512m",
        "--memory-swap=512m",
        "--cpuset-cpus=0-3",
        "-e", "HOME=/tmp",
        "-e", "TMPDIR=/tmp",
        "-e", "NVIDIA_VISIBLE_DEVICES=void",
        "--label", "org.rsi-inference.campaign=RSI-001",
        "--label", "org.rsi-inference.milestone=M2.2",
        "--label", "org.rsi-inference.role=python-sandbox",
        "--entrypoint", "python3",
        IMAGE_REF,
        "-c", harness,
    ]
    payload = json.dumps({"code": code, "test_code": test_code})
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s + 10,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "sandbox_timeout"
    except Exception as e:
        return False, f"sandbox_unavailable:{e}"

    if proc.returncode == 0 and "SANDBOX_TESTS_PASSED" in proc.stdout:
        return True, "tests_passed_sandboxed"
    err = (proc.stderr or proc.stdout or "").strip().splitlines()
    tail = err[-1] if err else f"rc={proc.returncode}"
    return False, f"exec_err={tail[:180]}"


def score_case(case: dict[str, Any], content: str) -> tuple[bool, str]:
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
        return run_python_test_sandboxed(code, case["test_code"])
    return False, "unknown_eval_type"


def eval_one(url: str, case: dict[str, Any], use_session_header: bool, rep_idx: int) -> dict[str, Any]:
    import httpx

    msgs = expand_messages(case["messages"])
    headers: dict[str, str] = {}
    session_id = f"m22-suite-{case['id']}" if use_session_header else None
    if session_id:
        headers["X-Session-ID"] = session_id
        headers["X-Request-ID"] = f"{session_id}-r{rep_idx}"

    t0 = time.perf_counter()
    err_msg = None
    data: dict[str, Any] = {}
    resp_headers: dict[str, str] = {}
    try:
        with httpx.Client(timeout=300.0) as client:
            r = client.post(
                f"{url}/v1/chat/completions",
                headers=headers,
                json={"model": MODEL, "messages": msgs, "max_tokens": case["max_tokens"], "temperature": 0.0, "seed": 42},
            )
            r.raise_for_status()
            data = r.json()
            resp_headers = {k.lower(): v for k, v in r.headers.items() if k.lower().startswith("x-")}
    except Exception as e:
        err_msg = str(e)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if err_msg:
        return {
            "id": case["id"],
            "category": case["category"],
            "session_id": session_id,
            "passed": False,
            "error": err_msg,
            "detail": f"request_error={err_msg}",
            "latency_ms": dt_ms,
            "usage": None,
            "content_preview": "",
            "resp_headers": resp_headers,
        }

    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    passed, detail = score_case(case, content)
    return {
        "id": case["id"],
        "category": case["category"],
        "session_id": session_id,
        "passed": passed,
        "error": None,
        "detail": detail,
        "latency_ms": dt_ms,
        "usage": data.get("usage"),
        "content_preview": content[:200],
        "resp_headers": resp_headers,
    }


def run_once(url: str, cases: list[dict[str, Any]], mode: str, rep_idx: int) -> dict[str, Any]:
    if mode == "legacy_concurrent":
        workers, use_hdr = 8, False
    elif mode in ("session_header_concurrent", "concurrent_stress"):
        workers, use_hdr = 8, True
    elif mode == "serial_deterministic":
        workers, use_hdr = 1, True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if workers == 1:
        results = [eval_one(url, c, use_hdr, rep_idx) for c in cases]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda c: eval_one(url, c, use_hdr, rep_idx), cases))

    by_cat: dict[str, dict[str, int]] = {}
    for r in results:
        b = by_cat.setdefault(r["category"], {"passed": 0, "total": 0})
        b["total"] += 1
        if r["passed"]:
            b["passed"] += 1
    req_errs = sum(1 for r in results if r["error"] is not None)
    passed = sum(1 for r in results if r["passed"])
    return {
        "rep": rep_idx,
        "mode": mode,
        "total_passed": passed,
        "total_cases": len(results),
        "request_errors": req_errs,
        "pass_rate": round(passed / len(results), 4),
        "by_category": by_cat,
        "results": results,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30000")
    p.add_argument("--suite", default="baselines/local/quality/local_suite.jsonl", type=Path)
    p.add_argument(
        "--mode",
        default="serial_deterministic",
        choices=["legacy_concurrent", "session_header_concurrent", "serial_deterministic", "concurrent_stress"],
    )
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    cases = [json.loads(line) for line in args.suite.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(cases) != 17:
        raise SystemExit(f"Expected 17 frozen local_suite cases, saw {len(cases)}")

    runs = [run_once(args.url, cases, args.mode, r) for r in range(args.reps)]
    all_pass = all(r["total_passed"] == 17 and r["request_errors"] == 0 for r in runs)
    payload = {
        "schema_version": 2,
        "mode": args.mode,
        "reps": args.reps,
        "status": "PASS" if all_pass else "FAIL",
        "total_passed": runs[-1]["total_passed"] if args.reps == 1 else min(r["total_passed"] for r in runs),
        "total_cases": 17,
        "request_errors": sum(r["request_errors"] for r in runs),
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary_print = {
        "mode": args.mode,
        "reps": args.reps,
        "status": payload["status"],
        "per_rep": [{"rep": r["rep"], "passed": r["total_passed"], "errs": r["request_errors"]} for r in runs],
    }
    print(json.dumps(summary_print, indent=2))
    if not all_pass:
        for r in runs:
            fails = [x for x in r["results"] if not x["passed"]]
            if fails:
                print(f"REP {r['rep']} FAILS:", [(f["id"], f["detail"]) for f in fails])
        sys.exit(1)


if __name__ == "__main__":
    main()
