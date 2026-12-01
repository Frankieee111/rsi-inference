#!/usr/bin/env python3
"""Phase 6.1 Functional Correctness checks against frozen B1 OpenAI-compatible server."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import httpx

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def check_completions(client: httpx.Client, url: str) -> dict:
    r = client.post(
        f"{url}/v1/completions",
        json={"model": MODEL, "prompt": "The capital of France is", "max_tokens": 32, "temperature": 0.0},
        timeout=120.0,
    )
    r.raise_for_status()
    data = r.json()
    text = data["choices"][0]["text"]
    ok = ("Paris" in text) and len(text.strip()) > 0
    return {"name": "basic_completion", "pass": ok, "finish_reason": data["choices"][0].get("finish_reason"), "sample": text[:120]}


def check_chat_and_reasoning(client: httpx.Client, url: str) -> dict:
    r = client.post(
        f"{url}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Compute 17 * 23. Give only the final number after thinking."}],
            "max_tokens": 2048,
            "temperature": 0.0,
        },
        timeout=180.0,
    )
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    ok = ("391" in content or "391" in reasoning) and (len(reasoning) > 0) and data["choices"][0].get("finish_reason") == "stop"
    return {
        "name": "chat_and_reasoning",
        "pass": ok,
        "finish_reason": data["choices"][0].get("finish_reason"),
        "has_reasoning": len(reasoning) > 0,
        "content": content[:120],
        "reasoning_len": len(reasoning),
        "usage": data.get("usage"),
    }


def check_multi_turn(client: httpx.Client, url: str) -> dict:
    msgs = [
        {"role": "user", "content": "Remember this secret code word: ALBATROSS-42."},
        {"role": "assistant", "content": "Understood, I will remember ALBATROSS-42."},
        {"role": "user", "content": "What was the secret code word I gave you? Reply with just the code word."},
    ]
    r = client.post(
        f"{url}/v1/chat/completions",
        json={"model": MODEL, "messages": msgs, "max_tokens": 1024, "temperature": 0.0},
        timeout=180.0,
    )
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    full = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
    ok = "ALBATROSS-42" in full
    return {"name": "multi_turn_dialogue", "pass": ok, "content": (msg.get("content") or "")[:120]}


def check_long_context(client: httpx.Client, url: str) -> dict:
    filler = "The sparse indexer caches compressed representations across transformer blocks. " * 2200
    needle = "The verification passkey for sector seven is EMERALD-9184."
    prompt = filler[: len(filler) // 2] + "\n" + needle + "\n" + filler[len(filler) // 2 :]
    r = client.post(
        f"{url}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt + "\n\nWhat is the verification passkey for sector seven?"}],
            "max_tokens": 1024,
            "temperature": 0.0,
        },
        timeout=300.0,
    )
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    ok = "EMERALD-9184" in content
    return {
        "name": "long_context_needle_32k",
        "pass": ok,
        "prompt_tokens": data.get("usage", {}).get("prompt_tokens"),
        "content": content[:120],
    }


def check_stop_handling(client: httpx.Client, url: str) -> dict:
    r = client.post(
        f"{url}/v1/completions",
        json={"model": MODEL, "prompt": "Count: 1, 2, 3, 4, 5, 6, 7", "max_tokens": 64, "temperature": 0.0, "stop": ["5"]},
        timeout=120.0,
    )
    r.raise_for_status()
    data = r.json()
    ch = data["choices"][0]
    ok = ch.get("finish_reason") == "stop" and ("5" not in ch["text"])
    return {"name": "eos_stop_handling", "pass": ok, "finish_reason": ch.get("finish_reason"), "stop_reason": ch.get("stop_reason"), "text": ch["text"]}


def check_cancellation(url: str) -> dict:
    chunks = 0
    with httpx.Client(timeout=120.0) as c:
        with c.stream(
            "POST",
            f"{url}/v1/chat/completions",
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": "Write a very long 500-word essay on distributed systems."}],
                "max_tokens": 1024,
                "temperature": 0.0,
                "stream": True,
            },
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    chunks += 1
                    if chunks >= 5:
                        break
    # Verify server remains healthy & responsive after client abort
    with httpx.Client(timeout=120.0) as c:
        h = c.get(f"{url}/health")
        r = c.post(
            f"{url}/v1/completions",
            json={"model": MODEL, "prompt": "2+2=", "max_tokens": 16, "temperature": 0.0},
        )
        ok = (chunks >= 5) and (h.status_code == 200) and (r.status_code == 200)
    return {"name": "request_cancellation_recovery", "pass": ok, "aborted_after_chunks": chunks, "post_cancel_health": h.status_code}


def check_concurrent_batch(url: str, n: int = 32) -> dict:
    def one(i: int) -> bool:
        with httpx.Client(timeout=180.0) as c:
            r = c.post(
                f"{url}/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": f"What is {i} + {i + 1}? Answer with just the integer."}],
                    "max_tokens": 512,
                    "temperature": 0.0,
                },
            )
            if r.status_code != 200:
                return False
            d = r.json()
            msg = d["choices"][0]["message"]
            txt = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or msg.get("reasoning") or "")
            return str(2 * i + 1) in txt

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(one, range(1, n + 1)))
    dt = round(time.time() - t0, 2)
    passed = sum(1 for x in results if x)
    return {"name": f"concurrent_{n}_requests", "pass": passed == n, "passed": passed, "total": n, "elapsed_s": dt}


def check_agentx_stream_format(client: httpx.Client, url: str) -> dict:
    saw_usage = False
    saw_spec = False
    chunks = 0
    with client.stream(
        "POST",
        f"{url}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "max_completion_tokens": 256,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        timeout=120.0,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunks += 1
            obj = json.loads(line[6:])
            if obj.get("usage"):
                saw_usage = True
            if (obj.get("metrics") or {}).get("speculative_decoding") or "spec" in json.dumps(obj).lower():
                saw_spec = True
    return {"name": "agentx_streaming_include_usage", "pass": saw_usage and chunks > 0, "chunks": chunks, "saw_usage": saw_usage, "saw_spec_field": saw_spec}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30001")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    results = []
    with httpx.Client() as client:
        results.append(check_completions(client, args.url))
        results.append(check_chat_and_reasoning(client, args.url))
        results.append(check_multi_turn(client, args.url))
        results.append(check_long_context(client, args.url))
        results.append(check_stop_handling(client, args.url))
        results.append(check_agentx_stream_format(client, args.url))
    results.append(check_cancellation(args.url))
    results.append(check_concurrent_batch(args.url, 32))

    summary = {
        "all_passed": all(r["pass"] for r in results),
        "passed_count": sum(1 for r in results if r["pass"]),
        "total_count": len(results),
        "checks": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
