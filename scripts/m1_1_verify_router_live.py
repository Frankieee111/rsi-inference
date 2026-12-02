#!/usr/bin/env python3
"""Live Phase 2.1 routing verification against real vLLM DP4 worker + vllm-router==0.1.14."""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


def fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=15) as r:
        return r.read().decode("utf-8", errors="replace")


def parse_prom_by_engine(prom_text: str, metric_name: str) -> dict[str, float]:
    out: dict[str, float] = {}
    pat = re.compile(rf"^{re.escape(metric_name)}\{{([^}}]*)\}}\s+([0-9eE.+\-]+)$")
    for line in prom_text.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        labels_str, val_str = m.group(1), m.group(2)
        eng_m = re.search(r'engine="([^"]+)"', labels_str)
        if eng_m:
            out[eng_m.group(1)] = out.get(eng_m.group(1), 0.0) + float(val_str)
    return out


def parse_router_processed(prom_text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    pat = re.compile(r'^vllm_router_processed_requests_total\{([^}]*)\}\s+([0-9eE.+\-]+)$')
    for line in prom_text.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        w_m = re.search(r'worker="([^"]+)"', m.group(1))
        if w_m:
            out[w_m.group(1)] = float(m.group(2))
    return out


def post_chat(url: str, messages: list[dict], corr_id: str) -> dict:
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Correlation-ID": corr_id,
            "X-Request-ID": f"live-{corr_id}-{len(messages)}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--router-url", default="http://127.0.0.1:30000")
    p.add_argument("--worker-metrics-url", default="http://127.0.0.1:30001/metrics")
    p.add_argument("--router-metrics-url", default="http://127.0.0.1:30090/metrics")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    # 1. Verify router health & active workers
    router_prom_0 = fetch_text(args.router_metrics_url)
    r_proc_0 = parse_router_processed(router_prom_0)

    # 2. Multi-turn sticky test (1 long conversation, 4 turns)
    # Use a ~2048-token shared prefix so prefix caching (block size 128) triggers cleanly.
    prefix_block = (
        "DeepSeek V4.1 Flash sparse MLA compressed latent verification context block. " * 220
    )
    corr_sticky = "m11-live-sticky-session-alpha"
    msgs: list[dict] = []
    turn_deltas = []
    for turn in range(4):
        w_before = fetch_text(args.worker_metrics_url)
        r_before = fetch_text(args.router_metrics_url)
        q_before = parse_prom_by_engine(w_before, "vllm:prefix_cache_queries_total")
        h_before = parse_prom_by_engine(w_before, "vllm:prefix_cache_hits_total")
        if not q_before:
            q_before = parse_prom_by_engine(w_before, "vllm:prefix_cache_queries")
            h_before = parse_prom_by_engine(w_before, "vllm:prefix_cache_hits")
        rp_before = parse_router_processed(r_before)

        user_msg = (
            f"{prefix_block}\nQuestion turn {turn}: Answer with 'ACK-{turn}'."
            if turn == 0
            else f"Follow-up turn {turn}: Answer with 'ACK-{turn}'."
        )
        msgs.append({"role": "user", "content": user_msg})
        resp = post_chat(args.router_url, msgs, corr_sticky)
        reply = resp["choices"][0]["message"].get("content") or "ok"
        msgs.append({"role": "assistant", "content": reply})
        time.sleep(0.5)

        w_after = fetch_text(args.worker_metrics_url)
        r_after = fetch_text(args.router_metrics_url)
        q_after = parse_prom_by_engine(w_after, "vllm:prefix_cache_queries_total")
        h_after = parse_prom_by_engine(w_after, "vllm:prefix_cache_hits_total")
        if not q_after:
            q_after = parse_prom_by_engine(w_after, "vllm:prefix_cache_queries")
            h_after = parse_prom_by_engine(w_after, "vllm:prefix_cache_hits")
        rp_after = parse_router_processed(r_after)

        q_delta = {k: round(q_after.get(k, 0.0) - q_before.get(k, 0.0), 1) for k in sorted(q_after)}
        h_delta = {k: round(h_after.get(k, 0.0) - h_before.get(k, 0.0), 1) for k in sorted(h_after)}
        r_delta = {k: round(rp_after.get(k, 0.0) - rp_before.get(k, 0.0), 1) for k in sorted(rp_after)}
        routed_ranks = [k for k, v in r_delta.items() if v > 0]
        turn_deltas.append({
            "turn": turn,
            "prompt_tokens_usage": resp.get("usage", {}).get("prompt_tokens"),
            "router_worker_delta": r_delta,
            "routed_workers": routed_ranks,
            "engine_queries_delta": q_delta,
            "engine_hits_delta": h_delta,
        })

    # 3. 20 distinct sessions distribution across all 4 DP ranks
    r_before_20 = parse_router_processed(fetch_text(args.router_metrics_url))
    for i in range(20):
        post_chat(
            args.router_url,
            [{"role": "user", "content": f"Session {i}: say hi."}],
            f"m11-live-dist-session-{i}",
        )
    time.sleep(0.5)
    r_after_20 = parse_router_processed(fetch_text(args.router_metrics_url))
    dist_20 = {k: int(r_after_20.get(k, 0.0) - r_before_20.get(k, 0.0)) for k in sorted(r_after_20)}

    sticky_workers = [w for td in turn_deltas for w in td["routed_workers"]]
    sticky_ok = len(set(sticky_workers)) == 1 and len(sticky_workers) == 4
    turns_2_4_hit = all(
        sum(td["engine_hits_delta"].values()) > 0
        for td in turn_deltas[1:]
    )
    all_4_ranks_used = len([v for v in dist_20.values() if v > 0]) == 4

    summary = {
        "sticky_4_turn_check": {
            "passed": sticky_ok and turns_2_4_hit,
            "sticky_single_rank": sticky_ok,
            "routed_workers_per_turn": [td["routed_workers"] for td in turn_deltas],
            "turns_2_4_prefix_cache_hits_nonzero": turns_2_4_hit,
            "turns": turn_deltas,
        },
        "distinct_20_sessions_distribution": {
            "passed": all_4_ranks_used,
            "counts_by_worker": dist_20,
        },
        "router_initial_workers": sorted(r_proc_0.keys()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not (sticky_ok and turns_2_4_hit and all_4_ranks_used):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
