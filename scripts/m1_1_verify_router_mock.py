#!/usr/bin/env python3
"""CPU-only mock verification of vllm-router==0.1.14 consistent_hash DP-rank routing."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.request
import urllib.error

ROUTER_BIN = Path(".venv/vllm-router/bin/vllm-router")
MOCK_WORKER_PORT = 30091
MOCK_ROUTER_PORT = 30092
MOCK_PROM_PORT = 30093

RECORDED_REQUESTS: list[dict] = []
FAIL_NEXT_500 = {"active": False}
LOCK = threading.Lock()


class MockVllmHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if self.path == "/v1/models":
            self._send_json(200, {
                "object": "list",
                "data": [{"id": "deepseek-ai/DeepSeek-V4.1-Flash", "object": "model"}],
            })
            return
        self._send_json(404, {"error": f"unknown path {self.path}"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            payload = {}

        headers_lc = {k.lower(): v for k, v in self.headers.items()}
        dp_rank = headers_lc.get("x-data-parallel-rank")
        with LOCK:
            if FAIL_NEXT_500["active"]:
                FAIL_NEXT_500["active"] = False
                RECORDED_REQUESTS.append({
                    "path": self.path,
                    "dp_rank": dp_rank,
                    "headers": headers_lc,
                    "status": 500,
                })
                self._send_json(500, {"error": {"message": "injected failure", "type": "mock_500"}})
                return
            RECORDED_REQUESTS.append({
                "path": self.path,
                "dp_rank": dp_rank,
                "headers": headers_lc,
                "status": 200,
            })

        self._send_json(200, {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": payload.get("model", "deepseek-ai/DeepSeek-V4.1-Flash"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"dp_rank={dp_rank}"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })


def post_chat(port: int, messages: list[dict], headers: dict[str, str], user_field: str | None = None) -> tuple[int, dict]:
    body: dict = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "messages": messages,
        "max_tokens": 16,
        "stream": False,
    }
    if user_field is not None:
        body["user"] = user_field
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", MOCK_WORKER_PORT), MockVllmHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    tmpdir = Path(tempfile.mkdtemp(prefix="vllm_router_mock_"))
    log_dir = tmpdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = tmpdir / "router_stdout.log"

    cmd = [
        str(ROUTER_BIN),
        "--host", "127.0.0.1",
        "--port", str(MOCK_ROUTER_PORT),
        "--policy", "consistent_hash",
        "--intra-node-data-parallel-size", "4",
        "--worker-urls", f"http://127.0.0.1:{MOCK_WORKER_PORT}",
        "--worker-startup-timeout-secs", "30",
        "--request-timeout-secs", "60",
        "--disable-retries",
        "--prometheus-host", "127.0.0.1",
        "--prometheus-port", str(MOCK_PROM_PORT),
        "--log-dir", str(log_dir),
        "--log-level", "debug",
    ]
    proc = subprocess.Popen(cmd, stdout=open(stdout_path, "w"), stderr=subprocess.STDOUT)
    try:
        # Wait for router health
        deadline = time.time() + 30
        healthy = False
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{MOCK_ROUTER_PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        healthy = True
                        break
            except Exception:
                time.sleep(0.3)
        if not healthy:
            raise RuntimeError(f"Mock router failed to become healthy:\n{stdout_path.read_text()}")

        # Test A: X-Correlation-ID ONLY (exact agentx default headers) with growing messages
        with LOCK:
            RECORDED_REQUESTS.clear()
        corr_ranks = []
        for sess_idx in range(5):
            cid = f"corr-session-{sess_idx}"
            msgs = []
            ranks_for_sess = []
            for turn in range(4):
                msgs.append({"role": "user", "content": f"Turn {turn} unique prompt {sess_idx}-{turn} " + ("x" * (turn * 50))})
                code, _ = post_chat(MOCK_ROUTER_PORT, msgs, {"X-Correlation-ID": cid, "X-Request-ID": f"req-{sess_idx}-{turn}"})
                assert code == 200
                msgs.append({"role": "assistant", "content": f"reply {turn}"})
                with LOCK:
                    ranks_for_sess.append(RECORDED_REQUESTS[-1]["dp_rank"])
            corr_ranks.append((cid, ranks_for_sess))

        # Test B: X-Session-ID with growing messages
        with LOCK:
            RECORDED_REQUESTS.clear()
        sess_ranks = []
        for sess_idx in range(5):
            sid = f"sess-id-{sess_idx}"
            msgs = []
            ranks_for_sess = []
            for turn in range(4):
                msgs.append({"role": "user", "content": f"Turn {turn} unique prompt {sess_idx}-{turn} " + ("y" * (turn * 50))})
                code, _ = post_chat(MOCK_ROUTER_PORT, msgs, {"X-Session-ID": sid, "X-Correlation-ID": sid})
                assert code == 200
                msgs.append({"role": "assistant", "content": f"reply {turn}"})
                with LOCK:
                    ranks_for_sess.append(RECORDED_REQUESTS[-1]["dp_rank"])
            sess_ranks.append((sid, ranks_for_sess))

        # Test C: 40 distinct sessions with X-Correlation-ID and 40 with X-Session-ID
        with LOCK:
            RECORDED_REQUESTS.clear()
        for i in range(40):
            post_chat(MOCK_ROUTER_PORT, [{"role": "user", "content": f"hello {i}"}], {"X-Correlation-ID": f"dist-corr-{i}"})
        dist_corr = Counter(r["dp_rank"] for r in RECORDED_REQUESTS)

        with LOCK:
            RECORDED_REQUESTS.clear()
        for i in range(40):
            post_chat(MOCK_ROUTER_PORT, [{"role": "user", "content": f"hello {i}"}], {"X-Session-ID": f"dist-sess-{i}"})
        dist_sess = Counter(r["dp_rank"] for r in RECORDED_REQUESTS)

        # Test D: Error / no-retry behavior
        with LOCK:
            RECORDED_REQUESTS.clear()
            FAIL_NEXT_500["active"] = True
        err_code, err_body = post_chat(MOCK_ROUTER_PORT, [{"role": "user", "content": "fail once"}], {"X-Session-ID": "err-test"})
        with LOCK:
            err_attempts = len(RECORDED_REQUESTS)

        # Read Prometheus & debug logs
        with urllib.request.urlopen(f"http://127.0.0.1:{MOCK_PROM_PORT}/metrics", timeout=5) as pr:
            prom_txt = pr.read().decode("utf-8")

        debug_lines = []
        for p in sorted(log_dir.glob("*")):
            for line in p.read_text(errors="replace").splitlines():
                if any(k in line for k in ("CONSISTENT_HASH", "Hash key", "dp_rank", "X-data-parallel-rank", "DPAware")):
                    debug_lines.append(line)

        out = {
            "test_a_correlation_id_only_multi_turn": corr_ranks,
            "test_a_all_sticky": all(len(set(r)) == 1 for _, r in corr_ranks),
            "test_b_session_id_multi_turn": sess_ranks,
            "test_b_all_sticky": all(len(set(r)) == 1 for _, r in sess_ranks),
            "test_c_dist_correlation_id_40": dict(sorted(dist_corr.items())),
            "test_c_dist_session_id_40": dict(sorted(dist_sess.items())),
            "test_d_injected_500_status": err_code,
            "test_d_worker_attempts_observed": err_attempts,
            "test_d_no_silent_retry": err_attempts == 1 and err_code == 500,
            "sample_debug_lines": debug_lines[:30],
            "prom_metric_lines": [l for l in prom_txt.splitlines() if l and not l.startswith("#")][:40],
        }
        print(json.dumps(out, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        server.shutdown()
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
