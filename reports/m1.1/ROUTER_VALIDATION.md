# M1.1 External `vllm-router` Validation Report (Phase 2.0 + Phase 2.1)

> **Date:** `2026-12-02` | **Milestone:** `M1.1 Phase 2` | **Router Package:** `vllm-router==0.1.14`
> **Verification Evidence:** `runs/m1.1/router_mock_verification.json`, `runs/m1.1/router_live_verification.json`

---

## 1. Purpose & Alignment Target

In the InferenceX B0 reference run ([Run `41894132869`](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/41894132869)), SemiAnalysis deployed external `vllm-router==0.1.14` (`--policy consistent_hash --intra-node-data-parallel-size 4 --disable-retries`) in front of the single DP4/EP4 worker so multi-turn AgentX conversations consistently hit the same DP rank (`@0..@3`) via `X-Correlation-ID` / `X-Session-ID`. Frozen local B1 omitted this external router and hit vLLM's internal Rust DP4 frontend directly, resulting in round-robin/cache-unaware DP rank dispersion (`76.259%` prefix cache hit vs `96.847%` in B0).

---

## 2. Deployment Architecture & Exact CLI

- **Isolated Installation:** `baselines/aligned/install-router.sh` installs `vllm-router==0.1.14` into `.venv/vllm-router` (Python `3.12.3`) without modifying system Python or container images.
- **Launch Wrapper:** [`baselines/aligned/launch-router.sh`](../../baselines/aligned/launch-router.sh) invokes:
```bash
vllm-router \
  --host 127.0.0.1 \
  --port 30000 \
  --policy consistent_hash \
  --intra-node-data-parallel-size 4 \
  --worker-urls http://127.0.0.1:30001 \
  --worker-startup-timeout-secs 7200 \
  --request-timeout-secs 14400 \
  --disable-retries \
  --prometheus-host 127.0.0.1 \
  --prometheus-port 30090 \
  --log-dir logs/m1.1/router \
  --log-level info
```
- **Client & Scrape Separation (Matching B0):**
  - Benchmark / correctness traffic targets router ingress `http://127.0.0.1:30000`.
  - AIPerf `--server-metrics` and Prometheus delta scripts scrape the vLLM worker directly at `http://127.0.0.1:30001/metrics` (avoiding router metric-endpoint contention), while router telemetry is independently captured from `http://127.0.0.1:30090/metrics`.

---

## 3. Phase 2.0 CPU Mock Validation (`scripts/m1_1_verify_router_mock.py`)

Before touching any GPU, we launched `vllm-router==0.1.14` (`--log-level debug`) against a multi-port/header-inspecting local HTTP mock server recording `X-data-parallel-rank` injected by `vllm-router`.

| Test Case | Result | Observed Evidence |
|---|---|---|
| `X-Correlation-ID` multi-turn affinity (5 sessions × 4 turns) | **PASS (`100%`)** | All 5 sessions stayed pinned to one rank across turns (`corr-session-0`→`[3,3,3,3]`, `1`→`[2,2,2,2]`, `2`→`[0,0,0,0]`, `3`→`[2,2,2,2]`, `4`→`[2,2,2,2]`). Debug log confirmed `hash_key.rs:59` extracted `header:x-correlation-id:<id>`. |
| `X-Session-ID` multi-turn affinity (5 sessions × 4 turns) | **PASS (`100%`)** | All 5 sessions pinned identically (`[0]*4`, `[3]*4`, `[1]*4`, `[2]*4`, `[1]*4`). |
| Multi-session distribution (40 sessions each) | **PASS (`4/4` ranks)** | `X-Correlation-ID`: DP0=10, DP1=12, DP2=12, DP3=6. `X-Session-ID`: DP0=8, DP1=12, DP2=12, DP3=8. |
| Retry disablement (injected HTTP `500`) | **PASS (0 retries)** | HTTP `500` propagated immediately to client (`status=500`), mock worker observed `1` attempt total (`test_d_no_silent_retry: true`). Router Prometheus recorded `vllm_router_retries_exhausted_total{route="/v1/chat/completions"} 1` and `vllm_router_cb_outcomes_total{worker="...@0",outcome="failure"} 1`. |

---

## 4. Phase 2.1 Live vLLM DP4 Worker Validation (`scripts/m1_1_verify_router_live.py`)

With `rsi-001-b1a-synth` serving DeepSeek V4.1 Flash-1017 (`DP4/EP4`) on `127.0.0.1:30001` and `vllm-router` on `127.0.0.1:30000`:

1. **Startup & Health Check:** `GET http://127.0.0.1:30000/health` returned `200 OK` (`All servers healthy`) and Prometheus reported `vllm_router_active_workers 1` (expanded internally into 4 logical DP rank endpoints `@0..@3`).
2. **4-Turn Sticky Session + Live Prefix Cache Hit Verification (`corr_id = m11-live-sticky-session-alpha`, ~3.56k prompt tokens):**

| Turn | Prompt Tokens | Routed Router Worker | Engine Queries Delta (`DP0/1/2/3`) | Engine Prefix Cache Hits Delta (`DP0/1/2/3`) |
|---:|---:|---|---|---|
| 0 | 3,563 | `127.0.0.1:30001@2` | `0 / 0 / 3,563 / 0` | `0 / 0 / 0 / 0` |
| 1 | 3,581 | `127.0.0.1:30001@2` | `0 / 0 / 3,581 / 0` | `0 / 0 / 3,456 / 0` |
| 2 | 3,599 | `127.0.0.1:30001@2` | `0 / 0 / 3,599 / 0` | `0 / 0 / 3,456 / 0` |
| 3 | 3,617 | `127.0.0.1:30001@2` | `0 / 0 / 3,617 / 0` | `0 / 0 / 3,584 / 0` |

- Only DP rank `2` received all 4 turns (`0` queries leaked to DP `0, 1, 3`), and turns 2–4 achieved `96.5%–99.1%` block-aligned prefix cache hits (`block_size=64`).
3. **20 Distinct Sessions Distribution Across DP Ranks:**
   - All 4 DP ranks served traffic (`@0: 4`, `@1: 5`, `@2: 6`, `@3: 5`), confirming balanced consistent hashing across concurrent users.

---

## 5. Observed Router Prometheus Metrics

- `vllm_router_active_workers`
- `vllm_router_policy_decisions_total{policy="consistent_hash",worker="http://127.0.0.1:30001@<rank>"}`
- `vllm_router_processed_requests_total{worker="http://127.0.0.1:30001@<rank>"}`
- `vllm_router_requests_total{route="/v1/chat/completions"}`
- `vllm_router_retries_exhausted_total{route="/v1/chat/completions"}`
- `vllm_router_cb_outcomes_total{worker="...",outcome="success|failure"}`
- `vllm_router_cb_state{worker="..."}` (`0` = closed/healthy)
- `vllm_router_generate_duration_seconds_bucket`

**Phase 2 Conclusion:** `vllm-router==0.1.14` (`consistent_hash`) is **VALIDATED** for B1A formal benchmarking and correctness requalification.
