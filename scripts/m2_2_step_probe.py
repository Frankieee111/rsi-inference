#!/usr/bin/env python3
"""
scripts/m2_2_step_probe.py — Non-invasive Cross-Rank Step & Expert Telemetry Probe (M2.2 Phase 5 Only).

Activated ONLY when RSI_ENABLE_STEP_PROBE=1 during dedicated profiling sessions.
Uses time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) so all DP0..DP3 processes share
an exact host-monotonic time origin without inter-process clock skew.
Logs sanitized aggregate counts/histograms only (no prompts or request IDs).
"""
from __future__ import annotations

import atexit
import functools
import json
import os
import time
from pathlib import Path
from typing import Any


def _mono_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def install_probe(out_dir: str = "/results/profiles/step_probe", max_steps: int = 80000) -> None:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()

    sched_buf: list[str] = []
    exec_buf: list[str] = []
    moe_buf: list[str] = []
    state: dict[str, Any] = {"dp_rank": None, "sched_count": 0, "exec_count": 0, "moe_count": 0}

    def _flush() -> None:
        tag = f"dp{state['dp_rank']}" if state["dp_rank"] is not None else f"pid{pid}"
        try:
            if sched_buf:
                with (out_root / f"sched_{tag}_pid{pid}.jsonl").open("a", encoding="utf-8") as f:
                    f.write("".join(sched_buf))
                sched_buf.clear()
            if exec_buf:
                with (out_root / f"exec_{tag}_pid{pid}.jsonl").open("a", encoding="utf-8") as f:
                    f.write("".join(exec_buf))
                exec_buf.clear()
            if moe_buf:
                with (out_root / f"moe_{tag}_pid{pid}.jsonl").open("a", encoding="utf-8") as f:
                    f.write("".join(moe_buf))
                moe_buf.clear()
        except Exception:
            pass

    atexit.register(_flush)

    # 1. Hook Scheduler.schedule & DPEngineCoreProc._process_engine_step
    try:
        from vllm.v1.core.sched.scheduler import Scheduler

        orig_schedule = Scheduler.schedule

        @functools.wraps(orig_schedule)
        def wrapped_schedule(self, *args, **kwargs):
            t0 = _mono_ns()
            if state["dp_rank"] is None:
                try:
                    state["dp_rank"] = int(self.vllm_config.parallel_config.data_parallel_rank)
                except Exception:
                    pass
            pre_computed = {r.request_id: r.num_computed_tokens for r in self.running}
            for r in self.waiting:
                pre_computed.setdefault(r.request_id, 0)
            res = orig_schedule(self, *args, **kwargs)
            t1 = _mono_ns()
            if state["sched_count"] < max_steps:
                state["sched_count"] += 1
                try:
                    n_decode = sum(1 for r in self.running if not r.is_prefill_chunk)
                    n_pchunk = sum(1 for r in self.running if r.is_prefill_chunk)
                    n_wait = len(self.waiting)
                    oldest_wait_ms = 0.0
                    if n_wait > 0:
                        req0 = self.waiting[0]
                        arr = getattr(req0, "arrival_time", None)
                        if arr:
                            oldest_wait_ms = round(max(0.0, (time.time() - float(arr)) * 1000.0), 2)
                    tot_toks = int(getattr(res, "total_num_scheduled_tokens", 0))
                    # Classify scheduled requests as prefill if prior num_computed_tokens < num_prompt_tokens
                    prefill_toks = 0
                    decode_toks = 0
                    req_map = {r.request_id: r for r in self.running}
                    for rid, ntok in (getattr(res, "num_scheduled_tokens", None) or {}).items():
                        rq = req_map.get(rid)
                        if rq is not None and pre_computed.get(rid, rq.num_computed_tokens) < rq.num_prompt_tokens:
                            prefill_toks += int(ntok)
                        else:
                            decode_toks += int(ntok)
                    sched_buf.append(json.dumps({
                        "dp_rank": state["dp_rank"],
                        "step": int(getattr(self, "current_step", -1)),
                        "t0_ns": t0,
                        "t1_ns": t1,
                        "sched_ms": round((t1 - t0) / 1e6, 3),
                        "n_decode": n_decode,
                        "n_pchunk": n_pchunk,
                        "n_wait": n_wait,
                        "oldest_wait_ms": oldest_wait_ms,
                        "tot_toks": tot_toks,
                        "prefill_toks": prefill_toks,
                        "decode_toks": decode_toks,
                        "prefill_cap_bound": bool(getattr(self, "prefill_capacity_bound", False)),
                        "throttle_arg": bool(args[0]) if args else bool(kwargs.get("throttle_prefills", False)),
                    }) + "\n")
                    if len(sched_buf) >= 200:
                        _flush()
                except Exception:
                    pass
            return res

        Scheduler.schedule = wrapped_schedule
    except Exception:
        pass

    # 2. Hook DPEngineCoreProc._process_engine_step to align step_counter & step wall clock
    try:
        from vllm.v1.engine.core import DPEngineCoreProc

        orig_step = DPEngineCoreProc._process_engine_step

        @functools.wraps(orig_step)
        def wrapped_dp_step(self, *args, **kwargs):
            if state["dp_rank"] is None:
                state["dp_rank"] = int(getattr(self, "dp_rank", -1))
            t0 = _mono_ns()
            sc = int(getattr(self, "step_counter", -1))
            wave = int(getattr(self, "current_wave", -1))
            executed = orig_step(self, *args, **kwargs)
            t1 = _mono_ns()
            if state["exec_count"] < max_steps:
                state["exec_count"] += 1
                exec_buf.append(json.dumps({
                    "kind": "dp_step",
                    "dp_rank": state["dp_rank"],
                    "wave": wave,
                    "step_counter": sc,
                    "executed": bool(executed),
                    "t0_ns": t0,
                    "t1_ns": t1,
                    "wall_ms": round((t1 - t0) / 1e6, 3),
                }) + "\n")
                if len(exec_buf) >= 200:
                    _flush()
            return executed

        DPEngineCoreProc._process_engine_step = wrapped_dp_step
    except Exception:
        pass

    # 3. Hook GPUModelRunner.execute_model for GPU batch descriptor & DP sync timing
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        orig_exec = GPUModelRunner.execute_model

        @functools.wraps(orig_exec)
        def wrapped_exec(self, scheduler_output, *args, **kwargs):
            if state["dp_rank"] is None:
                try:
                    state["dp_rank"] = int(getattr(self, "dp_rank", -1))
                except Exception:
                    pass
            dummy = bool(kwargs.get("dummy_run", False))
            t0 = _mono_ns()
            out = orig_exec(self, scheduler_output, *args, **kwargs)
            t1 = _mono_ns()
            if not dummy and state["exec_count"] < max_steps:
                state["exec_count"] += 1
                num_reqs = len(getattr(scheduler_output, "num_scheduled_tokens", {}) or {})
                num_toks = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0))
                exec_buf.append(json.dumps({
                    "kind": "worker_exec",
                    "dp_rank": state["dp_rank"],
                    "t0_ns": t0,
                    "t1_ns": t1,
                    "wall_ms": round((t1 - t0) / 1e6, 3),
                    "num_reqs": num_reqs,
                    "num_toks": num_toks,
                }) + "\n")
                if len(exec_buf) >= 200:
                    _flush()
            return out

        GPUModelRunner.execute_model = wrapped_exec
    except Exception:
        pass

    # 4. Sparse expert-token distribution sampling inside DeepGemmMegaMoEExperts.forward (non-graph / piecewise)
    try:
        import torch
        from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import DeepGemmMegaMoEExperts

        orig_moe_fwd = DeepGemmMegaMoEExperts.forward

        @functools.wraps(orig_moe_fwd)
        def wrapped_moe_fwd(self, hidden_states, topk_weights, topk_ids, *args, **kwargs):
            res = orig_moe_fwd(self, hidden_states, topk_weights, topk_ids, *args, **kwargs)
            # Skip during torch.cuda.is_current_stream_capturing() to keep CUDA graphs 100% clean
            if not torch.cuda.is_current_stream_capturing() and state["moe_count"] < 15000:
                state["moe_count"] += 1
                # Sample first 10 eager/piecewise calls and every 250th call per rank
                if state["moe_count"] <= 10 or state["moe_count"] % 250 == 0:
                    try:
                        flat = topk_ids.reshape(-1)
                        valid = flat[flat >= 0]
                        n_exp = int(self.num_experts)
                        counts = torch.bincount(valid, minlength=n_exp).to(torch.int32).cpu().tolist()
                        nonzero = [c for c in counts if c > 0]
                        moe_buf.append(json.dumps({
                            "dp_rank": state["dp_rank"],
                            "layer": getattr(self, "prefix", ""),
                            "num_experts": n_exp,
                            "top_k": int(self.top_k),
                            "num_tokens": int(hidden_states.shape[0]),
                            "active_experts": len(nonzero),
                            "max_toks_per_expert": max(nonzero) if nonzero else 0,
                            "mean_toks_active_expert": round(sum(nonzero) / len(nonzero), 2) if nonzero else 0.0,
                            "top8_counts": sorted(nonzero, reverse=True)[:8],
                        }) + "\n")
                        if len(moe_buf) >= 50:
                            _flush()
                    except Exception:
                        pass
            return res

        DeepGemmMegaMoEExperts.forward = wrapped_moe_fwd
    except Exception:
        pass
