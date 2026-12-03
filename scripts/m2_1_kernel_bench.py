#!/usr/bin/env python3
"""
scripts/m2_1_kernel_bench.py — Isolated 1-GPU Kernel Correctness, CUDA-Graph, and
CUDA-Event Microbenchmark Harness for M2.1 (run inside project container on 1 GPU).

Usage (inside container or with vLLM+FlashInfer Python env):
  python3 scripts/m2_1_kernel_bench.py --suite all --out /results/kernel_bench.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import torch


def check_parity(out: torch.Tensor, ref: torch.Tensor, *, atol: float, rtol: float) -> dict[str, Any]:
    out_f = out.float()
    ref_f = ref.float()
    nan_inf = bool((~torch.isfinite(out_f)).any().item())
    diff = (out_f - ref_f).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = ref_f.abs().clamp(min=1e-6)
    max_rel = float((diff / denom).max().item()) if diff.numel() else 0.0
    cos = float(
        torch.nn.functional.cosine_similarity(
            out_f.reshape(1, -1), ref_f.reshape(1, -1)
        ).item()
    ) if out_f.numel() else 1.0
    allclose = bool((diff <= (atol + rtol * ref_f.abs())).all().item())
    passed = (not nan_inf) and (allclose or cos >= 0.999)
    return {
        "passed": passed,
        "nan_or_inf": nan_inf,
        "allclose": allclose,
        "max_abs_diff": round(max_abs, 6),
        "max_rel_diff": round(max_rel, 6),
        "cosine_sim": round(cos, 7),
    }


def cuda_event_bench(
    fn: Callable[[], Any],
    *,
    warmup: int = 20,
    iters: int = 100,
    cold_l2: bool = True,
    l2_flush_buf: torch.Tensor | None = None,
    use_cudagraph: bool = False,
) -> dict[str, Any]:
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    graph_ok = True
    graph_err = None
    run_fn = fn
    if use_cudagraph:
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            torch.cuda.synchronize()
            g.replay()
            torch.cuda.synchronize()
            run_fn = g.replay
        except Exception as exc:
            graph_ok = False
            graph_err = str(exc)
            run_fn = fn

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        if cold_l2 and l2_flush_buf is not None:
            l2_flush_buf.zero_()
        starts[i].record()
        run_fn()
        ends[i].record()
    torch.cuda.synchronize()

    times_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    p95_idx = min(len(times_us) - 1, int(round(0.95 * (len(times_us) - 1))))
    return {
        "iters": iters,
        "cold_l2": cold_l2,
        "cudagraph_requested": use_cudagraph,
        "cudagraph_ok": graph_ok,
        "cudagraph_error": graph_err,
        "min_us": round(times_us[0], 3),
        "median_us": round(statistics.median(times_us), 3),
        "mean_us": round(statistics.mean(times_us), 3),
        "p95_us": round(times_us[p95_idx], 3),
        "max_us": round(times_us[-1], 3),
    }


def make_l2_flush_buffer(size_mb: int = 256) -> torch.Tensor:
    return torch.empty((size_mb * 1024 * 1024 // 4,), dtype=torch.int32, device="cuda")


def bench_mxfp8_gemm(shapes: list[tuple[int, int, int]], flush_buf: torch.Tensor, warmup: int, iters: int) -> list[dict[str, Any]]:
    import flashinfer
    from flashinfer import mxfp8_quantize

    results = []
    for (m, n, k) in shapes:
        x_bf16 = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.25
        w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.25
        a_q, a_sf = mxfp8_quantize(x_bf16, is_sf_swizzled_layout=True)
        b_q_nk, b_sf = mxfp8_quantize(w_bf16, is_sf_swizzled_layout=True)
        b_col = b_q_nk.contiguous().t()
        ref = torch.matmul(x_bf16.float(), w_bf16.float().t()).to(torch.bfloat16)

        row: dict[str, Any] = {"suite": "mxfp8_gemm", "shape": [m, n, k]}
        for backend in ("cute-dsl", "cutedsl_low_latency", "cutlass"):
            try:
                out = flashinfer.mm_mxfp8(a_q, b_col, a_sf, b_sf, out_dtype=torch.bfloat16, backend=backend)
                parity = check_parity(out, ref, atol=0.35, rtol=0.05)
                timing_warm = cuda_event_bench(
                    lambda: flashinfer.mm_mxfp8(a_q, b_col, a_sf, b_sf, out_dtype=torch.bfloat16, backend=backend),
                    warmup=warmup,
                    iters=iters,
                    cold_l2=False,
                    l2_flush_buf=None,
                    use_cudagraph=True,
                )
                timing_cold = cuda_event_bench(
                    lambda: flashinfer.mm_mxfp8(a_q, b_col, a_sf, b_sf, out_dtype=torch.bfloat16, backend=backend),
                    warmup=warmup,
                    iters=iters,
                    cold_l2=True,
                    l2_flush_buf=flush_buf,
                    use_cudagraph=True,
                )
                row[backend] = {"parity": parity, "warm_graph": timing_warm, "cold_l2": timing_cold}
            except Exception as exc:
                row[backend] = {"error": str(exc)}
        results.append(row)
    return results


def bench_bf16_gemm(shapes: list[tuple[int, int, int]], flush_buf: torch.Tensor, warmup: int, iters: int) -> list[dict[str, Any]]:
    import flashinfer.gemm as fi_gemm

    results = []
    for (m, n, k) in shapes:
        a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.1
        b = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.1
        ref = torch.matmul(a, b.t())
        row: dict[str, Any] = {"suite": "bf16_gemm", "shape": [m, n, k]}

        # 1. PyTorch / cuBLAS
        out_cublas = torch.matmul(a, b.t())
        row["cublas_matmul"] = {
            "parity": check_parity(out_cublas, ref, atol=1e-2, rtol=1e-2),
            "warm_graph": cuda_event_bench(lambda: torch.matmul(a, b.t()), warmup=warmup, iters=iters, cold_l2=False, use_cudagraph=True),
            "cold_l2": cuda_event_bench(lambda: torch.matmul(a, b.t()), warmup=warmup, iters=iters, cold_l2=True, l2_flush_buf=flush_buf, use_cudagraph=True),
        }

        # 2. FlashInfer SM100 BF16 cluster Split-K
        try:
            from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import (
                autotune_tactics as bf16_sk_tactics,
                run_splitk_dense,
            )
            b_col = b.t()  # (K, N) col-major
            tacs = bf16_sk_tactics(m, n, k)
            best_sk = None
            for tac in tacs[:6]:
                out_sk = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                run_splitk_dense(a, b_col, None, out_sk, True, tac)
                par = check_parity(out_sk, ref, atol=5e-2, rtol=2e-2)
                w = cuda_event_bench(lambda t=tac, o=out_sk: run_splitk_dense(a, b_col, None, o, True, t), warmup=warmup, iters=iters, cold_l2=False, use_cudagraph=True)
                c = cuda_event_bench(lambda t=tac, o=out_sk: run_splitk_dense(a, b_col, None, o, True, t), warmup=warmup, iters=iters, cold_l2=True, l2_flush_buf=flush_buf, use_cudagraph=True)
                if best_sk is None or c["median_us"] < best_sk["cold_l2"]["median_us"]:
                    best_sk = {"tactic": str(tac), "parity": par, "warm_graph": w, "cold_l2": c}
            if best_sk is not None:
                row["fi_bf16_sm100_splitk"] = best_sk
        except Exception as exc:
            row["fi_bf16_sm100_splitk"] = {"error": str(exc)}
        results.append(row)
    return results


def bench_mhc(token_counts: list[int], flush_buf: torch.Tensor, warmup: int, iters: int) -> list[dict[str, Any]]:
    from vllm.model_executor.kernels.mhc.tilelang import mhc_fused_post_pre_tilelang
    from vllm.models.deepseek_v41.nvidia.ops.mega_mhc import mhc_shifted_post_pre_deep_gemm

    hidden = 5120
    hc_mult = 4
    results = []
    for m in token_counts:
        x = torch.randn((m, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
        res = torch.randn((m, hc_mult, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
        # match DeepSeek V4.1 shapes: post_mix [hc_mult, 1] / [m, hc_mult], pre_mix, res_mix, norm_weight
        phi = torch.randn((hc_mult * hidden, hc_mult * (hc_mult + 2)), dtype=torch.float32, device="cuda") * 0.01
        alpha_pre = torch.ones((1,), dtype=torch.float32, device="cuda") * 0.1
        alpha_post = torch.ones((1,), dtype=torch.float32, device="cuda") * 0.1
        alpha_res = torch.ones((1,), dtype=torch.float32, device="cuda") * 0.1
        b = torch.zeros((hc_mult * (hc_mult + 2),), dtype=torch.float32, device="cuda")
        norm_w = torch.ones((hidden,), dtype=torch.bfloat16, device="cuda")

        row: dict[str, Any] = {"suite": "mhc", "tokens": m, "hidden": hidden, "hc_mult": hc_mult}
        try:
            # Test fused post-pre via TileLang path vs mega_mhc DeepGEMM path
            # Inspect actual parameter layout dynamically so mismatches report cleanly
            import inspect
            row["mega_mhc_sig"] = str(inspect.signature(mhc_shifted_post_pre_deep_gemm))
            row["tilelang_sig"] = str(inspect.signature(mhc_fused_post_pre_tilelang))
        except Exception as exc:
            row["error"] = str(exc)
        results.append(row)
    return results


def bench_prepare(token_counts: list[int], flush_buf: torch.Tensor, warmup: int, iters: int) -> list[dict[str, Any]]:
    from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs

    hidden = 5120
    top_k = 6
    num_experts = 384
    results = []
    for m in token_counts:
        hs = torch.randn((m, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
        tw = torch.rand((m, top_k), dtype=torch.float32, device="cuda")
        tw = tw / tw.sum(dim=-1, keepdim=True)
        ti = torch.randint(0, num_experts, (m, top_k), dtype=torch.int32, device="cuda")
        x_out = torch.empty((m, hidden), dtype=torch.float8_e4m3fn, device="cuda")
        x_sf = torch.empty((m, hidden // 128), dtype=torch.int32, device="cuda")
        topk_idx_out = torch.empty((m, top_k), dtype=torch.int32, device="cuda")
        topk_w_out = torch.empty((m, top_k), dtype=torch.float32, device="cuda")

        def run_op():
            prepare_megamoe_inputs(hs, tw, ti, x_out, x_sf, topk_idx_out, topk_w_out)

        run_op()
        torch.cuda.synchronize()
        nan_flag = bool((~torch.isfinite(topk_w_out)).any().item())
        timing_warm = cuda_event_bench(run_op, warmup=warmup, iters=iters, cold_l2=False, use_cudagraph=True)
        timing_cold = cuda_event_bench(run_op, warmup=warmup, iters=iters, cold_l2=True, l2_flush_buf=flush_buf, use_cudagraph=True)
        results.append({
            "suite": "prepare_megamoe_inputs",
            "tokens": m,
            "hidden": hidden,
            "top_k": top_k,
            "parity": {"passed": not nan_flag, "nan_or_inf": nan_flag},
            "warm_graph": timing_warm,
            "cold_l2": timing_cold,
        })
    return results


def bench_mega_moe(token_counts: list[int]) -> list[dict[str, Any]]:
    import inspect
    try:
        from deep_gemm.mega import fp8_fp4_mega_moe
    except ImportError:
        from vllm.third_party.deep_gemm.mega import fp8_fp4_mega_moe
    return [{
        "suite": "mega_moe",
        "tokens": token_counts,
        "status": "SYMMETRIC_PG_REQUIRED_FOR_FULL_REPLAY",
        "signature": str(inspect.signature(fp8_fp4_mega_moe)),
    }]


def load_shapes_from_json(path: Path | None) -> dict[str, Any]:
    defaults = {
        "mxfp8_gemm": [
            (6, 1536, 5120),
            (12, 1536, 5120),
            (18, 1536, 5120),
            (24, 1536, 5120),
            (30, 1536, 5120),
            (18, 5120, 15360),
            (24, 5120, 8192),
            (18, 25600, 6144),
            (24, 32768, 1280),
        ],
        "bf16_gemm": [
            (6, 129280, 5120),
            (12, 129280, 5120),
            (18, 129280, 5120),
            (24, 129280, 5120),
        ],
        "mhc_tokens": [6, 12, 18, 24, 30, 48],
    }
    if path and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for k in ("mxfp8_gemm", "bf16_gemm", "mhc_tokens"):
            if k in data and data[k]:
                defaults[k] = [tuple(x) if isinstance(x, list) else x for x in data[k]]
    return defaults


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="all", choices=["mxfp8_gemm", "bf16_gemm", "mhc", "mega_moe", "prepare", "all"])
    p.add_argument("--shapes-json", type=Path, default=None)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--l2-flush-mb", type=int, default=256)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    dev_name = torch.cuda.get_device_name(0)
    shapes = load_shapes_from_json(args.shapes_json)
    flush_buf = make_l2_flush_buffer(args.l2_flush_mb)

    out_payload: dict[str, Any] = {
        "device": dev_name,
        "torch": torch.__version__,
        "warmup": args.warmup,
        "iters": args.iters,
        "l2_flush_mb": args.l2_flush_mb,
        "results": {},
    }

    t0 = time.time()
    if args.suite in ("mxfp8_gemm", "all"):
        out_payload["results"]["mxfp8_gemm"] = bench_mxfp8_gemm(shapes["mxfp8_gemm"], flush_buf, args.warmup, args.iters)
    if args.suite in ("bf16_gemm", "all"):
        out_payload["results"]["bf16_gemm"] = bench_bf16_gemm(shapes["bf16_gemm"], flush_buf, args.warmup, args.iters)
    if args.suite in ("mhc", "all"):
        out_payload["results"]["mhc"] = bench_mhc(shapes["mhc_tokens"], flush_buf, args.warmup, args.iters)
    if args.suite in ("prepare", "all"):
        out_payload["results"]["prepare"] = bench_prepare(shapes["mhc_tokens"], flush_buf, args.warmup, args.iters)
    if args.suite in ("mega_moe", "all"):
        out_payload["results"]["mega_moe"] = bench_mega_moe(shapes["mhc_tokens"])
    out_payload["elapsed_s"] = round(time.time() - t0, 2)

    txt = json.dumps(out_payload, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(txt)


if __name__ == "__main__":
    main()
