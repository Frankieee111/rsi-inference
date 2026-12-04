#!/usr/bin/env python3
"""
scripts/m2_2_microbench_1gpu.py — Standalone 1-GPU CUDA-event microbenchmark for K23 (mHC) & K22 (Gate + Prep).
Uses only B1A dimensions (H=5120, hc_mult=4, E=384, topk=6, idx_topk=2048) with 20 warmup / 100 timed reps.
"""
from __future__ import annotations

import argparse
import json
import statistics
import torch

from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.kernels.mhc.tilelang import mhc_fused_post_pre_delayed_tilelang
from vllm.models.deepseek_v41.common.ops.cache_utils import _compute_global_topk_indices_and_lens_kernel
from vllm.models.deepseek_v41.nvidia.ops.mega_mhc import mhc_shifted_post_pre_deep_gemm
from vllm.utils.deep_gemm import bf16_mega_gate


def cuda_graph_bench(fn, warmup: int = 20, reps: int = 20, batch_in_graph: int = 20) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        for _ in range(batch_in_graph):
            fn()
    torch.cuda.synchronize()
    for _ in range(min(5, warmup)):
        g.replay()
    torch.cuda.synchronize()
    sb = torch.cuda.Event(enable_timing=True)
    eb = torch.cuda.Event(enable_timing=True)
    sb.record()
    for _ in range(reps):
        g.replay()
    eb.record()
    eb.synchronize()
    return round(sb.elapsed_time(eb) * 1000.0 / (reps * batch_in_graph), 3)


def cuda_bench(fn, warmup: int = 20, reps: int = 100) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)  # us
    torch.cuda.synchronize()
    sb = torch.cuda.Event(enable_timing=True)
    eb = torch.cuda.Event(enable_timing=True)
    sb.record()
    for _ in range(reps):
        fn()
    eb.record()
    eb.synchronize()
    batched_us = sb.elapsed_time(eb) * 1000.0 / reps
    graph_us = cuda_graph_bench(fn, warmup=warmup, reps=20, batch_in_graph=20)
    return {
        "sync_med_us": round(statistics.median(times), 3),
        "batched_us": round(batched_us, 3),
        "in_graph_us": graph_us,
    }


def bench_mhc(m_list: list[int], warmup: int, reps: int) -> list[dict]:
    device = torch.device("cuda")
    h, hc = 5120, 4
    mix_hc = hc * (hc + 2)
    torch.manual_seed(42)
    fn = torch.randn(mix_hc, hc * h, device=device, dtype=torch.float32) * 0.01
    hc_scale = torch.tensor([0.1, 0.1, 0.1], device=device, dtype=torch.float32)
    hc_base = torch.zeros(mix_hc, device=device, dtype=torch.float32)
    norm_w = torch.ones(h, device=device, dtype=torch.bfloat16)

    results = []
    for m in m_list:
        x = torch.randn(m, h, device=device, dtype=torch.bfloat16)
        residual = torch.randn(m, hc, h, device=device, dtype=torch.bfloat16)
        pre_mix = torch.ones(m, hc, device=device, dtype=torch.float32) * 0.25
        post_mix = torch.ones(m, hc, 1, device=device, dtype=torch.float32) * 0.25
        comb_res_mix = torch.eye(hc, device=device, dtype=torch.float32).unsqueeze(0).expand(m, hc, hc).contiguous()

        def run_dg():
            return mhc_shifted_post_pre_deep_gemm(
                x, residual, pre_mix, post_mix, comb_res_mix, fn,
                hc_scale, hc_base, 1e-6, 1e-6, 2.0, 1e-6, 5, norm_w, 1e-6,
            )

        def run_tl():
            return mhc_fused_post_pre_delayed_tilelang(
                x, residual, post_mix, comb_res_mix, fn,
                hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 5,
                pre_mix=pre_mix, norm_weight=norm_w, norm_eps=1e-6, capture_aux=False,
            )

        dg_out = run_dg()
        tl_out = run_tl()
        diffs = {
            "new_residual": float((dg_out[0] - tl_out[0]).abs().max().item()),
            "new_post_mix": float((dg_out[1] - tl_out[1]).abs().max().item()),
            "new_comb_res_mix": float((dg_out[2] - tl_out[2]).abs().max().item()),
            "y_bf16": float((dg_out[3] - tl_out[3]).abs().max().item()),
            "new_prev_mix": float((dg_out[4] - tl_out[4]).abs().max().item()),
        }
        t_dg = cuda_bench(run_dg, warmup=warmup, reps=reps)
        t_tl = cuda_bench(run_tl, warmup=warmup, reps=reps)
        results.append({
            "M": m,
            "mega_mhc_us": t_dg,
            "tilelang_us": t_tl,
            "max_abs_diff": diffs,
        })
    return results


def bench_gate_and_prep(m_list: list[int], warmup: int, reps: int) -> list[dict]:
    device = torch.device("cuda")
    h, e, topk, idx_topk, blk_sz = 5120, 384, 6, 2048, 64
    torch.manual_seed(42)
    gate_w = torch.randn(e, h, device=device, dtype=torch.bfloat16) * 0.02
    bias = torch.zeros(e, device=device, dtype=torch.float32)
    block_table = torch.arange(0, 64 * 128, device=device, dtype=torch.int32).reshape(64, 128)

    results = []
    for m in m_list:
        x = torch.randn(m, h, device=device, dtype=torch.bfloat16)
        x_q = torch.empty(m, h, device=device, dtype=torch.float8_e4m3fn)
        x_sf = torch.empty(m, h // 128, device=device, dtype=torch.int32)
        shared_rows = ((m + 15) // 16) * 128
        shared_x_sf = torch.empty(shared_rows, h // 128, device=device, dtype=torch.int32)
        tk_idx_out = torch.empty(m, topk, device=device, dtype=torch.int64)
        tk_w_out = torch.empty(m, topk, device=device, dtype=torch.float32)

        t_gate = cuda_bench(
            lambda: bf16_mega_gate(
                x, gate_w, topk,
                scoring_func="sqrtsoftplus", routed_scaling_factor=2.5,
                ep_rank=0, bias=bias,
            ),
            warmup=warmup, reps=reps,
        )
        tw, tid = bf16_mega_gate(
            x, gate_w, topk,
            scoring_func="sqrtsoftplus", routed_scaling_factor=2.5,
            ep_rank=0, bias=bias,
        )
        t_prep = cuda_bench(
            lambda: prepare_megamoe_inputs(
                x, tw, tid, x_q, x_sf, tk_idx_out, tk_w_out,
                shared_x_sf=shared_x_sf, shared_block_m=16, hidden_quant=kMxfp8Dynamic,
            ),
            warmup=warmup, reps=reps,
        )

        topk_indices = torch.randint(0, 128 * blk_sz, (m, idx_topk), device=device, dtype=torch.int32)
        glob_out = torch.empty_like(topk_indices)
        lens_out = torch.empty(m, dtype=torch.int32, device=device)
        t_to_req = torch.zeros(m, dtype=torch.int32, device=device)
        is_val = torch.ones(m, dtype=torch.bool, device=device)
        t_glob = cuda_bench(
            lambda: _compute_global_topk_indices_and_lens_kernel[(m,)](
                glob_out, glob_out.stride(0), lens_out,
                topk_indices, topk_indices.stride(0), idx_topk,
                t_to_req, block_table, block_table.stride(0), blk_sz, is_val,
                TRITON_BLOCK_SIZE=1024,
            ),
            warmup=warmup, reps=reps,
        )
        t_glob_2048 = cuda_bench(
            lambda: _compute_global_topk_indices_and_lens_kernel[(m,)](
                glob_out, glob_out.stride(0), lens_out,
                topk_indices, topk_indices.stride(0), idx_topk,
                t_to_req, block_table, block_table.stride(0), blk_sz, is_val,
                TRITON_BLOCK_SIZE=2048,
            ),
            warmup=warmup, reps=reps,
        )
        # Verify exact match between TRITON_BLOCK_SIZE=1024 and 2048
        _compute_global_topk_indices_and_lens_kernel[(m,)](
            glob_out, glob_out.stride(0), lens_out,
            topk_indices, topk_indices.stride(0), idx_topk,
            t_to_req, block_table, block_table.stride(0), blk_sz, is_val,
            TRITON_BLOCK_SIZE=1024,
        )
        g_ref, l_ref = glob_out.clone(), lens_out.clone()
        _compute_global_topk_indices_and_lens_kernel[(m,)](
            glob_out, glob_out.stride(0), lens_out,
            topk_indices, topk_indices.stride(0), idx_topk,
            t_to_req, block_table, block_table.stride(0), blk_sz, is_val,
            TRITON_BLOCK_SIZE=2048,
        )
        glob_exact = bool(torch.equal(glob_out, g_ref) and torch.equal(lens_out, l_ref))

        results.append({
            "M": m,
            "mega_gate": t_gate,
            "prepare_megamoe": t_prep,
            "global_topk_1024": t_glob,
            "global_topk_2048": t_glob_2048,
            "global_topk_exact": glob_exact,
            "combined_batched_us": round(t_gate["batched_us"] + t_prep["batched_us"] + t_glob["batched_us"], 3),
            "combined_in_graph_us": round(t_gate["in_graph_us"] + t_prep["in_graph_us"] + t_glob["in_graph_us"], 3),
        })
    return results


def bench_k22_fp8_fusion(m_list: list[int], warmup: int, reps: int) -> list[dict]:
    from vllm.utils.deep_gemm import mega_mhc

    device = torch.device("cuda")
    h, hc, e, topk = 5120, 4, 384, 6
    mix_hc = hc * (hc + 2)
    torch.manual_seed(42)
    fn = torch.randn(mix_hc, hc * h, device=device, dtype=torch.float32) * 0.01
    hc_scale = torch.tensor([0.1, 0.1, 0.1], device=device, dtype=torch.float32)
    hc_base = torch.zeros(mix_hc, device=device, dtype=torch.float32)
    norm_w = torch.ones(h, device=device, dtype=torch.bfloat16)

    results = []
    for m in m_list:
        x = torch.randn(m, h, device=device, dtype=torch.bfloat16)
        residual = torch.randn(m, hc, h, device=device, dtype=torch.bfloat16)
        pre_mix = torch.ones(m, hc, device=device, dtype=torch.float32) * 0.25
        post_mix = torch.ones(m, hc, 1, device=device, dtype=torch.float32) * 0.25
        comb_res_mix = torch.eye(hc, device=device, dtype=torch.float32).unsqueeze(0).expand(m, hc, hc).contiguous()

        new_res = torch.empty_like(residual)
        new_prev = torch.empty(m, hc, 1, device=device, dtype=torch.float32)
        new_post = torch.empty_like(post_mix)
        new_comb = torch.empty_like(comb_res_mix)
        y_bf16 = torch.empty(m, h, device=device, dtype=torch.bfloat16)

        x_q_ref = torch.empty(m, h, device=device, dtype=torch.float8_e4m3fn)
        x_sf_ref = torch.empty(m, h // 128, device=device, dtype=torch.int32)
        shared_rows = ((m + 15) // 16) * 128
        sh_sf_ref = torch.empty(shared_rows, h // 128, device=device, dtype=torch.int32)
        tk_ids = torch.randint(0, e, (m, topk), device=device, dtype=torch.int64)
        tk_w = torch.full((m, topk), 1.0 / topk, device=device, dtype=torch.float32)
        tk_idx_out = torch.empty_like(tk_ids)
        tk_w_out = torch.empty_like(tk_w)

        def run_unfused():
            mega_mhc(
                x=x, residual=residual, shifted_prev_mix=pre_mix.unsqueeze(-1),
                post_mix=post_mix, comb_res_mix=comb_res_mix, fn=fn,
                mix_scales=hc_scale, mix_bases=hc_base, hc_mult=hc,
                hc_norm_eps=1e-6, hc_pre_eps=1e-6, hc_post_scale=2.0,
                sinkhorn_eps=1e-6, num_sinkhorn_iters=5,
                rmsnorm_weight=norm_w, rmsnorm_eps=1e-6, rmsnorm_scale=1.0,
                new_residual=new_res, new_prev_mix=new_prev,
                new_post_mix=new_post, new_comb_res_mix=new_comb, y_bf16=y_bf16,
            )
            prepare_megamoe_inputs(
                y_bf16, tk_w, tk_ids, x_q_ref, x_sf_ref, tk_idx_out, tk_w_out,
                shared_x_sf=sh_sf_ref, shared_block_m=16, hidden_quant=kMxfp8Dynamic,
            )

        x_q_fus = torch.empty_like(x_q_ref)
        x_sf_fus = torch.empty_like(x_sf_ref)
        sh_sf_fus = torch.empty((h // 128, shared_rows), device=device, dtype=torch.int32).T

        def run_fused():
            mega_mhc(
                x=x, residual=residual, shifted_prev_mix=pre_mix.unsqueeze(-1),
                post_mix=post_mix, comb_res_mix=comb_res_mix, fn=fn,
                mix_scales=hc_scale, mix_bases=hc_base, hc_mult=hc,
                hc_norm_eps=1e-6, hc_pre_eps=1e-6, hc_post_scale=2.0,
                sinkhorn_eps=1e-6, num_sinkhorn_iters=5,
                rmsnorm_weight=norm_w, rmsnorm_eps=1e-6, rmsnorm_scale=1.0,
                new_residual=new_res, new_prev_mix=new_prev,
                new_post_mix=new_post, new_comb_res_mix=new_comb,
                y_bf16=y_bf16, y_fp8=x_q_fus, y_routed_sf=x_sf_fus,
                y_shared_sf=sh_sf_fus, shared_sf_block_m=16,
            )

        entry = {"M": m}
        try:
            run_unfused()
            run_fused()
            fp8_byte_diffs = int((x_q_ref.view(torch.uint8) != x_q_fus.view(torch.uint8)).sum().item())
            sf_diffs = int((x_sf_ref != x_sf_fus).sum().item())
            sh_sf_diffs = int((sh_sf_ref[: ((m + 15) // 16) * 128] != sh_sf_fus[: ((m + 15) // 16) * 128]).sum().item())
            t_unf = cuda_bench(run_unfused, warmup=warmup, reps=reps)
            t_fus = cuda_bench(run_fused, warmup=warmup, reps=reps)
            entry.update({
                "unfused_mhc_plus_prep": t_unf,
                "fused_mhc_fp8": t_fus,
                "in_graph_saved_us": round(t_unf["in_graph_us"] - t_fus["in_graph_us"], 3),
                "fp8_byte_diffs": fp8_byte_diffs,
                "routed_sf_diffs": sf_diffs,
                "shared_sf_diffs": sh_sf_diffs,
            })
        except Exception as exc:
            entry["fused_error"] = repr(exc)
        results.append(entry)
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--m-list", default="6,12,18,24,30,36,48,64")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--out", default="")
    p.add_argument("--include-k22", action="store_true")
    p.add_argument("--only-k22", action="store_true")
    args = p.parse_args()
    ms = [int(x) for x in args.m_list.split(",") if x.strip()]

    if args.only_k22:
        out = {
            "device": torch.cuda.get_device_name(0),
            "k22_fp8_fusion": bench_k22_fp8_fusion(ms, args.warmup, args.reps),
        }
    else:
        out = {
            "device": torch.cuda.get_device_name(0),
            "mhc": bench_mhc(ms, args.warmup, args.reps),
            "gate_and_prep": bench_gate_and_prep(ms, args.warmup, args.reps),
        }
        if args.include_k22:
            out["k22_fp8_fusion"] = bench_k22_fp8_fusion(ms, args.warmup, args.reps)
    txt = json.dumps(out, indent=2)
    print(txt)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()
