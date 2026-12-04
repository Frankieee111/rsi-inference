#!/usr/bin/env python3
"""
scripts/m2_2_microbench_megamoe.py — Standalone 4-GPU EP4 CUDA-event microbenchmark for K21 (sm100_fp8_fp4_mega_moe).

Run via: torchrun --nproc_per_node=4 scripts/m2_2_microbench_megamoe.py [--save-ref /path.pt | --check-ref /path.pt]
Uses exact DSV4.1 Flash target dimensions: H=5120, I=2304, E=384, num_shared_experts=1, topk=6, fp8xfp4.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import torch
import torch.distributed as dist

from vllm.model_executor.layers.fused_moe.prepare_megamoe import prepare_megamoe_inputs
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
import vllm.third_party.deep_gemm as dg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--m-list", default="6,12,18,24,30,48")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--save-ref", default="")
    p.add_argument("--check-ref", default="")
    p.add_argument("--out", default="")
    args = p.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "4"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://", world_size=world_size, rank=rank)
    group = dist.group.WORLD
    device = torch.device(f"cuda:{local_rank}")

    h, inter, n_exp, n_shared, topk = 5120, 2304, 384, 1, 6
    n_local = n_exp // world_size  # 96
    max_m = 34560

    torch.manual_seed(1000 + rank)
    l1_w = torch.randint(-120, 120, (n_local, 2 * inter, h // 2), device=device, dtype=torch.int8)
    l1_sf = torch.full((n_local, h // 128, 2 * inter), 0x7F7F7F7F, device=device, dtype=torch.int32).transpose(-1, -2)
    l2_w = torch.randint(-120, 120, (n_local, h, inter // 2), device=device, dtype=torch.int8)
    l2_sf = torch.full((n_local, inter // 128, h), 0x7F7F7F7F, device=device, dtype=torch.int32).transpose(-1, -2)
    # Use deterministic non-zero FP8 values for shared weights cleanly via bf16->fp8
    sh1_w = (torch.randn(2 * inter, h, device=device, dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
    sh1_sf = torch.full((h // 128, 2 * inter), 0x7F7F7F7F, device=device, dtype=torch.int32).transpose(-1, -2)
    sh2_w = (torch.randn(h, inter, device=device, dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
    sh2_sf = torch.full((inter // 128, h), 0x7F7F7F7F, device=device, dtype=torch.int32).transpose(-1, -2)

    (l1_tr, l2_tr) = dg.mega.transform_weights_for_mega_moe((l1_w, l1_sf), (l2_w, l2_sf), "swiglu")
    (sh1_tr, sh2_tr) = dg.mega.transform_weights_for_mega_moe((sh1_w, sh1_sf), (sh2_w, sh2_sf), "swiglu")

    sym_buf = dg.mega.SymmBuffer(
        group, n_exp, max_m, topk, h, inter,
        num_shared_experts=n_shared, mma_type="fp8xfp4", activation="swiglu",
    )

    ms = [int(x) for x in args.m_list.split(",") if x.strip()]
    results = []
    ref_tensors = {}
    ref_path = args.check_ref if rank == 0 else args.check_ref.replace(".pt", f".r{rank}.pt")
    check_refs = torch.load(ref_path, map_location=device) if args.check_ref else None

    for m in ms:
        torch.manual_seed(2026 + rank * 100 + m)
        x = torch.randn(m, h, device=device, dtype=torch.bfloat16) * 0.25
        # Balanced diverse topk_ids per token across 384 experts
        tid = torch.stack([torch.randperm(n_exp, device=device)[:topk] for _ in range(m)]).to(torch.int64)
        tw = torch.full((m, topk), 1.0 / topk, device=device, dtype=torch.float32)
        bm = dg._C.get_block_m_for_mega_moe(world_size, n_exp, max_m, m, topk, "fp8xfp4")

        prepare_megamoe_inputs(
            x, tw, tid,
            sym_buf.x[:m], sym_buf.x_sf[:m],
            sym_buf.topk_idx[:m], sym_buf.topk_weights[:m],
            shared_x_sf=sym_buf.shared_l1_acts_sf, shared_block_m=bm,
            hidden_quant=kMxfp8Dynamic,
        )
        y = torch.empty(m, h, device=device, dtype=torch.bfloat16)

        def call_moe():
            dg.mega.fp8_fp4_mega_moe(
                y, l1_tr, l2_tr, sym_buf,
                shared_l1_weights=sh1_tr, shared_l2_weights=sh2_tr,
                fast_math=True,
            )

        for _ in range(args.warmup):
            call_moe()
        dist.barrier()
        torch.cuda.synchronize()

        times_us = []
        for _ in range(args.reps):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            call_moe()
            e.record()
            e.synchronize()
            times_us.append(s.elapsed_time(e) * 1000.0)

        # Measure back-to-back GPU kernel time free of per-call host sync overhead
        dist.barrier()
        torch.cuda.synchronize()
        sb = torch.cuda.Event(enable_timing=True)
        eb = torch.cuda.Event(enable_timing=True)
        sb.record()
        for _ in range(args.reps):
            call_moe()
        eb.record()
        eb.synchronize()
        batched_us = sb.elapsed_time(eb) * 1000.0 / args.reps

        call_moe()
        torch.cuda.synchronize()
        ref_tensors[f"rank{rank}_M{m}"] = y.detach().clone()
        max_diff = None
        if check_refs is not None:
            ref_y = check_refs[f"rank{rank}_M{m}"].to(device)
            max_diff = float((y - ref_y).abs().max().item())

        med = statistics.median(times_us)
        mean = statistics.mean(times_us)
        t_tensor = torch.tensor([med, mean, batched_us], dtype=torch.float64, device=device)
        all_t = [torch.zeros_like(t_tensor) for _ in range(world_size)]
        dist.all_gather(all_t, t_tensor)
        if rank == 0:
            results.append({
                "M": m,
                "block_m": bm,
                "per_rank_median_us": [round(float(x[0]), 3) for x in all_t],
                "max_median_us": round(max(float(x[0]) for x in all_t), 3),
                "mean_us": round(sum(float(x[1]) for x in all_t) / world_size, 3),
                "batched_us": [round(float(x[2]), 3) for x in all_t],
                "batched_max_us": round(max(float(x[2]) for x in all_t), 3),
                "max_abs_diff": max_diff,
            })

    if args.save_ref:
        # Gather onto rank 0 or save per-rank cleanly
        saved = {}
        for k, v in ref_tensors.items():
            saved[k] = v.cpu()
        if rank == 0:
            torch.save(saved, args.save_ref)
        else:
            p_r = args.save_ref.replace(".pt", f".r{rank}.pt")
            torch.save(saved, p_r)

    if rank == 0:
        summary = {"results": results}
        txt = json.dumps(summary, indent=2)
        print(txt)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")

    dist.barrier()
    sym_buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
