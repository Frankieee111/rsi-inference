#!/usr/bin/env python3
"""
scripts/m2_1_shape_probe.py — Phase 4 Runtime Shape Extractor & Summarizer.

Can run in two modes:
1. Summarizing Kineto traces (`--kineto-json profiles/m2.1/hotspot_inventory.json`) +
   optional live runtime shape logs (`--probe-dir runs/m2.1/profiles/shapes`) into
   `profiles/m2.1/runtime_shape_inventory.json`.
2. Installing a lightweight non-invasive Python monkey-patch (`install_probe()`)
   ONLY inside a dedicated Phase 4 profiling session to sample exact runtime tensor
   shapes (mm_mxfp8, bf16 linear, mega_moe, mhc, core_attn, execute_model) into
   JSONL without modifying any vLLM/FlashInfer source tree.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def install_probe(out_dir: str = "/results/profiles/shapes", max_events: int = 8000) -> None:
    """Install lightweight bounded shape sampling hooks in worker processes."""
    import atexit
    import functools

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    out_file = Path(out_dir) / f"shapes_pid{pid}.json"
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    total = [0]

    def flush() -> None:
        try:
            payload = {op: dict(c.most_common(100)) for op, c in counts.items()}
            out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

    def rec(op: str, key: str) -> None:
        if total[0] >= max_events:
            return
        counts[op][key] += 1
        total[0] += 1
        if total[0] in (100, 500, 1500, 4000, 8000):
            flush()

    atexit.register(flush)

    try:
        import flashinfer.gemm as fi_gemm

        if hasattr(fi_gemm, "mm_mxfp8"):
            orig_mm = fi_gemm.mm_mxfp8

            @functools.wraps(orig_mm)
            def wrapped_mm_mxfp8(a, b, *args, **kwargs):
                rec("mm_mxfp8", f"M={a.shape[0]},K={a.shape[1]},N={b.shape[1]},backend={kwargs.get('backend','auto')}")
                return orig_mm(a, b, *args, **kwargs)

            fi_gemm.mm_mxfp8 = wrapped_mm_mxfp8
    except Exception:
        pass

    try:
        import vllm.models.deepseek_v41.nvidia.ops.mhc as mhc_mod

        orig_mhc = mhc_mod.mhc_shifted_post_pre

        @functools.wraps(orig_mhc)
        def wrapped_mhc(x, residual, *args, **kwargs):
            cap = kwargs.get("capture_aux", False)
            rec("mhc_shifted_post_pre", f"M={x.shape[0]},H={x.shape[-1]},capture_aux={bool(cap)}")
            return orig_mhc(x, residual, *args, **kwargs)

        mhc_mod.mhc_shifted_post_pre = wrapped_mhc
    except Exception:
        pass

    try:
        import deep_gemm.mega as dg_mega

        if hasattr(dg_mega, "fp8_fp4_mega_moe"):
            orig_moe = dg_mega.fp8_fp4_mega_moe

            @functools.wraps(orig_moe)
            def wrapped_moe(y, x, *args, **kwargs):
                act = kwargs.get("activation_scheme", "default")
                rec("fp8_fp4_mega_moe", f"M={x.shape[0]},K={x.shape[1]},y={tuple(y.shape)}")
                return orig_moe(y, x, *args, **kwargs)

            dg_mega.fp8_fp4_mega_moe = wrapped_moe
    except Exception:
        pass

    try:
        import torch.nn.functional as F

        orig_lin = F.linear

        @functools.wraps(orig_lin)
        def wrapped_linear(inp, weight, bias=None):
            if inp.dim() >= 2 and weight.shape[0] >= 512 and weight.shape[1] >= 512:
                m_flat = 1
                for d in inp.shape[:-1]:
                    m_flat *= int(d)
                rec("F_linear", f"M={m_flat},K={inp.shape[-1]},N={weight.shape[0]},dtype={inp.dtype}")
            return orig_lin(inp, weight, bias)

        F.linear = wrapped_linear
    except Exception:
        pass


def decode_kineto_contexts(kineto_data: dict[str, Any]) -> dict[str, Any]:
    """Extract workload & batch size distributions from Kineto context annotations."""
    latest = kineto_data.get("latest_capture")
    cap = kineto_data.get("captures", {}).get(latest, {}) if latest else {}

    per_rank: dict[str, Any] = {}
    agg_buckets = Counter()
    decode_tokens = Counter()
    prefill_tokens = Counter()
    template_shapes = defaultdict(Counter)

    pat = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
    moe_pat = re.compile(r"sm100_fp8_fp4_mega_moe_impl<(\d+)u,\s*(\d+)u,\s*(\d+)u,\s*(\d+)u,\s*(\d+)u,\s*(\d+)u,\s*(\d+)u")

    for dp, rdata in sorted(cap.items()):
        rank_ctxs = {}
        for cname, cinfo in rdata.get("contexts", {}).items():
            cnt = int(cinfo.get("count", 0))
            rank_ctxs[cname] = {"count": cnt, "avg_us": cinfo.get("avg_us", 0.0), "gpu_ms": cinfo.get("gpu_ms", 0.0)}
            m = pat.match(cname)
            if m:
                ctx_reqs, ctx_toks, gen_reqs, gen_toks = map(int, m.groups())
                agg_buckets[f"ctx={ctx_reqs}({ctx_toks})_gen={gen_reqs}({gen_toks})"] += cnt
                if ctx_toks == 0 and gen_toks > 0:
                    decode_tokens[str(gen_toks)] += cnt
                elif ctx_toks > 0:
                    prefill_tokens[f"ctx={ctx_toks},gen={gen_toks}"] += cnt
        per_rank[dp] = rank_ctxs

        for k in rdata.get("top_kernels", []):
            name = k["name"]
            mm = moe_pat.search(name)
            if mm:
                n_or_k, hidden, inter, experts, _ep, topk, block_m = mm.groups()
                template_shapes["mega_moe"][f"H={hidden},I={inter},E={experts},topk={topk},BLOCK_M={block_m}"] += int(k["count"])

    return {
        "context_distribution_by_rank": per_rank,
        "decode_token_batch_counts": dict(decode_tokens.most_common(30)),
        "prefill_mixed_batch_counts": dict(prefill_tokens.most_common(30)),
        "kernel_template_configs": {k: dict(v) for k, v in template_shapes.items()},
    }


def merge_probe_files(probe_dir: Path | None) -> dict[str, Any]:
    if not probe_dir or not probe_dir.exists():
        return {}
    merged: dict[str, Counter[str]] = defaultdict(Counter)
    for fp in sorted(probe_dir.glob("shapes_pid*.json")):
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
            for op, cnts in d.items():
                for k, v in cnts.items():
                    merged[op][k] += int(v)
        except Exception:
            continue
    return {op: dict(c.most_common(50)) for op, c in merged.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kineto-json", type=Path, required=True)
    p.add_argument("--probe-dir", type=Path, default=None)
    p.add_argument("--autotune-cache", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    kdata = json.loads(args.kineto_json.read_text(encoding="utf-8"))
    summary = decode_kineto_contexts(kdata)
    summary["runtime_probe_shapes"] = merge_probe_files(args.probe_dir)

    if args.autotune_cache and args.autotune_cache.exists():
        ac = json.loads(args.autotune_cache.read_text(encoding="utf-8"))
        unique_nk = sorted({
            k.split("), (")[1].split(")")[0]
            for k in ac
            if not k.startswith("_") and "), (" in k
        })
        summary["flashinfer_autotune_nk_shapes"] = unique_nk

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
