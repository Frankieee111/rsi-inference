#!/usr/bin/env python3
"""Fill the performance/resource placeholders in the M2.0B final report and diagnostic report."""
from __future__ import annotations
import json
from pathlib import Path


def fmt(v, nd=2):
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    return f"{v:,}"


def pct(v):
    return "N/A" if v is None else f"{v:+.2f}%"


def main():
    c = json.loads(Path("runs/m2.0b/diagnostic_comparison.json").read_text())
    b1p, b1a, comp = c["b1p"], c["b1a_control"], c["comparison"]
    frozen = {
        "aiperf_output_tput_tps": 3411.4376,
        "infx_output_tput_tps": 3429.5661,
        "output_tput_per_gpu_tps": 852.86,
        "mean_ttft_ms": 1957.6568,
        "mean_itl_ms": 3.6843,
        "request_tpot_ms": 3.6042,
        "observed_prefix_cache_hit_pct": 96.4287,
    }

    perf = []
    perf.append("| Metric | Frozen B1A (3,600 s ×3) | Fresh native control (900 s) | B1P RSIPod (900 s) | B1P vs control | B1P vs frozen |")
    perf.append("|---|---:|---:|---:|---:|---:|")
    rows = [
        ("InferenceX output throughput (tok/s)", "infx_output_tput_tps", 2),
        ("AIPerf output throughput (tok/s)", "aiperf_output_tput_tps", 2),
        ("Output throughput per GPU (tok/s)", "output_tput_per_gpu_tps", 2),
        ("Mean TTFT (ms)", "mean_ttft_ms", 2),
        ("P99 TTFT (ms)", "p99_ttft_ms", 2),
        ("Mean ITL (ms)", "mean_itl_ms", 4),
        ("P99 ITL (ms)", "p99_itl_ms", 4),
        ("Request-level TPOT (ms)", "request_tpot_ms", 4),
        ("Observed prefix-cache hit (%)", "observed_prefix_cache_hit_pct", 2),
    ]
    for label, key, nd in rows:
        fz = frozen.get(key)
        r = comp.get(key, {})
        perf.append(
            f"| {label} | {fmt(fz, nd)} | {fmt(b1a.get(key), nd)} | {fmt(b1p.get(key), nd)} | "
            f"{pct(r.get('b1p_vs_control_pct'))} | {pct(r.get('b1p_vs_frozen_pct'))} |"
        )
    perf.append(f"| Request success rate (%) | 100.0 | {fmt(b1a.get('success_rate_pct'), 2)} | {fmt(b1p.get('success_rate_pct'), 2)} | — | — |")
    perf.append(f"| Requests / errors | 11,936 / 0 | {b1a.get('requests')} / {b1a.get('errors')} | {b1p.get('requests')} / {b1p.get('errors')} | — | — |")
    perf.append("")
    perf.append("**Label:** `DIAGNOSTIC_NOT_FORMAL`. The frozen column is the M1.1 formal mean over three 3,600 s runs; the control and B1P columns are single 900 s runs. Do not compare their CVs or treat the delta as a formal qualification. Positive throughput delta = B1P higher; positive latency delta = B1P slower.")
    perf_text = "\n".join(perf)

    res = []
    res.append("| Item | B1A control | B1P | Delta / note |")
    res.append("|---|---:|---:|---|")
    def d(key):
        a, b = b1a.get(key), b1p.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return b - a
        return None
    res.append(f"| Host DRAM peak (GiB) | {fmt(b1a.get('host_dram_peak_gib'), 2)} | {fmt(b1p.get('host_dram_peak_gib'), 2)} | {fmt(d('host_dram_peak_gib'), 2)} GiB |")
    res.append(f"| GPU power mean (W, 4 GPUs) | {fmt(b1a.get('gpu_power_mean_w'), 2)} | {fmt(b1p.get('gpu_power_mean_w'), 2)} | {fmt(d('gpu_power_mean_w'), 2)} W |")
    res.append(f"| Peak HBM per GPU (MiB) | {b1a.get('peak_hbm_mib')} | {b1p.get('peak_hbm_mib')} | same KV budget |")
    res.append(f"| GPU utilization mean (%) | {b1a.get('gpu_util_mean_pct')} | {b1p.get('gpu_util_mean_pct')} | — |")
    res.append(f"| Total output tokens | {fmt(b1a.get('total_output_tokens'), 0)} | {fmt(b1p.get('total_output_tokens'), 0)} | — |")
    res.append("")
    res.append("Additional control-plane process: **0** (host thread inside `EngineCore_DP0`). Additional HBM: **0** (same 12,884,901,888-byte KV budget; peaks within run variance). Additional disk: **7.75 MiB** (source + venv). No shadow/standby replica. The matched control isolates the adapter's passive overhead from environmental drift.")
    res_text = "\n".join(res)

    rp = Path("reports/M2.0B_RSIPOD_QUALIFICATION_REPORT.md")
    txt = rp.read_text()
    txt = txt.replace("<!-- PERF_SECTION -->", perf_text)
    txt = txt.replace("<!-- RESOURCE_SECTION -->", res_text)
    rp.write_text(txt)

    dp = Path("reports/m2.0b/DIAGNOSTIC_BENCHMARK.md")
    txt = dp.read_text()
    txt = txt.replace("<!-- RESULTS_TABLE -->", perf_text)
    txt = txt.replace("<!-- RESOURCE_TABLE -->", res_text)
    txt = txt.replace("<!-- INTERPRETATION -->",
        "B1P and the fresh native control are compared under matched conditions. "
        "The adapter's passive overhead is the B1P-vs-control delta; any B1P-vs-frozen delta also includes "
        "the 900 s diagnostic window and environmental drift. The run is not a formal qualification.")
    dp.write_text(txt)
    print("filled report placeholders")
    print(perf_text)
    print()
    print(res_text)


if __name__ == "__main__":
    main()
