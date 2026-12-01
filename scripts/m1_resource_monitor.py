#!/usr/bin/env python3
"""Read-only GPU (approved 0-3 + protected 4-7) and container RSS telemetry sampler."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import subprocess
import time
from pathlib import Path


def query_gpus() -> list[tuple[int, int, int, float]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        rows.append((int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])))
    return rows


def query_container_mem_gib(container: str) -> float | None:
    try:
        out = subprocess.check_output(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        used = out.split("/")[0].strip()
        if used.endswith("GiB"):
            return float(used[:-3])
        if used.endswith("MiB"):
            return round(float(used[:-3]) / 1024.0, 3)
        if used.endswith("TiB"):
            return round(float(used[:-3]) * 1024.0, 3)
    except Exception:
        return None
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--container", default="rsi-001-b1-vllm")
    p.add_argument("--interval", type=float, default=15.0)
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "ts_utc",
        "container_mem_gib",
        "gpu0_mem_mib", "gpu0_util", "gpu0_pwr_w",
        "gpu1_mem_mib", "gpu1_util", "gpu1_pwr_w",
        "gpu2_mem_mib", "gpu2_util", "gpu2_pwr_w",
        "gpu3_mem_mib", "gpu3_util", "gpu3_pwr_w",
        "prot4_mem_mib", "prot5_mem_mib", "prot6_mem_mib", "prot7_mem_mib",
    ]
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        while True:
            try:
                gpus = {idx: (mem, util, pwr) for idx, mem, util, pwr in query_gpus()}
                cmem = query_container_mem_gib(args.container)
                row = [
                    dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "" if cmem is None else f"{cmem:.3f}",
                ]
                for i in range(4):
                    m, u, pw = gpus[i]
                    row.extend([m, u, f"{pw:.1f}"])
                for i in range(4, 8):
                    row.append(gpus[i][0])
                w.writerow(row)
                f.flush()
            except Exception:
                pass
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
