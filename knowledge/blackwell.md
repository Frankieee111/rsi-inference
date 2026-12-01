# Blackwell B200 (SM100) — Hardware Notes for Inference Optimization

> Target: NVIDIA B200 SXM (HGX/DGX 8-GPU system), compute capability 10.0, 148 SMs (local driver measurement), 183,359 MiB total HBM per GPU (728 MiB reserved; ~182,632 MiB usable).
> All numbers are vendor-published or locally measured, with the source type marked. Do **not** mix B200 with GB200/B300/GB300 specs.

## 1. Compute

| Fact | Value | Evidence |
|---|---|---|
| Architecture | Blackwell, two-die GPU, 208B transistors, NV-HBI 10 TB/s die-to-die | OFFICIAL_DOC (Blackwell technical brief) |
| Compute capability | 10.0; targets `sm_100`, `sm_100a`, `sm_100f` | OFFICIAL_DOC (CUDA compute capabilities) |
| SMs per GPU | 148 (both dies combined) | LOCAL driver attribute `cuDeviceGetAttribute(16)`; not stated in public datasheet |
| Tensor Cores | 5th generation, 2nd-gen Transformer Engine with micro-tensor scaling for FP4 | OFFICIAL_DOC |
| Supported inputs | FP64, TF32, BF16, FP16, FP8 (E4M3/E5M2), FP6, FP4, INT8; no INT4 for cc 10.0 | OFFICIAL_DOC |
| FP4 throughput (HGX B200, 1000 W) | 9 PFLOPS dense / 18 PFLOPS sparse per GPU | OFFICIAL_DOC |
| FP8/FP6 throughput | 4.5 PFLOPS dense / 9 PFLOPS sparse | OFFICIAL_DOC |
| FP16/BF16 | 2.2 PFLOPS dense / 4.5 PFLOPS sparse | OFFICIAL_DOC |
| TF32 | 1.1 PFLOPS dense / 2.2 PFLOPS sparse | OFFICIAL_DOC |
| INT8 | 4.5 POPS dense / 9 POPS sparse | OFFICIAL_DOC |
| FP32 / FP64 | 75 TFLOPS / 37 TFLOPS | OFFICIAL_DOC |

**Use dense numbers for roofline unless the kernel actually uses structured sparsity.** The sparse/dense labels do not specify the sparsity mechanism for B200 in the public tables.

## 2. Memory hierarchy

| Fact | Value | Evidence |
|---|---|---|
| HBM3e capacity (official) | “up to 192 GB” per B200 GPU | OFFICIAL_DOC (technical brief) |
| Local capacity | 191,503,007,744 B device total (`cuDeviceTotalMem` = 182,632 MiB usable); `nvidia-smi` memory.total 183,359 MiB includes 728 MiB reserved | LOCAL |
| HBM3e bandwidth (HGX B200 table) | 7.7 TB/s per GPU | OFFICIAL_DOC |
| GB200 per-GPU bandwidth (comparison) | 8 TB/s (16 TB/s per 2-GPU superchip) | OFFICIAL_DOC (GB200 page) |
| DGX B200 system bandwidth | 64 TB/s across 8 GPUs (≈8 TB/s/GPU) | OFFICIAL_DOC (DGX B200 page) |
| L2 cache | 126 MB per GPU (GB200 tuning guide); local 132,644,864 B | OFFICIAL_DOC + LOCAL |
| Shared memory | 228 KB per SM; up to 227 KB per block (opt-in); 256 KB unified L1/shared/texture | OFFICIAL_DOC |
| Registers | 64K 32-bit registers (256 KiB) per SM; max 255 per thread | OFFICIAL_DOC |
| Threads/blocks | 2048 threads (64 warps), 32 blocks per SM | OFFICIAL_DOC |
| Tensor Memory (TMEM) | 512 columns × 128 lanes × 32-bit per CTA = 256 KiB; allocated in 32-column units | OFFICIAL_DOC (PTX ISA) |
| TMA | Supported on cc 10.x; bulk/bulk-tensor async copies, up to 5-D, tensor maps + mbarriers | OFFICIAL_DOC |
| `tcgen05.mma` | Asynchronous MMA, single-thread issue, accumulator in TMEM; `cta_group::1/2` | OFFICIAL_DOC |
| Clusters | Portable cluster size 8; nonportable up to 16 | OFFICIAL_DOC (Blackwell tuning guide) |

**Capacity caveat:** official sources disagree (192 GB marketing, ~180–186 GB system-derived, 183,359 MiB usable locally). Plan memory budgets against the usable value reported on the host, not the marketing number.

## 3. Interconnect and I/O

| Fact | Value | Evidence |
|---|---|---|
| NVLink 5 | 18 links per GPU; 50 GB/s per direction per link → 900 GB/s per direction, 1.8 TB/s bidirectional | OFFICIAL_DOC |
| 8-GPU NVSwitch system | 2× NVSwitch, 14.4 TB/s aggregate NVLink (1.8 TB/s per GPU) | OFFICIAL_DOC (DGX B200) |
| Local topology | NV18 between all 8 GPUs (full all-to-all) | LOCAL `nvidia-smi topo -m` |
| PCIe | Gen5 ×16 for B200 SXM; Gen6 only on B300/GB300 | OFFICIAL_DOC |
| Power | Up to 1000 W per B200 SXM in HGX B200; ~14.3 kW max for DGX B200 | OFFICIAL_DOC; local default/limit 1000 W |

## 4. Software requirements

- Native `sm_100` cubins require CUDA Toolkit **12.8+** (12.7 and earlier need PTX JIT).
- CUDA 13.x requires driver **≥580**. The project host runs 580.159.03 with CUDA 13.0-capable driver; the audited serving image is CUDA 13.4 (`cu134`).
- ECC is enabled and MIG is disabled on the host. Do not assume MIG partitions or reset clocks.

## 5. Optimization implications for our workload

1. **FP4 is first-class** on SM100 (tcgen05 block-scaled MMA, MXFP4/NVFP4). DeepSeek V4.1 Flash uses FP4 experts and FP4 main KV in the model design; the serving recipe may store KV as FP8 — verify which path is active.
2. **TMEM + asynchronous tcgen05** changes kernel structure: accumulators live in TMEM, one thread issues the MMA, and epilogues read TMEM. Kernels written for Hopper WGMMA/registers are not directly portable.
3. **TMA + warp specialization** is the standard way to feed tensor cores; decode-attention kernels on Blackwell (CUTLASS design) specialize `q_seqlen=1` with a producer warp, MMA warp, softmax warpgroups and correction warpgroup. Reusing a prefill pipeline for decode is usually a loss.
4. **Shared memory/registers are the occupancy levers**: 228 KB SMEM, 64K registers, 2048 threads. Tile selection must budget TMEM columns and SMEM stages together.
5. **NVLink is fast but not free**: 1.8 TB/s bidirectional per GPU; TP4 all-reduce and EP4 all-to-all still matter at decode-scale messages. Megamoe/DeepEP-style fusion reduces exposed communication.
6. **L2 is 126 MB**: prefix reuse and KV layout can exploit it, but long-context sparse attention still streams large KV working sets from HBM.
7. **Power/clock behaviour** on a shared node can perturb measurements. Record power and do not infer algorithmic gains from clock boost.

## 6. Open verification items

- Exact per-SKU HBM bandwidth (7.7 vs 8 TB/s) — record both, use 7.7 TB/s for conservative rooflines.
- B200 SM count is local-driver-derived (148), not a public datasheet value.
- TMEM 256 KiB is computed from PTX geometry, not an explicit vendor sentence.
- Cluster/occupancy behaviour with the target kernels must be measured, not assumed.
