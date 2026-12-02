# M2.0B Phase 9.3 — Kernel Hot-Reload Coverage

> **Result:** `NOT_TESTED` / `UNVERIFIED` on this engine. No kernel hot-patch was demonstrated.
> **Do not infer** native DeepGEMM/FlashMLA/FlashInfer hot-reload support from any upstream Triton demonstration.

---

## 1. B1A kernel hotspots and implementation types

From `profiles/m1.1/kineto_detailed_breakdown.json` (frozen M1.1 evidence):

| Hotspot | Share of GPU time | Representative kernels | Implementation type |
|---|---:|---|---|
| MoE Mega-GEMM | 40.6–49.3% | `deep_gemm::sm100_fp8_fp4_mega_moe_impl`, `_prepare_megamoe_inputs_kernel` | **Native DeepGEMM** (prebuilt CUDA/CuTe extension) |
| Dense BlockScaled GEMM | 27.1–27.7% | `flashinfer::Sm100BlockScaledPersistentDenseGemmKernel`, `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl`, `sm100_bf16_mega_gate_impl` | **Native FlashInfer + DeepGEMM** |
| mHC Hyper-Connection | 11.1–12.6% | `sm100_mega_mhc_impl`, `mhc_pre_big_fuse_with_norm` | **Native DeepGEMM / fused CUDA** |
| Sparse MLA Attention | 8.0–8.6% | FlashMLA mega attention backend (`FLASHMLA_MEGA_ATTN_DSV41`) | **Native FlashMLA / custom CUDA** |
| Lightning Indexer / Top-K | (within attention/MoE) | DeepGEMM / DeepSelect indexer | **Native DeepGEMM / DeepSelect** |
| Quantization / norm / RoPE | (fused) | norm-quant, act-quant, RoPE fusions | **Native C++ / Triton** |

The dominant kernels are compiled shared libraries loaded into each worker, not Python functions and not single-unit `.cu` files.

---

## 2. RSIPod mechanism coverage (upstream capability)

| Mechanism | Upstream support | Applies to B1A hotspots? |
|---|---|---|
| Direct Python function/body replacement (`R0`) | Yes | Only Python dispatch/wrapper code, not the native binaries |
| Triton `@triton.jit` rebuild | Yes | Some auxiliary Triton kernels; none selected/tested on B1A |
| Native `.cu` side-library compile + rebind | Yes, for a single translation unit | **Not** DeepGEMM/FlashMLA/FlashInfer prebuilt multi-file extensions |
| Dispatch-wrapper replacement | Yes (Python wrapper around a native call) | Possible for some call sites, but not the kernel binary itself |
| Selective CUDA graph recapture (`R1`) | Yes, for target V1/V2 graph descriptors | Target graphs only; **drafter-only DSpark graphs excluded** |
| Partial component restart | **Not built upstream** | No |
| Warm restart (zygote/weight holder) | Upstream exists for vLLM | Not validated with DSpark/DP4/Engram |
| Full model/engine restart | Native workflow | The only verified path for native binaries |
| Direct DeepGEMM/CUTLASS/FlashMLA/FlashInfer binary hot reload | **No verified support** | No |

---

## 3. What the campaign actually demonstrated

- **Nothing at L3.** The DP4 transaction was refused before any plan could be validated or committed; no Triton kernel, `.cu` file, or native library was selected, compiled, loaded, or witnessed.
- The adapter's native module (`adapter/native.py`) imports against the frozen vLLM, but its `BackgroundBuildPool` CPU test had one environment-specific failure (subprocess survived cancel inside the container PID namespace).
- The 900 s diagnostic used the stock kernels only; no kernel was replaced.

---

## 4. Required evidence for a future kernel live-patch claim

1. A named kernel target actually executed on all required ranks.
2. A compiled artifact (Triton cubin or versioned shared library) whose identity can be observed at runtime.
3. Per-rank execution witnesses and output parity against a fresh process.
4. Graph recapture evidence if the kernel is inside a captured graph.
5. Rollback restoring the exact prior binary and graph state.
6. A DP4-safe all-rank commit (the current blocker).

None of these were obtainable in M2.0B.

---

## 5. Conclusion

`kernel_hot_patch: NOT_TESTED` (capability `UNSUPPORTED` for the native hotspots on this revision and topology). The only verified update path for DeepGEMM, FlashMLA, FlashInfer, DeepSelect, and CUTLASS-class changes remains the native warm/full restart workflow. A Python dispatch-wrapper change could be tested in the future only after DP4 all-rank coordination exists.
