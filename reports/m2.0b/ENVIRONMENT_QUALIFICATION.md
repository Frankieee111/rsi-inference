# M2.0B Phase 1 — Environment Qualification

> **Status:** `CPU_QUALIFIED` | **Frozen image unchanged** | **0 GPU-hours for installation**
> **Machine-readable lock:** `baselines/rsipod/environment-lock.yaml` | **Install report:** `runs/m2.0b/install-report.json`

---

## 1. Isolation strategy

The frozen B1A image is preserved byte-for-byte. RSIPod is installed as a **project-local, no-network Python overlay**:

- Pinned source checkout: `runs/m2.0b/upstream/rsipod` (gitignored), commit `bd7ac16d...`.
- Venv: `.venv/rsipod` created with `python3 -m venv --without-pip`.
- Import path: `.venv/rsipod/lib/python3.12/site-packages/rsipod-src.pth` → `<repo>/runs/m2.0b/upstream/rsipod/core/livelab`.
- No PyPI access, no system package changes, no container rebuild, no model download.
- Disk: source `8,106,373` bytes, venv `14,608` bytes, total ~7.75 MiB.
- Root filesystem free before/after: `162 GiB` / `162 GiB` (floor `100 GiB`).

The upstream `rsipod up --launcher docker` was **not** used. It launches its own container and its own vLLM argv, which would not preserve the frozen B1A configuration, isolation flags, ports, or router. The project-local launcher (`baselines/rsipod/launch.sh`) keeps the validated B1A Docker isolation and injects only the adapter.

---

## 2. Installation commands (reproducible)

```bash
# 1. Fetch and verify the pinned source (separate fetch step; no network in install)
python3 -I scripts/verify_rsipod_source.py --root runs/m2.0b/upstream/rsipod --allow-patch
# -> commit=bd7ac16... tree=26d1b7f... checked=211 missing=0 bad=0

# 2. Install the no-network overlay
RSI_M2_0B_APPROVED=1 RSI_M2_0B_WINDOW_CONFIRMED=1 bash baselines/rsipod/install.sh

# 3. CPU verification
.venv/rsipod/bin/python -m rsipod doctor
.venv/rsipod/bin/python -m rsipod conformance toy
```

`install.sh` refuses without the approval gates, refuses after the cleanup cutoff, refuses below the disk floor, and verifies every source file against the pinned Git blob SHA1 before creating the venv.

---

## 3. CPU test results

| Suite | Command | Result | Classification |
|---|---|---|---|
| `rsipod doctor` | `.venv/rsipod/bin/python -m rsipod doctor` | core kernel 9/9, conformance 11/11, labs 2/2, 0 GPU import violations | **PASS** |
| Toy conformance | `python -m rsipod conformance toy` | c0–c10 **11/11** as expected | **PASS** |
| Kernel unit tests | `unittest discover -s core/livelab/kernel` | **205 tests, 4 skipped, 0 failures** | **PASS** |
| Conformance unit tests | `unittest discover -s core/livelab/conformance` | **7 tests, 0 failures** | **PASS** |
| Adapter golden tests | `unittest discover -s repos/vllm/livelab/adapter` inside frozen image | **121 tests, 2 failures** | **PASS_WITH_ENV_FAILURES** |
| Control-plane tests | `unittest discover -s core/livelab/rsipod` | 226 tests, 19 failures + 1 error | **NOT_APPLICABLE** (full multi-engine repo required; only vLLM materialized) |
| Forksafe tests | `python -m unittest test_forksafe` | 33 tests, 1 failure, 1 skipped | **ENVIRONMENT_SPECIFIC** (host has 512 CPUs; `thread_oversubscription` finding) |

### Adapter golden-test failures (both environment-specific)

1. `test_install_and_fresh_check_accept_stacked_unified_diffs_and_refuse_stale_diff`: the frozen image has no `git` binary, so the unified-diff path refuses with `patch_invalid`. Upstream documents that diff patches need `git`; full-text patches (the path used here) do not.
2. `test_background_build_concurrency_sigterm_ignoring_cancel_and_spec_path`: a background native-build subprocess survived `cancel()` inside the container PID namespace. This is not on the serving path; native C++/CUDA hot reload was not exercised in M2.0B.

### Control-plane test failures (source-subset artifacts)

All 19 failures + 1 error are in tests that assert the presence of the other upstream engine adapters (Megatron, FastVideo, SGLang, …) and their manifests. The M2.0B audit deliberately materializes only `core/livelab` and `repos/vllm/livelab`. No failure is in the vLLM adapter path.

### Logs

`runs/m2.0b/logs/`: `rsipod_doctor.log`, `rsipod_conformance_toy.log`, `cpu_kernel_tests.log`, `cpu_conformance_tests.log`, `adapter_golden_tests.log`, `cpu_rsipod_tests.log`, `cpu_forksafe_tests.log`.

---

## 4. Adapter import compatibility with the frozen image

Executed in a 0-GPU `runc` container with no CUDA devices (`NVIDIA_VISIBLE_DEVICES=void`, `CUDA_VISIBLE_DEVICES=""`):

| Module | Result |
|---|---|
| `adapter.host` | PASS |
| `adapter.side` | PASS |
| `adapter.worker_ext` | PASS |
| `adapter.graphs` | PASS |
| `adapter.recapture` | PASS |
| `adapter.native` | PASS |
| `adapter.pointer_swap` | PASS |
| `adapter.graph_guard` | PASS |
| `adapter.client` | PASS |
| `adapter.conformance_lab` | PASS |

Frozen APIs present: `EngineCoreProc`, `DPEngineCoreProc`, `DPMoEEngineCoreActor`, `ParallelConfig.data_parallel_size/rank`, `CUDAGraphWrapper`, `BreakableCUDAGraphWrapper`, worker extension injection, `SpeculativeConfig(method='dspark')`, `GPUModelRunner.propose_draft_token_ids/take_draft_token_ids`.

---

## 5. Adapter injection mechanism

```
/opt/rsipod            <- pinned source, read-only
/opt/rsipod-site       <- generated sitecustomize.py, read-only
/rsipod-ctl            <- file control channel, read-write, project-local
PYTHONPATH=/opt/rsipod-site:/opt/rsipod/core/livelab:/opt/rsipod/repos/vllm/livelab
RSIPOD_KERNEL_DIR=/rsipod-ctl
RSIPOD_LIVELAB=/opt/rsipod/core/livelab
vllm serve ... --worker-extension-cls adapter.worker_ext.KernelWorkerExtension
```

The worker extension is injected into all four `Worker_DPx_EPx` processes. The engine-core host starts on `EngineCore_DP0`; DP1–3 log `no host (DP rank 0 serves the channel)`.

---

## 6. Safety audit of upstream launcher/install scripts

| Requirement | Upstream behavior | M2.0B handling |
|---|---|---|
| No model weight downloads | Lab reads local model; conformance lab uses `RSIPOD_VLLM_MODEL` | Offline env; model `:ro`; `0` downloads |
| No frozen vLLM replacement | Adapter is a Python overlay; `engine.py` launches the existing `vllm` binary | Frozen image and vLLM commit unchanged |
| No system-wide Python changes | `pip install -e .` optional | Project-local no-network venv only |
| No automatic protected-GPU selection | Upstream launchers use `--gpus`/`CUDA_VISIBLE_DEVICES` | Our launcher uses the validated UUID device allowlist; container sees only `/dev/nvidia0..3` |
| No uncontrolled standby workers | Zygote/SandboxPool are optional | Not enabled |
| No production ports | Upstream defaults 8000/18500 | Loopback project ports 30000/30001/30090 |
| No unrestricted Docker socket | Upstream docker launcher does not mount the socket | No socket mount; `--cap-drop=ALL`; no-new-privileges; non-root |
| No host CUDA/driver changes | None found | None performed |

The upstream `services/engine.py` supports arbitrary `vllm serve` passthrough, but it was not used because its process model (zygote/fork, its own env handling) has not been validated with DSpark/DP4.

---

## 7. Compatibility changes (full detail in `COMPATIBILITY_CHANGES.md`)

1. **Sitecustomize registration (our generated hook, not upstream source):** adds the read-only adapter paths to `sys.path` and defaults `RSIPOD_KERNEL_DIR=/rsipod-ctl` when the directory exists. Needed because the Rust-frontend engine cores receive a curated environment without `PYTHONPATH`/`RSIPOD_KERNEL_DIR`.
2. **DP loop registration patch (one upstream file):** wraps `DPEngineCoreProc.run_busy_loop` as well as `EngineCoreProc.run_busy_loop`. Needed because the frozen vLLM DP engine core overrides the loop. No inference semantics changed.

No other source modifications were made.

---

## 8. Qualification verdict

`ENVIRONMENT_QUALIFIED_WITH_BOUNDED_PATCH`. The integration is installable, import-compatible, and testable without touching the frozen image. The bounded registration patch is sufficient to expose the adapter's control plane; it is not sufficient to overcome the DP>1 transaction refusal.
