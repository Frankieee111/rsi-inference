# M2.0B Phase 0 — RSIPod Upstream Audit and Revision Lock

> **Campaign:** `RSI-001` | **Milestone:** `M2.0B` | **Date:** `2026-12-02`
> **Pinned revision:** `bd7ac16d481190080b712659d080427b2d3476f0` (`main`, `2026-12-01T05:50:10Z`)
> **License:** Apache-2.0 | **Package:** `rsipod` 0.1.0, Python `>=3.11`, zero runtime dependencies

---

## 1. Executive summary

RSIPod is a real, substantial upstream project: a stdlib transaction kernel plus thin per-engine adapters that hot-swap Python code, rebuild Triton kernels, selectively recapture CUDA graphs, and reload C++/CUDA side libraries inside a warm engine, with per-rank execution witnesses and journaled rollback. Its vLLM adapter is on `main` and imports cleanly against our exact frozen vLLM `0.33.0rc1.dev573+g40941f2c4` (10/10 modules; 121 adapter tests, 2 environment-specific failures).

However, the pinned revision **cannot provide all-rank live patching on our frozen DP4/EP4 engine** for two independent, code-level reasons:

1. **DP>1 is refused by design.** `host.py` starts a control host only in DP rank 0 and constructs the worker group with `expected = [0, "dp1", "dp2", "dp3"]`. The host's `collective_rpc` reaches only its own `world_size=1` worker, so every transaction is refused with a blocking `participant_missing`. This is stated in the module docstring, `parallel()`, `_on_loop_start`, `recapture.py`, and the adapter README.
2. **The engine-core host does not register under the frozen Rust-frontend DP4 process model.** The upstream core hook wraps `EngineCoreProc.run_busy_loop`, but the frozen vLLM's `DPEngineCoreProc` overrides `run_busy_loop` for DP wave coordination. The control plane therefore never starts on the DP engine cores. A bounded local patch (one file, wrapping the DP override too) makes the host start and proves the refusal at runtime, but it does not — and cannot within scope — add cross-DP coordination.

The two-phase kernel is inherently single-loop-owner: phase 2 runs in **one gap between two steps of one busy loop**, so participants that step together never run mixed versions. Four independent DP engine cores are four loop owners; spanning them safely requires a global cross-engine-core two-phase barrier (or integration with vLLM's DP pause protocol), i.e. a distributed transaction framework. The M2.0B specification explicitly forbids implementing one.

**Verdict:** the DP4 all-rank hot-patch capability is `VERIFIED_UNSUPPORTED` at this revision; resolving it requires major upstream development, not a bounded adapter fix. Serving compatibility (frozen engine, DSpark, DP4/EP4, router, CUDA graphs) is separately qualified at runtime in `reports/m2.0b/SERVING_COMPATIBILITY.md`.

---

## 2. Repository and revision verification

| Item | Verified value | Method |
|---|---|---|
| Official repository | `https://github.com/hao-ai-lab/rsipod` | GitHub API |
| Former repository | `https://github.com/hao-ai-lab/rsibox` | HTTP/API redirects to repository id `1440726256` (`rsipod`) |
| Technical blog | `https://haoailab.com/blogs/rsipod/` | repository homepage |
| Default branch | `main` | GitHub API |
| Pinned commit | `bd7ac16d481190080b712659d080427b2d3476f0` | `git ls-remote`, GitHub API |
| Commit date | `2026-12-01T05:50:10Z` | commit object |
| Commit message | `fix(site): show RSIPod in the deck nav and hero wordmark (#346)` | commit object |
| Tree SHA | `26d1b7fd8a2243dfd73115d57e4b3040417249f8` | commit object |
| Parent | `85d6b59330eee3dbaad49e2afcf599a31e665300` | commit object |
| GitHub signature | `verified: true` (`valid`) | commit object |
| Repository size | 9,145 KiB | GitHub API |
| Last push | `2026-12-02T09:23:08Z` | GitHub API |
| License | Apache-2.0 | `LICENSE`, `pyproject.toml` |
| Package version | `0.1.0` | `pyproject.toml` |
| Git tags | **none** | GitHub API `/tags` empty |
| GitHub releases | **none** | GitHub API `/releases` empty |

### Release claim vs. reality

The README changelog says `[2026/11/27] Released RSIPod v0.0.2 🎉`, and the prompt records that claim. Independent verification found **no Git tag and no GitHub Release** for v0.0.2 or any other version; the package version in `pyproject.toml` is `0.1.0`. The changelog entry is therefore a documentation statement, not a release artifact. The latest official upstream revision is the verified `main` HEAD above, which is what this campaign pins.

### Subsequent fixes considered

Seven PRs were open at the pin; none adds data-parallel engine-core coordination:

| PR | Title | Relevance |
|---:|---|---|
| 349 | chore(livelab): remove the formal specs and the static survey | none |
| 348 | chore(livelab): remove SandboxPool and the multi-tenant services | none |
| 347 | chore(repo): drop engines outside the v1 scope, keep vLLM and SGLang | none |
| 342 | feat(plugins): add native SGLang and vLLM entry-point plugins | none |
| 341 | feat(kernel): add ProcessStateGuard, WeightIntegrityGuard, c11 conformance | none |
| 343 | feat(sglang): add GraphReplayGuard and Tier-A CUDA graph pointer swap | none |
| 337 | feat(vllm): native vllm serve CLI arg passthrough | none |

No branch named for DP coordination was present (`git ls-remote`). The adapter's own docs and code state DP>1 is unsupported, and no later official revision fixes it.

---

## 3. What RSIPod actually provides

Architecture (upstream `docs/concepts.md`, `docs/mechanisms.md`, `repos/vllm/livelab/adapter/README.md`):

- **Control plane** (`core/livelab/rsipod/`): CLI/HTTP box, `SandboxPool` (not enabled in M2.0B), `BaseLab`.
- **Hot-reload kernel** (`core/livelab/kernel/`): stdlib two-phase coordinator, `swap` (Python code objects), `jit` (Triton rebuild), `journal` (exact inverse), `witness` (per-rank call counters), `findings`/`identity`.
- **Warm recovery** (`core/livelab/rsipod/warm/`, `forksafe.py`): zygote, CUDA IPC weight holder, Dynamo GMS/CRIU hooks.
- **Engine adapters** (`repos/<engine>/livelab/`): 15 engines upstream; vLLM is the relevant one.

The vLLM adapter contract:

| Verb | Behavior |
|---|---|
| `install(patch)` | Stage on every reachable rank in a background thread, then validate + commit in one gap where no batch is in flight; atomic across the participants it reaches |
| `check(workload)` | Run a probe in the warm engine; returns `proven` and per-rank `witness` counts (execution proof only, not numerical equivalence) |
| `reset(kind)` | Drain and clear state, or respawn the worker group |
| `uninstall(id)` | Replay the inverse journal, newest first |
| `status()` | Base/edited/poisoned plus identity |

Mechanisms relevant to our future RSI work:

| Class | Upstream mechanism | Relevance to frozen B1A |
|---|---|---|
| Python body swap (`R0`) | Swap `FunctionType.__code__` on every rank, witness, journal | Supported within one engine core + its worker group |
| Triton `@jit` rebuild | Rebuild kernel and inlined callers, keep old binary for undo | Not exercised in M2.0B; no B1A Triton target selected |
| CUDA graph recapture (`R1`) | Selectively recapture graph descriptors in the commit gap | Supported for V1/V2 target graphs; **drafter-only modes excluded** |
| Native `.cu` side library | Compile + rebind `torch.ops._C`, recapture | Not exercised in M2.0B |
| Component restart / zygote | Warm respawn / fork server | Upstream services exist; not validated with this engine |
| Multi-agent pool / shadow / snapshots | SandboxPool, Dynamo GMS, CRIU | **Not enabled** (outside M2.0B scope) |

---

## 4. Adapter process model and injection

The adapter is injected without changing the frozen image:

1. Mount the pinned source read-only at `/opt/rsipod`.
2. Put `/opt/rsipod/core/livelab` and `/opt/rsipod/repos/vllm/livelab` on `PYTHONPATH`.
3. A `sitecustomize.py` imports `adapter.host` when `RSIPOD_KERNEL_DIR` is set.
4. Launch vLLM with `--worker-extension-cls adapter.worker_ext.KernelWorkerExtension`.
5. The host serves a file channel: `<ctl>/ctl.json` → `<ctl>/reply/<seq>.json`.
6. The worker extension is injected by vLLM's `WorkerWrapperBase.init_worker` into all four workers (verified in the B1P log: `Injected <class 'adapter.worker_ext.KernelWorkerExtension'> ...`).

The frozen B1A topology is different from the upstream-tested topology:

| Aspect | Upstream conformance lab | Frozen B1A |
|---|---|---|
| Parallelism | TP1/TP2 (`--distributed-executor-backend mp`) | **DP4/EP4, TP1** |
| Frontend | Python | **Rust frontend (`VLLM_USE_RUST_FRONTEND=1`)** |
| Speculative decoding | none | **DSpark** |
| Engine cores | one | **four independent `DPEngineCoreProc` processes** |
| CUDA graphs | optional | **FULL_AND_PIECEWISE + 18 DSpark FULL graphs per worker** |

The adapter was never tested against this topology. Two concrete failure points were confirmed:

### 4.1 DP>1 refusal (upstream by design)

`host.py`:

- Module docstring: *"At data parallel >1 vLLM runs one engine core per DP group and this host reaches only its own, so the other groups are expected too and every transaction is refused naming them (DP>1 unsupported, said plainly). Only DP rank 0 serves the channel."*
- `parallel()` returns `expected = [0, "dp1", "dp2", "dp3"]` and the note *"data parallel 4: this host (DP rank 0) reaches only its own group's 1 worker(s); ... DP>1 is not supported by the adapter yet"*.
- `_on_loop_start()` starts a host only when `data_parallel_rank == 0`; DP1–3 print `no host (DP rank 0 serves the channel)`.
- `recapture.py`: *"Not here: ubatched (DBO) graphs, encoder graphs, drafter-only modes, DP > 1 (the host refuses)."*
- `README.md`: *"... at data parallel >1 it also expects the other DP groups, which it cannot reach, so a transaction there is refused with a blocking `participant_missing` (DP>1 unsupported, said plainly)."*

Runtime verification (B1P launch 3, after the bounded registration patch):

```
$ adapter.client <ctl> '{"op":"ping"}'
{"ok": true, "parallel": {"world": 1, "dp": 4, "dp_rank": 0,
 "expected": [0, "dp1", "dp2", "dp3"],
 "note": "data parallel 4: this host (DP rank 0) reaches only its own group's 1 worker(s); ..."}}

$ adapter.client <ctl> '{"op":"txn","plan":{...}}'
{"ok": false, "outcome": "aborted", ... "participant_missing":
 "prepare_start: no reply from dp1, dp2, dp3 (replies from 0)"}
```

The refusal happens in phase 1 before any commit; the worker and core participants report `journal_len: 0`, and the engine keeps serving. The host session then requires recovery because it cannot prove `at_base` across the missing groups.

### 4.2 Engine-core host registration under the frozen DP loop

The upstream core hook (`services/core_hook.py`) wraps `EngineCoreProc._handle_client_request`, `_process_engine_step`, and `run_busy_loop`. The frozen vLLM's `DPEngineCoreProc` **overrides `run_busy_loop`** for DP wave coordination (`vllm/v1/engine/core.py`, class `DPEngineCoreProc`). The upstream hook therefore never calls `plugin.on_loop_start` in a DP engine core, and the control host never starts.

Observed in B1P launch 2: the sitecustomize imported `adapter.host` in all four engine-core PIDs (marker files), the workers received the extension, the server was healthy — but `adapter.client ping` timed out and no `no host` / host log lines appeared.

A bounded local registration patch (`baselines/rsipod/compat/0001-dp-engine-core-loop-hook.patch`) factors the loop wrapper into `_loop_with_plugins()` and applies it to both `EngineCoreProc.run_busy_loop` and `DPEngineCoreProc.run_busy_loop`. It changes no inference semantics; it only lets the passive control channel start. After the patch, the host answered `ping` on DP0 and DP1–3 logged `no host`. The upstream `adapter.test_host` suite still passes (13/13).

This patch is necessary just to reach the DP>1 refusal; it does **not** make all-rank transactions possible.

---

## 5. Known critical compatibility risks — classification

| Risk (upstream architecture doc) | Classification | Evidence |
|---|---|---|
| Adapter reachability across multiple DP engine cores | **VERIFIED_UNSUPPORTED** | `host.py` `parallel()`, `_on_loop_start`, `WorkerGroup`; runtime `participant_missing` |
| Distributed worker coordination | **VERIFIED_UNSUPPORTED** for DP>1; supported within one TP/PP group | `coordinator.py` single-gap phase 2; `WorkerGroup` one `collective_rpc` |
| Persistent speculative decoding state | **REQUIRES_RUNTIME_VALIDATION** for Python body swaps; **VERIFIED_UNSUPPORTED** for drafter-only graph recapture | `recapture.py` exclusions; DSpark state map in `DP4_PARTICIPANT_MANIFEST.json` |
| Scheduler and KV-cache consistency | Supported for one engine core; **UNSUPPORTED across DP4** | `coordinator.py`; one scheduler/KV manager per `EngineCore_DPx` |
| CUDA Graph rebuilding during active serving | **PARTIAL**: idle-gap R1 supported; rebuild under load not built | adapter README; upstream architecture doc §6 |
| Component restart boundaries | **VERIFIED_UNSUPPORTED** (not built upstream) | `repos/vllm/docs/architecture.md` §6 |
| DP4 all-rank patch with DSpark enabled | **VERIFIED_UNSUPPORTED** | combination of the above |

---

## 6. Official skills and provenance

The upstream agent skill is `core/agents/livelab_overview.md` (frontmatter name `livelab`), with the fuller reference at `.claude/skills/rsipod/SKILL.md`. Both are Apache-2.0. M2.0B registers the vendored `livelab` skill in the project skill inventory (`skills/SOURCES.yaml`, `skills/rsipod-livelab/SKILL.md`) and in the agent discovery directories, preserving provenance and license. Actual runtime discovery is verified separately in `reports/m2.0b/ENVIRONMENT_QUALIFICATION.md`.

---

## 7. Source integrity

- Fetch method: blobless clone (`--filter=blob:none --depth 1`) plus `git show` for the needed subtrees.
- 211 materialized files were checked against the pinned Git blob SHA1s: **211/211 match**, 0 mismatches, 0 missing (the Lean proof folder `core/livelab/formal/lean/` is intentionally excluded; it is not runtime code).
- Manifest: `baselines/rsipod/source-manifest.json`.
- Local checkout: `runs/m2.0b/upstream/rsipod` (gitignored), `SOURCE_PIN.txt` records commit/tree/retrieval.
- The campaign applies exactly one compatibility patch, recorded in `baselines/rsipod/compat/0001-dp-engine-core-loop-hook.patch`; no other source changes.

---

## 8. Conclusion

The pinned upstream is credible, well-tested for single-engine/TP topologies, and compatible at the Python-import and worker-extension level with our frozen vLLM. It is **not** compatible with our DP4/EP4 all-rank hot-patch requirement, and the required change is architectural rather than a bounded adapter repair. This conclusion is independent of performance: even a perfectly fast B1P would still be unable to perform the campaign's required distributed live edits.

---

## 9. Independent verification

A separate read-only audit ran eight agents (four dimension readers + four adversarial verifiers) against the same pinned tree and the frozen-topology evidence. All four dimensions were `CONFIRMED`; all four verifiers returned `refuted: false, confidence: high`:

| Dimension | Audit verdict | Adversarial verdict |
|---|---|---|
| Transaction kernel / single-loop 2PC | CONFIRMED | not refuted (high confidence) |
| vLLM adapter DP reachability / host registration | CONFIRMED | not refuted (high confidence) |
| CUDA graph recapture / DSpark state | CONFIRMED | not refuted (high confidence) |
| Launcher/services and test coverage (TP-only, no DP4/Rust/DSpark tests) | CONFIRMED | not refuted (high confidence) |

The verifiers explicitly searched for cross-DP coordination, a host reaching all DP groups, DSpark graph support, or a tested DP>1 path, and found none. Full evidence: `reports/m2.0b/INDEPENDENT_AUDIT_VERIFICATION.json` (workflow `wf_74bb43e3-76d`).
