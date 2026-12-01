# Resource Isolation Plan — RSI-001 (4× B200)

> Status: **GOVERNANCE_DESIGNED / STATIC_CHECKED / RUNTIME_ENFORCEMENT_UNVERIFIED**.
> M0 performed no GPU work, started no container, and changed no hardware or service state. All statements about enforcement below are designs, not runtime-verified facts.

## 1. Objective

Guarantee that RSI-001 experiments use only the approved four B200 GPUs, never disturb the protected four GPUs or any foreign service, and cannot exceed agreed CPU, memory, disk, port, and process budgets. `CUDA_VISIBLE_DEVICES` alone is **not** an isolation mechanism and is not accepted as one.

## 2. Audited state (2026-12-01, read-only)

| Item | Finding |
|---|---|
| Total GPUs | 8× NVIDIA B200 SXM, full NV18 NVLink mesh, two NUMA groups of four |
| Approved future set | physical GPU 0–3 (NUMA 0) |
| Protected set | physical GPU 4–7 (NUMA 1), ~178 GB HBM used each, ~98 % utilization, production KServe predictor |
| Approved-set occupancy | **All four approved GPUs are occupied by a root-owned, foreign SGLang TP4 service** (~142–150 GB HBM each, 0 % instantaneous utilization at audit) |
| Host | shared with other users' containers; Kubernetes node co-located |
| Isolation currently enforced by this project | none |

### Consequence
The M1 precondition — four physically free, project-isolated B200s — is **not met today**. M1 must not start until the owner of the foreign service releases GPU 0–3 and the project is granted an exclusive window. This plan defines how that window will be used safely; it does not authorize taking it.

## 3. Device governance

### 3.1 Approved / protected allowlists
- **Approved UUID allowlist** (physical 0–3) and **protected UUID list** (4–7) live in the gitignored `configs/local/resources.yaml`.
- UUIDs, not indices, are authoritative. Indices can reorder across reboots or driver reloads.
- The allowlist must be disjoint from the protected list; the preflight script enforces this statically.

### 3.2 Enforcement at device-access level
Preferred execution path for every GPU job:

1. Container launch with an explicit **device allowlist by UUID** (e.g. NVIDIA container toolkit device selection / `docker run --gpus '"device=<uuid>,..."'`), never `--gpus all`.
2. Run as a **non-root user** inside the container; drop all capabilities (`--cap-drop=ALL`), `--security-opt=no-new-privileges`, no privileged mode, no host PID/IPC namespaces, no Docker socket mount.
3. Verify inside the container that `nvidia-smi -L` shows **only** the four approved UUIDs. This is the runtime proof; it has not been executed yet (RUNTIME_ENFORCEMENT_UNVERIFIED).
4. Verify the container's device cgroup / mounted `/dev/nvidia*` nodes do not include protected devices. If the runtime cannot prove this, the run is rejected.

Why this matters: environment variables and application-level masking are cooperative. A process that can open protected device nodes can use those GPUs. True isolation requires the container runtime or kernel to deny access, plus a non-root user that cannot create devices.

### 3.3 Host-level safeguards
- No privileged containers, no host network unless explicitly approved, no host mounts beyond read-only model and dataset paths.
- No changes to the NVIDIA driver, CUDA installation, Docker daemon, systemd, or Kubernetes objects.
- No `nvidia-smi --reset`, clock changes, power-limit changes, MIG reconfiguration, or GPU mode changes.
- No `MPS`/time-slicing across the approved/protected boundary.

## 4. CPU, memory, disk, I/O and port budgets

| Resource | Proposed governance | Enforcement point |
|---|---|---|
| CPU | project cpuset on NUMA 0 (proposal: 0–31) | container `--cpuset-cpus`; host `taskset` only as defense-in-depth |
| Host RAM | 256 GiB budget (Engram host tables dominate) | container `--memory`, swap disabled; monitor RSS |
| Disk | 150 GiB within project directory; no model copies | quota/`df` checks; preflight |
| Disk I/O | no full-model hashing or copies; ≤ 2 concurrent downloads | operational policy |
| Service ports | 30000–30100, bind loopback by default | preflight port scan; launch args |
| PIDs/processes | `--pids-limit`, project marker env | container runtime + `pgrep` audit |
| Wall-clock / GPU-hours | campaign ledger | budget policy |

The 223 GB root-filesystem headroom is a hard constraint: no additional 39 GB-class image pulls without explicit approval and cleanup planning.

## 5. Identification and safe cleanup

- **Containers:** name prefix `rsi-`, label `org.rsi-inference.campaign=RSI-001`, label `org.rsi-inference.owner=<user>`.
- **Processes:** environment `RSI_CAMPAIGN=RSI-001`, working directory under the project, command line containing the project marker.
- **Cleanup rule:** only remove containers/processes that match the project labels/marker **and** were created in the current run ledger. Never `pkill sglang`, never `docker rm` by image, never clean up by broad name patterns.
- **Before cleanup:** confirm the process is project-owned and no benchmark is active; record the cleanup action in the run log.

## 6. Production-service protection protocol

1. Before any launch: capture protected-GPU state (UUID, memory used, utilization, process count). Read-only.
2. Never signal, restart, reconfigure, exec into, or attach a profiler to a protected process.
3. No port, network, cgroup, or Kubernetes changes that could affect production.
4. After every run: re-capture protected-GPU state; if it changed, stop and report an incident.
5. If the preflight finds a foreign process on an approved GPU, the run is **BLOCKED**, not “worked around”.

## 7. Releasing GPU 0–3 (requires owner/admin action)

This project cannot and will not stop the foreign service. The release procedure is:

1. Identify the owner of the service occupying physical GPU 0–3 and request a maintenance window.
2. The owner (not this project) stops the service and confirms GPU memory is released.
3. Read-only verification: `nvidia-smi --query-gpu=uuid,memory.used --format=csv` shows the four approved UUIDs idle; no compute apps attached.
4. Project window is recorded (start/end) in the campaign ledger.
5. Preflight runs in enforcement mode; it must PASS before any GPU job.
6. At the end of the window, the project tears down its own resources and reports the GPUs free; the owner restores their service.

## 8. Validation status

| Layer | Status | Evidence |
|---|---|---|
| Design | GOVERNANCE_DESIGNED | this document |
| Static checks | STATIC_CHECKED | `scripts/preflight-readonly.sh --report-only` run in M0; YAML allowlists parsed; ports/disk/memory/model metadata checked |
| Device-level enforcement | RUNTIME_ENFORCEMENT_UNVERIFIED | requires an actual container run, forbidden in M0 |
| In-container GPU visibility proof | RUNTIME_UNVERIFIED | requires `nvidia-smi -L` inside a container |
| Protected-service invariant | PARTIAL | pre/post state capture is designed and was executed once read-only; continuous monitoring not implemented |
| Co-tenant performance interference | UNVERIFIED | shared NVLink/NVSwitch and PCIe can affect measurements; M1 must record a noise/steady-state check |

## 9. M1 isolation gate checklist

A run may start only if all of the following are true:
- [ ] Approved GPU UUIDs are free and reserved in writing for the run window.
- [ ] Preflight (enforcement mode) passes.
- [ ] Container launch uses a device allowlist by UUID, non-root, no privileged mode, no Docker socket.
- [ ] In-container `nvidia-smi -L` shows only the approved UUIDs.
- [ ] Protected-GPU state is captured before launch.
- [ ] Ports, cpuset, memory, and disk budgets are applied.
- [ ] Run ledger records owner, campaign, image digest, and cleanup plan.
- [ ] After the run: project resources cleaned, protected state unchanged, GPUs released.

## 10. Residual risks

- Shared NVLink/NVSwitch fabric means even “idle” foreign GPUs can add interference; cross-NUMA traffic between GPU sets should be minimized.
- Root-owned foreign services may change state without notice; preflight is a point-in-time check, not a guarantee.
- Driver-level telemetry and ECC events are global; no control is available to this project.
- Without an admin-enforced device cgroup, a malicious or buggy host process could still bypass user-space masking. Closing this requires platform-level policy outside this repository.
