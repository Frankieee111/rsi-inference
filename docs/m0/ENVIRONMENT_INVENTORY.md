# M0 Environment Inventory — RSI-001

> Status: M0 Phase 0 deliverable. Audit date: 2026-12-01. Read-only audit; **0 GPU-hours**, no CUDA context initialized, no model loaded, no container started, no service touched.
> Sensitive identifiers (hostnames, internal IPs, GPU UUIDs, container names, PIDs) are intentionally omitted here and kept in the gitignored `configs/local/resources.yaml`.

## 1. Host summary

| Item | Observed value | Status |
|---|---|---|
| OS | Ubuntu 24.04.4 LTS (Noble) | AVAILABLE |
| Kernel | Linux 6.8.0-100-generic x86_64 | AVAILABLE |
| CPU | 2× AMD EPYC 9755 (128 cores each; 512 hardware threads visible) | AVAILABLE |
| NUMA | 2 nodes (CPU 0–127,256–383 / 128–255,384–511) | AVAILABLE |
| Host RAM | 1.5 TiB total, ~1.4 TiB available | AVAILABLE |
| Root filesystem | ext4, 3.4 TB, **94 % used, ~223–227 GB free** | CONSTRAINT |
| Network filesystem | internal NFS4 export, 7.0 TB, ~3.8 TB free (server/export redacted) | AVAILABLE (shared) |
| Local NVMe | multiple devices; model storage is on local NVMe ext4 | AVAILABLE |
| Shared server | Yes — other users' GPU services and a Kubernetes node co-exist | CONSTRAINT |

Disk headroom is the tightest local resource (~223 GB). It cannot host additional multi-hundred-GB model copies or many multi-10-GB container images. **No model or image download was attempted in M0.**

## 2. Toolchain matrix

| Tool | Version / finding | Status | Notes |
|---|---|---|---|
| git | 2.43.0 | AVAILABLE | SSH remote `git@github.com:Frankieee111/rsi-inference.git` |
| GitHub SSH auth | `ssh -T git@github.com` → authenticated as repo owner | AVAILABLE | Verified 2026-12-01 |
| GitHub CLI | gh 2.105.0, logged in (ssh protocol, repo scope) | AVAILABLE | Used for read-only upstream audit |
| Python | 3.12.3 system interpreter | AVAILABLE | `pip` 24.0 present |
| Python venv | `python3 -m venv` fails: `ensurepip` missing (`python3.12-venv` not installed) | MISSING | Installing needs admin (`apt`); DEFERRED |
| uv | not installed | MISSING | Optional; InferenceX uses uv inside its own image |
| Conda | not installed | MISSING | Not required |
| Docker client | 28.3.3, server reachable (overlay2, cgroup v2, nvidia runtime) | AVAILABLE | User is in `docker` group; non-privileged use only |
| Kubernetes client | kubectl 1.34.2 | AVAILABLE (client only) | No cluster credentials; API at localhost:8080 refused → BLOCKED for k8s reads |
| NVIDIA driver | 580.159.03 (open kernel module) | AVAILABLE | Read-only `nvidia-smi` queries only |
| nvidia-smi | present | AVAILABLE | Used read-only |
| CUDA toolkit / nvcc | `nvcc`: command not found; no `/usr/local/cuda*`; only `/opt/nvidia/nvlsm` | MISSING | DEFERRED; container-provided CUDA is the expected route |
| Nsight Systems (`nsys`) | not on host PATH | MISSING | DEFERRED; may exist in container images (unverified) |
| Nsight Compute (`ncu`) | not on host PATH | MISSING | DEFERRED; likely available in the serving image (unverified) |
| pdftotext / poppler | not installed | MISSING | Worked around with an isolated `pypdf` target install under `/tmp` (no system change) |
| Antigravity CLI | `agy` 1.5.21 at `~/.local/bin/agy`; model "Orchestrator (Neon)" | AVAILABLE | Project workspace already trusted |
| Claude Code | 2.1.333 (`~/.local/bin/claude`) | AVAILABLE | Current execution harness |

### Tool status definitions
- **AVAILABLE** — present and usable without privilege escalation.
- **MISSING** — not present; installation would need admin or a download.
- **DEFERRED** — deliberately postponed to M1 or later (needs approval or an environment change).
- **BLOCKED** — cannot be obtained within M0 constraints.
- **UNVERIFIED** — presence or behaviour not established by direct evidence.

## 3. GPU inventory (read-only)

| Item | Observation |
|---|---|
| GPU model | 8× NVIDIA B200 (SXM; 183 359 MiB total per GPU, 728 MiB reserved, ~182 632 MiB usable) |
| Compute capability | 10.0 (SM100), queried read-only via NVML |
| Driver | 580.159.03 |
| Interconnect | NV18 between every GPU pair (full NVLink/NVSwitch mesh); 18 links per GPU at 53.125 GB/s |
| PCIe | Gen5 ×16 per GPU |
| ECC / MIG | ECC enabled on all GPUs; MIG disabled on all GPUs |
| NUMA grouping | GPUs 0–3 → NUMA 0; GPUs 4–7 → NUMA 1 |
| NICs | 16× mlx5 HCAs, GPUDirect-relevant topology present (names redacted) |
| Project-approved future set | physical GPU **0–3** (per campaign constraints) |
| Protected set | physical GPU **4–7** (production service) |

### Critical occupancy finding

All eight GPUs currently have non-project compute processes attached:

| GPU set | Status at audit | Implication |
|---|---|---|
| 0–3 | ~142–150 GB HBM used per GPU, 0 % instantaneous utilization, root-owned SGLang TP4 service (foreign container) | **NOT FREE.** Future experiments on GPU 0–3 require coordination with the owning user; M0 performed no action. |
| 4–7 | ~178 GB HBM used per GPU, 98 % utilization, Kubernetes KServe production predictor (DeepSeek V4.1) | **PROTECTED.** Read-only observation only. |

Consequence: the M1 prerequisite “4× B200 physically free for the project” is **not currently satisfiable**. This is recorded as a **BLOCKER** for M1 execution, not for M0 preparation. No process was signalled, stopped, restarted, or reconfigured.

No `nvidia-smi` state change (`--reset`, clocks, power limits, MIG) was performed. GPU UUIDs are stored locally in `configs/local/resources.yaml`.

## 4. Storage

| Location | Type | Capacity / free | Use in this project |
|---|---|---|---|
| Root filesystem (`/`, incl. home) | ext4 local NVMe | 3.4 TB, ~94 % used (~223 GB free) | Project repo, small artifacts; **insufficient** for additional model copies or large image pulls |
| Internal NFS mount | NFSv4 | 7.0 TB, ~3.8 TB free | Shared storage; suitability for benchmark artifacts must be approved before use |
| Model directory | ext4 local NVMe | ~510 GB model (48 shards) | Read-only reuse; no copy, no hash sweep |

## 5. Container & cluster context (read-only)

- Docker daemon reachable; cgroup v2; default runtime `nvidia`; **no container was started**.
- Existing local images include an internal SGLang admin image (~39.5 GB). No InferenceX vLLM image is present; pulling one is **DEFERRED** (large download, needs approval and disk headroom).
- Kubernetes: a KServe predictor for DeepSeek V4.1 is running on the node, but this shell has **no cluster API access** (client only). No Kubernetes object was read or modified.

## 6. Agent harnesses

| Harness | Version / evidence | Project customization root |
|---|---|---|
| Claude Code | 2.1.333 | `CLAUDE.md`, `.claude/skills/<name>/SKILL.md` |
| Google Antigravity CLI | 1.5.21, workspace trusted | `AGENTS.md`, `.agents/skills/<name>/SKILL.md` (also `.agent/`, `_agents/`, `_agent/`) |

Antigravity's own builtin `agy-customizations` guide was read to confirm the discovery rules. Skill loading is progressive (name + description first). Harness-specific hooks/plugins are not assumed portable.

## 7. Explicit non-actions (M0 attestation)

The following were **not** performed: GPU computation, CUDA initialization, model loading, inference server launch, GPU container launch, profiling capture, model download, package installation into system Python, privilege escalation, Docker/system/k8s mutation, or any interference with existing services.

## 8. Status roll-up

- AVAILABLE: OS, CPU, RAM, NVMe, NFS, 8× B200, driver, git/gh/ssh, Docker client, Python, Antigravity, Claude Code.
- MISSING: nvcc, nsys, ncu, conda, uv, python3-venv, poppler (host-level).
- DEFERRED: profiling toolchain provisioning, container image pull, project venv creation.
- BLOCKED: GPU 0–3 not free; Kubernetes API access unavailable; disk headroom for large images.
- UNVERIFIED: presence/versions of nsys/ncu inside container images; SM100 runtime properties; isolation enforcement.

---

## M1.1 Supplemental Environment Update (2026-12-02)

User-space NVIDIA profiling tools were installed locally without modifying the host CUDA installation, NVIDIA driver (`580.159.03`), or frozen InferenceX vLLM container image:

- **Environment activation script:** `~/.config/nvidia-profiler/env.sh` (exports `NVIDIA_PROFILER_ROOT`, `NCU_HOME`, `NSYS_HOME`, and updates `PATH`)
- **Nsight Systems (`nsys`):** version `2026.3.2.476-263238834031v0` (`$NSYS_HOME/target-linux-x64/nsys`)
- **Nsight Compute (`ncu`):** version `2026.3.1.0` (`$NCU_HOME/ncu`)

### Active kernel / driver counter restrictions
- `RmProfilingAdminOnly`: `1` (verified via `/proc/driver/nvidia/params`) — GPU hardware performance counter access remains restricted for unprivileged users.
- `kernel.perf_event_paranoid`: `4` — CPU PMU sampling is unavailable to the unprivileged user.

### Usage & container bind-mount guidance
- When profiling inside a project-owned container (`--user`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`), bind-mount the **entire** `$NVIDIA_PROFILER_ROOT` directory read-only (`-v "$NVIDIA_PROFILER_ROOT:/opt/nvidia-profiler:ro"`) rather than mounting individual binaries, so supporting libraries and target resources remain available.
- For unprivileged Nsight Systems CUDA software tracing:
  ```bash
  nsys profile \
      --trace=cuda-sw,nvtx \
      --sample=none \
      --cpuctxsw=none \
      --gpu-metrics-devices=none \
      -o inference_profile \
      <application> <arguments>
  ```
- Nsight Compute hardware counter collection remains blocked under `RmProfilingAdminOnly=1` and requires separate privileged/admin coordination outside M1.1.

---

## M2.0B Supplemental Environment Update (2026-12-02)

RSIPod qualification added only user-space, project-local artifacts. No host toolchain, driver, CUDA install, container image, Docker daemon, Kubernetes object, clock, or power setting was changed.

| Item | State |
|---|---|
| RSIPod source pin | `runs/m2.0b/upstream/rsipod` (gitignored), commit `bd7ac16d481190080b712659d080427b2d3476f0`, 8.1 MiB, 211/211 files match Git blob SHA1 |
| Project-local venv | `.venv/rsipod` (14.6 KiB), `python3 -m venv --without-pip` + `.pth` overlay; no network, no system packages |
| Frozen vLLM image | Unchanged `vllm/vllm-openai@sha256:13e92fcd...`; no rebuild, no additional layers |
| Skill registration | `skills/rsipod-livelab/` (vendored upstream `livelab` skill, Apache-2.0) + `.claude/skills/` and `.agents/skills/` symlinks |
| Compatibility patch | `baselines/rsipod/compat/0001-dp-engine-core-loop-hook.patch` (one file: DP engine-core loop registration) |
| Disk | Root `/` free `162 GiB` before and after; RSIPod total ~7.75 MiB |
| Host DRAM | M2.0B container peak ~33.9 GiB under load (limit 256 GiB) |
| Protected GPUs 4–7 | Untouched; no profiling, no device access, no process interaction |
