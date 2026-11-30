# Stage 1B-2: bounded synthetic GPU validation recipe

Issue #20, D18. The proposal was conditionally accepted for **bounded preparation, not
execution** (`PCC-BOWELNCA-GPU-PROPOSAL:CONDITIONAL-ACCEPTANCE-20261130`), and this recipe
carries those conditions.

**Nothing in this document authorizes execution.** Before the single G1 to G3 session, all of
the following are needed:

- independent review of the exact lock and this recipe;
- a named host whose driver supports CUDA 12.6;
- the owner's explicit authorization of one session, with a hard wall-time limit, an exact
  total cost bound and provider-side termination and billing safeguards.

There is no real data, prostate training, optional compiled extension or retry. Owner priority is
institutional GPU access first, with a one-off disposable cloud GPU capped at USD 5 in total as
the fallback.

A result is **synthetic fit-and-cost evidence only**. It is not a reproduction, not bowel
feasibility, and gives no basis for extrapolating real-data training cost or generalization.

## Files

| File | Role |
|---|---|
| `env/reference/requirements-octreenca-1b-cu126.{in,lock}` | The four accepted direct pins with the official `torch 2.14.1+cu126` wheel (exact URL and SHA-256) and the full transitive closure, 32 packages, hash-pinned, NVIDIA runtime wheels included. The CPU lock is unchanged |
| `tests/reference/octreenca_1b_gpu_validation.py` | The G1 to G3 harness. It reuses the accepted CPU probe's stubs, configuration, phantom, hierarchy check and guards by import, without changing that file |
| `tests/python/test_octreenca_gpu_validation.py` | Tests of the harness helpers that need neither torch nor upstream (memory-limit reading, configuration, timing, outcome, evidence) |

### Lock facts (resolved 30 Nov 2026)

| Item | Value |
|---|---|
| Resolution | `uv pip compile --python-version 3.11 --python-platform x86_64-manylinux_2_28 --generate-hashes --exclude-newer 2026-11-01T00:00:00Z` (full command in the `.in` header) |
| CUDA-specific packages | nvidia-{cublas 12.6.4.1, cuda-cupti 12.6.80, cuda-nvrtc 12.6.85, cuda-runtime 12.6.77, cudnn 9.10.2.21, cufft 11.3.0.4, cufile 1.11.1.6, curand 10.3.7.77, cusolver 11.7.1.2, cusparse 12.5.4.2, cusparselt 0.7.1, nccl 2.29.3, nvjitlink 12.9.86, nvshmem 3.4.5, nvtx 12.6.77}-cu12, cuda-toolkit 12.6.3, cuda-bindings 12.9.10, cuda-pathfinder 1.8.5, triton 3.8.0 |
| Advisories | OSV batch query, 30 Nov 2026: **0** for all 32 packages (torch queried as 2.14.1). OSV covers published advisories only |
| Licenses (PyPI metadata) | NVIDIA runtime wheels: NVIDIA proprietary terms (installed in the disposable session only, never redistributed by this repository). triton MIT; cuda-bindings and cuda-pathfinder Apache-2.0. The remaining packages are as for the CPU lock |
| Host requirement | An NVIDIA driver that supports CUDA 12.6 (checked at G1). A host that needs another CUDA build needs a new lock and review; `cu130` is the only other 2.14.1 build for cp311 |

## Stages (predeclared; each failure stops the session)

**Environment checks, before any stage:**
- the upstream checkout is at `0131eeb` and clean;
- the installed versions equal the cu126 lock;
- the optional CUDA extension is absent;
- every upstream configuration key is present;
- both hierarchies (G2 and G3) are valid.

### G1: environment

- `torch 2.14.1+cu126` and CUDA available. Record the device name, capability, total memory,
  CUDA, cuDNN, driver version and CPU count.
- TF32 disabled for both matmul and cuDNN. Throughout, all work is FP32.
- **Independent numerical check:** a seeded 1024×1024 FP32 matmul on the GPU. Its relative
  Frobenius error against a float64 CPU reference must be at most 1e-4.
- **Allocation check:** allocate and sum 256 MiB on the device.
- **CPU memory check: effective limit, actually enforced.** This is the CPU-probe lesson. The
  harness reads its own cgroup from `/proc/self/cgroup` and takes the minimum limit over that
  cgroup and its ancestors (v2 `memory.max`, v1 `memory.limit_in_bytes`). It requires all of
  the following:
  - the limit is at most **8 GiB**;
  - the cgroup's own usage counter observes this process (at least 64 MiB after CUDA
    initialisation), which a configuration flag or an exit statistic cannot show;
  - either no swap, or swap limited by the cgroup.

  Otherwise G1 fails and nothing else runs. On a scheduler, the job's memory request is that
  cgroup. On a VM, the container's memory limit is. No host-wide swap change and no sudo on
  shared machines.

### G2: the accepted CPU recipe on CUDA

- Configuration:
  - the reduced phantom and hierarchy from `docs/STAGE_1B_CPU_PROBE.md`;
  - a fresh seed 42 and FP32;
  - 100 steps;
  - the same Adam settings.
- Every step checks finite outputs, loss and parameters. Step 1 also checks finite, nonzero
  gradients at every level and that the update changed the parameters.
- Bitwise parity with the CPU result is **not** expected (device RNG streams differ).
- **PASS rule unchanged:** all checks pass, loss ratio ≤ 0.7, final Dice ≥ 0.5.
- PARTIAL or FAIL **stops** the session. The evidence is still reported.

### G3: full-size fit and cost

Only after a G2 PASS.

- G2's model, optimizer and tensors are released, and the CUDA cache is emptied.
- A fresh model is built (seed 42) with the upstream `train_prostate2.py` shape:
  - hierarchy 320×320×24 / 160×160×12 / 80×80×6 / 40×40×6 / 20×20×6, steps 10/10/10/10/20;
  - training patches 80×80×6, 80×80×6, none, none, none;
  - channel_n 16, hidden 64.
- **Batch 3:** three phantoms with noise seeds 42, 43 and 44 (same geometry), stacked explicitly.
- **50 updates**, with the same per-step and first-step checks as G2. There is no learning
  criterion.
- **Training timing:** CUDA is synchronised around each step. The first **5** steps are warm-up
  and excluded. Report the median and total of steps 6 to 50.
- **Training memory:** peak stats are reset at the start of G3. Report peak **allocated and
  reserved** CUDA memory, plus free and total device memory at the start.
- **Inference:**
  - stats reset first; eval mode with `no_grad`;
  - batch 1 at the full volume (1×320×320×24×1);
  - 1 warm-up pass, then 3 synchronised timed passes; report the median time and peak
    allocated and reserved memory.
- CUDA out-of-memory, a nonfinite value or the deadline is a **stop**. Nothing is retried at
  another size, batch, patch, precision or step count, and nothing is adapted after seeing
  memory or time.

### Outcome and exit status

| Outcome | Condition | Exit status |
|---|---|---|
| COMPLETE | G1 PASS, G2 PASS, G3 COMPLETE | 0 |
| STOPPED-PARTIAL | G1 PASS, G2 PARTIAL, G3 not run | 1 |
| FAIL | Anything else, including a stub use, an error, nonfinite evidence, or G3 running after a non-PASS G2 | 2 |
| Refusal | A preflight check fails | 3 |

**Evidence handling:**
- The harness decides the outcome once, writes it as strict JSON (exclusive create, mode 0600)
  and exits from that same record.
- `octreenca_1b_gpu_validation.py verify --evidence FILE --exit-status N` is the supervisor
  check. It reads only a bounded regular file and recomputes the outcome from the recorded
  stages.
- Tracebacks go only to the private `--diag` file.

## Bounds

- **One session:** G1, then G2, then G3 in a single process, run once. No retry or deletion of
  history.
- **Time:** at most **60 minutes** from instance or job start to teardown, including setup,
  cleanup and billing. The host's own limit enforces it (scheduler `--time` or provider
  auto-termination). The harness stops cooperatively at 50 minutes to leave room for teardown.
- **CPU memory:** at most 8 GiB, enforced and demonstrated at G1 as above.
- **GPU memory:** what the device has. G3 measures what it uses.
- **Cost:** zero on an institutional allocation. On a cloud fallback, at most USD 5 in total
  including storage, fees, setup and shutdown, with a provider-side spending or termination
  safeguard set before start.
- **Isolation:**
  - a disposable container or VM, or the institution's scheduler;
  - no repository secrets, credentials, private mounts or patient data;
  - no network after setup, where the host allows it (recorded either way);
  - no standing instance and no self-hosted runner.

## Execution (to be completed after host selection)

The exact commands depend on the host, and are added and reviewed once the host is named.
Either way the shape is:

1. **Setup (network on):**
   - clone this repository at the reviewed commit and upstream at `0131eeb`;
   - `python3.11 -m venv`, then `pip install --isolated --require-hashes --no-deps
     --only-binary=:all: -r env/reference/requirements-octreenca-1b-cu126.lock` and
     `pip check`.
2. **Run (network off where possible), inside the memory-limited job or container:**
   `python -I tests/reference/octreenca_1b_gpu_validation.py --upstream … --out … --diag …
   --bowelnca-commit <sha>`.
3. **`verify`** on the evidence. Copy out only the evidence JSON, then tear down.

**Host-specific templates:**
- **Institutional (preferred):** one batch job requesting 1 GPU, 4 CPUs, `--mem=8G` and a
  60-minute time limit. The scheduler's cgroup supplies the memory limit that G1 verifies. No
  sudo.
- **Cloud fallback:** one disposable on-demand x86_64 instance with 16 to 24 GiB of VRAM
  (prefer 24 GiB at comparable cost), with auto-termination at 60 minutes and a spend alert.
  The run uses a GPU container with `--network none --memory 8g --memory-swap 8g`, then the
  instance is deleted.

## Reporting

`reports/stage_1b_gpu_validation.md`, kept short, covers:
- G1 facts;
- the G2 result against the unchanged rule;
- G3 completion, steady-state seconds per step, peak allocated and reserved memory, device
  memory, inference time, CPU RSS and the effective limit;
- the stop reason, if any;
- the constraint 10 record and the configuration deviations: no EMA, scheduler, augmentation or
  data loader; Python 3.11; synthetic phantoms.

Every estimate is conditional on the measured configuration. There is no extrapolation to bowel
epochs.
