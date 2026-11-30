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
- **actual identity of both checkouts**, verified by the harness itself:
  - the BowelNCA checkout's HEAD equals the reviewed commit passed by the launcher, and the
    upstream HEAD equals `0131eeb`;
  - both trees are clean, including untracked and ignored files (no `sitecustomize.py` or
    other override can sit beside the code), with no assume-unchanged or skip-worktree
    entries;
  - the harness, the CPU helpers and the lock are byte-identical to their HEAD blobs. Their
    SHA-256 values are recorded, and the recorded commit is the one read from the checkout;
  - the harness runs as `python -I -B`, and writes no bytecode, so the trees stay clean;
- the installed versions equal the cu126 lock;
- the optional CUDA extension is absent;
- every upstream configuration key is present, for both the G2 and the G3 configuration;
- both hierarchies (G2 and G3) are valid.

### G1: environment

- **CPU memory check first, before any CUDA work** (see below).
- `torch 2.14.1+cu126` (CUDA 12.6) and CUDA available. Record the device name, capability,
  total memory, CUDA, cuDNN, driver version and CPU count.
- TF32 disabled for both matmul and cuDNN. Throughout, all work is FP32.
- **Independent numerical check:** a seeded 1024×1024 FP32 matmul on the GPU. Its relative
  Frobenius error against a float64 CPU reference must be at most 1e-4.
- **Allocation check:** allocate and sum 256 MiB on the device.
- **CPU memory check: effective limit, actually applied to this process.** This is the
  CPU-probe lesson. The harness:
  - finds its memory controller from `/proc/self/cgroup` (v1, including hybrid hosts, or v2)
    and the matching mount and mount root from `/proc/self/mountinfo`. Anything it cannot
    map, or more than one candidate mount, fails closed;
  - takes the minimum limit over its own cgroup and the visible ancestors (v2 `memory.max`,
    v1 `memory.limit_in_bytes`) and requires it to be at most **8 GiB**;
  - requires its own PID in that cgroup's `cgroup.procs`;
  - touches a bounded **128 MiB** CPU allocation page by page and requires the cgroup's usage
    counter (v2 `memory.current`, v1 `memory.usage_in_bytes`) to rise by at least half of it.
    This shows that this process is accounted by the limiting controller, which a
    configuration flag, a preexisting usage figure or an exit statistic cannot show. OOM is
    never triggered on purpose;
  - requires either no swap, or swap bounded by the cgroup (v2 `memory.swap.max` 0; v1
    `memory.memsw.limit_in_bytes` at or below the memory limit).

  Otherwise G1 fails and nothing else runs. Membership and the same effective limit are
  **rechecked** at the start of G2, at the start of G3 and after G3 training; a change stops
  the session. On a scheduler, the job's memory request is that cgroup. On a VM, the
  container's memory limit is. Only the controller of the chosen host needs to be supported;
  the host review confirms which. No host-wide swap change and no sudo on shared machines.

### G2: the accepted CPU recipe on CUDA

- Configuration:
  - the reduced phantom and hierarchy from `docs/STAGE_1B_CPU_PROBE.md`;
  - Python, NumPy and torch RNGs reset to seed 42; FP32;
  - 100 steps;
  - the same Adam settings.
- Every step checks finite outputs, loss and parameters. Step 1 also checks finite, nonzero
  gradients at every level and that the update changed the parameters.
- Bitwise parity with the CPU result is **not** expected (device RNG streams differ).
- The deadline is checked after the final evaluation, before `final_budget` is recorded. The
  step-time median is a proper median.
- **PASS rule unchanged:** all checks pass, loss ratio ≤ 0.7, final Dice ≥ 0.5.
- PARTIAL or FAIL **stops** the session. The evidence is still reported.

### G3: full-size fit and cost

Only after a G2 PASS.

- G2's model, optimizer and tensors are released, and the CUDA cache is emptied.
- Python, NumPy and torch RNGs are reset to seed 42 again (upstream patch sampling uses
  Python's `random`), and a fresh model is built with the upstream `train_prostate2.py` shape:
  - hierarchy 320×320×24 / 160×160×12 / 80×80×6 / 40×40×6 / 20×20×6, steps 10/10/10/10/20;
  - training patches 80×80×6, 80×80×6, none, none, none;
  - channel_n 16, hidden 64.
- **Batch 3:** three phantoms with noise seeds 42, 43 and 44 (same geometry), stacked explicitly.
- **50 updates**, with the same per-step and first-step checks as G2. There is no learning
  criterion.
- **Training timing:** CUDA is synchronised around each step. Step times are instrumented and
  include the per-step guards. Report the total over all 50 steps, and, separately, the
  steady-state total and median of steps 6 to 50 (the first **5** are warm-up).
- **Training memory:** peak stats are reset at the start of G3. Report peak **allocated and
  reserved** CUDA memory, plus free and total device memory at the start.
- **Inference:**
  - stats reset first; eval mode with `no_grad`;
  - batch 1 at the full volume (1×320×320×24×1);
  - 1 warm-up pass, then 3 synchronised timed passes. Each pass must return logits of the full
    batch-1 volume shape (1×320×320×24×1) and be finite; report the passes completed, the three
    times and their median, and peak allocated and reserved memory;
  - the deadline is checked after every pass and at finalisation.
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

**A claimed result must be substantiated by its own fields** (`assess`, used by both the
harness and `verify`):
- G1: the torch and CUDA build, device facts, the matmul error within 1e-4, the allocation
  and TF32 checks, and the memory evidence above passing the same rule;
- G2: 100 finite losses and step times, Dice in [0, 1], all eight checks, the loss ratio and
  median recomputed from the recorded values, the memory recheck, and an outcome equal to the
  accepted CPU rule applied to that record;
- G3: the predeclared configuration, input shape and seed, 50 completed updates with 50
  finite losses and step times, all checks, the timing summary recomputed from the step times,
  consistent nonnegative device memory figures, both memory rechecks, and inference with the
  full output shape, 4 completed passes, 3 timed values and their median;
- the record: no stub use and no error, the pinned upstream commit, the verified checkout
  identity and hashes, peak RSS at most 8 GiB and wall time at most 60 minutes.

A bare `PASS`/`COMPLETE` label without these is FAIL, as is any wrong type, missing field or
malformed structure.

**Evidence handling:**
- The harness decides the outcome once, writes it as strict JSON (exclusive create, mode 0600)
  and exits from that same record. Losses and step times are recorded as they happen, so a
  handled stop keeps the completed steps and the last CUDA peak memory figures; that never
  turns partial work into COMPLETE.
- `octreenca_1b_gpu_validation.py verify --evidence FILE --exit-status N --termination T
  --wall-seconds S --expect-bowelnca-commit … --expect-harness-sha256 …
  --expect-cpu-helpers-sha256 … --expect-lock-sha256 …` is the supervisor check. The host
  supplies the termination (`exited`, or for example `timeout` or `oom-kill`) and its own wall
  time; the supervisor computes the expected identities from the reviewed commit itself. It
  reads only a bounded regular file (size checked on the bytes actually read), rejects
  non-standard constants and numbers that overflow to infinity (such as `1e999`), recomputes
  the outcome with `assess`, and reports FAIL for any mismatch, abnormal termination or wall
  time over 60 minutes.
- Tracebacks go only to the private `--diag` file. Before anything is published, the evidence
  is summarised by hand into the report; no raw file is published.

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
That review is mandatory before execution and covers: the 60-minute hard cap from billable
start to teardown; on a cloud host, an all-in cost of at most USD 5 enforced by the
provider (a spend alert alone is not a cap); no automatic retry; the actual GPU assignment
and driver compatibility; no credentials or private mounts; network isolation after setup,
or an explicitly approved institutional limitation; and a verified supervisor stop and
cleanup.
Either way the shape is:

1. **Setup (network on):**
   - clone this repository at the reviewed commit and upstream at `0131eeb`;
   - `python3.11 -m venv`, then `pip install --isolated --require-hashes --no-deps
     --only-binary=:all: -r env/reference/requirements-octreenca-1b-cu126.lock` and
     `pip check`.
2. **Run (network off where possible), inside the memory-limited job or container:**
   `python -I -B tests/reference/octreenca_1b_gpu_validation.py --upstream … --out … --diag …
   --bowelnca-commit <reviewed sha>`. The venv, `--out` and `--diag` are outside both
   checkouts.
3. **`verify`** on the evidence with the host's termination and wall time and the expected
   identities. Copy out only the evidence JSON, then tear down.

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
