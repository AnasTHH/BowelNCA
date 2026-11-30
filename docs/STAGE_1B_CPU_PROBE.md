# Stage 1B-0/1B-1: OctreeNCA reference environment and CPU probe

Issue #20, D18. The review accepted the plan conditionally on 30 Nov 2026
(`PCC-BOWELNCA-STAGE1B-PROPOSAL:CONDITIONAL-ACCEPTANCE-20261130`). The project owner
approved public publication of these narrowly scoped reference locks. The owner also
authorized **one** isolated, zero-cost synthetic CPU execution, which may run only after
independent acceptance of the exact pins and of this recipe. GPU execution, dataset
acquisition and paid compute need separate authorization.


**Executed once on 30 Nov 2026: PASS**, accepted by the owner with the memory-enforcement limitation
recorded. See [`reports/stage_1b_cpu_probe.md`](../reports/stage_1b_cpu_probe.md). The workflow's one-shot
guard now refuses any further run.

## Scope

- **Upstream:** a separate checkout of `MECLabTUDA/OctreeNCA` pinned at
  `0131eeb7282dd07651a59f336deaeddfbb1b53b7` (MIT, D12; `reports/license_review.md`). It
  is kept outside this repository and is not modified.
- **Probe:** `tests/reference/octreenca_1b_cpu_probe.py`. It imports the actual
  `OctreeNCA3DPatch2` model class and the `WeightedLosses` Dice+BCE loss path. It does
  not run `train_prostate2.py`, which executes a study, training, evaluation and OOD
  evaluation at module top level. The probe itself is not in pytest's testpaths, the dev
  lock or CI; its helpers are tested without torch or upstream code by
  `tests/python/test_octreenca_probe_harness.py`.
- **Execution environment:** `.github/workflows/stage1b-cpu-probe.yml`, a one-shot job on
  a fresh GitHub-hosted runner, with the probe under a transient systemd service. Existing
  supervisors supply the isolation and the limits; this repository adds no sandbox code.
- **Data:** one synthetic phantom generated in memory (a bright ellipsoid plus a tube on
  a dim noisy background). No datasets, checkpoints, deserialization, network, GPU or
  logging service.

A pass is **plumbing and optimisation evidence only**. It is not full-size CUDA evidence,
not a reproduction of the published prostate result and not bowel feasibility.

## Environment (CPU variant only)

| Item | Value |
|---|---|
| Interpreter and platform | CPython 3.11, Linux x86_64 |
| Direct pins (`env/reference/requirements-octreenca-1b.in`) | `torch 2.14.1+cpu` (official PyTorch CPU index, exact cp311 URL and SHA-256), `numpy 1.24.4`, `scipy 1.15.3`, `einops 0.8.1` |
| Resolved closure (`.lock`, hash-pinned, PyPI only besides torch) | einops 0.8.1, filelock 4.2.6, fsspec 2026.9.0, jinja2 3.1.6, markupsafe 3.0.4, mpmath 1.3.0, networkx 3.6.1, numpy 1.24.4, scipy 1.15.3, setuptools 84.2.1, sympy 1.14.0, torch 2.14.1+cpu, typing-extensions 4.16.0 |
| Resolution | `uv pip compile --python-version 3.11 --python-platform x86_64-manylinux_2_28 --generate-hashes --exclude-newer 2026-11-01T00:00:00Z` (full command in the `.in` header) |
| Advisories | OSV batch query, 30 Nov 2026: **0** for all 13 resolved packages (torch queried as 2.14.1, its local version label removed). OSV covers published advisories only |
| Licenses (PyPI metadata) | torch Apache-2.0 with BSD/MIT/BSL components; numpy, scipy, fsspec, markupsafe, networkx BSD-3-Clause; jinja2, mpmath, sympy BSD; einops, filelock, setuptools MIT; typing-extensions PSF-2.0 |
| Why Python 3.11, not upstream's 3.10.14 | torch needs filelock, and every advisory-free filelock release needs Python 3.11 or newer. This matches the D33 reference environment. Recorded as a deviation |

A CUDA build for the GPU phases is a different, platform-specific lock and needs its own
review. This CPU lock is not a CUDA pin.

### Minimal import closure

The model and loss modules import some packages only for visualisation (matplotlib,
PIL), the unused ViTCA option (torchvision, requests, PIL), or nothing at runtime
(torchio). The harness replaces exactly these with **fail-loudly import stubs**:
`torchio`, `torchvision`, `torchvision.transforms`, `torchvision.transforms.functional`,
`requests`, `matplotlib`, `matplotlib.pyplot`, `PIL`, `PIL.Image`, `PIL.ImageDraw`,
`PIL.ImageFont`.

Any call, iteration, indexing or truth test on a stub raises, and every such use is
recorded: a recorded use makes the outcome FAIL even if upstream code caught the
exception. Ordinary introspection (dunder lookups, `find_spec`) is not a use. The stubs are installed
only after numpy and torch are imported. No upstream file is patched, so there is no
patch artifact. The optional CUDA inference extension must **not** be importable, and
the harness refuses to run if it is.

## Probe recipe

The hierarchy is upstream's `train_prostate2.py` hierarchy reduced 4× in-plane only. The
z sizes, steps per level and level ratios are unchanged.

| Setting | Value (upstream value in brackets where reduced) |
|---|---|
| Octree levels and steps | 80×80×24 / 10, 40×40×12 / 10, 20×20×6 / 10, 10×10×6 / 10, 5×5×6 / 20 [320×320×24 … 20×20×6] |
| Training patches | 20×20×6, 20×20×6, none, none, none [80×80×6, 80×80×6, none …] |
| Model | `BasicNCA3DFast` backbone, separate model per level, channel_n 16, hidden 64, kernel 3, fire rate 0.5, normalization none |
| Loss and optimizer | DiceLoss + BCELoss, weights 1.0/1.0; Adam lr 1.6e-3, betas (0.9, 0.99) |
| Run | Batch 1, 100 training steps in total, seed 42, at most 4 CPU threads, explicit CPU device |
| Not used (deviations) | Learning-rate scheduler, EMA, augmentation, data loader, checkpointing, logging, evaluation loop |

The harness validates the hierarchy before building the model: integer scale factors,
each patch within its grid and within the upsampled patch of the level below, and an
unpatched coarsest level.

### Checks, in order

1. **Preflight** (a refusal here exits 3):
   - CPython 3.11 on Linux x86_64;
   - the upstream checkout is at the pinned commit with no modified or untracked files;
   - the installed package versions equal the lock, and the optional CUDA extension is
     absent;
   - every `config['…']` key read by the three upstream files on the model and loss path
     is present in the probe configuration (static AST scan, no execution; two keys read
     only on the shared-model branch are exempt);
   - the hierarchy is valid;
   - the evidence and diagnostic paths are outside both checkouts and do not exist.
   After the imports: `torch 2.14.1+cpu` with no CUDA device visible.
2. **Instantiation:** the model is built and its parameters are counted.
3. **Every training step:** logits and target have the same shape and are finite, the
   loss is a finite tensor, and the parameters are finite after the optimizer step.
4. **Step 1 in addition:** every level's NCA has finite, nonzero gradients, and the
   optimizer step changes the parameters.
5. **Overfit:** 100 steps in total, with evaluation Dice (sigmoid > 0.5, full volume)
   before and after, then a final budget check.

### Predeclared outcome (not retuned after the run)

| Outcome | Condition |
|---|---|
| **PASS** | All checks pass, the mean loss of the last 10 steps is at most 0.7 × the mean of the first 10, and the final evaluation Dice is at least 0.5 |
| **PARTIAL** | All plumbing checks pass but an overfit criterion is missed. Reported as such; no second run without new authorization |
| **FAIL** | A check, numerical guard, stub use or budget fails, fewer than 100 steps complete, the evidence holds a nonfinite value, the supervisor reports an external termination, or the exit status does not match the outcome |

### Budget and isolation (enforced by existing supervisors, not by the harness)

The probe runs on a fresh, disposable GitHub-hosted runner VM (standard runner, public
repository, so zero charge; CPU only). It never runs in an agent's container, which holds
credentials. The workflow references no repository secrets, the job token is read-only
(contents, plus actions read for the guard), and checkout does not persist credentials.
The harness repeats the time and memory checks cooperatively for reporting only.

| Bound | Enforcement |
|---|---|
| Owner trigger | `workflow_dispatch` only (no automatic trigger), and only on `main` by the repository owner. The probe files on `main` must be byte-identical to the accepted PR head given as input |
| One run, no retry | Before anything executes, the job refuses a re-run attempt, or any earlier run of this workflow that was not skipped (GitHub's own run history is the marker). A refused, failed, cancelled or interrupted run needs new authorization |
| 30 minutes | systemd `RuntimeMaxSec=1770` plus `TimeoutStopSec=30`: at most 1800 s including the kill grace. `KillMode=control-group` ends every probe process; the job checks the unit is gone before reading results |
| 4 GiB memory | systemd `MemoryMax=4G` and `MemorySwapMax=0` on cgroup v2, after `swapoff -a` and a check that swap is 0 |
| No network egress | systemd `PrivateNetwork=yes` for the probe. The network is used only in setup (checkout, upstream clone, hash-locked install) |
| No GPU | systemd `PrivateDevices=yes`: the probe sees a minimal `/dev` with no GPU or other device nodes. CPU-only torch build; `CUDA_VISIBLE_DEVICES` empty. Standard runners have no GPU |
| No credentials or private paths | systemd `DynamicUser=yes` (a transient unprivileged user), `ProtectHome=yes`, `ProtectSystem=strict`, `PrivateTmp=yes`, `NoNewPrivileges=yes`, a clean unit environment and stdin from `/dev/null` |

### Final outcome

The harness decides the outcome once (`finalize_record`), writes that record as strict
JSON, prints it, and derives its exit status from it. The workflow then runs
`octreenca_1b_cpu_probe.py verify` as the supervisor's check, treating the evidence as
untrusted data. The final outcome is PASS only with exit status 0, and PARTIAL only with
exit status 1, and only when all of these hold:

- the supervisor reports a normal exit within 1800 s;
- the evidence is a regular file (symlinks are not followed) of at most 1 MiB and strict
  JSON;
- its recorded outcome follows from its own recorded checks under the predeclared rule;
- its peak memory is within 4 GiB.

Anything else is FAIL, including missing, malformed or unknown evidence. Only
whitelisted plain fields of the evidence are printed to the public job log.

### Failure handling

- An error is recorded with its stage, exception type and a path-free category
  (`stub-used`, `guard`, `memory`, `import`, `upstream-contract`, `runtime`, `other`).
  The probe's own refusal messages are fixed strings and are recorded too. The raw
  traceback goes only to a private diagnostic file, which is never published.
- Upstream's loss calls `input()` on one error path; the harness makes `input()` raise
  instead of blocking.
- The evidence file is created exclusively with mode 0600. A nonfinite value anywhere in
  it replaces the record with a minimal FAIL record.
- The workflow classifies the termination from systemd's result as `exited`, `timeout`,
  `memory-limit`, `not-terminated` or another systemd result. Anything but `exited` is
  FAIL, also when no evidence JSON exists.

## Execution (only after acceptance; one run)

After the reviewer accepts the exact head and the owner authorizes and performs the
merge, the owner triggers the workflow once from `main` (Actions, "stage1b-cpu-probe",
Run workflow) with the accepted PR head SHA as input. The workflow then:

1. runs the one-shot guard;
2. checks out `main`, verifies the harness, lock and workflow match the accepted head,
   extracts the harness and lock with `git archive`, clones
   upstream at the pin, and installs the lock into a root-owned venv with `pip --isolated
   --require-hashes --no-deps --only-binary=:all:` and `pip check`;
3. turns swap off and prints sanitized environment facts (kernel, CPU count, memory,
   swap, systemd version, the count of host GPU nodes, Python version);
4. runs the harness once as a transient systemd service with the bounds above;
5. runs `verify` and prints the final outcome and the whitelisted summary.

The job fails unless the final outcome is PASS or PARTIAL. Harness exit status: 0 PASS,
1 PARTIAL, 2 FAIL, 3 preflight refusal.

The evidence JSON records:

- the outcome and every check;
- the per-step losses, Dice before and after, the parameter count and the median
  seconds per step;
- the peak memory and wall time;
- the versions, seed and configuration;
- the upstream commit, the reviewed BowelNCA commit, and the SHA-256 of the harness and
  of the lock;
- on failure, the stage, exception type and category.

The job log adds systemd's result, runtime and memory peak, the termination class, the
exit status and the wall time.

It records no hostnames, user names or absolute paths. The full evidence file stays on
the runner VM and is discarded with it; the whitelisted summary in the job log, and a
sanitized summary posted on issue #20, are the record. Any constraint 10 fields not covered by the JSON are recorded by hand. No
weights, logs or upstream files are committed.
