# Stage 1B-0/1B-1: OctreeNCA reference environment and CPU probe

Issue #20, D18. The review accepted the plan conditionally on 30 Nov 2026
(`PCC-BOWELNCA-STAGE1B-PROPOSAL:CONDITIONAL-ACCEPTANCE-20261130`). The project owner
approved public publication of these narrowly scoped reference locks. The owner also
authorized **one** isolated, zero-cost synthetic CPU execution, which may run only after
independent acceptance of the exact pins and of this recipe. GPU execution, dataset
acquisition and paid compute need separate authorization.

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
- **Launcher:** `scripts/proposed/run_octreenca_1b_cpu_probe.sh` (setup, run, cleanup),
  which supplies the isolation and the external limits.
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
| **FAIL** | A check, numerical guard, stub use or budget fails, fewer than 100 steps complete, the evidence holds a nonfinite value, or the launcher reports an external termination |

### Budget and isolation (enforced by the launcher, not by the harness)

`scripts/proposed/run_octreenca_1b_cpu_probe.sh` enforces the bounds at the OS level.
The harness repeats the time and memory checks cooperatively for reporting only.

| Bound | Enforcement |
|---|---|
| One run, no retry | `run` refuses if evidence or a launcher record already exists |
| 30 minutes | `timeout --kill-after=30s 30m` around the whole namespace tree |
| 4 GiB memory | A memory cgroup (v1 limit and swap limit, or v2 `memory.max` with swap 0); refuses if the limit does not read back, or if swap exists and cannot be limited |
| No network egress | A new, empty network namespace (only a down loopback); refuses if any other interface is visible. Network is used only in `setup` |
| No GPU | Refuses if a GPU device node exists; CPU-only torch build; `CUDA_VISIBLE_DEVICES` empty |
| No credentials or private mounts | New mount and PID namespaces; tmpfs over `/root`, `/home`, `/tmp`, `/var/tmp`, `/mnt`, `/media`, `/opt` and `/run`; host processes invisible; the probe tree is read-only except its output directory |
| Unprivileged | A dedicated system user with no capabilities, `no_new_privs`, `env -i` with only `PATH`, `HOME`, `TMPDIR`, locale and thread variables, and stdin from `/dev/null` |
| Zero charge | Not verifiable by a script. The operator runs it in an ephemeral, zero-charge CPU session |

The sandbox is a disposable container run as root, because namespaces and cgroups need
it. That container also holds the agent's own credentials, so isolation comes from the
namespaces, the unprivileged user and the empty environment above. If the host cannot
create them, the launcher refuses rather than running unbounded. Nothing persists except
the sanitized evidence; `cleanup` removes the probe root and user.

The launcher was exercised with a dummy payload in place of Python (not the probe): the
payload saw an empty environment, empty hidden paths, only a down loopback, no
capabilities, a read-only probe tree and stdin from `/dev/null`; a 3 second limit was
reported as `timeout`, a 64 MiB limit as `memory-limit`, and a second `run` refused.

### Failure handling

- An error is recorded with its stage, exception type and a path-free category
  (`stub-used`, `guard`, `memory`, `import`, `upstream-contract`, `runtime`, `other`).
  The probe's own refusal messages are fixed strings and are recorded too. The raw
  traceback goes only to a private diagnostic file, which is never published.
- Upstream's loss calls `input()` on one error path; the harness makes `input()` raise
  instead of blocking.
- The evidence file is created exclusively with mode 0600. A nonfinite value anywhere in
  it replaces the record with a minimal FAIL record.
- The launcher classifies the termination as `exited`, `timeout`, `memory-limit` or
  `signal`. Anything but `exited` is FAIL, also when no evidence JSON exists.

## Execution (only after acceptance; one run)

In a disposable, zero-charge CPU container, from a clean BowelNCA checkout at the
reviewed commit `$SHA`, as root inside that container (no host or device privileges):

```bash
bash scripts/proposed/run_octreenca_1b_cpu_probe.sh setup --repo "$PWD" --reviewed-commit "$SHA"
bash scripts/proposed/run_octreenca_1b_cpu_probe.sh run
# copy /srv/octprobe/out/evidence.json and launcher.json for the sanitized summary
bash scripts/proposed/run_octreenca_1b_cpu_probe.sh cleanup
```

`setup` copies the harness and lock from the reviewed commit, clones upstream at the pin,
and installs the lock into a venv with `pip --isolated --require-hashes --no-deps
--only-binary=:all:` and `pip check`, then makes the tree root-owned and read-only.
`run` executes the harness once inside the bounds above. Exit status: 0 PASS, 1 PARTIAL,
2 FAIL, 3 refusal.

The evidence JSON records:

- the outcome and every check;
- the per-step losses, Dice before and after, the parameter count and the median
  seconds per step;
- the peak memory and wall time;
- the versions, seed and configuration;
- the upstream commit, the reviewed BowelNCA commit, and the SHA-256 of the harness and
  of the lock;
- on failure, the stage, exception type and category.

`launcher.json` adds the termination class, exit status, wall time, the enforced limits,
the cgroup's peak usage and OOM-kill count.

It records no hostnames, user names or absolute paths. A sanitized summary is posted on
issue #20. Any constraint 10 fields not covered by the JSON are recorded by hand. No
weights, logs or upstream files are committed.
