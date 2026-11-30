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
  evaluation at module top level. It is not in pytest's testpaths, the dev lock or CI.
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

Any call or attribute use on a stub raises and fails the probe. The stubs are installed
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

1. **Preflight:**
   - CPython 3.11 on Linux x86_64 and `torch 2.14.1+cpu`, with no CUDA device visible;
   - the upstream checkout is at the pinned commit with no modified or untracked files;
   - the evidence path is outside both checkouts and does not already exist;
   - all network sockets are blocked.
2. **Instantiation:** the model is built and its parameters are counted.
3. **Step 1:**
   - the forward pass and the loss are finite;
   - every level's NCA has finite, nonzero gradients;
   - the optimizer step changes the parameters.
4. **Overfit:** 100 steps in total, with evaluation Dice (sigmoid > 0.5, full volume)
   before and after.

### Predeclared outcome (not retuned after the run)

| Outcome | Condition |
|---|---|
| **PASS** | All checks pass, the mean loss of the last 10 steps is at most 0.7 × the mean of the first 10, and the final evaluation Dice is at least 0.5 |
| **PARTIAL** | All plumbing checks pass but an overfit criterion is missed. Reported as such; no second run without new authorization |
| **FAIL** | A check, numerical guard, stub use or budget fails |

### Budget (the run stops when any limit is hit)

- One ephemeral, zero-charge CPU session.
- At most 30 minutes from preflight to evidence.
- At most 4 GiB peak resident memory.
- No GPU and no paid usage.
- Nothing persists except the sanitized evidence record.

## Execution (only after acceptance; one run)

```bash
# isolated, ephemeral environment; nothing installed system-wide
git clone https://github.com/MECLabTUDA/OctreeNCA.git "$WORK/octreenca"
git -C "$WORK/octreenca" checkout --detach 0131eeb7282dd07651a59f336deaeddfbb1b53b7
python3.11 -m venv "$WORK/venv"
"$WORK/venv/bin/pip" install --require-hashes --no-deps --only-binary=:all: \
    -r env/reference/requirements-octreenca-1b.lock
"$WORK/venv/bin/pip" check
"$WORK/venv/bin/python" -I tests/reference/octreenca_1b_cpu_probe.py \
    --upstream "$WORK/octreenca" --out "$WORK/octreenca-1b-cpu-probe.json"
```

`$WORK` is a scratch directory outside this repository. The evidence JSON records:

- the outcome and every check;
- the per-step losses, Dice before and after, the parameter count and the median
  seconds per step;
- the peak memory and wall time;
- the versions, seed and configuration;
- the upstream commit, and the SHA-256 of the harness and of the lock.

It records no hostnames, user names or absolute paths. A sanitized summary is posted on
issue #20. Any constraint 10 fields not covered by the JSON are recorded by hand. No
weights, logs or upstream files are committed.
