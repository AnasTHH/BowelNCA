# Stage 1B-1 experimental report: synthetic CPU probe of the licensed upstream OctreeNCA

**Result: PASS, accepted by the project owner on 30 Nov 2026, with the memory-enforcement
limitation below explicitly recorded.** Work order: issue #20 (D18). Recipe and predeclared
criteria: [`docs/STAGE_1B_CPU_PROBE.md`](../docs/STAGE_1B_CPU_PROBE.md), reviewed in PR #24
(final review at `5a75e0e`, carried forward to `affde45`) before execution. This is a stage
sub-report, not the Stage 1B report: Stage 1B still needs CUDA evidence and either the prostate
reproduction or an approved exception.

## Question

Does the licensed upstream `OctreeNCA3DPatch2` model, with its Dice+BCE loss path, run and learn
end to end on CPU from a minimal hash-locked dependency set, without the heavy upstream import
closure?

## Method (as predeclared; nothing retuned)

- **Code:** upstream OctreeNCA at `0131eeb7282dd07651a59f336deaeddfbb1b53b7` (MIT), separate
  checkout, unmodified. Harness `tests/reference/octreenca_1b_cpu_probe.py`. Visualisation, ViTCA,
  download and torchio imports replaced by fail-loudly stubs.
- **Data:** one synthetic phantom generated in memory (a bright ellipsoid plus a tube on a dim
  noisy background, seed 42). No dataset or split.
- **Configuration:** upstream `train_prostate2.py` hierarchy reduced 4× in-plane (80×80×24 to
  5×5×6, steps 10/10/10/10/20, patches 20×20×6 on the two finest levels). `BasicNCA3DFast`,
  channel_n 16, hidden 64, fire rate 0.5. DiceLoss + BCELoss 1:1. Adam lr 1.6e-3, betas
  (0.9, 0.99). Batch 1, 100 steps, seed 42.
- **Criteria:**
  - **PASS:** all plumbing checks pass, last-10/first-10 mean loss is at most 0.7, and the final
    full-volume Dice (sigmoid > 0.5) is at least 0.5.
  - **PARTIAL:** an overfit criterion is missed.
  - **FAIL:** anything else.
- **Execution:** one manual dispatch of `.github/workflows/stage1b-cpu-probe.yml`.
  - Where it ran: a fresh standard GitHub-hosted `ubuntu-24.04` runner, at zero charge (public
    repository).
  - Isolation: a transient systemd service with `DynamicUser`, `PrivateNetwork`,
    `PrivateDevices`, `ProtectHome`, `ProtectSystem=strict`, `PrivateTmp` and
    `NoNewPrivileges`.
  - Requested limits: `MemoryMax=4G` and `MemorySwapMax=0` (swap off on the VM), plus a 1800 s
    hard limit.
  - The supervisor's `verify` step checked consistency between the evidence file, the exit
    status and the termination.

## Results

Run: [stage1b-cpu-probe #1](https://github.com/AnasTHH/BowelNCA/actions/runs/46401656610),
30 Nov 2026, from `main` at `acdad0a` (probe files byte-identical to the accepted head `affde45`).
It was attempt 1, and the one-shot guard passed. The run will not be repeated.

| Measure | Value | Criterion |
|---|---|---|
| Final outcome (claimed, exit status, termination) | PASS (PASS, 0, exited normally) | n/a |
| Steps completed | 100 / 100 | 100 |
| Plumbing checks | 8 / 8 true; 0 stub uses | all |
| Mean loss, first 10 → last 10 steps | 1.5421 → 0.2284 (ratio **0.148**) | ≤ 0.7 |
| Evaluation Dice, start → end | 0.000 → **0.969** | ≥ 0.5 |
| Parameters | 17,600 (five separate level models) | n/a |
| Median time per step / harness wall time | 0.063 s / 9.5 s | ≤ 1800 s |
| Peak RSS (harness `getrusage`) | 0.59 GiB (637,415,424 bytes) | ≤ 4 GiB |

### Constraint 10 record

| Item | Value |
|---|---|
| Source commits | BowelNCA `acdad0a8c75e47cb0e355925bbe363bca392fa5a`; upstream `0131eeb7282dd07651a59f336deaeddfbb1b53b7` |
| Hashes | harness SHA-256 `d1e5ff5af0cb9ba5301e26782c118a29b38d0345b438110483b07a676507b1a7`; lock SHA-256 `b11729a2cf41ef0e40696bf53a814fed3d946ffa3059c70c33672402c2e3566d` |
| Dataset / split | synthetic in-memory phantom only; none |
| Seed | 42 |
| Hardware | standard hosted runner: x86_64, 4 vCPU (4 torch threads), 16 GB RAM, swap off, no GPU |
| Versions | CPython 3.11.18; torch 2.14.1+cpu, numpy 1.24.4, scipy 1.15.3, einops 0.8.1 (13-package hash-checked lock, `pip check` passed); systemd 255 |
| Steps, memory, wall clock | 100 steps; 0.59 GiB peak RSS; 9.5 s harness, 10.1 s service runtime |
| Full configuration | the recipe document and harness at the commits above |

## Limitation recorded with the acceptance: memory enforcement not evidenced

systemd reported `Memory peak: 948.0K` for the probe unit, while the harness measured 0.59 GiB
peak RSS. The two figures are inconsistent, so the unit's memory accounting did not observe the
probe as intended. This run therefore provides **no evidence that the 4 GiB `MemoryMax` limit was
enforced**. The bound was never approached by the probe's own measurement, so the numerical result
is unaffected. The network, device, user and time isolation do not depend on this accounting.
Before any later run relies on a systemd memory limit, it must first demonstrate enforcement
(for example, by reading the unit's effective `memory.max` and `memory.current` while it runs).
No rerun or infrastructure change was made to investigate this.

## Interpretation

- **Established:** the upstream model and loss path import with a minimal closure (4 direct
  pins), instantiate from the probe configuration, and produce finite outputs and gradients at all
  five octree levels. They overfit a single synthetic volume quickly (Dice 0.97 in 100 steps) on
  CPU. The pinned upstream code can therefore serve the image-only baseline without vendoring and
  without the heavy dependency stack.
- **Not established:**
  - full-size behaviour (320×320 in-plane);
  - CUDA numerics, memory or speed;
  - the published prostate result;
  - generalisation to unseen volumes;
  - anything about jejunum-ileum MRI.

  A single overfit volume is a plumbing and optimisation check, not a performance estimate.

## Next gates (unchanged by this result)

- **Synthetic GPU validation:** proposed separately on issue #20. It needs host confirmation and
  compute authorization.
- **Prostate reproduction:** stays pending Dr. Iyad's scientific decision on tolerance or an
  approved exception (D18).
- **Real-data work:** stays gated by Stage 2 (D32, `docs/DATA_GOVERNANCE.md`).
