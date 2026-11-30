# Stage 1A - Xavier environment report

**Date (UTC):** 2026-11-30
**Device owner/reviewer:** Dr. Iyad Naim
**Engineer:** Claude Code (lead implementation agent), for Anas
**Git commit:** core run at `b8615170ca78b298b59642b00b051f77daf4b410` (PR #25 merge); D22 record merged as `f0e5862` (PR #26)
**Plan version:** `docs/DEVELOPMENT_PLAN_v1.2.md`
**Status:** **Draft for review.** The core environment (D22) passed. The optional scientific environment (D23) is **deferred by the owner** and not executed. This report does not close Stage 1A; closure needs the reviewer gate in `docs/STAGE_GATES.md`.

All device facts below are owner/agent-reported from a supervised session and sanitized. Raw records, console logs and diagnostics stay private on the device and are not published. The reviewer verified source, Git object identities and CI, not the hardware execution.

## 0. Summary for the reviewer

| Gate item (`docs/STAGE_GATES.md`, 1A) | State | Evidence |
|---|---|---|
| Stage 0 acceptance | Done (D14, 26 Nov 2026) | `reports/stage_0.md`, `docs/DECISIONS.md` |
| D21 account separation | **Done** 30 Nov 2026, with a recorded execution exception (section 4) | Issue #7 D21 record; `docs/DECISIONS.md` D21 |
| W2 separated-layout workspace check | **Passed**: 0 FAIL, 0 WARN, with and without `--write-test`; re-run before each D22 run with the same result | Section 1 |
| Core environment record, bounded CUDA smoke test | **Passed** under `D22-2026-11-30-ANR`: record ends `result: pass`, 33 of 33 smoke checks | Sections 2 and 3 |
| Optional scientific environment record | **Deferred by the owner** (30 Nov 2026); D23 not executed | Section 5 |
| Redacted `reports/stage_1a.md` | This document | |

## 1. Workspace (W2)

- Layout: workspace root on the NVMe `/data` filesystem, administrator-owned, mode 750, research group. `datasets` is administrator-owned 750 (read-only to the research account). The eight execution subdirectories are research-owned 700.
- `scripts/verify_workspace.sh --layout separated`: 0 FAIL, 0 WARN.
- `--layout separated --write-test`: 0 FAIL, 0 WARN. A 1 MiB write was fsynced, verified and removed.
- W2 was repeated before both D22 runs with the same result.
- The workspace and venvs are on the NVMe. This does not claim that nothing project-related exists on the eMMC root.

## 2. Core environment (D22)

### 2.1 Runs

| Reference | Commit | Outcome |
|---|---|---|
| `D22-2026-11-30-AN` | `4d88027` (PR #22 merge) | **Failed and rolled back.** Install steps passed; the smoke test reported a NaN matmul error. No venv and no passing core record remained; private diagnostics are kept on the device. Reference consumed |
| `D22-2026-11-30-ANR` | `b861517` (PR #25 merge) | **Passed.** Reference consumed |

Each run followed the same preflight: a clean checkout detached at the exact merge commit, all ten installer-input hashes compared against the reviewed table (not regenerated on the device), W2, and `install_xavier_env.sh --stage core --check-only`. Each was a single attempt by the non-sudo research account in a detached terminal session, with no retries, dependency changes, power-mode or clock changes.

### 2.2 Environment record (sanitized, `D22-2026-11-30-ANR`)

```
stage: core
approval_core: D22-2026-11-30-ANR
reviewed_commit: b8615170ca78b298b59642b00b051f77daf4b410
l4t: R35 (release), REVISION: 6.4
torch_wheel_sha256: 5112e2ef5051f1003ae2ffb545ae596377df66979d62a954d774f18009064dbe
lock_sha256: e66e9c1a5ff5ca56186924d81daf6fd8233e501a1e57b8bb58ebcaf1618dacf1  requirements-xavier-bootstrap.lock
lock_sha256: 2fd9e9ef24445c76476ac2f2c27241d6560b18d7925e998fe8c0f631e1163499  requirements-xavier-core.lock
lock_sha256: 66fe5010388bf875245ea84de316b6662fe751036f503f4a88906a5ed8f2863d  requirements-xavier-sci.lock
installed: filelock 3.16.1, fsspec 2025.3.0, Jinja2 3.1.6, MarkupSafe 2.1.5, mpmath 1.3.0, networkx 3.1,
           numpy 1.24.4, pip 24.3.1, setuptools 44.0.0, sympy 1.13.3, typing_extensions 4.13.2,
           torch 2.1.0a0+41361538.nv23.06 (local wheel, SHA-256 above)
result: pass
```

The wheel SHA-256 was verified before installation, every install was hash-locked, `pip check` was clean, and `verify_installed_versions.py` passed (11 packages). The venv is `xavier-jp516-py38-torch21-core-v1` (636 MiB on `/data`). After the run the root filesystem had 4.6 GB free and `/data` 363 GB free.

## 3. CUDA and CPU smoke results (`D22-2026-11-30-ANR`)

| Item | Result |
|---|---|
| Python / torch / CUDA build / cuDNN | 3.8.10 / 2.1.0a0+41361538.nv23.06 / 11.4 / 8600 |
| Device / compute capability | Xavier / 7.2 |
| `OPENBLAS_CORETYPE` (checked before BLAS loads) | `CORTEXA57` |
| Input and float64 reference finite; 6 `math.fsum` anchors | Yes; worst anchor error 6.8e-13 |
| CPU float32 GEMM into NaN-filled output, 3 repetitions | 0 non-finite; max abs error 8.94e-4 against float64 (rtol 1e-3, atol 1e-2) |
| CPU float64 GEMM into NaN-filled output, 3 repetitions | 0 non-finite; max abs error 0.0 |
| GPU float32 GEMM against float64 reference | 0 non-finite; max abs error 1.53e-3 (rtol 1e-3, atol 1e-2) |
| 256 MiB GPU allocation | Readback correct; peak 272.1 MiB of 14886.7 MiB |

The GPU matmul took 5.6 s including first-use initialization. It is not a benchmark and supports no performance claim.

## 4. Deviations and findings

1. **Execution by the agent under owner supervision (D21, D22).** The plan wording has the administrator run Stage 1A manually. The owner authorized Claude in writing to run non-privileged steps over the owner's own SSH session. Every password was typed only by the owner, and every sudo step ran in the owner's authenticated terminal or was pasted by the owner. Claude never handled a credential. This is recorded in `docs/DECISIONS.md` (D21 execution note, D22 limited delegation). No standing device access was granted.
2. **Host defect in the system OpenBLAS (first D22 run).** The NVIDIA wheel links the system OpenBLAS 0.3.8 (Ubuntu 20.04, `openblas-pthread`). On the Carmel cores it auto-selects a generic `armv8` GEMM kernel that does not ignore the output buffer when beta = 0, so earlier contents (including NaN) leak into results. Owner-approved bounded diagnostics in a throwaway venv (deleted afterwards, no sudo) showed the GPU path correct and NumPy's bundled OpenBLAS correct. The reviewed mitigation (PR #25) exports `OPENBLAS_CORETYPE=CORTEXA57` from the venv activation hook, and the smoke test now validates CPU GEMM and the GPU result against an anchored float64 reference. Details and limits: `docs/XAVIER_ENVIRONMENT.md` section 6.1.
   - **Limits:** the variable must be set before NumPy or torch load OpenBLAS, so start a fresh process after activation. `deactivate` does not unset it; use a dedicated fresh shell for research runs. Code outside the venv hook is not covered. Only GEMM was validated, not every BLAS routine, and this is no evidence of training correctness. The system library is unchanged; replacing it would need a separate privileged decision.
3. **Hardware groups.** The research account keeps the device's default hardware and desktop groups (video and render for the GPU, plus audio, i2c, gpio, gdm and weston-launch). The D21 check reported none as root-equivalent; this is an owner/agent-reported assessment, not a review of effective device, ACL or service permissions. The owner accepted them for the bounded D22 test only. **They must be reassessed before any real-data access.**

## 5. Not done in Stage 1A

- **D23** (scientific environment, `--stage sci`, import checks): **deferred by the owner on 30 Nov 2026** under the optional gate item. It runs only when an approved Xavier task needs the scientific dependencies, under its own execution reference and a separate supervised non-sudo authorization. Stage 1B CPU reference work does not need it or the Xavier.
- No upstream OctreeNCA code was run on the Xavier, no real data was transferred, and no training, benchmark, `jetson_clocks` or power-mode change took place.

## 6. Requested decisions

1. Review of this report against the Stage 1A gate. Stage 1A stays open until that review.
2. Scientific lead acknowledgment of the Stage 1A disposition, including the owner's D23 deferral.
3. The plan for the hardware-group reassessment ahead of Stage 2: one bounded least-privilege review by the human administrator in a private session, keeping video and render only where CUDA needs them, followed by a fresh login, W2 and, if separately authorized, a GPU smoke check.
