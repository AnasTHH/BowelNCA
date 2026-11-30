---
project: BowelNCA
summary: Feature-augmented OctreeNCA for jejunum-ileum MRI segmentation (research, not clinical software).
state: active
health: yellow
phase: Stage 1A (Xavier environment) plus D19 synthetic-only CPU development; Stage 1B preparation
focus: D19 P8 run manifests (issue #19) in review; Stage 1B reproduction proposal now that the licensing record (D12/D17) is merged; D33 final HD95 rules (issue #15).
next:
  - Prepare and review the Stage 1B reproduction proposal under D18 (licensing record D12/D17 merged)
  - Stage 1A: review the OpenBLAS mitigation (issue #7), then one owner-approved D22 re-run (first run failed on a CPU BLAS defect; GPU correct)
  - Review D19 P8 (issue #19, the last synthetic package) and the final D33 HD95 rules (issue #15); confirm the provisional D29 strata
blockers:
  - Stage 1A is blocked: the single authorized D22 run failed its CUDA smoke test and was rolled back; OpenBLAS mitigation in review (issue #7)
  - Stage 1B also needs its reproduction proposal accepted plus separate compute and data permissions (D18)
waiting_on: Anas (Stage 1A mitigation review and administration, P8 review)
target: Stage 1B reproduction proposal, then the first valid model run
updated: 2026-11-30
updated_by: Claude (D22 run failed on a CPU OpenBLAS defect; mitigation PR in review; Anas to confirm)
---

## Where we are

Stage 0 was approved by the scientific lead on 2026-11-26, together with D24 (Stage 1 split into
1A and 1B), D25 (delegated device administration) and the Q1 to Q6 evaluation decisions (D26 to
D31). Security enforcement (gitleaks, hooks, publication allowlist, private-link checks) is merged.
D19 P1 (synthetic fixtures and canonical digest, PR #6) and P2 (validated source-label mapping, PR #12)
merged on 2026-11-29, each verified by post-merge CI on main. No model has been trained or validated, and this repository holds no MRI data, weights or results.
D19 P4 (original-grid inverse mapping, Dice and provisional HD95) merged on 2026-11-29 at `de00331`
with green post-merge CI. D19 P7 (deterministic patient-disjoint split tooling, issue #16) merged on
2026-11-30; its stratum parameters (D29) and allocation are provisional, and no real split exists.
D33 (owner-reported, 30 Nov 2026) accepts the HD95 convention and penalizes empty predictions with a
worst-case diagonal; its implementation merged on 2026-11-30 at `5adbac8`. The remaining HD95 rules
(issue #15) are implemented separately; HD95 stays provisional until then. P8 (issue #19, run manifests and an optional A/B pairing check; standalone runs need no pair) is in review and closes the synthetic tranche.
The upstream OctreeNCA repository added an MIT license at commit `0131eeb`, whose only change on top
of the Stage 0 commit is that file. The record resolving D12 and satisfying D17 ahead of the 16 Dec
deadline (`reports/license_review.md`) is merged; upstream stays a separate pinned checkout.
Health is yellow because no model run exists yet and Stage 1B still needs its proposal and permissions. The D32 amendment
(owner-reported, 28 Nov 2026) was merged on 2026-11-29 (PR #11; issue #8 closed): no separate data
steward is needed, the owner holds the restricted data role and the scientific lead approves the
audit and split. D32 does not authorize Stage 2. Stage 2 entry conditions are not yet verified: dataset rights, applicable institutional policy and practical access isolation (DATA_GOVERNANCE.md).

## Roadmap

| Stage | State | Gate |
| --- | --- | --- |
| 0 Jetson inventory and toolchain proposal | done | Approved 2026-11-26 |
| 1A Xavier environment | blocked: D21 and W2 done 2026-11-30; first D22 run failed (CPU OpenBLAS defect), mitigation in review | Review before 1B |
| 1B Upstream reproduction | planned | License record (D12/D17) merged; reproduction proposal, D18 environment, compute and data permissions |
| 2 Data audit and patient-disjoint split | planned | Owner audit and split, approved by the scientific lead (D32) |
| 3 GPU benchmark pilot | planned | Requires 1B and 2 |
| 4 to 6 Arm screen, design freeze, learning curve | planned | Scientific review, separate HPC approval |

## Key documents

- [`DEVELOPMENT_PLAN_v1.2.md`](DEVELOPMENT_PLAN_v1.2.md): authoritative specification
- [`STAGE_GATES.md`](STAGE_GATES.md): stages and sign-off gates
- [`DECISIONS.md`](DECISIONS.md): approvals and decisions log
- [`SYNTHETIC_FIXTURES.md`](SYNTHETIC_FIXTURES.md), [`LABEL_MAPPING.md`](LABEL_MAPPING.md), [`EVALUATION_MAPPING_AND_METRICS.md`](EVALUATION_MAPPING_AND_METRICS.md) (with [`HD95_MONAI_REFERENCE.md`](HD95_MONAI_REFERENCE.md)), [`SPLIT_TOOLING.md`](SPLIT_TOOLING.md), [`RUN_MANIFEST.md`](RUN_MANIFEST.md): D19 P1, P2, P4, P7 and P8 package contracts
