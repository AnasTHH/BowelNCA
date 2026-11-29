---
project: BowelNCA
summary: Feature-augmented OctreeNCA for jejunum-ileum MRI segmentation (research, not clinical software).
state: active
health: yellow
phase: Stage 1A (Xavier environment) plus D19 synthetic-only CPU development
focus: D19 synthetic-only, CPU-only development: P1, P2 and the D32 amendment merged; P4 (inverse mapping and metrics, D28, issue #13) is in review.
next:
  - Review P4 (issue #13) and obtain the scientific lead's decision on the provisional HD95 surface convention (D27)
  - Human administrator completes Stage 1A and publishes the redacted reports/stage_1a.md
  - Settle the OctreeNCA licensing decision (D17) before Stage 1B
blockers:
  - Stage 1B upstream reproduction is blocked on the OctreeNCA license decision (D17, deadline 2026-12-16)
waiting_on: Anas (Stage 1A administration, license decision)
target: 2026-12-16 OctreeNCA licensing decision deadline (D17)
updated: 2026-11-29
updated_by: Claude (D32 merged, issue #8 closed; P4 in review; Anas to confirm)
---

## Where we are

Stage 0 was approved by the scientific lead on 2026-11-26, together with D24 (Stage 1 split into
1A and 1B), D25 (delegated device administration) and the Q1 to Q6 evaluation decisions (D26 to
D31). Security enforcement (gitleaks, hooks, publication allowlist, private-link checks) is merged.
D19 P1 (synthetic fixtures and canonical digest, PR #6) and P2 (validated source-label mapping, PR #12)
merged on 2026-11-29, each verified by post-merge CI on main. No model has been trained or validated, and this repository holds no MRI data, weights or results.
D19 P4 (original-grid inverse mapping, Dice and provisional HD95, issue #13) is in review and not
merged; its HD95 boundary-surface convention is provisional until the scientific lead agrees (D27).
Health is yellow only because the D17 licensing deadline gates Stage 1B. The D32 amendment
(owner-reported, 28 Nov 2026) was merged on 2026-11-29 (PR #11; issue #8 closed): no separate data
steward is needed, the owner holds the restricted data role and the scientific lead approves the
audit and split. D32 does not authorize Stage 2. Stage 2 entry conditions are not yet verified:
dataset rights, applicable institutional policy and practical access isolation (DATA_GOVERNANCE.md).

## Roadmap

| Stage | State | Gate |
| --- | --- | --- |
| 0 Jetson inventory and toolchain proposal | done | Approved 2026-11-26 |
| 1A Xavier environment | in progress (manual, human administrator) | Review before 1B |
| 1B Upstream reproduction | planned | License status (D12/D17), D18 environment |
| 2 Data audit and patient-disjoint split | planned | Owner audit and split, approved by the scientific lead (D32) |
| 3 GPU benchmark pilot | planned | Requires 1B and 2 |
| 4 to 6 Arm screen, design freeze, learning curve | planned | Scientific review, separate HPC approval |

## Key documents

- [`DEVELOPMENT_PLAN_v1.2.md`](DEVELOPMENT_PLAN_v1.2.md): authoritative specification
- [`STAGE_GATES.md`](STAGE_GATES.md): stages and sign-off gates
- [`DECISIONS.md`](DECISIONS.md): approvals and decisions log
- [`SYNTHETIC_FIXTURES.md`](SYNTHETIC_FIXTURES.md), [`LABEL_MAPPING.md`](LABEL_MAPPING.md): D19 P1 and P2 package contracts
