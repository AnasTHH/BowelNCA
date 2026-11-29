---
project: BowelNCA
summary: Feature-augmented OctreeNCA for jejunum-ileum MRI segmentation (research, not clinical software).
state: active
health: yellow
phase: Stage 1A (Xavier environment) plus D19 synthetic-only CPU development
focus: Start D19 package P1 on synthetic data while the human administrator prepares Stage 1A manually.
next:
  - Begin D19 P1 (synthetic, CPU-only) now that the approval record is merged
  - Human administrator completes Stage 1A and publishes the redacted reports/stage_1a.md
  - Settle the OctreeNCA licensing decision (D17) before Stage 1B
blockers:
  - Stage 1B upstream reproduction is blocked on the OctreeNCA license decision (D17, deadline 2026-12-16)
waiting_on: Anas (Stage 1A administration, license decision)
target: 2026-12-16 OctreeNCA licensing decision deadline (D17)
updated: 2026-11-29
updated_by: Claude (first draft from repository docs; Anas to confirm)
---

## Where we are

Stage 0 was approved by the scientific lead on 2026-11-26, together with D24 (Stage 1 split into
1A and 1B), D25 (delegated device administration) and the Q1 to Q6 evaluation decisions (D26 to
D31). Security enforcement (gitleaks, hooks, publication allowlist, private-link checks) is merged.
No model has been trained or validated, and this repository holds no MRI data, weights or results.
Health is yellow only because the D17 licensing deadline gates Stage 1B.

## Roadmap

| Stage | State | Gate |
| --- | --- | --- |
| 0 Jetson inventory and toolchain proposal | done | Approved 2026-11-26 |
| 1A Xavier environment | in progress (manual, human administrator) | Review before 1B |
| 1B Upstream reproduction | planned | License status (D12/D17), D18 environment |
| 2 Data audit and patient-disjoint split | planned | Data steward and scientific lead review |
| 3 GPU benchmark pilot | planned | Requires 1B and 2 |
| 4 to 6 Arm screen, design freeze, learning curve | planned | Scientific review, separate HPC approval |

## Key documents

- [`DEVELOPMENT_PLAN_v1.2.md`](DEVELOPMENT_PLAN_v1.2.md): authoritative specification
- [`STAGE_GATES.md`](STAGE_GATES.md): stages and sign-off gates
- [`DECISIONS.md`](DECISIONS.md): approvals and decisions log
- [`SYNTHETIC_FIXTURES.md`](SYNTHETIC_FIXTURES.md), [`LABEL_MAPPING.md`](LABEL_MAPPING.md): D19 P1 and P2 package contracts

## In review

- D19 P2, validated source-label mapping (issue #10): synthetic-only, CPU-only; awaiting independent review and owner merge
