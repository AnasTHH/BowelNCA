# Engineering stages, pull requests and sign-off gates

Stage 0 was approved by Dr. Iyad on 26 Nov 2026 (20:16 UTC). Stage 1 is split into **1A** (Xavier environment) and **1B** (upstream reproduction), approved as D24 on 26 Nov 2026 (20:16 UTC). **Current authorization:** manual Stage 1A preparation by the human administrator is permitted within the recorded approvals (D21 to D23, D25) and the runbook constraints; agents have no device access. D19 (synthetic-only, CPU-only parallel development) is approved (26 Nov 2026 (21:53 UTC)); it does not authorize real MRI access, upstream reproduction, GPU training, paid compute or privileged execution. D32 (reported by the project owner on 28 Nov 2026) assigns the Stage 2 restricted data role to the project owner instead of a separate data steward; it authorizes no real-data access. The stages below define sequencing, not blanket spending authorization.

| Stage | Suggested issue / branch | Exit evidence | Gate |
|---|---|---|---|
| 0 | `stage0/jetson-env` | Redacted inventory, pinned toolchain proposal, license investigation, `reports/stage_0.md` | Dr. Iyad reviews any changes before installation |
| 1A | `stage1a/xavier-env` | Separated-layout workspace check (W2), core environment record and bounded CUDA smoke test (`result: pass`), optional scientific environment record, redacted `reports/stage_1a.md` | Stage 0 acceptance; D21 done; recorded D22/D23 references; review before Stage 1B on the Xavier |
| 1B | `stage1b/octree-repro` | CUDA forward/backward and overfit check, upstream prostate reproduction or approved exception, timings, in the environment chosen under D18 | License status (D12/D17): resolved for upstream-owned code at the pinned commit `0131eeb` once the licensing record (`reports/license_review.md`, issue #20) is accepted and merged; an accepted Stage 1B reproduction proposal on that pin; D18 environment; separate GPU/compute and data permissions; review before data training |
| 2 | `stage2/data-audit` | Reproducible duplicate audit that re-derives the reported findings, patient-disjoint split, QC overlays, hashes and transfer ACL (identifiers, manifests and restricted hashes in private storage only, D31) | Project owner performs the restricted data role; Dr. Iyad reviews and approves the audit and split (D32) |
| 3 | `stage3/benchmark` | 200-step measured GPU pilot, memory/run-time matrix, cost estimate | Requires Stages 1B and 2 complete; permission for Stage 4; 24-hour stop limit |
| 4 | `stage4/arm-screen` | A/B/D n=20 one-seed results on Selection30, per-case output | Scientific review |
| 5 | `stage5/design-freeze` | Signed design freeze, source/version/checkpoint hashes | Lock before learning curve |
| 6 | `stage6/learning-curve` | 20/30/40 validation10 results; UoN request estimate | Separate HPC approval |
| HPC | Future authorization | Frozen confirmatory matrix, repeated seeds, nnU20/40, single held-out test | New budget + test-unlock sign-off |

PR checklist: issue linked, plan version noted, config/code hashes, tests performed, logs redacted, data permissions respected, numerical outputs identified as actual or illustrative, scientific impact explained. Never self-merge a scientifically consequential stage PR.
