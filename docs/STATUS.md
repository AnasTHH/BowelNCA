---
project: BowelNCA
summary: Feature-augmented OctreeNCA for jejunum-ileum MRI segmentation (research, not clinical software).
state: active
health: yellow
phase: Stage 1A report merged (awaiting scientific acknowledgment); Stage 1B (CPU probe passed, synthetic GPU validation proposed)
focus: Stage 1B synthetic GPU validation recipe (issue #20); Stage 2 audit and split preparation; shortest path to the image-only bowel baseline; D33 final HD95 rules (issue #15).
next:
  - Stage 1B: review the synthetic GPU validation recipe and cu126 lock (issue #20); confirm a GPU host (institutional first, USD 5 cloud fallback) and one-session authorization
  - Stage 1A: Dr. Iyad's acknowledgment of the merged Stage 1A report (`reports/stage_1a.md`; issue #7 stays open); D23 deferred
  - Final D33 HD95 rules (issue #15); confirm the provisional D29 strata
blockers:
  - Before any real-data access: reassess the research account's extra hardware groups (accepted for the bounded D22 test only)
  - Stage 1B GPU phases need a confirmed GPU host, compute caps and dataset authorization (D18); the scientific lead decides the reproduction tolerance and any feasibility-first exception
waiting_on: Anas (GPU host and compute authorization, data decisions); scientific lead (Stage 1A acknowledgment; prostate reproduction tolerance or exception)
target: image-only OctreeNCA bowel baseline (synthetic GPU validation next)
updated: 2026-11-30
updated_by: Claude (Stage 1B GPU validation recipe prepared, not executed; Anas to confirm)
---

## Where we are

Stage 0 was approved by the scientific lead on 2026-11-26, together with D24 (Stage 1 split into
1A and 1B), D25 (delegated device administration) and the Q1 to Q6 evaluation decisions (D26 to
D31). Security enforcement (gitleaks, hooks, publication allowlist, private-link checks) is merged.
D19 P1 (synthetic fixtures and canonical digest, PR #6) and P2 (validated source-label mapping, PR #12)
merged on 2026-11-29, each verified by post-merge CI on main. This repository holds no MRI data, weights or real-data results.
D19 P4 (original-grid inverse mapping, Dice and provisional HD95) merged on 2026-11-29 at `de00331`
with green post-merge CI. D19 P7 (deterministic patient-disjoint split tooling, issue #16) merged on
2026-11-30; its stratum parameters (D29) and allocation are provisional, and no real split exists.
D33 (owner-reported, 30 Nov 2026) accepts the HD95 convention and penalizes empty predictions with a
worst-case diagonal; its implementation merged on 2026-11-30 at `5adbac8`. The remaining HD95 rules
(issue #15) are implemented separately; HD95 stays provisional until then. P8 (issue #19, run manifests and an optional A/B pairing check; standalone runs need no pair) merged on 2026-11-30 and closes the synthetic tranche.
The upstream OctreeNCA repository added an MIT license at commit `0131eeb`, whose only change on top
of the Stage 0 commit is that file. D12 is resolved and D17 satisfied (PR #21, merged 2026-11-30 at `aa214ac`);
upstream stays a separate pinned checkout. The first OctreeNCA model run passed on 2026-11-30: the single synthetic CPU probe (PR #24, `reports/stage_1b_cpu_probe.md`) reached Dice 0.97 and loss ratio 0.15 in 100 steps;
accepted by Anas as PASS with 4 GiB memory enforcement recorded as not evidenced. Plumbing evidence only: not CUDA, reproduction or bowel feasibility.
Health is yellow because the Stage 1A report awaits scientific acknowledgment and the Stage 1B GPU phases still need a host and permissions. The D32 amendment
(owner-reported, 28 Nov 2026) was merged on 2026-11-29 (PR #11; issue #8 closed): no separate data
steward is needed, the owner holds the restricted data role and the scientific lead approves the
audit and split. D32 does not authorize Stage 2. Stage 2 entry conditions are not yet verified: dataset rights, applicable institutional policy and practical access isolation (DATA_GOVERNANCE.md).

## Roadmap

| Stage | State | Gate |
| --- | --- | --- |
| 0 Jetson inventory and toolchain proposal | done | Approved 2026-11-26 |
| 1A Xavier environment | report merged 2026-11-30 (PR #27): D21, W2 and D22 core environment done (OpenBLAS kernel override); issue #7 open pending Dr. Iyad's acknowledgment; D23 deferred; hardware-group review before real data | Review before 1B |
| 1B Upstream reproduction | in progress: synthetic CPU probe PASS 2026-11-30; synthetic GPU validation recipe in review | D12/D17 done; GPU host, compute caps, dataset authorization; reproduction tolerance or approved exception |
| 2 Data audit and patient-disjoint split | preparing (issue #29): synthetic audit tooling (S2-1) merged 2026-11-30 (PR #31); synthetic split and transfer-manifest tooling (S2-2) in review; no data acquired | S2-0 stop conditions; patient-identity source; owner audit and split, approved by the scientific lead (D32) |
| 3 GPU benchmark pilot | planned | Requires 1B and 2 |
| 4 to 6 Arm screen, design freeze, learning curve | planned | Scientific review, separate HPC approval |

## Key documents

- [`DEVELOPMENT_PLAN_v1.2.md`](DEVELOPMENT_PLAN_v1.2.md): authoritative specification
- [`STAGE_GATES.md`](STAGE_GATES.md): stages and sign-off gates
- [`DECISIONS.md`](DECISIONS.md): approvals and decisions log
- [`SYNTHETIC_FIXTURES.md`](SYNTHETIC_FIXTURES.md), [`LABEL_MAPPING.md`](LABEL_MAPPING.md), [`EVALUATION_MAPPING_AND_METRICS.md`](EVALUATION_MAPPING_AND_METRICS.md) (with [`HD95_MONAI_REFERENCE.md`](HD95_MONAI_REFERENCE.md)), [`SPLIT_TOOLING.md`](SPLIT_TOOLING.md), [`RUN_MANIFEST.md`](RUN_MANIFEST.md): D19 P1, P2, P4, P7 and P8 package contracts
- [`DATASET_AUDIT.md`](DATASET_AUDIT.md), [`STAGE2_SPLIT_AND_TRANSFER.md`](STAGE2_SPLIT_AND_TRANSFER.md): Stage 2 audit (S2-1) and provisional real-split and transfer-manifest tooling (S2-2), synthetic only
