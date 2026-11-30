# OctreeNCA upstream license review (D12, D17)

**Status: licensed-upstream route accepted for review in issue #20** (proposal accepted on
30 Nov 2026, `PCC-BOWELNCA-LICENSE-PROPOSAL:APPROVED-20261130`). The resolution takes effect when
this decision record is accepted and merged. This is not legal advice and not a blanket grant over
third-party assets.

Work order: issue #20 (`PCC-BOWELNCA-LICENSE-RESOLUTION:20261130`). Earlier history:
[`docs/UPSTREAM_LICENSE_REVIEW.md`](../docs/UPSTREAM_LICENSE_REVIEW.md) (Stage 0, 25 Nov 2026).

## Evidence (checked 30 Nov 2026)

The check used a blobless bare clone kept outside this repository. Only Git object metadata (refs,
commit headers, tree listings and blob hashes) and the `LICENSE` blob were read. **No upstream
implementation source was opened.** No private correspondence is relied on, quoted or published.

| Item | Value |
|---|---|
| Upstream repository | https://github.com/MECLabTUDA/OctreeNCA (official implementation of arXiv:2508.06993) |
| Default branch and refs (`git ls-remote`) | `HEAD` = `refs/heads/master` = `0131eeb7282dd07651a59f336deaeddfbb1b53b7` (only branch) |
| Licensed commit | `0131eeb7282dd07651a59f336deaeddfbb1b53b7`, "Add MIT License to the project", 2026-11-27, signed web commit |
| Its parent | `70f774232305b76330a75edef9fddda8ec960cab` ("init", 2025-08-13), the commit inspected in Stage 0 |
| Change between the two (`git diff --raw`) | Exactly one: `A LICENSE`, mode 100644, blob `c3bd9846c7e1842c75dc78d671c921f839d3c4f5` |
| Tree coverage | Tree `dce1a36948c069a040ef783b185a988d0f321902`: 223 entries against 222 at the parent. All 222 earlier paths keep identical blob hashes |
| Implementation paths named in Plan v1.2 section 5.1 | `src/models/Model_OctreeNCA_3d_patching2.py` and `train_prostate2.py` are present and unchanged |
| LICENSE text | Standard MIT License text, copyright line `Copyright (c) 2026 Nick Lemke` |
| GitHub repository license metadata | SPDX `MIT`, confirmed by the independent reviewer in issue #20; not reachable from the agent environment |
| Other license, notice or packaging files | None in the tree (no NOTICE, COPYING, `setup.py`, `pyproject.toml` or requirements file) |

Reproduce the metadata checks without reading implementation source:

```bash
git clone --bare --filter=blob:none https://github.com/MECLabTUDA/OctreeNCA.git octreenca.git
cd octreenca.git
git ls-remote origin
git log --format='%H %P %s' --all
git diff --raw 70f774232305b76330a75edef9fddda8ec960cab 0131eeb7282dd07651a59f336deaeddfbb1b53b7
git ls-tree 0131eeb7282dd07651a59f336deaeddfbb1b53b7 LICENSE
git cat-file -p c3bd9846c7e1842c75dc78d671c921f839d3c4f5
```

The licensed revision is therefore byte-for-byte the implementation identified in Stage 0, plus the
`LICENSE` file. The license covers the implementation intended for reproduction.

## Resolution

- **D12** (upstream code licensing and redistribution): resolved for upstream-owned code at the
  pinned commit `0131eeb`. MIT permits use, modification and redistribution provided the copyright
  notice and permission notice are retained.
- **D17** (16 Dec 2026 decision deadline): satisfied ahead of the deadline by a public license. The
  clean-room fallback is not needed. The deadline stays in the record as history.
- **Clean-room restriction:** lifted for this pinned licensed route once this record is accepted.

## Operating rules (unchanged by this record)

- Upstream stays a **separate pinned checkout** of `0131eeb`, outside this repository
  (`OctreeNCA/`, `upstream/` and `third_party/` stay git-ignored). No upstream code is copied or
  vendored into BowelNCA by this change.
- Copying or adapting upstream code into this repository needs its own reviewed PR that adds the
  MIT copyright and permission notice (for example a `THIRD_PARTY_NOTICES.md`) and updates the
  publication allowlist, `SECURITY.md` and `CLAUDE.md` constraint 9 at that time.
- Every run built on upstream records the upstream commit `0131eeb` (`CLAUDE.md` constraint 10).

## Notice and attribution obligations

When any upstream code, or a substantial portion of it, is redistributed (in this repository, an
archive, a container image or a release), include the MIT copyright notice and permission notice
from blob `c3bd9846…`. Cite arXiv:2508.06993 in reports and publications, as the upstream README
requests.

## Separate rights not covered by the repository license

| Matter | Status |
|---|---|
| Provenance of individual upstream files | Stage 0 noted that some baseline-model files may originate elsewhere. MIT covers the upstream authors' own copyright only. Check per file before reusing any file other than the OctreeNCA model and training path, and also for that path if third-party material is identified |
| Third-party dependencies (PyTorch, CUDA toolkit, compiled extensions and others) | Each keeps its own license; assessed in the Stage 1B environment proposal |
| Upstream checkpoints or trained weights | Not covered by the repository license; none acquired under issue #20 |
| Datasets (prostate reproduction data; bowel dataset, Zenodo 10.5281/zenodo.13839321) | Separate terms checks; the code license grants no data rights |
| Publication of BowelNCA weights and results | Still governed by D15 and the data terms |
| Copyright holder | The notice names one author. Recorded as a residual note only; not pursued further without concrete contrary evidence |
| Applicable institutional rules | Remain in force for data handling (`docs/DATA_GOVERNANCE.md`) |

## What this record does not authorize

No installation, GPU or paid compute, real dataset or checkpoint acquisition, device access,
training or merge. Stage 1B still needs its own reproduction proposal under D18, separate compute
and data permissions, and the stage gate in [`docs/STAGE_GATES.md`](../docs/STAGE_GATES.md).
