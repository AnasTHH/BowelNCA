# Dataset duplicate and identity audit tooling (Stage 2, S2-1)

`bowelnca.audit` is the tool the project owner runs, in the restricted data role (D32), to re-derive the reported duplicate findings (plan v1.2 section 3.2) before any split. This repository develops and tests it **on synthetic NIfTI volumes only** (issue #29; owner authorization of S2-1, 30 Nov 2026).

> **No real data here.** No agent and no CI job downloads, opens, processes or transfers the dataset. The owner runs the real audit in verified restricted storage, after the S2-0 stop conditions are recorded and separate entry authority exists. A real audit holds real identifiers and digests, so its output is private by protocol (D31). Only the aggregate summary may be published.

> **Never resolves anything.** The tool reports evidence. It does not choose canonical scans, does not assign patients and does not decide eligibility. Its best status is `ready_for_human_review`. Turning an approved reconciliation into P7 input is S2-2 work, and it needs recorded scientific approval.

## 1. Environment

The tool runs in a separate, hash-pinned environment: `env/reference/requirements-s2-audit.in` and `.lock`.

- **Platform:** CPython 3.11 on Linux x86_64 and aarch64.
- **Packages:** binary wheels only, from PyPI, with `--require-hashes`.
- **NIfTI reader:** NiBabel 5.3.3 is the only reader. It is imported lazily, so `bowelnca` still imports without it. NumPy 1.24.4 matches the production pin.
- **Test-only packages:** pytest 9.0.3 and hypothesis.
- **Advisories:** an OSV batch query on 30 Nov 2026 found no advisory for any locked package.
  - pytest 8.3.5, the version pinned in `env/dev`, carries GHSA-6w46-j5rx-g56g (tmpdir handling). That is why this lock uses 9.0.3. The dev lock is unchanged here; see the PR's limitations.

The Python 3.8 dev, core and Xavier stacks are unchanged. The CI job `s2-audit-synthetic` installs this lock on x86_64 and ARM64 runners. It sets `BOWELNCA_REQUIRE_AUDIT_ENV=1`, so the NIfTI tests fail rather than skip. It then runs the whole synthetic suite.

## 2. Pipeline

| Step | Function | Fails closed on |
|---|---|---|
| Archive check and extraction | `extract_archive(archive, dest_parent, published_md5=None, limits=None)` | The archive is not a regular file, or its MD5 differs from the published value (stop before extraction). A member name is unsafe: absolute, drive letter, `..`, `.`, an empty component, a backslash, a control character, or overlong. A member is a symlink or special file, or is encrypted. The compression method is unsupported. Names are duplicated, including duplicates that differ only by case, or a file and a directory share a path. A member count, per-file size, total size or compression ratio exceeds its limit. A CRC mismatch or a size that differs from the declared size. The destination is not an empty, normalized, real directory outside every Git work tree |
| Inventory | `inventory(root, layout)` | Symlinks or special files in the tree. A file that matches no pattern, or more than one. An invalid case ID. A repeated image or label for one case. An image without a label, or the reverse. An alternate label without an image. A repeated alternate version |
| Volume checks | `inspect_volume(path, role)` via `run_audit` | See section 3 |
| Comparisons | `run_audit(root, layout, archive, identity, limits, data_class)` | See section 4 |
| Private output | `audit_bytes`, `write_private_audit(parent, name, audit)` | A parent inside a Git work tree, a non-normalized or symlinked parent, an existing target (never overwrites). Files are written with mode 0600 and the directory with 0700 |
| Public summary | `public_summary(audit)` | Built only from integers, booleans and fixed finding codes |

The command line is for owner use in restricted storage only:

```
python -m bowelnca.audit --archive ARCHIVE --published-md5 MD5 --extract-parent EMPTY_DIR \
    --layout LAYOUT.json [--identity IDENTITY.json] --out-parent PRIVATE_DIR --name RUN
```

It prints only the aggregate summary. It exits 2 when the audit is blocked.

Extraction validates every member before writing anything. It writes into a private staging directory with `O_EXCL|O_NOFOLLOW`, streaming within each member's declared size. Only after every member and its CRC check out is the staging directory renamed to `dest_parent/source`. On any failure the staging directory is removed.

**Layout.** The archive's file naming is not assumed. It must be established by the owner after authorized acquisition, and is passed as an `AuditLayout`: full-match regular expressions for images and labels (named group `case`), optional alternate labels (`case`, `version`) and files to ignore, such as a README or licence text. Pairs are inventoried as image plus mask. The plan's "114 files" is a count to re-derive, not an input.

## 3. Volume checks

Every volume is NIfTI-1 or NIfTI-2 and must be 3D within the voxel limit.

**Fatal:**
- Unreadable file or not NIfTI.
- Not 3D.
- Non-finite or non-positive voxel sizes.
- An affine rejected by `inverse.validate_affine`, which checks finiteness, spacing range and conditioning.
- An unsupported dtype.
- A label volume with non-identity scaling, non-integer values, non-finite values, or values outside the P2 source set 0 to 10.
- An image and label that are not on the same grid (tolerance `GEOMETRY_ATOL_MM` = 1e-4 mm, because NIfTI stores affines in float32).

**For review:**
- No coded orientation.
- qform and sform disagree.
- Spatial unit other than mm.
- Scaled image.
- Non-finite image voxels.
- Empty target (no source label 3).
- Any reader warning.

Nothing is resampled, rounded or clipped.

**Digests**, recorded privately:
- SHA-256 of the raw file.
- `voxel_digest`: stored, unscaled values in stored axis order.
- `canonical_voxel_digest`: the same values reoriented to the closest RAS axes by a lossless permutation and flip.

Each voxel digest covers the dtype, shape and the reader's scaling. Values are little-endian. Every float in the audit is serialized as `float.hex` text, so the canonical JSON holds no binary floats.

## 4. Comparisons

- **Exact duplicate images.** Candidates share a canonical voxel digest. Every candidate is then confirmed with `numpy.array_equal`, independently of the digest. A failed confirmation is fatal. Groups are classified as `exact` (canonical affines agree) or `voxels_equal_geometry_differs` (for review). A different storage orientation is flagged too.
- **Suspicious near-duplicates.** Images that are not identical but share a canonical shape, with a Pearson correlation of at least 0.999, are flagged for human review. They are never merged. The screen has a pair limit; reaching it is flagged.
- **Label versions.** Within each duplicate group, and for each alternate label against its primary, labels are compared only when the grids are verified equal. The comparison records whether they are identical, the number of differing voxels and the label-3 Dice (P4 `metrics.dice`, D26 rules). This is **annotation-version variability, not reader variability**.
- **Candidate canonical scan.** The lowest numeric case ID is recorded as `candidate_canonical` with `candidate_approved: false`. It is a deterministic candidate rule, not evidence that its mask is the better one. Non-numeric IDs give no candidate.
- **Patient identity.** Identity comes only from `IdentityEvidence`, which the owner supplies from an authoritative source; the source text stays private. Without it, identity is `unknown` and every case lacks `patient_id`. The tool never derives patients from scan IDs or anatomy. With evidence, it reports:
  - coverage gaps;
  - evidence for unknown cases (fatal);
  - duplicate groups with the same or conflicting patients;
  - repeated patients, meaning more than one distinct image for one patient.

  The Data Descriptor describes one case per patient but no recoverable patient-to-file mapping (review on #29). An unresolved identity question stops the split.
- **Counts.** Re-derived counts are compared with the reported 114 pairs, 11 groups, 12 exclusions and 102 unique scans. A mismatch is a review finding. Evidence is kept even when eligibility differs; the counts are never forced.

## 5. Outputs

The private audit (`bowelnca.dataset-audit/1`) is `dataset_audit.json` plus a `sha256sum`-format sidecar. It contains:
- archive digests;
- the layout;
- limits and thresholds;
- reported and re-derived counts;
- every case with its digests and facts;
- duplicate groups, near-duplicates and identity status;
- the findings.

Two runs on the same tree produce identical bytes.

The public summary, intended for `reports/duplicate_audit.md`, contains:
- the status;
- the count table;
- class counts;
- the identity status;
- the number of label-version comparisons, with the minimum, median and maximum label-3 Dice;
- counts per finding code.

A test checks that alphanumeric case IDs, patient IDs, the layout directories, file extensions, the evidence source, temporary paths and hex digests never appear in it.

## 6. Verification

The tests are `tests/python/test_audit_archive.py` and `tests/python/test_audit_volumes.py`.

- **Archive tests** need only the standard library. They run in every CI job, including Python 3.8. They cover a safe extraction with private modes, MD5 match, mismatch and absence, nine unsafe-name forms, links and special files, duplicate and case-folded names, file and directory conflicts, encryption, a compression bomb, the three size and count limits, a corrupt member leaving nothing behind, a non-ZIP file, destination rules (non-empty, symlink, unnormalized, inside Git, missing), a symlinked archive, and limits and layout validation.
- **NIfTI tests** use P1 phantoms written to `tmp_path`. They cover:
  - a clean cohort, which reaches review status, never resolved;
  - byte-identical, reoriented and relocated duplicates;
  - label-version and alternate-label Dice against a hand-computed value;
  - near-duplicate flagging and the pair bound;
  - identity conflicts, repeats, gaps, unknown cases and a same-patient group;
  - every fatal and review volume check;
  - layout findings, ambiguous matches and symlinks;
  - determinism and the private writer;
  - the identifier-free public summary;
  - an end-to-end command-line run on a synthetic ZIP.

## 7. Open items (not decided here)

- Patient identity source and rule (#29 decision 4), D29 parameters, allocation, the canonical-selection rule and the 2a/2b amendment are scientific decisions.
- The layout of the real archive is established by the owner after authorized acquisition.
- The 0.999 near-duplicate correlation and the 1e-4 mm geometry tolerance are engineering defaults. They only trigger human review; they decide nothing.
