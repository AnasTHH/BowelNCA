# Dataset duplicate and identity audit tooling (Stage 2, S2-1)

`bowelnca.audit` (tool version `bowelnca.audit/1.3.0`) is the tool the project owner runs, in the restricted data role (D32), to re-derive the reported duplicate findings (plan v1.2 section 3.2) before any split. This repository develops and tests it **on synthetic NIfTI volumes only** (issue #29; owner authorization of S2-1, 30 Nov 2026).

> **No real data here.** No agent and no CI job downloads, opens, processes or transfers the dataset. The owner runs the real audit in verified restricted storage, after the S2-0 stop conditions are recorded and separate entry authority exists. A real audit holds real identifiers, paths and digests, so its output is private by protocol (D31).

> **Never resolves anything.** The tool reports evidence. It never chooses canonical scans, never assigns patients, never establishes eligibility (`eligibility_established` is always `false`) and never converts units. Its best status is `ready_for_human_review`. Turning an approved reconciliation into P7 input is S2-2 work and needs recorded scientific approval.

## 1. Environment

The tool runs in a separate, hash-pinned environment: `env/reference/requirements-s2-audit.in` and `.lock`.

- **Platform:** CPython 3.11 on Linux x86_64 and aarch64.
- **Packages:** binary wheels only, from PyPI, with `--require-hashes`.
- **NIfTI reader:** NiBabel 5.3.3 is the only reader. It is imported lazily, so `bowelnca` still imports without it. NumPy 1.24.4 matches the production pin.
- **Test-only packages:** pytest 9.0.3 and hypothesis.
- **Advisories:** an OSV batch query on 30 Nov 2026 found no advisory for any locked package. The `env/dev` pytest 8.3.5 pin has GHSA-6w46-j5rx-g56g; never use that environment for restricted audit work.

The Python 3.8 dev, core and Xavier stacks are unchanged. The CI job `s2-audit-synthetic` installs this lock on x86_64 and ARM64 runners. It sets `BOWELNCA_REQUIRE_AUDIT_ENV=1`, so the NIfTI tests fail rather than skip. It then runs the whole synthetic suite.

**Supported platform.** Everything below assumes a trusted local POSIX filesystem: file identity, atomic renames and symlinks, and no concurrent hostile writer. It is not an access control. Network filesystems, Windows and archives other than ZIP (stored or deflated) are out of scope.

## 2. Pipeline

| Step | Function | Fails closed on |
|---|---|---|
| Archive check and extraction | `extract_archive(archive, dest_parent, published_md5=None, limits=None)` | See below |
| Inventory | `inventory(root, layout)` | Symlinks or special files in the tree. A file that matches no pattern, or more than one. An invalid case ID. A repeated image or label for one case. An image without a label, or the reverse. An alternate label without an image. A repeated alternate version |
| Volume checks | inside `run_audit` (`inspect_volume` for one file) | See section 3 |
| Comparisons | `run_audit(root, layout, archive, identity, limits, data_class)` | See sections 4 and 5 |
| Private output | `write_private_audit`, `read_private_audit` | See section 6 |
| Public summary | `public_summary(audit)` | Built only from integers, booleans and fixed finding codes |

**Archive check and extraction** fails closed on any of the following:
- The archive is a symlink or not a regular file.
- Its MD5 differs from the published value. This stops before extraction.
- It changed while being hashed or extracted.
- A member name is unsafe: absolute, a drive letter, `..`, `.`, an empty component, a backslash, a control character, an overlong name, or a NUL in the original name.
- A member is a symlink or special file, or is encrypted.
- The compression method is unsupported.
- Names are duplicated, or differ only by case, including implicit parent directories. A file and a directory share a path.
- A member count, per-file size, total size or compression ratio exceeds its limit.
- A CRC mismatch, or a member whose size differs from its declared size.
- The destination is not an empty, normalized, real directory outside every Git work tree.

The archive is opened once, without following symlinks. The same open file is hashed and then parsed, and its device, inode, size and modification time are checked again after extraction. Every member is validated before anything is written.

Extraction writes into a private staging directory with `O_EXCL|O_NOFOLLOW`, streaming within each declared size. The SHA-256 of each extracted file is recorded in `ArchiveInfo.extracted_files`. The staging directory is renamed to `dest_parent/source` only on success; on any failure it is removed.

**Restricted runs are bound to a verified extraction.** `data_class="restricted"` requires an `ArchiveInfo` whose published MD5 matched. `root` must be that archive's extraction root. **Before any volume is decoded,** the complete inventoried regular-file set, ignored files such as a README or terms file included, is compared with the extraction record, and every file is re-hashed (opened without following links) and compared with its extraction digest. Missing, unexpected, changed or unreadable files produce a fatal `extracted_tree_modified` finding, the private `extraction_binding` record lists them, and **no volume is decoded**: the audit is returned blocked. Each opened volume's digest is still checked again when it is opened and when a comparison reloads it. The scope stays trusted local POSIX storage; this is drift detection, not a defence against a hostile filesystem.

The command line is for owner use in restricted storage only:

```
python -m bowelnca.audit --archive ARCHIVE --published-md5 MD5 --extract-parent EMPTY_DIR \
    --layout LAYOUT.json [--identity IDENTITY.json] [--limits LIMITS.json] \
    --out-parent PRIVATE_DIR --name RUN
```

It validates the output destination, the layout, the identity file and the limits file before it touches the archive. `--limits` takes the owner's privately confirmed resource budget: a JSON object with any subset of the `Limits` fields (`max_members`, `max_member_bytes`, `max_total_bytes`, `max_compression_ratio`, `max_voxels`, `max_near_duplicate_pairs`, `max_working_bytes`, `max_retained_bytes`, `screen_max_voxels`), each a positive integer. Unknown keys, booleans and duplicate keys are refused. The same limits are passed to extraction and to the audit, and are recorded in the private audit. Omitted fields keep their defaults. It parses JSON strictly: duplicate keys and NaN or Infinity are rejected, so a patient mapping cannot be ambiguous. It prints only the aggregate summary and exits 2 when the audit is blocked.

**Layout.** The archive's file naming is not assumed. The owner establishes it after authorized acquisition and passes it as an `AuditLayout`: full-match regular expressions for images and labels (named group `case`), optional alternate labels (`case`, `version`) and files to ignore.

## 3. Volume checks

Every volume must be NIfTI-1 or NIfTI-2 and 3D. Every interpretation step is guarded, so a malformed header, orientation or scaling becomes a recorded fatal finding, never an uncaught error. The voxel count is computed with Python integers before any data is read.

**Fatal:**
- Unreadable or not NIfTI; `header_uninterpretable`; `orientation_or_data_failed`.
- Not 3D.
- Voxel count above `max_voxels`, or `resource_budget_exceeded`: one volume's working set (stored plus canonical copies plus float64 decoded and scratch) exceeds `max_working_bytes`.
- Unsupported dtype.
- `invalid_scaling`: an infinite raw scaling field, or a non-finite or zero effective slope. Per NIfTI, a raw slope of 0 or NaN means "no scaling". The raw fields are recorded alongside the effective ones.
- Non-finite or non-positive voxel sizes, or an affine rejected by `inverse.validate_affine`.
- `geometry_unresolved`: the spatial unit is not mm (including `unknown`), there is no coded orientation, or qform and sform disagree. The specific reason is also recorded as a review finding.
- For label volumes: scaling, non-integer, non-finite, or outside the P2 source set 0 to 10. Labels are then held as `uint8`.

**For review:** scaled image; non-finite stored image voxels or non-finite decoded values; empty target (no source label 3); any reader warning.

**Geometry claims.** Only a volume with `geometry_verified_mm: true` gets `spacing_mm`. Any other volume gets `spacing_native_units` and its affine fields are named `*_native_units`. No physical-grid relation is claimed between two volumes unless both are verified.

A grid relation records two things separately:
- `canonical_grid_equal`: lossless reorientation to the closest RAS axes gives the same shape and affine within `GEOMETRY_ATOL_MM` (1e-4 mm).
- `stored_grid_equal`: the stored axis order and affine also agree. This matters for later preprocessing.

An image and label on the same canonical grid but a different stored grid is a review finding.

**Digests,** all private:
- SHA-256 of the raw file.
- `voxel_digest`: stored, unscaled values in stored order.
- `canonical_voxel_digest`: the same values in canonical order. Both voxel digests include dtype, shape and scaling.
- `decoded_digest` (images): decoded float64 values in canonical order, independent of encoding.

All floats in the audit are `float.hex` text.

## 4. Comparisons

- **Exact duplicate images.** Candidates share a canonical voxel digest. Each pair is confirmed with `numpy.array_equal` after reloading. Classes:
  - `exact`: verified and on the same canonical grid.
  - `voxels_equal_geometry_differs`: for review.
  - `voxels_equal_geometry_unverified`.

  A different stored orientation is flagged. Exactness includes dtype and scaling by design, so this is **not an exhaustive unique-image determination**.
- **Decoded-equal candidates.** Images with equal decoded values but a different encoding are listed in `decoded_equal_candidates` and flagged for review. They are never merged.
- **Suspicious near-duplicates.** Pairs on the same canonical shape are screened on bounded strided subsamples. Any pair at or above correlation 0.999 is confirmed on the full arrays. Confirmed pairs are flagged, never merged.
- **Label versions.** Within each duplicate group, and for each alternate label against its primary, labels are compared only on a verified, equal canonical millimetre grid. The comparison records whether they are identical, how many voxels differ, and the label-3 Dice (P4 `metrics.dice`, D26). It is reported as annotation-version variability, not reader variability. A comparison with unresolved geometry is refused, not computed.
- **Candidate canonical scan.** The lowest numeric case ID is recorded with `candidate_approved: false`.
- **Patient identity.** Identity comes only from owner-supplied `IdentityEvidence`. Without it, identity is `unknown` and no `patient_id` exists. With it, the audit reports:
  - coverage gaps;
  - evidence for unknown cases (fatal);
  - groups with the same or conflicting patients;
  - repeated patients.

  Every known case contributes, aliases included. A patient is "repeated" when it is linked to more than one distinct image (a duplicate group counts as one image). So a conflicting alias that shares a patient with another image is not hidden. Conflicts stay unresolved. A group's known patient IDs are checked first: two or more distinct known patients make the group a `conflict` even when other aliases have no evidence. Each group records `known_distinct_patients` and `members_without_patient` separately; a group is `unknown` only when no conflict is known and some member lacks evidence. No patient is ever inferred for a member without evidence.

## 5. Resource bounds and honest coverage

At most two volumes are resident at a time. The first pass records facts and digests and discards the arrays. Every comparison reloads its pair, verifies each file's digest against the first pass, and checks the pair's estimated working set against `max_working_bytes` before loading. The only data retained across the audit are the screening subsamples. Their total is capped by `max_retained_bytes`, and each is capped by `screen_max_voxels`. A budget overrun is a fatal `resource_budget_exceeded` finding with private evidence; out-of-memory is never used as a control. The working and retained bounds are **additive** (the peak estimate is roughly their sum) and estimate only the arrays the audit holds; they are not an absolute cap on process memory, since interpreter, library and decompression overheads come on top. The owner confirms the real budget privately before acquisition and passes it with `--limits`. The defaults are not a measurement.

**Counts** are split into four groups:
- **Inventoried:** `inventoried_image_files`, `inventoried_label_files`, `inventoried_pairs`, `alternate_label_files`, `ignored_files`.
- **Opened and validated:** `images_opened_ok`, `labels_opened_ok`, `alternates_opened_ok`.
- **Comparable with the report:**
  - `image_label_pairs`: verified, aligned pairs.
  - `duplicate_image_groups`.
  - `excluded_files`: exact-group aliases.
  - `unique_images`: images opened minus aliases. This is an estimate, not an eligibility determination.
  - `decoded_equal_candidates` and `near_duplicate_pairs`: the number of entries in the corresponding lists.
- **`coverage`** has no single "complete" flag. It records each limitation counter (refused comparisons, undefined correlations, images with a unique shape that were not screened, images without a decoded digest, unconfirmed exact-group and near-duplicate comparisons, pairs screened, whether the screen finished) and separately scoped results:
  - `extraction_verified`: `null` without an archive.
  - `layout_complete`: no fatal layout finding (ambiguous, unexpected, repeated or unpaired files, invalid IDs). When it is `false`, the classified files are only a subset of the archive, so every scoped result below is `false` and every report match is `null`; no subset count is presented as a full-archive reconciliation.
  - `volumes_inventoried` (images, labels and alternate labels the layout classified), `volumes_attempted` (volumes the audit tried to open; 0 when the extraction check blocks before decoding) and `volumes_opened_ok`.
  - `pair_accounting_complete`: every inventoried image and label opened and every pair's geometry was verified.
  - `exact_group_accounting_complete`: every inventoried image opened and every exact-group candidate was confirmed.
  - `decoded_equal_check_complete`: exact accounting is complete and every image has a decoded digest.
  - `near_duplicate_screen`: `status` is `incomplete` or `method_limited`, never complete. `complete_within_method` is true only when the screen finished, no correlation was undefined and no confirmation was refused. The method compares only images with the same canonical shape, so different-shape or resampled near-duplicates are not examined.
  - `unique_images_established`: exact accounting and the decoded-equal check are complete, the screen is complete within its method, and no decoded-equal or near-duplicate candidate remains unresolved.
  - `duplicate_investigation_exhaustive`: always `false`.
  - `scope`: the text condition for each reported quantity.

Each re-derived count is compared with its reported value (114 pairs, 11 groups, 12 exclusions, 102 unique scans) **only when that quantity is established**: pairs need pair accounting, groups and exclusions need exact-group accounting, and unique images need `unique_images_established`. Otherwise the match is `null`, which reads "not established", and a `coverage_incomplete` finding names the quantities. Unknown comparisons are never counted as verified. Evidence is kept even when eligibility differs; counts are never forced.

## 6. Outputs

**Private audit.** The audit (`bowelnca.dataset-audit/2`; version 2 replaces the single coverage flag with the scoped fields above and adds `extraction_binding`) is published with the P7 pattern. Both `dataset_audit.json` and its `sha256sum` sidecar are written to a 0700 staging directory with mode 0600 and `O_EXCL`, and fsynced. Then one `symlink` makes the complete pair visible as `parent/name`. The write:
- never overwrites, including against a concurrent writer that wins the race;
- removes only its own staging directory on a failure before the commit;
- reports "published but durability unconfirmed" if only the final directory fsync fails.

`read_private_audit` accepts only a symlink to a private staging directory holding exactly the two bounded regular files, with a matching sidecar and canonical, strictly parsed JSON. Two runs on the same tree produce identical bytes. The private audit includes relative paths, per-file digests and the extraction record. It never leaves private storage.

**Public summary.** `public_summary` produces an aggregate-only draft for `reports/duplicate_audit.md`, built from a trusted `run_audit` record. It is meant for human review before publication and is not a general redactor for imported JSON. It contains:
- the status, whether the extraction was re-verified, and each scoped coverage result;
- the count table, with "not established" for each quantity whose evidence is incomplete;
- inventory and opened counts;
- class counts and screen limitations;
- the identity status;
- the minimum, median and maximum label-3 Dice;
- counts per finding code.

A test checks that alphanumeric case IDs, patient IDs, layout directories, file extensions, the evidence source, temporary paths and hex digests never appear in it.

## 7. Verification

**`tests/python/test_audit_archive.py`** needs only the standard library and runs in every CI job, including Python 3.8. It covers:
- extraction modes and the per-file digest record;
- the three MD5 cases;
- unsafe names, including a NUL in the original name;
- links and special files, including a FIFO archive;
- duplicate names and case-folded collisions, including implicit parents;
- encryption, a compression bomb, and the size and count limits;
- a corrupt member leaving nothing behind;
- destination rules;
- strict JSON;
- layout and limits validation.

**`tests/python/test_audit_volumes.py`** uses P1 phantoms in `tmp_path`. Round one covered: a clean cohort, all three duplicate kinds, label versions and alternates, near-duplicates and the pair bound, identity, every volume check, layout findings, determinism and the identifier-free summary. Round two adds regressions for:
- mm against metre and unknown units, with alignment and Dice refused and no `spacing_mm`;
- conflicting qform and sform;
- canonical-equal but stored-different grids;
- invalid and zero scaling;
- overflowing header dimensions;
- decoded-equal encodings, never merged;
- constant images (undefined correlation);
- alias identity not dropped;
- working, pairwise and retained budgets;
- failed images excluded from counts, with "not established" matches;
- `uint8` labels;
- restricted-run binding and tamper detection;
- the private pair round trip, an injected second-file failure, a lost race and tampered reads;
- the command line refusing an existing output and duplicate-key identity before extraction.

Tool 1.3.0 (S2-2) adds regressions for the inventory denominator on a pre-decode block, fatal layout findings leaving no established match, and an end-to-end synthetic audit consumed by `bowelnca.stage2` (see [`STAGE2_SPLIT_AND_TRANSFER.md`](STAGE2_SPLIT_AND_TRANSFER.md)). Consumers refuse a blocked audit whatever its count matches say.

Round three adds regressions for:
- a recorded verified extraction;
- ignored-file-only drift, a changed volume, added and removed files and an unreadable file, each blocking with no volume decoded;
- a known patient conflict reported despite an alias without evidence, and a single known patient staying `unknown`;
- scoped matches: an unresolved decoded-equal or near-duplicate candidate, or an undefined correlation, leaves `unique_images` not established while established quantities are still compared;
- `decoded_equal_candidates` and `near_duplicate_pairs` counts taken from the actual lists;
- the `--limits` file: invalid input refused before extraction, and the same limits applied to extraction and audit.

## 8. Open items (not decided here)

- Patient identity source and rule (#29 decision 4), D29 parameters, allocation, the canonical-selection rule and the 2a/2b amendment are scientific decisions.
- The real archive layout and the real memory budget are owner inputs, confirmed privately.
- The 0.999 near-duplicate correlation and the 1e-4 mm geometry tolerance are engineering defaults. They only trigger human review; they decide nothing.
