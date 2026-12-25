# Stage 2 real-split builder and allowed-transfer manifest (S2-2)

`bowelnca.stage2` (tool version `bowelnca.stage2/1.1.0`) is the code that turns a reconciled private dataset audit into a provisional real split, and that split into the list of files allowed to leave restricted storage. This repository develops and tests it **on synthetic records only** (issue #29; S2-2 authorized by the owner on 30 Nov 2026 as synthetic-only, CPU-only work). It uses the standard library only.

> **No real data here.** No agent and no CI job reads, splits or transfers the dataset. The owner runs these functions in restricted storage, after S2-0, an approved audit (S2-3) and the scientific decisions listed in section 6. Real manifests, identifiers, paths and digests stay private (D31).

> **Provisional by construction.** A schema-2 manifest always records `source.status` = `provisional: recorded scientific approval required before freeze (D29, D32)`. No input can mark it approved. Freezing a split is a separate, approved step (S2-4).

## 1. Inputs

**Dataset audit bytes.** The private `dataset_audit.json` written by `bowelnca.audit` (schema `bowelnca.dataset-audit/2`, see `docs/DATASET_AUDIT.md`). `parse_dataset_audit` accepts only canonical JSON of that exact schema. It refuses schema 1 and any other version, duplicate keys, and NaN or Infinity.

**Reconciliation.** The owner's explicit statements; nothing is inferred:

| Field | Meaning |
|---|---|
| `reference` | Identifier of the private reconciliation and approval record |
| `dataset_version` | Identifier for the dataset version |
| `canonical_rule` | `lowest_numeric_case_id` (each choice must equal the audit's candidate) or `explicit_per_group` |
| `canonical_of_group` | Duplicate group ID to chosen member, for **every** group in the audit and no other |
| `in_plane_axes` | Canonical (RAS) axis pair for in-plane spacing: `RA` (axial), `RS` (coronal) or `AS` (sagittal). The acquisition plane is a scientific input, never guessed |
| `accepted_count_exceptions` | Reported quantities (`image_label_pairs`, `duplicate_image_groups`, `excluded_files`, `unique_images`) whose comparison is not established or differs and that the reconciliation accepts. An exception for a quantity that matches is refused |
| `distinct_candidates` | Decoded-equal sets and near-duplicate pairs in the audit acknowledged as distinct scans. Together with `merged_candidates`, exactly the audit's candidates, no more and no fewer |
| `merged_candidates` | Decoded-equal sets (never near-duplicate pairs) that an approved amendment treats as copies of one image. Default empty. See section 1a |
| `patient_rule` | `audit_evidence` (default: patients come from the audit's identity evidence) or `unique_image` (approved amendment; see section 1a) |
| `amendment_reference` | Identifier of the private approval record. Required exactly when `merged_candidates` is non-empty or `patient_rule` is `unique_image`; refused otherwise |

## 1a. Approved amendment inputs (D34)

Both inputs are off by default; without them the builder behaves exactly as before.

- **Merged candidates.** `duplicate_units(audit, merged_candidates)` merges each named decoded-equal set with any exact group that shares a member (repeated until stable). Merged groups get IDs `mrg001`, `mrg002` and so on, in order of their lowest member; untouched exact groups keep their audit IDs. Every member of a merged group must have verified millimetre geometry, the same canonical shape and canonical affines equal within 1e-4 mm, else the build is refused. The candidate canonical is the lowest numeric case ID. After merging, the duplicate-group, excluded-file and unique-image counts are re-derived and must equal the audit's `reported_counts` exactly, else the build is refused; those three then count as matching, so an exception for them is refused. Near-duplicate pairs can never be merged. The near-duplicate screen limits (strided-subsample false negatives; different-shape or resampled duplicates never examined) still apply.
- **`unique_image` patient rule.** Allowed only when the audit has no identity evidence at all (`identity.status` is `unknown`, no case carries a patient ID). Each case's patient ID is `img-` followed by its group's canonical case ID (its own ID when ungrouped), so aliases share their canonical member's patient and every unique image is one patient. This is a recorded assumption, not identity evidence: different scans of one patient cannot be detected.
- The manifest's `source` block is unchanged; `reconciliation_reference` names the private record, which also records the amendment.

## 2. `build_real_split(audit_bytes, reconciliation, policy=None, allow_synthetic_audit=False)`

Refuses (fail closed, `ReconciliationError`) when any of these holds:

- the audit is `blocked`, or its status is not `ready_for_human_review`. **A blocked audit is never consumed**, whatever its count matches say;
- the audit is `synthetic` and `allow_synthetic_audit` is not set (tests only);
- there is no archive extraction record, a restricted audit's archive did not match its published MD5, or the extraction was not re-verified before decoding;
- `coverage.layout_complete` is not `true` (fatal layout findings, or an audit from before tool 1.3.0), or any fatal finding exists;
- a report comparison is `null` or `false` and is not named in `accepted_count_exceptions`;
- the acknowledged candidates differ from the audit's candidates;
- under `audit_evidence`, identity evidence is not `complete`, or a duplicate group has conflicting or unknown patients;
- a duplicate group is not `exact` (`voxels_equal_geometry_differs` or `_unverified` need an amendment), a choice is not a member, or a choice breaks the stated rule;
- with merged candidates: a merged set is not one of the audit's decoded-equal sets, its members are not on one verified canonical grid, or the merged counts differ from the report;
- with the `unique_image` rule: the audit carries any identity evidence;
- any case lacks a validated image and label, verified mm geometry, a verified aligned label, or patient evidence.

Then each audit case becomes a P7 `CaseRecord`. Chosen members and ungrouped cases are `canonical`; other group members are `excluded` aliases that point at the chosen member. The in-plane spacing is the column norm of the verified canonical affine for the two named axes, converted to a decimal string with at most 6 places (`ROUND_HALF_UP` on the shortest float repr). P7's stratum rounding (0.01 mm, provisional) is applied afterwards, so values within 5e-7 mm of a stratum boundary could round differently than a direct conversion; this is recorded as a limitation. The source fingerprint is the archive SHA-256.

P7 then applies all of its own rules unchanged: exactly 102 canonical cases, unique known patients, one canonical member per group, and the same provisional stratum policy and nested Hamilton allocation with seed 42. A P7 refusal is reported as `P7 refused the reconciled audit`.

## 3. P7 manifest schema 2

`make_splits(audit, seed=42, policy=None, source=None)`: with `source=None` the manifest is schema 1 (`synthetic: true`) and **byte-for-byte unchanged** (the pinned P7 digest test still passes). With a `source` block it is `bowelnca.splits-manifest/2`:

- `synthetic: false`;
- a `source` block with exactly: `dataset_audit_schema_version` (`bowelnca.dataset-audit/2`), `dataset_audit_tool_version`, `dataset_audit_sha256`, `dataset_audit_data_class`, `canonical_rule`, `in_plane_axes`, `reconciliation_reference` and the fixed provisional `status`;
- `notes` worded for a provisional real split (`NOTES_REAL`).

The allocation is identical to schema 1 for the same records, policy and seed. `validate_split_manifest` accepts both versions. For schema 2 it checks the `source` block's exact keys and forms and replays the algorithm with the same `source`. A schema-1 manifest cannot carry a `source`, and a schema-2 manifest cannot claim `synthetic: true`. Like the rest of the manifest, the `source` block establishes internal consistency, not provenance: a consistent rewrite with a recomputed sidecar is not detected (a test documents this).

**P8.** `runs.verify_cohort` calls `validate_split_manifest`, so it accepts schema 2 and schema 1. A record bound to one manifest fails against the other, and an unknown schema fails strict validation.

## 4. Allowed-transfer manifest

`build_transfer_manifest(split, audit_bytes, reconciliation, policy=None, allow_synthetic_audit=False) -> (transfer.json bytes, sidecar)` runs in restricted storage only.

**Re-derivation first.** It requires a schema-2 split bound to the exact audit bytes (SHA-256 checked). It then re-derives the split with `build_real_split(audit_bytes, reconciliation, policy, ...)` and requires byte equality with the supplied split. So:
- every builder gate applies on this entry point too, and a blocked or otherwise ineligible audit is refused, even when the split was built directly with P7 and bound to that audit's digest;
- a split that P7 can replay but that does not follow from the audit and reconciliation is refused, such as a different canonical member while claiming `lowest_numeric_case_id`, another reconciliation, or another policy;
- a split made under a non-default policy needs that policy passed explicitly; it is never taken from the split.

**Contents.** `transfer.json` (`bowelnca.transfer-manifest/1`) lists, for each `development50` case, the `image` and `label` entries with `case_id`, `role`, relative `path` and `sha256`. It also records:
- a fixed draft `status`;
- `split_manifest_sha256`, `dataset_audit_sha256` and `archive_sha256`;
- `dataset_audit_data_class`.

The sidecar is `<64 hex>  transfer.json\n`.

Refused or never listed:
- test cases;
- alternate labels;
- duplicate aliases;
- ignored files;
- unsafe paths (absolute, `..`, `.`, empty components, backslashes or other unusual characters);
- any digest that differs from the extraction record;
- two entries sharing a path.

`publish_transfer_manifest(parent, name, bytes, sidecar)` and `read_transfer_manifest(parent, name)` use the P7 private publication pattern:
- 0700 staging directory;
- 0600 `O_EXCL` files, fsynced;
- one symlink commit;
- never overwrites;
- refuses Git work trees and unnormalized parents;
- removes only its own staging on failure.

## 4a. Two-sided delivery check (keeps private inputs off the Xavier)

The audit, split, reconciliation, transfer manifest and their digests are restricted (D31, D32, `DATA_GOVERNANCE.md`). None of them is copied to the Xavier, and restricted storage is never mounted from it. The check therefore has two sides, run by the owner. This adds no automation or service.

1. **Restricted side, preparation.** Build the draft with `build_transfer_manifest` from the private audit, split and reconciliation. Publish it privately. After scientific sign-off, the owner records two digests in the private approval record: the frozen split manifest's SHA-256 (S2-4) and the authorized transfer manifest's SHA-256 (S2-5).
2. **Destination side, measurement.** Run `python -m bowelnca.stage2 measure-tree ROOT > evidence.json` (or `measure_delivered_tree(root)`). It receives only the delivered development tree. It writes `bowelnca.transfer-evidence/1`, which holds each regular file's relative path and SHA-256 and nothing else: no case identity, test path or restricted digest. It fails closed on:
   - any traversal, stat or read error, including an unreadable nested directory;
   - a symlink;
   - a special file;
   - an unsafe name;
   - more than 10,000 entries.

   Messages never name a path.
3. **Restricted side, comparison.** Carry `evidence.json` back, outside the Xavier, and compare it there:
   - `compare_transfer_evidence(evidence, transfer_bytes, sidecar)` is the engineering check of a draft. It requires exactly the listed file set with equal digests and reports counts only.
   - `accept_transfer_evidence(evidence, transfer_bytes, sidecar, approval)` is **operational acceptance**. `approval` is an `OwnerTransferApproval(reference, frozen_split_sha256, authorized_transfer_sha256)` copied from the owner's private approval record, never recomputed from a delivery, a manifest in hand or a sidecar. The manifest's own digest must equal `authorized_transfer_sha256` and the split it binds must equal `frozen_split_sha256`. A manifest from a synthetic audit is never operational. Only then is the evidence compared.
4. The owner promotes the delivered tree only after acceptance.

`verify_transfer_tree(root, transfer_bytes, transfer_sidecar, trusted_split, trusted_audit_bytes, reconciliation, policy=None, allow_synthetic_audit=False)` combines the three steps for restricted-side staging. It rebuilds the manifest (with re-derivation), requires byte equality, measures `root` and compares. It needs the private inputs, so it is **never run on the Xavier**, and it is not operational acceptance.

Assumptions: trusted local POSIX, no concurrent hostile writer during measurement, and no filesystem sandbox.

## 5. Verification

`tests/python/test_stage2.py` (standard library; every CI job) covers:
- schema 2 round trip and replay;
- schema 1 unchanged, with identical allocation;
- schema-2 tampering layers;
- the documented consistent-rewrite limit;
- P8 accepting schema 2 and schema 1, and refusing mixed and unknown versions;
- every builder refusal listed in section 2;
- exact count exceptions, canonical rules and acknowledged candidates;
- P7 rules through the builder;
- axis choice and decimal conversion;
- transfer manifest contents and exclusions, audit binding, digest drift and unsafe paths;
- re-derivation: a direct P7 schema-2 split bound to a blocked audit, a replayable split with an inconsistent canonical choice, another reconciliation and another policy are all refused;
- tree verification (extra, missing, symlink, digest and forged-manifest cases);
- fail-closed traversal: an injected traversal error on a nested directory (message names no path), a real unreadable directory (non-root runs), special files, symlinked directories and unsafe names;
- the two-sided check: a destination process given only the tree path, evidence free of restricted digests and test paths, comparison, and operational acceptance with and without the owner's recorded digests;
- private publication and reading;
- a standard-library-only import check.

`tests/python/test_audit_volumes.py` (audit environment) adds an end-to-end run: 103 synthetic NIfTI cases with one exact duplicate, an alternate label and a README are archived, extracted and audited, then built into a schema-2 split (102 canonical) and a 50-case transfer manifest. A delivered tree is verified and then tampered with, and a blocked copy of the audit is refused.

## 6. Open items (not decided here)

- D29 stratum parameters and the allocation algorithm: provisional (`docs/SPLIT_TOOLING.md` sections 3 and 4).
- The canonical rule, duplicate merge, identity rule and strata were approved on 17 Dec 2026 (D34); the reconciliation itself and the split stay private (D31).
- The 2a/2b Stage 2 exit amendment.
- Transfer to the Xavier also needs the #7 device-owner residuals resolved (S2-5).
