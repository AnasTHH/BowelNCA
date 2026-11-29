# Dataset isolation and integrity policy

## Trust boundary

Only the person holding the restricted data role may read the full acquired 114-file archive before the final-test campaign. Under D32 that role is held by the project owner; no separate data steward is appointed (see *Roles and access separation* below). Development users and AI coding agents on the Xavier receive *only* the approved 50 development images/masks after the canonical-image audit and split freeze. The 52 locked test cases are never sent to Xavier, including their alternate annotation versions.

## Roles and access separation (D32)

Approved by Dr. Iyad, as reported by the project owner on 28 Nov 2026 (`DECISIONS.md` D32). This division of responsibilities replaces the earlier request for a separate data steward; it does not relax any control in this document.

| Role | Holder | Responsibilities |
|---|---|---|
| Restricted data role and engineering lead | Project owner (Anas) | Implements the reproducible duplicate and patient-identity audit, the patient-level split, the private manifests (D31) and the technical access controls; executes only authorized development transfers and the authorized final-test unlock |
| Scientific oversight | Dr. Iyad | Reviews and approves the dataset audit and the split; authorizes the single final-test unlock only after the approved checkpoint and analysis freeze (D10) |
| AI coding agents | None of the above | Never receive restricted data, test data, real identifiers, manifests or restricted hashes, and never act in the restricted data role |

Because one person holds both the restricted data role and development administration, the project does **not** claim independent data stewardship. The independent check on the audit and split is Dr. Iyad's review, and test isolation is enforced by storage, access and transfer controls rather than by a separate person:

- **Two kinds of access are kept distinct.** *Restricted audit access* (full archive, all masks, alternate annotations, duplicate audit, full split, locked test cohort) exists only in restricted storage. *Model-development access* (Xavier, development workspaces, agents) holds only the approved 50 development cases after the audit and split are approved. The restricted storage is never mounted on, synchronized to or reachable from the Xavier or any development or agent environment.
- **Final test images, test labels and all alternate annotation versions stay off the Xavier** and out of every development and agent environment.
- **Development transfers are allowlisted**: the transferred file list must equal the approved allowed-transfer manifest, with checksums recorded (manifest private, D31).
- **The final-test unlock is auditable**: it happens once, only after Dr. Iyad's written authorization following the approved checkpoint and analysis freeze, and the owner records date, authorization reference, the frozen code and checkpoint hashes and what was accessed (record private; sanitized summary public).
- Patient-disjoint splits, duplicate checks, the conditional 40/10/52 allocation (only if eligibility is verified, D07) and private identifiers, manifests and restricted hashes (D31) are unchanged.

**Stop conditions.** Before restricted audit access starts, the owner confirms that the dataset's licence and terms, and any institutional policy that applies, permit this access and processing, and that the separate restricted storage and access described above exist in practice. If dataset rights, institutional policy, patient identity or practical access isolation are unclear, stop and raise the specific unresolved issue with Dr. Iyad before continuing.

## Independent duplicate audit (re-derivation of the reported findings)

*Independent* here means the audit re-derives the reported duplicate findings from the data rather than trusting the earlier report; it does not mean an independent data custodian (see D32 above).

The 25 Nov v1.1 source document reported 11 duplicate-image groups, 12 excluded file IDs, and 102 unique scans. These are preliminary external observations. Write a reproducible audit using original file digests plus decompressed-array comparison, affine and shape checks, and inspection of possible patient identity. Label disagreement must be reported as *annotation-version variability*. Do not describe it as an independently measured reader-to-reader ceiling.

## Conditional splitting

- Target total: 102 independent eligible cases, **only after verified**.
- Partition: canonical 40 train, 10 development-validation, 52 final test; nested train20/train30/train40.
- Use fixed seed 42 and documented acquisition-spacing stratification (D29); retain the exact generation algorithm in Git and the IDs in private research storage.
- Reject any duplicate group, same-patient scans, or slices crossing partitions.
- Store manifest checksum as sidecar `splits.json.sha256` to avoid self-referential hashing.
- The split manifest, its sidecar and all real identifiers are kept **in private research storage only** (D31) and are version-controlled there, frozen and reviewed. Changes require formal amendment. Only the generation code and tests on synthetic fixtures are in this public repository.

## Selection set is not an independent validation set

For exploratory n=20 arm ranking only, Selection30 = validation10 plus 20 future training cases. This choice reuses development data; its scores must not support held-out accuracy claims. After design freeze, train20/30/40 are evaluated provisionally on validation10 only, with confirmed conclusions reserved for the locked test campaign.

## Directory and access separation (example)

```text
private_data_steward/          # restricted data role (D32); folder name kept for the policy checks
  source_archive/             # original complete dataset; never on Xavier
  canonical_and_duplicates/   # audit only; can include test-linked annotations
  locked_test/                # restricted 52 cases; absent from Xavier
  approved_dev_transfer/      # exactly 50 canonical dev cases with checksums
xavier_dev/
  data/raw_dev/               # only 50 approved dev cases; ignored in Git
  data/derived/               # generated from dev only; ignored
  reports/                    # de-identified logs and quality checks
```

Make sure data identifiers cannot be reverse-mapped to patients without authorization. **No real case identifiers are published** (D31): real-data split manifests, duplicate-audit identifiers, allowed-transfer manifests and restricted hashes stay in private research storage. Public reports contain only sanitized, aggregate information.

## Publication boundary

No raw NIfTI volumes, real patient masks, DICOM IDs, credentials or private storage paths in GitHub Actions logs, code review comments or public issues. Publication of exemplar MRI overlays, derived masks and checkpoints is subject to dataset license/rights review and human approval.

## Public repository consequences

The GitHub repository is **public from day one** (owner decision, 25 Nov 2026; see `DECISIONS.md` D16). Treat every commit, issue, pull request, review comment, Actions log and artifact as world-readable and permanently cached.

- Device evidence (inventory logs) is committed only after redaction of hostnames, usernames, IP/MAC addresses, serial numbers and home-directory paths. Unredacted logs stay local (`*_inventory_local.log` is git-ignored).
- Hosted CI uses GitHub-hosted runners, `permissions: contents: read`, no secrets and synthetic inputs only.
- **Self-hosted runners (Xavier or HPC) must never be attached to workflows that run on `pull_request` events.** On a public repository any fork can open a PR, and a self-hosted runner would execute that untrusted code on the device that holds development data. The plan's optional "GPU smoke via a private runner" (Plan Section 12) therefore needs a design review before it is enabled: for example, `workflow_dispatch` only, an environment with required reviewers, an ephemeral runner, and no data mounts.
- `scripts/check_repo_policy.sh` blocks restricted directories at any depth (data, steward, locked-test, alternate-label, artefact, log and upstream-checkout folders), medical-image, weight, pickle, archive and key file types, log and raw console files, images outside `docs/figures/`, secret-like strings and files over 2 MiB. Committed device evidence must live in `reports/evidence/` and start with `REDACTED-BY-HUMAN: <initials> <YYYY-MM-DD>`. Unapproved drafts are never committed (a folder in a public repository is not private): any `evidence-draft` path or file marked `PENDING-HUMAN-APPROVAL` is rejected. Approved evidence is scanned for private, VPN (CGNAT) and link-local IPv4, `*.ts.net` names, private IPv6, MAC addresses, emails, home paths, block-device paths and SSH key material. It is a safety net for mistakes, not an access control.
