# Patient-disjoint split tooling (D19 package P7)

`bowelnca.splits` turns a resolved dataset audit of exactly 102 canonical independent scans into the nested protocol partitions, writes them as a canonical JSON manifest with a SHA-256 sidecar, validates such a manifest strictly, and publishes or reads the pair as one atomically visible directory.

It is synthetic-only development code under D19 (issue #16). It uses the standard library only (no NumPy), reads no images, and has no real-data loader, CLI, storage integration or transfer tooling. Nothing it produces on synthetic inputs is a research result.

Decisions implemented: D07 (102 eligible independent scans, 52 test), D29 (spacing strata; parameters provisional), D30 (Selection30), D31 (real IDs, manifests and hashes stay private), D32 (roles). See plan v1.2 sections 3.2 to 3.4 and 6.1.

> **Provisional.** The stratum policy (section 3) and the allocation algorithm (section 4) are engineering proposals. Neither is approved for a real-data split. Dr. Iyad must approve the real strata, the audit and the split before any Stage 2 split is frozen.

> **Private by protocol (D31).** Real case identifiers, real manifests, their sidecars and real dataset digests never go into Git, CI, issues or PR text. No manifest or sidecar, even synthetic, is committed: tests write them only to pytest's `tmp_path`.

## 1. Input contract

```python
CaseRecord(case_id, patient_id, duplicate_group, status, canonical_case_id, in_plane_spacing_mm)
SplitAudit(dataset_version, source_fingerprint_sha256, audit_verified, records)
make_splits(audit, seed=42, policy=None) -> SplitResult
```

Constructing a `SplitAudit` validates the whole input. Any violation raises, so no partial result exists.

| Field | Rule |
|---|---|
| `case_id`, `patient_id`, `duplicate_group`, `canonical_case_id`, `dataset_version` | Exact `str` matching `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`. `patient_id`, `duplicate_group` and `canonical_case_id` may be `None` where allowed below |
| `status` | `"canonical"` (an independent scan eligible for the split) or `"excluded"` (a duplicate-image alias) |
| `canonical_case_id` | `None` for canonical records. For excluded records, the case ID of the canonical member of the same group |
| `in_plane_spacing_mm` | A tuple of two decimal strings, `[0-9]{1,3}(\.[0-9]{1,6})?`, each 0.05 to 50 mm. Floats, signs, exponents and NaN are rejected |
| `source_fingerprint_sha256` | 64 lowercase hex digits. An **unauthenticated label** supplied by the caller; it proves nothing about source data |
| `audit_verified` | Must be literally `True`: the caller's attestation that the audit was done. It is not provenance and not an access boundary |

**Invariants** (checked in this order):
1. Case IDs are unique.
2. Every duplicate group has **exactly one** canonical member. Zero or two or more is an unresolved group and is rejected.
3. Every member of a duplicate group has the **same, known** `patient_id`. Otherwise `IdentityConflictError` is raised. Its message names the group and case IDs, never patient IDs.
4. Every excluded alias points at its group's canonical member.
5. Every canonical record has a known `patient_id`, and canonical patient IDs are **unique**. Repeated patients are rejected: P7 needs independent scans and never regroups.
6. There are exactly **102** canonical records (`CohortSizeError` names the count). Nothing is dropped, deduplicated or resized.

### Identity conflicts need Stage 2 reconciliation

An identical image under two patient IDs, or under an unknown patient, is an identity or provenance inconsistency. Such groups are not assumed impossible, and P7 does not assert they are safe. They must be reconciled offline in the restricted Stage 2 audit, which keeps the original immutable IDs and evidence privately, before P7 can run. P7 never renames, reassigns or chooses between identities. Accepting an input that carries an approved resolution would need a later, separately reviewed schema version.

Image comparison, patient identity resolution and canonical selection are Stage 2 audit work and are outside this module.

### Synthetic adapter

`synthetic_audit_from_cohort(cases, dataset_version, source_fingerprint_sha256)` accepts a list or tuple of P1 `SyntheticCase` records only. It parses P1's exact `spacing_group` grammar `([0-9]{1,3}\.[0-9]{2})x(...)x(...)` and rejects anything else. It takes the first two tokens as the in-plane pair **by P1 fixture convention only**. P1's records are not clinical image headers, so no clinical axis is inferred. Every record becomes canonical. Duplicate groups are rejected (P1 builds them from different patients, so they raise `IdentityConflictError`), and unknown or repeated patients are rejected by the audit invariants. Resolved-duplicate inputs are built from explicit `CaseRecord`s in the tests.

## 2. Audit digest

The canonical audit bytes are the canonical JSON (section 5) of:

```
{"schema_version": "bowelnca.split-audit/1", "dataset_version", "source_fingerprint_sha256",
 "audit_verified": true, "records": [every record, excluded aliases included, sorted by case_id,
 with case_id, patient_id, duplicate_group, status, canonical_case_id, in_plane_spacing_mm]}
```

`audit_digest_sha256` is SHA-256 of those bytes. P7 recomputes it; the caller never supplies it. It binds every audit field into the manifest and establishes **internal consistency only, not provenance**: someone who rewrites the audit, its digest and the sidecar consistently is not detected.

## 3. Stratum policy (provisional, D29)

`StratumPolicy(rounding_mm="0.01", rounding_mode="ROUND_HALF_UP", min_stratum_size=3, pooled_name="other", use_through_plane=False)`, version `bowelnca.stratum-policy/1-provisional`.

| Field | Accepted values |
|---|---|
| `rounding_mm` | Decimal string from 0.001 to 1 |
| `rounding_mode` | `"ROUND_HALF_UP"` or `"ROUND_HALF_EVEN"` |
| `min_stratum_size` | `int` from 1 to 102 (not `bool`) |
| `pooled_name` | Identifier grammar, and must not start with `ip` (any case), so it can never collide with a generated key |
| `use_through_plane` | Must be `False` in version 1. Using through-plane spacing is an open scientific decision |

- **Key:** each in-plane value is rounded to a multiple of `rounding_mm` with `decimal` (exact and platform-independent), then the two are sorted ascending, so axis order never matters. The key is `ip<a>x<b>`, for example `ip1.25x1.25`.
- **Pooling:** done once over the 102 canonical cases. Every key with fewer than `min_stratum_size` cases joins the single pooled stratum. If the pooled stratum is itself too small, it is kept and reported with `"pooled": true, "below_min_size": true`. A cohort with one key has a single stratum.

These defaults are provisional synthetic choices, not an approval of D29.

## 4. Allocation algorithm `bowelnca.splits/1.0.0`

1. **Seed:** `PROTOCOL_SEED = 42`. `make_splits` and the manifest accept only the `int` 42 (not `bool`, not `42.0`). The internal helpers `rank_key`, `hamilton_quotas`, `allocate_level` accept other seeds for unit tests only; those never reach a manifest.
2. **Ranking:** at level `L`, case `c` ranks by `int.from_bytes(sha256("bowelnca.splits/1|seed=<seed>|level=<L>|case=<c>"), "big")`, ties by `case_id`. There is no PRNG state, no hash randomization and no NumPy. Every key depends only on (seed, level, ID), and the algorithm consumes only the record set sorted by `case_id`, so input order never matters.
3. **Largest-remainder (Hamilton) quotas**, in integer arithmetic. With `N` cases in the pool and `k` to select, stratum `s` with `n_s` cases gets `floor(n_s·k/N)`. The leftover seats go to the largest remainders `(n_s·k) mod N`, ties broken by the stratum rank key (`...|stratum=<key>`) and then the key. A quota never exceeds `n_s`. `k > N` raises `AllocationError`. Each stratum then takes its quota in level-rank order.
4. **Levels:**

   | Level | Selects | From | Remainder |
   |---|---|---|---|
   | `test` | test52 | the 102 canonical cases | development50 |
   | `validation` | validation10 | development50 | train40 |
   | `train30` | train30 | train40 | |
   | `train20` | train20 | train30 | |

   `train20 ⊂ train30 ⊂ train40` holds by construction. Small strata can be absent from some partitions; the strata table reports this.
5. **Selection30** = validation10 ∪ (train40 − train20): exactly 30 development cases, no train20 or test member. It is an **exploratory design-selection set (D30), not an independent validation cohort**.
6. **test52 is a cohort assignment only.** Frozen test-storage isolation is enforced outside this library (D10, D31, D32).

**Hand-worked examples** (tests and the independent reference pin both):
- Strata of 61, 31 and 10 cases, `k = 52`, `N = 102`: `61·52 = 31·102 + 10`, `31·52 = 15·102 + 82`, `10·52 = 5·102 + 10`. The floors sum to 51, and the one leftover seat goes to remainder 82, giving **[31, 16, 5]**.
- Strata of 5, 3 and 2, `k = 5`, `N = 10`: floors [2, 1, 1], remainders [5, 5, 0]. The tied seat goes to the lower stratum rank key; for seed 42 at level `test` that is the second stratum, giving **[2, 2, 1]**.

## 5. Manifest and sidecar

`splits.json`, schema `bowelnca.splits-manifest/1`:

```
{"schema_version", "algorithm_version", "synthetic": true, "seed": 42,
 "dataset": {"version", "source_fingerprint_sha256", "audit_schema_version", "audit_verified": true,
             "audit_digest_sha256"},
 "stratum_policy": {"version", "status": "provisional: D29 parameters pending confirmation",
                    "rounding_mm", "rounding_mode", "min_stratum_size", "pooled_name",
                    "use_through_plane": false},
 "records": [{"case_id", "patient_id", "duplicate_group", "status", "canonical_case_id",
              "in_plane_spacing_mm", "stratum"}],          # stratum is null for excluded aliases
 "partitions": {"test52", "development50", "validation10", "train40", "train30", "train20",
                "selection30"},
 "strata": [{"stratum", "n", "pooled", "below_min_size", "source_strata", <a count per partition>}],
 "ordering", "notes"}
```

- **No floats anywhere.** Counts are integers and spacings are strings. `synthetic: true` is required in schema 1. The real-data variant is schema 2 (section 9); real manifests stay private (D31).
- **Canonical bytes:** `json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n"`. Lists are in `case_id` order (bytewise ASCII); strata rows are in key order.
- **Sidecar `splits.json.sha256`:** exactly `<64 lowercase hex>  splits.json\n` (`sha256sum` format).

### Strict validation (`validate_split_manifest`), layer by layer

1. **Size and sidecar:** at most 4 MiB; exact sidecar format; digest match.
2. **Canonical JSON:** ASCII; nesting deeper than 8 levels (counted outside strings, before parsing) and integer tokens longer than 10 digits are rejected, so no `RecursionError` or huge-integer conversion escapes; duplicate keys, floats, NaN and Infinity are rejected; the bytes must equal their own canonical re-serialization.
3. **Schema:** exact keys at every level, exact types (`bool` is never an `int`), supported versions, seed 42, fixed notes.
4. **Audit digest:** recomputed from the embedded dataset fields and records; must equal `audit_digest_sha256`.
5. **Audit invariants:** the embedded records are re-validated with every section 1 rule, independent of the allocator.
6. **Partition invariants**, checked directly: sizes; sorting; every canonical case in exactly one of test52, validation10 or train40; no excluded alias anywhere; nesting; Selection30 from its definition; patient and duplicate-group disjointness with aliases mapped to their canonical case; each record's stratum; the strata table.
7. **Replay:** the algorithm is re-run from the embedded audit, seed and policy, and must reproduce the manifest byte for byte.

Error messages start with the layer name (`sidecar`, `not canonical JSON`, `schema`, `audit digest`, `audit invariant`, `partition invariant`, `replay`).

## 6. Publication and reading

```python
publish_split_manifest(parent, name, result) -> final path
read_split_manifest(parent, name) -> SplitResult
```

**Publishing:**
1. Refuse unless `parent` is a normalized path (`os.path.normpath(parent) == parent`: no trailing slash, no empty, `.` or `..` component, so a symlinked final component cannot be resolved through an equivalent spelling such as `link/` or `link/.`), names an existing real directory (its final component is not a symlink; ancestor directories are trusted local directories) outside any Git work tree (no `.git` in it or any ancestor), and `name` matches the identifier grammar. Refuse with `ManifestExistsError` if `parent/name` exists in any form, including a dangling symlink.
2. Validate the manifest pair fully before writing.
3. Create a private staging directory `tempfile.mkdtemp(prefix=".splits-staging-", dir=parent)` (mode 0700). Write both files with `O_CREAT|O_EXCL|O_NOFOLLOW`, mode 0600, fsync each, then fsync the staging directory.
4. Commit with one `os.symlink(<staging basename>, parent/name)`. It fails with `EEXIST` if the name exists, so it never overwrites. Then fsync `parent`.
5. On any failure before the commit, remove only this call's own files and staging directory, then raise `ManifestWriteError` (interrupts such as `KeyboardInterrupt` are re-raised after cleanup).
6. At the commit, the outcome is decided by what `parent/name` points at afterwards, not by the exception. If it points at this call's staging directory, the pair is published and is **never removed**: an `OSError` becomes `ManifestWriteError` saying the pair is published, and an interrupt is re-raised. If it does not (another writer won, or the symlink was never created), only this call's staging directory is removed and `ManifestExistsError` or `ManifestWriteError` is raised. The state is "not ours" only when the name is positively absent (`FileNotFoundError` from `lstat`) or positively something else (not a symlink, or a symlink to another target). If `lstat` or `readlink` fails for any other reason, the outcome is unknown: the staging directory is kept for operator inspection, since it may already be referenced by the final name, and `ManifestWriteError` reports an unknown outcome (an interrupt is re-raised). If only the final parent fsync fails, the complete pair is already visible and `ManifestWriteError` says durability is unconfirmed.

**Reading:** `parent` must pass the same normalized-path rule and is opened with `O_DIRECTORY|O_NOFOLLOW`; all later lookups are relative to directory file descriptors. `name` must be a symlink whose target is a single sibling component `.splits-staging-[A-Za-z0-9_]+` (no `/`, `..` or absolute path). The target is opened with `O_NOFOLLOW` and must hold exactly the two files, each opened `O_NOFOLLOW|O_NONBLOCK`, a regular file, and within its size bound. Then full strict validation runs. A missing name, plain directory, lone file, extra file, escaping or symlinked target, non-regular file or oversize file fails closed with `ManifestNotReadyError` or `ManifestValidationError`.

**Crash behaviour:** a crash before the commit leaves only an unreferenced staging directory, which readers never see. A crash after it leaves a complete pair. P7 never removes other runs' staging directories; cleaning them up is a manual operator step after inspection.

**Limitations:**
- This is atomic **name visibility** on a local POSIX filesystem. It is not immutability, access control or a durable cross-filesystem transaction. Anyone with filesystem permissions can still modify or remove the target; the reader then fails the sidecar or semantic checks, but an internally consistent rewrite is not detected (section 2).
- The reader's checks resist symlink swaps through no-follow, fd-relative opens, but its security claims are limited to trusted local directories.
- Verified on CI's Ubuntu x86-64 and ARM64 only. There is no Windows or network-filesystem claim, and no real-data storage use is authorized.

## 7. Verification

- **Independent reference** (`tests/python/p7_reference.py`): `hashlib` and `decimal` only, with no `bowelnca` import (a test checks this). It re-implements the stratum key, pooling, rank keys, Hamilton quotas and the nested levels; full partitions must match on P1 cohorts, several policies and other seeds, and quotas must match on generated inputs.
- **Valid cohorts:** P1 cohorts with three strata; one stratum; extreme imbalance (100 + 1 + 1, undersized pooled stratum); rare strata pooled; 114 records with resolved duplicate groups of two and three members.
- **Determinism:** shuffled inputs and repeated runs give byte-identical manifests, and a pinned manifest digest must match on all four CI platforms.
- **Fail-closed inputs:** 0, 101, 103 and 114 canonical; malformed or duplicate IDs; float or out-of-range spacing; unknown and repeated patients; unresolved, zero-canonical and two-canonical groups; cross-patient, unknown-patient and three-member identity conflicts (also through P1 duplicate groups); bad alias pointers; `audit_verified` not `True`; a `bool` or non-42 seed; policy bounds.
- **Tampering:** every semantic tamper is re-signed with a recomputed sidecar (and, where stated, a recomputed audit digest) so that only the intended layer can catch it, through to a consistent swap that only the replay detects. Strict JSON and sidecar format cases, a one-byte flip and the size bound are covered too.
- **Immutability:** `SplitResult` strata rows hold tuples, and `manifest_object()` returns fresh lists and dicts, so mutating an export never changes the result, its bytes or its digest.
- **Strict parsing bounds:** re-signed manifests with 50,000-level and 9-level nesting and with 11-digit and 5,000-digit integers fail with `ManifestValidationError`.
- **Publication:** concurrent writers (exactly one wins, losers leave nothing), a lost symlink race, an interrupt or error after the symlink exists (the published pair survives and validates), an interrupt after losing a race, an unknown commit outcome (a real symlink plus a transient `lstat` or `readlink` error in the real classifier; the pair survives and validates), injected write, fsync and commit failures, equivalent spellings of a symlinked or unnormalized parent on writer and reader, stale and orphan states, untrusted symlink targets, a symlinked parent, Git-tree refusal, bad names and post-publication modification.

CI runs these tests on `ubuntu-24.04` and `ubuntu-24.04-arm` with Python 3.8 and 3.10. P1 golden digests, P2 mappings and P4 results are unchanged.

## 8. Open decisions (scientific confirmation before any real split freeze)

1. **D29 parameters:** 0.01 mm rounding, `ROUND_HALF_UP` on the declared decimal value, pooling below 3 into one stratum, and keeping an undersized pooled stratum. All provisional.
2. **Through-plane spacing:** not used in version 1; the real choice is Dr. Iyad's.
3. **Repeated patients:** rejected. A grouped design would be a protocol amendment.
4. **Cross-patient duplicates:** fail closed pending restricted Stage 2 reconciliation.
5. **Allocation:** nested Hamilton allocation with seed 42 is an engineering proposal; the real split algorithm must be frozen and approved separately.

## 9. Schema 2: provisional real-data manifest (S2-2, issue #29)

`make_splits(audit, seed=42, policy=None, source=None)`. Without `source` the manifest is schema 1 and unchanged byte for byte. With a `source` block (`check_source`) it is `bowelnca.splits-manifest/2`: `synthetic: false`, an extra `source` key binding the split to a reconciled `bowelnca.dataset-audit/2` record by SHA-256, and notes worded for a provisional real split. The allocation, partitions, strata and all audit and partition invariants are identical. `validate_split_manifest` accepts both schemas and replays schema 2 with its `source`. `source.status` is a fixed provisional text; no input can mark a split approved. The builder that produces these inputs, and the allowed-transfer manifest, are specified in [`STAGE2_SPLIT_AND_TRANSFER.md`](STAGE2_SPLIT_AND_TRANSFER.md). Everything in section 8 still applies.
