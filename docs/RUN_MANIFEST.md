# Run manifests and the A/B pairing check (D19 package P8)

`bowelnca.runs` records what is needed to reproduce one training or evaluation run (plan v1.2 section 11) as write-once, strictly validated canonical JSON records. It can also check, as an optional preflight, whether an Arm A record and an Arm B record declare the compatible conditions that the B−A contrast requires (plan sections 5.2, 7.1 and 7.2; decision D28).

It is synthetic-only development code under D19 (issue #19). It trains nothing, evaluates nothing and stores no metric values. Nothing it produces on synthetic inputs is a research result.

> **Not authentication.** Records are unsigned, like P7 manifests. Validation shows internal consistency only. A passing pair check means that two records *declare* compatible conditions. It does not prove that the runs executed as declared or on identical hardware, it does not verify any test-cohort pairing, it confers no confirmatory eligibility, and it is not a scientific result. P8 is not a provenance, authorization or scientific gate.

> **Private by protocol (D31).** A real record contains real case identifiers and dataset digests, so it lives only in private research storage. Records are never written inside a Git work tree, and the tests write only to pytest's `tmp_path`.

## 1. Scope

- **Standalone runs are first-class.** One record lifecycle describes one run. An exploratory run, such as an image-only Arm A baseline at `train20`, `train30` or `train40`, is complete without any partner run. Pairing is an optional check.
- **No design freeze.** The module imposes no seed count, stage schedule or arm list for the confirmatory phase. Plan v1.2 sections 7.2 and 9 and later approvals govern those choices.
- **Evaluator identity, not metric values.** A record binds the label-mapping, inverse-mapping and metrics versions and the HD95 convention digest of the running code. Metric values belong to P4 summaries.

## 2. Record lifecycle

A run has at most three records, each published once:

| Status | File slot | Outcome |
|---|---|---|
| `planned` | `<run_id>.planned.json` | must be `null` |
| `running` | `<run_id>.running.json` | must be `null` |
| `completed` or `failed` | `<run_id>.terminal.json` | required, every field present |

Allowed transitions: planned → running → completed or failed, and planned → failed. Both terminal statuses share one slot, so a run can never have two terminal records.

The **plan sections** below are identical across a run's records. `plan_digest_sha256` is the SHA-256 of the canonical JSON of the schema version, `run_id` and the plan sections. It is recomputed on every validation and never supplied by the caller. A plan change between records is a `LifecycleError`. `status_time_utc` never goes backwards, and `deviations` are append-only.

`advance(record, ...)` builds the next record from the previous one by copying its plan, then checks the transition.

## 3. Schema `bowelnca.run-manifest/1`

Canonical JSON (sorted keys, ASCII, compact, trailing newline), at most 1 MiB and nesting depth 6. Unknown or missing keys are rejected, and so are floats, NaN and duplicate keys. Integer tokens may have at most 19 digits. Each field then has its own bounds (for example memory up to 2^50 bytes), so 16 GiB in bytes is accepted. Decimals (threshold, learning rate) are strings with a fixed grammar.

A **fact** is either `{"value": x}` or `{"unavailable": reason}`, where reason is one of `not_measured`, `not_supported`, `not_applicable`, `not_reached` or `lost`. Nothing is ever defaulted.

| Section | Fields |
|---|---|
| top level | `schema_version`, `run_id` (`[A-Za-z0-9][A-Za-z0-9_-]{0,47}`), `record_status`, `status_time_utc` (`YYYY-MM-DDTHH:MM:SSZ`), `plan_digest_sha256`, `outcome`, `failure_code`, `deviations` |
| `protocol` | `plan_version` (`v1.2`), `stage` (`synthetic`, `1B`, `3`, `4`, `5`, `6`, `hpc`), `purpose` (`synthetic`, `exploratory`, `confirmatory`). The purpose is `synthetic` if and only if the stage is `synthetic` |
| `code` | `repo_commit` (40 hex), `repo_tree_clean` (must be `true`), `upstream`: list of `{name, revision, status}`. `status` is `placeholder` (revision `PLACEHOLDER`) or `pinned`. Synthetic records must use the placeholder. A `pinned` revision is accepted only when it appears in `LICENSED_UPSTREAM_REVISIONS`, which currently holds only OctreeNCA at the commit whose MIT licensing is recorded (`0131eeb`, D12/D17). Adding a revision is a reviewed change backed by a licensing record |
| `data` | `dataset_version`, `archive_sha256`, `split_manifest_sha256` (P7 manifest digest), `split_audit_digest_sha256`, `split_seed`, `training_partition` (`train20`, `train30`, `train40`), `train_case_ids`, `validation_partition` (`validation10`), `validation_case_ids`. The ID lists are sorted and unique, with exactly the partition size, and do not overlap. Only the partition **names** are restricted (no test or Selection30 partition): the record schema cannot tell whether the listed IDs really belong to the named partition. Membership is checked only by `verify_cohort` against a trusted private split manifest |
| `environment` | facts: `python`, `numpy`, `torch`, `cuda`, `cudnn`, `jetpack`, `os`, `gpu_type`, `power_mode` (text), `system_memory_bytes`, `gpu_memory_bytes` (integers). This is the declared environment |
| `model` | `arm`, `input_channels`, `output_classes`, `feature_set`, `feature_definitions_version`, `input_width_adaptation`, `config` (bounded JSON object; identifier keys; integers, text, booleans, null, lists and two nested levels) |
| `pipeline` | `preprocessing_version`, `preprocessing_config_sha256`, `augmentation_version`, `augmentation_config_sha256`, `label_mapping_version` (must equal `labels.LABEL_MAPPING_VERSION`), `postprocessing` |
| `evaluation` | `inverse_mapping_version`, `metrics_version` and `hd95_convention_digest` (each must equal the running code's constant), `discretization`, `policy_frozen` |
| `training` (intended) | `seed`, `max_steps`, `planned_epochs` (or null), `sampler` (`name`, `epoch_definition`, `samples_per_step`), `batch_size`, `patch_size_voxels`, `loss`, `optimizer`, `learning_rate`, `checkpoint_selection_rule` |
| `outcome` (recorded) | facts: `steps_completed`, `samples_seen`, `epochs_completed` (as defined by the sampler), `wall_clock_ms`, `peak_gpu_memory_bytes`, `peak_system_memory_bytes`, `parameter_count`, `checkpoint_sha256`, `checkpoint_bytes`, `checkpoint_selected_step`, `checkpoint_selected_utc` |
| `deviations` | list of `{code, description, consequential}` |

**Arm contract** (plan section 5.2):

| Arm | Input channels | Feature set | Output classes | Discretization | Feature version and input-width adaptation |
|---|---:|---|---:|---|---|
| A | 1 | `mri` | 2 | threshold | both null |
| B | 4 | `mri+hessian3` | 2 | threshold | both required |
| D | 4 | `mri+hessian3` | 4 | argmax | both required |
| nnunet | 1 | `mri` | 2 | threshold (equivalent procedure, D28) | both null |

**Terminal rules.** A `completed` record must carry observed `steps_completed` and `samples_seen` (each at least 1: zero-step or evaluation-only records are not completed training records), `parameter_count`, `checkpoint_sha256`, `checkpoint_bytes`, `checkpoint_selected_step` and `checkpoint_selected_utc`, and no `failure_code`. `not_applicable` is accepted only for `peak_gpu_memory_bytes` of a declared CPU-only run (`environment.gpu_type` is `not_applicable`) and for `epochs_completed` when the sampler has no epoch concept (`training.planned_epochs` is null, where it is then required). Every other outcome field is either observed or unavailable for another stated reason. A `failed` record must carry a `failure_code`, and any of its outcome facts may be unavailable. In both cases, `steps_completed` ≤ `max_steps`, the selected step is ≤ `steps_completed`, and the selection time is no later than `status_time_utc`.

**Helpers:**

- `cohort_section(split_result, training_partition, archive_sha256)` fills `data` from a P7 `SplitResult`, so IDs are never typed by hand.
- `verify_cohort(record, manifest_bytes, sidecar_bytes, archive_sha256)` revalidates a P7 manifest pair strictly and compares every `data` field against it. The pair must come from trusted private split storage, and `archive_sha256` from the authorized external dataset record, never from the record itself. Errors are category-level and name fields only. P7's own error text, which can contain case identifiers, is never forwarded, and the original exception is not chained.
- `evaluation_section(arm, policy=None, policy_frozen=False)` fills `evaluation` from the running code and a P4 `ThresholdPolicy`.

## 4. A/B pairing

`check_ab_pair(a, b, mode="exploratory", split_manifest=None)` → `PairReport`

A preflight compatibility check on unsigned records. Standalone and exploratory records at n=20, 30 or 40 never need it.

- `a` must be Arm A and `b` Arm B, with distinct run IDs. Either both are `planned` (a pre-registration check before compute is spent) or both are terminal. `running` records cannot be paired.
- `mode="primary"` requires `train40` (n=40), the B−A contrast of plan v1.2. `mode="exploratory"` accepts any equal protocol partition (for example n=20).
- **Allowed plan differences:** `run_id`, `model.arm`, `model.input_channels`, `model.feature_set`, `model.feature_definitions_version`, `model.input_width_adaptation` and `model.config.input_width`. **Any other plan difference raises `PairingError`**, which names field paths only. That covers protocol, code, the data section including every case ID, the declared environment (hardware and software), pipeline, the whole evaluation block (D28) and the whole training block. Equal hand-edited ID lists still pass this structural comparison, which is why membership is verified separately.
- `split_manifest` is an optional `(manifest_bytes, sidecar_bytes, archive_sha256)` triple from trusted private storage and the authorized dataset record. When it is given, both records go through `verify_cohort`, and a failure raises `PairingError` without identifiers. When it is absent, "cohort membership not verified" is an issue.
- **Issues** (any issue means the pair is not a valid completed comparison):
  - unverified cohort membership;
  - a placeholder or missing upstream identity (an incomplete declaration, not an actual OctreeNCA run), which also applies to planned pairs;
  - a failed run;
  - early termination (`steps_completed` below `training.max_steps`);
  - `samples_seen` different from `steps_completed × sampler.samples_per_step`;
  - `epochs_completed` different from `training.planned_epochs`;
  - any outcome fact unavailable for a reason other than a validated `not_applicable`;
  - unequal recorded `steps_completed`, `samples_seen` or `epochs_completed` between arms;
  - any consequential deviation.
- **Notes:** validated `not_applicable` facts, non-consequential deviations, and an evaluation policy that is not yet frozen (D28 requires freezing before final testing; P8 does not enforce or certify that freeze).
- **Measured differences** (expected between arms): parameter count, wall-clock, memory and checkpoint size.
- `valid_completed_comparison` is true only for terminal pairs with no issues. `primary_records_compatible` is true when, in addition, the mode is primary. It is a record-level n=40 compatibility indicator only: it confers no confirmatory eligibility, and neither a frozen policy nor a `confirmatory` purpose changes it. Scientific design, freeze and cohort authorization stay with the existing gates. Every report carries the disclaimer above.
- B vs D and nnU-Net pairing are out of scope.

## 5. Publication and reading

`publish_run_record(parent, record)` → final path. `read_run_record(parent, run_id, slot)` and `read_run_lifecycle(parent, run_id)` read records back.

- `parent` must be a normalized `str` path naming a real directory (not a symlink) outside any Git work tree, using P7's rules. Both the writer and the reader enforce this.
- Before writing, the writer reads and validates the run's existing records and requires a valid transition. A planned record must exist before any later one, a second record for an existing slot fails with `RunRecordExistsError`, and a run with a terminal record accepts nothing more.
- The record is written to a private temporary file (`O_CREAT|O_EXCL|O_NOFOLLOW`, mode 0600) and fsynced. If the temporary file cannot be created (for example, a colliding name already exists), nothing is removed, because this attempt created nothing. One `os.link` then makes it visible, failing if the name exists, so nothing is ever overwritten. A successfully linked final file is never removed: if the temporary-file cleanup or the parent fsync fails afterwards, `RunRecordWriteError` says that the record is published and durability is unconfirmed. If `link` reports an error but the final name is already this file, the record is treated as published.
- The reader opens the directory with `O_DIRECTORY|O_NOFOLLOW` and the record with `O_NOFOLLOW|O_NONBLOCK` relative to it. It requires a regular file within the size bound, runs full validation, and checks that the record's run ID and slot match its file name.

**Concurrency contract.** Concurrent publication of the **same slot** is safe: exactly one writer wins and the others leave nothing behind. The lifecycle check and the link are **not one atomic step across different slots**. Racing writers of different statuses for one run (running against planned → failed) are unsupported: **use one lifecycle writer per run**. The shared terminal slot still guarantees that at most one terminal record exists. `read_run_lifecycle` rechecks the whole sequence on read.

**Limits.** Trusted local POSIX directories on one host only. No locking beyond the atomic link, no signing and no access control. An interrupted publication can leave a hidden `.<run_id>.<slot>.tmp-*` file, which readers ignore.

## 6. Verification

`tests/python/test_runs.py` (synthetic records, `tmp_path` only):

- **Schema:** round trips per status; each missing, extra or invalid field; strict JSON; field-specific integer bounds; upstream pinning limited to the licensed revision and refused in synthetic records.
- **Lifecycle:** no observations before a terminal record; required evidence in completed records; failure codes; outcome consistency; allowed and refused transitions; plan changes across transitions; monotone time; append-only deviations.
- **Cohort:** `data` built from a P7 result at every training size; verification against the trusted manifest pair and archive digest, including a swapped test-cohort ID, without leaking IDs; a malformed but digest-consistent manifest whose P7 error names a case, checked so that the identifier is not emitted and the error is not chained; malformed cohorts.
- **Evaluator binding:** versions and the HD95 digest come from the running code; arm contracts.
- **Pairing:**
  - planned pre-registration pairs;
  - valid completed pairs only with pinned licensed upstream identity and a verified cohort;
  - exploratory n=20 pairs, which are refused in primary mode;
  - the narrow primary compatibility indicator (unchanged by a frozen policy);
  - identical hand-edited cohorts, which are unverified without the manifest and refused with it;
  - zero-step records, hidden core evidence and misused `not_applicable` rejected;
  - early termination, both runs short, schedule-inconsistent samples or epochs;
  - one test per non-allowed difference (seed, schedule, batch, patch, optimizer, learning rate, checkpoint rule, sampler, split digest, split seed, archive, augmentation, preprocessing, postprocessing, threshold, policy freeze, environment software and hardware, commit, protocol, model config);
  - a single changed case ID, without leaking IDs;
  - structural errors;
  - visible budget and evidence issues, failed runs and consequential deviations.
- **Publication:**
  - the full lifecycle and its reading;
  - no overwrite and a single terminal record;
  - invalid transitions refused before any file appears;
  - concurrent same-slot writers;
  - published records preserved after cleanup, fsync or link errors;
  - nothing left behind after earlier failures;
  - a colliding temporary name, where the foreign file is left untouched;
  - refusal of Git work trees, symlinked or unnormalized parents, and symlinked or non-regular record files;
  - foreign and tampered records detected.

CI runs these tests in the existing Python 3.8 and 3.10 matrix, and the existing checkout-write guard confirms that the tests write nothing inside the checkout.
