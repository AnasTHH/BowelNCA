"""Minimal reproducible run manifests and the A/B pairing check (D19 package P8).

Synthetic-only development code (issue #19). It records what is needed to
reproduce one training/evaluation run (plan v1.2 section 11) as write-once,
strictly validated, canonical JSON records, and checks whether two records
declare the matched conditions that the primary B-A contrast requires (plan
sections 5.2, 7.1 and 7.2, decision D28).

What this module is not:

* It trains nothing, evaluates nothing and stores no metric values. Metric
  values belong to P4 summaries; a run record only binds the evaluator
  identity (versions and the HD95 convention digest of the running code).
* Records are unsigned. Validation establishes internal consistency, not
  authenticity or provenance, and a passing pair check means that two records
  *declare* matched conditions. It is not proof that the runs executed as
  declared, and it is not a scientific result.
* A standalone run needs no pair. Exploratory runs (for example an image-only
  Arm A baseline at any protocol training size) are complete on their own;
  pairing is an optional check, and only the primary mode requires n=40.
* It does not freeze the confirmatory design: no seed count, stage or arm
  schedule is imposed here.

Real case identifiers, real dataset digests and real records are private by
protocol (D31). Records are written only to a trusted local directory outside
any Git work tree; synthetic tests write only to pytest's ``tmp_path``.
"""

import copy
import dataclasses
import datetime
import decimal
import errno
import hashlib
import json
import os
import re
import secrets
import stat

from bowelnca import inverse as _inverse
from bowelnca import labels as _labels
from bowelnca import metrics as _metrics
from bowelnca import splits as _splits

SCHEMA_VERSION = "bowelnca.run-manifest/1"
RUNS_VERSION = "bowelnca.runs/1.0.0"
PLAN_VERSION = "v1.2"

STATUSES = ("planned", "running", "completed", "failed")
TERMINAL_STATUSES = ("completed", "failed")
#: File slot of each status. Both terminal statuses share one slot, so at most
#: one terminal record can ever be published for a run (atomic no-clobber link).
SLOT_OF_STATUS = {"planned": "planned", "running": "running",
                  "completed": "terminal", "failed": "terminal"}
SLOTS = ("planned", "running", "terminal")
#: Allowed (earlier, later) status transitions.
TRANSITIONS = frozenset({("planned", "running"), ("running", "completed"),
                         ("running", "failed"), ("planned", "failed")})

STAGES = ("synthetic", "1B", "3", "4", "5", "6", "hpc")
PURPOSES = ("synthetic", "exploratory", "confirmatory")
ARMS = ("A", "B", "D", "nnunet")
FEATURE_SETS = ("mri", "mri+hessian3")
#: Training partitions a run may train on, with their protocol sizes. The
#: test cohort and Selection30 are deliberately not representable.
TRAIN_PARTITIONS = {"train20": 20, "train30": 30, "train40": 40}
VALIDATION_PARTITIONS = {"validation10": 10}
UNAVAILABLE_REASONS = ("not_measured", "not_supported", "not_applicable", "not_reached", "lost")
UPSTREAM_STATUSES = ("placeholder", "pinned")
#: Upstream revisions a non-synthetic record may pin: only revisions whose
#: licensing is recorded (D12/D17: OctreeNCA, MIT, at this exact commit).
#: Synthetic records must use the placeholder. Adding a revision is a
#: reviewed change backed by a licensing record.
LICENSED_UPSTREAM_REVISIONS = {"octreenca": "0131eeb7282dd07651a59f336deaeddfbb1b53b7"}
UPSTREAM_PLACEHOLDER = "PLACEHOLDER"
PAIR_MODES = ("primary", "exploratory")
PRIMARY_TRAIN_PARTITION = "train40"

#: Arm contract (plan v1.2 section 5.2): input channels, feature set, output
#: classes, discretization kind, whether a feature version and a declared
#: input-width adaptation are required.
ARM_CONTRACT = {
    "A": dict(input_channels=1, feature_set="mri", output_classes=2, discretization="threshold",
              features=False),
    "B": dict(input_channels=4, feature_set="mri+hessian3", output_classes=2,
              discretization="threshold", features=True),
    "D": dict(input_channels=4, feature_set="mri+hessian3", output_classes=4,
              discretization="argmax", features=True),
    "nnunet": dict(input_channels=1, feature_set="mri", output_classes=2,
                   discretization="threshold", features=False),
}

#: Plan fields that may differ between the A and B records of a pair. Every
#: other plan field must be identical.
PAIR_ALLOWED_DIFFERENCES = ("run_id", "model.arm", "model.input_channels", "model.feature_set",
                            "model.feature_definitions_version", "model.input_width_adaptation",
                            "model.config.input_width")

PAIR_DISCLAIMER = ("A passing pair check means only that two unsigned records declare compatible "
                   "conditions. It does not authenticate the records, does not prove that the "
                   "runs executed as declared or on identical hardware, does not verify any "
                   "test-cohort pairing, confers no confirmatory eligibility and is not a "
                   "scientific result.")

#: Evaluator identity of the running code; records must match it exactly.
THRESHOLD_POLICY_VERSION = _inverse.ThresholdPolicy().version

MAX_RECORD_BYTES = 1024 * 1024
MAX_JSON_DEPTH = 6
MAX_JSON_INT_DIGITS = 19
MAX_LIST = 64
MAX_CASES = 64
MAX_TEXT = 500

PLAN_SECTIONS = ("protocol", "code", "data", "environment", "model", "pipeline", "evaluation",
                 "training")
TOP_KEYS = ("schema_version", "run_id", "record_status", "status_time_utc", "plan_digest_sha256",
            "outcome", "failure_code", "deviations") + PLAN_SECTIONS

ENVIRONMENT_TEXT_FIELDS = ("python", "numpy", "torch", "cuda", "cudnn", "jetpack", "os",
                           "gpu_type", "power_mode")
ENVIRONMENT_INT_FIELDS = ("system_memory_bytes", "gpu_memory_bytes")

#: Outcome fields and integer bounds (inclusive). Memory is in bytes, time in
#: milliseconds; 2**50 bytes is 1 PiB.
_BYTES_MAX = 2 ** 50
OUTCOME_INT_BOUNDS = {
    "steps_completed": (0, 10 ** 9),
    "samples_seen": (0, 10 ** 15),
    "epochs_completed": (0, 10 ** 9),
    "wall_clock_ms": (0, 10 ** 13),
    "peak_gpu_memory_bytes": (0, _BYTES_MAX),
    "peak_system_memory_bytes": (0, _BYTES_MAX),
    "parameter_count": (1, 10 ** 12),
    "checkpoint_bytes": (1, _BYTES_MAX),
    "checkpoint_selected_step": (0, 10 ** 9),
}
OUTCOME_FIELDS = tuple(sorted(tuple(OUTCOME_INT_BOUNDS) + ("checkpoint_sha256",
                                                           "checkpoint_selected_utc")))
#: Evidence a completed record must carry as observed values.
COMPLETED_REQUIRED = ("steps_completed", "samples_seen", "parameter_count", "checkpoint_sha256",
                      "checkpoint_bytes", "checkpoint_selected_step", "checkpoint_selected_utc")
#: The only outcome fields that may be marked "not_applicable", and when:
#: GPU memory for a declared CPU-only run (environment.gpu_type is
#: not_applicable), epochs when the sampler has no epoch concept
#: (training.planned_epochs is null). Core training and checkpoint evidence
#: can never be "not_applicable".
NOT_APPLICABLE_OUTCOME_FIELDS = ("peak_gpu_memory_bytes", "epochs_completed")
#: Execution budget fields compared within a completed pair.
BUDGET_FIELDS = ("steps_completed", "samples_seen", "epochs_completed")
#: Measured fields that are expected to differ between arms; reported only.
MEASURED_FIELDS = ("parameter_count", "wall_clock_ms", "peak_gpu_memory_bytes",
                   "peak_system_memory_bytes", "checkpoint_bytes")

_RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}\Z")
_ID_RE = _splits._ID_RE
_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+/:-]{0,127}\Z")
_TEXT_RE = re.compile(r"[\x21-\x7e]([\x20-\x7e]*[\x21-\x7e])?\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_HEX40_RE = re.compile(r"[0-9a-f]{40}\Z")
_TIME_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\Z")
_DECIMAL_RE = re.compile(r"[0-9]{1,6}(\.[0-9]{1,12})?(e-[0-9]{1,2})?\Z")
_THRESHOLD_RE = re.compile(r"0\.[0-9]{1,6}\Z")


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------

class RunManifestError(ValueError):
    """Base class for run-manifest errors."""


class RunRecordValidationError(RunManifestError):
    """A record, or a field in it, is invalid."""


class LifecycleError(RunRecordValidationError):
    """An invalid status transition or lifecycle sequence."""


class CohortMismatchError(RunRecordValidationError):
    """The record's cohort does not match the validated P7 split manifest."""


class PairingError(RunManifestError):
    """Two records do not declare matched A/B conditions."""


class RunRecordExistsError(RunManifestError):
    """The record slot is already published; nothing was overwritten."""


class RunRecordWriteError(RunManifestError):
    """Publication failed, or succeeded with unconfirmed cleanup or durability."""


class RunRecordNotFoundError(RunManifestError):
    """No published record under this name."""


def _fail(path, what):
    raise RunRecordValidationError("%s: %s" % (path, what))


# --------------------------------------------------------------------------
# Strict canonical JSON (bounded; field-specific integer bounds come later)
# --------------------------------------------------------------------------

canonical_json_bytes = _splits.canonical_json_bytes


def _reject_constant(name):
    raise RunRecordValidationError("not canonical JSON: constant %s is not allowed" % name)


def _reject_float(text):
    raise RunRecordValidationError("not canonical JSON: float %s is not allowed" % text)


def _bounded_int(text):
    if len(text.lstrip("-")) > MAX_JSON_INT_DIGITS:
        raise RunRecordValidationError("not canonical JSON: integer token longer than %d digits"
                                       % MAX_JSON_INT_DIGITS)
    return int(text)


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise RunRecordValidationError("not canonical JSON: duplicate key %r" % k)
        out[k] = v
    return out


def _check_depth(text):
    depth = 0
    for ch in _splits._JSON_BRACKET_RE.findall(_splits._JSON_STRING_RE.sub("", text)):
        if ch in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise RunRecordValidationError("not canonical JSON: nesting deeper than %d"
                                               % MAX_JSON_DEPTH)
        else:
            depth -= 1


def _strict_parse(data):
    if type(data) is not bytes:
        raise RunRecordValidationError("record must be bytes")
    if len(data) > MAX_RECORD_BYTES:
        raise RunRecordValidationError("record exceeds %d bytes" % MAX_RECORD_BYTES)
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        raise RunRecordValidationError("not canonical JSON: record is not ASCII")
    _check_depth(text)
    try:
        obj = json.loads(text, object_pairs_hook=_no_duplicates, parse_float=_reject_float,
                         parse_int=_bounded_int, parse_constant=_reject_constant)
    except RunRecordValidationError:
        raise
    except (ValueError, RecursionError) as exc:
        raise RunRecordValidationError("not canonical JSON: %s" % type(exc).__name__)
    if canonical_json_bytes(obj) != data:
        raise RunRecordValidationError("not canonical JSON: bytes differ from canonical form")
    return obj


# --------------------------------------------------------------------------
# Field validators
# --------------------------------------------------------------------------

def _keys(v, keys, path):
    if type(v) is not dict:
        _fail(path, "must be an object")
    if set(v) != set(keys):
        missing = sorted(set(keys) - set(v))
        extra = sorted(set(v) - set(keys))
        _fail(path, "missing keys %s, unexpected keys %s" % (missing, extra))


def _match(v, regex, path, what):
    if type(v) is not str or not regex.match(v):
        _fail(path, "must be %s" % what)
    return v


def _text(v, path, maxlen=MAX_TEXT):
    if type(v) is not str or len(v) > maxlen or not _TEXT_RE.match(v):
        _fail(path, "must be printable ASCII text of 1 to %d characters without surrounding "
                    "spaces" % maxlen)
    return v


def _int(v, path, lo, hi):
    if type(v) is not int or not lo <= v <= hi:
        _fail(path, "must be an integer from %d to %d" % (lo, hi))
    return v


def _enum(v, choices, path):
    if type(v) is not str or v not in choices:
        _fail(path, "must be one of %s" % (list(choices),))
    return v


def _time(v, path):
    _match(v, _TIME_RE, path, "a UTC time YYYY-MM-DDTHH:MM:SSZ")
    try:
        datetime.datetime.strptime(v, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        _fail(path, "is not a valid calendar time")
    return v


def _fact(v, path, inner):
    """A fact is {"value": x} or {"unavailable": reason}; never defaulted."""
    if type(v) is not dict or len(v) != 1:
        _fail(path, 'must be {"value": ...} or {"unavailable": <reason>}')
    if "value" in v:
        inner(v["value"], path + ".value")
    elif "unavailable" in v:
        _enum(v["unavailable"], UNAVAILABLE_REASONS, path + ".unavailable")
    else:
        _fail(path, 'must be {"value": ...} or {"unavailable": <reason>}')


def _observed(fact):
    return fact is not None and "value" in fact


def _config_value(v, path, depth):
    if v is None or type(v) is bool:
        return
    if type(v) is int:
        _int(v, path, -10 ** 15, 10 ** 15)
    elif type(v) is str:
        if v != "":
            _text(v, path, 256)
    elif type(v) is list:
        if len(v) > MAX_LIST:
            _fail(path, "list longer than %d" % MAX_LIST)
        for i, item in enumerate(v):
            _config_value(item, "%s[%d]" % (path, i), depth + 1)
    elif type(v) is dict:
        _config_object(v, path, depth + 1)
    else:
        _fail(path, "unsupported configuration value")


def _config_object(v, path, depth=0):
    if type(v) is not dict:
        _fail(path, "must be an object")
    if depth > 2:
        _fail(path, "configuration nested too deeply")
    if len(v) > MAX_LIST:
        _fail(path, "more than %d keys" % MAX_LIST)
    for k, item in v.items():
        _match(k, _ID_RE, path, "an object with identifier keys")
        _config_value(item, path + "." + k, depth)


def _case_list(v, path, n):
    if type(v) is not list or len(v) != n:
        _fail(path, "must list exactly %d case IDs" % n)
    for i, cid in enumerate(v):
        _match(cid, _ID_RE, "%s[%d]" % (path, i), "a case identifier")
    if v != sorted(set(v)):
        _fail(path, "case IDs must be unique and sorted ascending")


# --------------------------------------------------------------------------
# Section validators
# --------------------------------------------------------------------------

def _check_protocol(p):
    _keys(p, ("plan_version", "stage", "purpose"), "protocol")
    _enum(p["plan_version"], (PLAN_VERSION,), "protocol.plan_version")
    _enum(p["stage"], STAGES, "protocol.stage")
    _enum(p["purpose"], PURPOSES, "protocol.purpose")
    if (p["purpose"] == "synthetic") != (p["stage"] == "synthetic"):
        _fail("protocol", "purpose 'synthetic' if and only if stage 'synthetic'")


def _check_code(c, purpose):
    _keys(c, ("repo_commit", "repo_tree_clean", "upstream"), "code")
    _match(c["repo_commit"], _HEX40_RE, "code.repo_commit", "40 lowercase hex digits")
    if c["repo_tree_clean"] is not True:
        _fail("code.repo_tree_clean", "must be true (runs come from a clean, committed tree)")
    up = c["upstream"]
    if type(up) is not list or len(up) > 8:
        _fail("code.upstream", "must be a list of at most 8 entries")
    names = []
    for i, u in enumerate(up):
        path = "code.upstream[%d]" % i
        _keys(u, ("name", "revision", "status"), path)
        names.append(_match(u["name"], _ID_RE, path + ".name", "an identifier"))
        _enum(u["status"], UPSTREAM_STATUSES, path + ".status")
        if u["status"] == "placeholder":
            _enum(u["revision"], (UPSTREAM_PLACEHOLDER,), path + ".revision")
        else:
            if purpose == "synthetic":
                _fail(path + ".status", "synthetic records must use the placeholder revision")
            _match(u["revision"], _HEX40_RE, path + ".revision", "40 lowercase hex digits")
            if LICENSED_UPSTREAM_REVISIONS.get(u["name"]) != u["revision"]:
                _fail(path + ".revision", "is not a revision with a recorded licensing "
                                          "decision (D12/D17)")
    if names != sorted(set(names)):
        _fail("code.upstream", "names must be unique and sorted")


def _check_data(d):
    _keys(d, ("dataset_version", "archive_sha256", "split_manifest_sha256",
              "split_audit_digest_sha256", "split_seed", "training_partition", "train_case_ids",
              "validation_partition", "validation_case_ids"), "data")
    _match(d["dataset_version"], _ID_RE, "data.dataset_version", "an identifier")
    for k in ("archive_sha256", "split_manifest_sha256", "split_audit_digest_sha256"):
        _match(d[k], _HEX64_RE, "data." + k, "64 lowercase hex digits")
    _int(d["split_seed"], "data.split_seed", 0, 2 ** 32 - 1)
    _enum(d["training_partition"], tuple(TRAIN_PARTITIONS), "data.training_partition")
    _enum(d["validation_partition"], tuple(VALIDATION_PARTITIONS), "data.validation_partition")
    _case_list(d["train_case_ids"], "data.train_case_ids", TRAIN_PARTITIONS[d["training_partition"]])
    _case_list(d["validation_case_ids"], "data.validation_case_ids",
               VALIDATION_PARTITIONS[d["validation_partition"]])
    if set(d["train_case_ids"]) & set(d["validation_case_ids"]):
        _fail("data", "training and validation case IDs overlap")


def _check_environment(e):
    _keys(e, ENVIRONMENT_TEXT_FIELDS + ENVIRONMENT_INT_FIELDS, "environment")
    for k in ENVIRONMENT_TEXT_FIELDS:
        _fact(e[k], "environment." + k, lambda v, p: _text(v, p, 128))
    for k in ENVIRONMENT_INT_FIELDS:
        _fact(e[k], "environment." + k, lambda v, p: _int(v, p, 1, _BYTES_MAX))


def _check_model(m):
    _keys(m, ("arm", "input_channels", "output_classes", "feature_set",
              "feature_definitions_version", "input_width_adaptation", "config"), "model")
    arm = _enum(m["arm"], ARMS, "model.arm")
    spec = ARM_CONTRACT[arm]
    _int(m["input_channels"], "model.input_channels", 1, 16)
    _int(m["output_classes"], "model.output_classes", 2, 16)
    _enum(m["feature_set"], FEATURE_SETS, "model.feature_set")
    for k in ("input_channels", "output_classes", "feature_set"):
        if m[k] != spec[k]:
            _fail("model." + k, "must be %r for arm %s (plan v1.2 section 5.2)" % (spec[k], arm))
    if spec["features"]:
        _match(m["feature_definitions_version"], _VERSION_RE, "model.feature_definitions_version",
               "a version string for a feature arm")
        _text(m["input_width_adaptation"], "model.input_width_adaptation")
    else:
        if m["feature_definitions_version"] is not None:
            _fail("model.feature_definitions_version", "must be null for an image-only arm")
        if m["input_width_adaptation"] is not None:
            _fail("model.input_width_adaptation", "must be null for an image-only arm")
    _config_object(m["config"], "model.config")


def _check_pipeline(p):
    _keys(p, ("preprocessing_version", "preprocessing_config_sha256", "augmentation_version",
              "augmentation_config_sha256", "label_mapping_version", "postprocessing"), "pipeline")
    for k in ("preprocessing_version", "augmentation_version"):
        _match(p[k], _VERSION_RE, "pipeline." + k, "a version string")
    for k in ("preprocessing_config_sha256", "augmentation_config_sha256"):
        _match(p[k], _HEX64_RE, "pipeline." + k, "64 lowercase hex digits")
    _enum(p["label_mapping_version"], (_labels.LABEL_MAPPING_VERSION,),
          "pipeline.label_mapping_version")
    _text(p["postprocessing"], "pipeline.postprocessing")


def _check_evaluation(ev, arm):
    _keys(ev, ("inverse_mapping_version", "discretization", "metrics_version",
               "hd95_convention_digest", "policy_frozen"), "evaluation")
    _enum(ev["inverse_mapping_version"], (_inverse.INVERSE_MAPPING_VERSION,),
          "evaluation.inverse_mapping_version")
    _enum(ev["metrics_version"], (_metrics.METRICS_VERSION,), "evaluation.metrics_version")
    _enum(ev["hd95_convention_digest"], (_metrics.HD95_CONVENTION_DIGEST,),
          "evaluation.hd95_convention_digest")
    if type(ev["policy_frozen"]) is not bool:
        _fail("evaluation.policy_frozen", "must be a boolean")
    d = ev["discretization"]
    kind = ARM_CONTRACT[arm]["discretization"]
    if kind == "argmax":
        _keys(d, ("kind",), "evaluation.discretization")
        _enum(d["kind"], ("argmax",), "evaluation.discretization.kind")
    else:
        _keys(d, ("kind", "threshold", "comparison", "version"), "evaluation.discretization")
        _enum(d["kind"], ("threshold",), "evaluation.discretization.kind")
        t = _match(d["threshold"], _THRESHOLD_RE, "evaluation.discretization.threshold",
                   "a decimal string 0.d (up to 6 digits)")
        if decimal.Decimal(t) == 0:
            _fail("evaluation.discretization.threshold", "must lie strictly between 0 and 1")
        _enum(d["comparison"], (">", ">="), "evaluation.discretization.comparison")
        _enum(d["version"], (THRESHOLD_POLICY_VERSION,), "evaluation.discretization.version")


def _check_training(t):
    _keys(t, ("seed", "max_steps", "planned_epochs", "sampler", "batch_size", "patch_size_voxels",
              "loss", "optimizer", "learning_rate", "checkpoint_selection_rule"), "training")
    _int(t["seed"], "training.seed", 0, 2 ** 32 - 1)
    _int(t["max_steps"], "training.max_steps", 1, 10 ** 9)
    if t["planned_epochs"] is not None:
        _int(t["planned_epochs"], "training.planned_epochs", 1, 10 ** 9)
    s = t["sampler"]
    _keys(s, ("name", "epoch_definition", "samples_per_step"), "training.sampler")
    _match(s["name"], _ID_RE, "training.sampler.name", "an identifier")
    _text(s["epoch_definition"], "training.sampler.epoch_definition")
    _int(s["samples_per_step"], "training.sampler.samples_per_step", 1, 10 ** 6)
    _int(t["batch_size"], "training.batch_size", 1, 4096)
    ps = t["patch_size_voxels"]
    if type(ps) is not list or len(ps) != 3:
        _fail("training.patch_size_voxels", "must be a list of 3 integers")
    for i, v in enumerate(ps):
        _int(v, "training.patch_size_voxels[%d]" % i, 1, 4096)
    _text(t["loss"], "training.loss")
    _text(t["optimizer"], "training.optimizer")
    lr = _match(t["learning_rate"], _DECIMAL_RE, "training.learning_rate", "a decimal string")
    if decimal.Decimal(lr) == 0:
        _fail("training.learning_rate", "must be positive")
    _text(t["checkpoint_selection_rule"], "training.checkpoint_selection_rule")


def _check_deviations(devs):
    if type(devs) is not list or len(devs) > MAX_LIST:
        _fail("deviations", "must be a list of at most %d entries" % MAX_LIST)
    for i, dv in enumerate(devs):
        path = "deviations[%d]" % i
        _keys(dv, ("code", "description", "consequential"), path)
        _match(dv["code"], _ID_RE, path + ".code", "an identifier")
        _text(dv["description"], path + ".description")
        if type(dv["consequential"]) is not bool:
            _fail(path + ".consequential", "must be a boolean")


def _outcome_inner(name):
    if name == "checkpoint_sha256":
        return lambda v, p: _match(v, _HEX64_RE, p, "64 lowercase hex digits")
    if name == "checkpoint_selected_utc":
        return _time
    lo, hi = OUTCOME_INT_BOUNDS[name]
    return lambda v, p: _int(v, p, lo, hi)


def _check_outcome_and_status(r):
    status = r["record_status"]
    out = r["outcome"]
    if status in ("planned", "running"):
        if out is not None:
            _fail("outcome", "must be null for a %s record (no observations before the run "
                             "ends)" % status)
        if r["failure_code"] is not None:
            _fail("failure_code", "must be null for a %s record" % status)
        return
    _keys(out, OUTCOME_FIELDS, "outcome")
    for k in OUTCOME_FIELDS:
        _fact(out[k], "outcome." + k, _outcome_inner(k))
    cpu_only = r["environment"]["gpu_type"] == {"unavailable": "not_applicable"}
    no_epochs = r["training"]["planned_epochs"] is None
    for k in OUTCOME_FIELDS:
        if out[k] == {"unavailable": "not_applicable"}:
            if k == "peak_gpu_memory_bytes" and cpu_only:
                continue
            if k == "epochs_completed" and no_epochs:
                continue
            _fail("outcome." + k, "may be not_applicable only for GPU memory of a declared "
                                  "CPU-only run or epochs of a sampler without epochs")
    if no_epochs and _observed(out["epochs_completed"]):
        _fail("outcome.epochs_completed", "must be not_applicable when training.planned_epochs "
                                          "is null")
    if status == "completed":
        if r["failure_code"] is not None:
            _fail("failure_code", "must be null for a completed record")
        for k in COMPLETED_REQUIRED:
            if not _observed(out[k]):
                _fail("outcome." + k, "a completed record must carry an observed value")
        for k in ("steps_completed", "samples_seen"):
            if out[k]["value"] < 1:
                _fail("outcome." + k, "a completed training record needs at least one step "
                                      "and one sample")
    else:
        _match(r["failure_code"], _ID_RE, "failure_code", "an identifier for a failed record")
    steps = out["steps_completed"]
    if _observed(steps) and steps["value"] > r["training"]["max_steps"]:
        _fail("outcome.steps_completed", "exceeds training.max_steps")
    sel = out["checkpoint_selected_step"]
    if _observed(sel) and _observed(steps) and sel["value"] > steps["value"]:
        _fail("outcome.checkpoint_selected_step", "exceeds outcome.steps_completed")
    when = out["checkpoint_selected_utc"]
    if _observed(when) and when["value"] > r["status_time_utc"]:
        _fail("outcome.checkpoint_selected_utc", "is later than status_time_utc")


def _plan_object(r):
    obj = {k: r[k] for k in PLAN_SECTIONS}
    obj["schema_version"] = r["schema_version"]
    obj["run_id"] = r["run_id"]
    return obj


def _plan_digest(r):
    return hashlib.sha256(canonical_json_bytes(_plan_object(r))).hexdigest()


def _check_record(r):
    _keys(r, TOP_KEYS, "record")
    _enum(r["schema_version"], (SCHEMA_VERSION,), "schema_version")
    _match(r["run_id"], _RUN_ID_RE, "run_id", "an identifier [A-Za-z0-9][A-Za-z0-9_-]{0,47}")
    _enum(r["record_status"], STATUSES, "record_status")
    _time(r["status_time_utc"], "status_time_utc")
    _check_protocol(r["protocol"])
    _check_code(r["code"], r["protocol"]["purpose"])
    _check_data(r["data"])
    _check_environment(r["environment"])
    _check_model(r["model"])
    _check_pipeline(r["pipeline"])
    _check_evaluation(r["evaluation"], r["model"]["arm"])
    _check_training(r["training"])
    _check_deviations(r["deviations"])
    _check_outcome_and_status(r)
    _match(r["plan_digest_sha256"], _HEX64_RE, "plan_digest_sha256", "64 lowercase hex digits")
    if r["plan_digest_sha256"] != _plan_digest(r):
        _fail("plan_digest_sha256", "does not match the plan sections")


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class RunRecord:
    """One validated, immutable run record held as canonical bytes."""

    data: bytes

    def __post_init__(self):
        _check_record(_strict_parse(self.data))

    def as_dict(self):
        """A fresh deep copy of the record (mutating it changes nothing here)."""
        return json.loads(self.data.decode("ascii"))

    @property
    def run_id(self):
        return self.as_dict()["run_id"]

    @property
    def status(self):
        return self.as_dict()["record_status"]

    @property
    def plan_digest(self):
        return self.as_dict()["plan_digest_sha256"]


def parse_run_record(data):
    """Strictly parse and validate canonical record bytes."""
    return RunRecord(data)


def observed(value):
    """Fact helper: a value that was actually observed or declared."""
    return {"value": value}


def unavailable(reason):
    """Fact helper: an explicitly unavailable observation."""
    if reason not in UNAVAILABLE_REASONS:
        raise RunRecordValidationError("unavailable reason must be one of %s"
                                       % (list(UNAVAILABLE_REASONS),))
    return {"unavailable": reason}


def build_run_record(*, run_id, record_status, status_time_utc, protocol, code, data, environment,
                     model, pipeline, evaluation, training, outcome=None, failure_code=None,
                     deviations=()):
    """Build and validate one record; the plan digest is computed, never supplied."""
    r = {
        "schema_version": SCHEMA_VERSION, "run_id": run_id, "record_status": record_status,
        "status_time_utc": status_time_utc, "protocol": protocol, "code": code, "data": data,
        "environment": environment, "model": model, "pipeline": pipeline,
        "evaluation": evaluation, "training": training, "outcome": outcome,
        "failure_code": failure_code, "deviations": list(deviations),
    }
    r = copy.deepcopy(r)
    try:
        r["plan_digest_sha256"] = _plan_digest(r)
        data_bytes = canonical_json_bytes(r)
    except (TypeError, ValueError) as exc:
        raise RunRecordValidationError("record is not serializable as canonical JSON: %s" % exc)
    return RunRecord(data_bytes)


def advance(record, *, record_status, status_time_utc, outcome=None, failure_code=None,
            new_deviations=()):
    """Build the next lifecycle record of the same run, copying its plan exactly.

    Deviations are append-only: ``new_deviations`` are added after the
    earlier record's deviations.
    """
    if type(record) is not RunRecord:
        raise RunRecordValidationError("record must be a RunRecord")
    r = record.as_dict()
    nxt = build_run_record(
        run_id=r["run_id"], record_status=record_status, status_time_utc=status_time_utc,
        outcome=outcome, failure_code=failure_code,
        deviations=r["deviations"] + list(new_deviations),
        **{k: r[k] for k in PLAN_SECTIONS})
    check_transition(record, nxt)
    return nxt


def check_transition(earlier, later):
    """Require a valid lifecycle step between two records of one run."""
    if type(earlier) is not RunRecord or type(later) is not RunRecord:
        raise LifecycleError("records must be RunRecord instances")
    a, b = earlier.as_dict(), later.as_dict()
    if a["run_id"] != b["run_id"]:
        raise LifecycleError("records belong to different runs")
    if (a["record_status"], b["record_status"]) not in TRANSITIONS:
        raise LifecycleError("transition %s -> %s is not allowed"
                             % (a["record_status"], b["record_status"]))
    if a["plan_digest_sha256"] != b["plan_digest_sha256"]:
        raise LifecycleError("the plan changed between lifecycle records (plan digests differ)")
    if b["status_time_utc"] < a["status_time_utc"]:
        raise LifecycleError("status_time_utc goes backwards")
    if b["deviations"][:len(a["deviations"])] != a["deviations"]:
        raise LifecycleError("deviations are append-only; an earlier entry changed or vanished")


def validate_lifecycle(records):
    """Validate an ordered lifecycle: planned, then optional running, then optional terminal."""
    records = tuple(records)
    if not records or records[0].status != "planned":
        raise LifecycleError("a lifecycle starts with a planned record")
    for earlier, later in zip(records, records[1:]):
        check_transition(earlier, later)
    return records


# --------------------------------------------------------------------------
# Section helpers bound to P7 and to the running evaluator
# --------------------------------------------------------------------------

def cohort_section(result, training_partition, archive_sha256):
    """The ``data`` section filled from a P7 ``SplitResult``; IDs are never hand-typed."""
    if type(result) is not _splits.SplitResult:
        raise RunRecordValidationError("result must be a P7 SplitResult")
    if training_partition not in TRAIN_PARTITIONS:
        raise RunRecordValidationError("training_partition must be one of %s"
                                       % (list(TRAIN_PARTITIONS),))
    section = {
        "dataset_version": result.audit.dataset_version,
        "archive_sha256": archive_sha256,
        "split_manifest_sha256": hashlib.sha256(result.manifest_bytes()).hexdigest(),
        "split_audit_digest_sha256": result.audit_digest_sha256,
        "split_seed": result.seed,
        "training_partition": training_partition,
        "train_case_ids": list(result.partitions[training_partition]),
        "validation_partition": "validation10",
        "validation_case_ids": list(result.partitions["validation10"]),
    }
    _check_data(section)
    return section


def verify_cohort(record, manifest_bytes, sidecar_bytes, archive_sha256):
    """Check the record's cohort against a trusted P7 manifest pair and archive digest.

    ``manifest_bytes`` and ``sidecar_bytes`` must come from the trusted
    private split storage and ``archive_sha256`` from the authorized external
    dataset record, never from the record itself. Every ``data`` field is
    compared. Messages are category-level: they name fields, never case or
    patient identifiers, and P7's own error text is not forwarded.
    """
    if type(record) is not RunRecord:
        raise RunRecordValidationError("record must be a RunRecord")
    if type(archive_sha256) is not str or not _HEX64_RE.match(archive_sha256):
        raise RunRecordValidationError("archive_sha256 must be 64 lowercase hex digits")
    try:
        result = _splits.validate_split_manifest(manifest_bytes, sidecar_bytes)
    except _splits.SplitError:
        raise CohortMismatchError("split manifest failed strict P7 validation") from None
    d = record.as_dict()["data"]
    expected = cohort_section(result, d["training_partition"], archive_sha256)
    bad = sorted(k for k in expected if expected[k] != d[k])
    if bad:
        raise CohortMismatchError("cohort does not match the trusted split manifest or archive "
                                  "digest: %s" % ", ".join(bad))


def evaluation_section(arm, policy=None, policy_frozen=False):
    """The ``evaluation`` section bound to the running code's evaluator identity."""
    if arm not in ARMS:
        raise RunRecordValidationError("arm must be one of %s" % (list(ARMS),))
    if ARM_CONTRACT[arm]["discretization"] == "argmax":
        if policy is not None:
            raise RunRecordValidationError("arm %s uses argmax; no threshold policy" % arm)
        disc = {"kind": "argmax"}
    else:
        if policy is None:
            policy = _inverse.ThresholdPolicy()
        if not isinstance(policy, _inverse.ThresholdPolicy):
            raise RunRecordValidationError("policy must be a ThresholdPolicy")
        text = repr(float(policy.threshold))
        if not _THRESHOLD_RE.match(text):
            raise RunRecordValidationError("threshold %s is not representable as 0.d with up to "
                                           "6 digits" % text)
        disc = {"kind": "threshold", "threshold": text, "comparison": policy.comparison,
                "version": policy.version}
    section = {
        "inverse_mapping_version": _inverse.INVERSE_MAPPING_VERSION,
        "discretization": disc,
        "metrics_version": _metrics.METRICS_VERSION,
        "hd95_convention_digest": _metrics.HD95_CONVENTION_DIGEST,
        "policy_frozen": policy_frozen,
    }
    _check_evaluation(section, arm)
    return section


# --------------------------------------------------------------------------
# A/B pairing
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class PairReport:
    """Outcome of check_ab_pair. Plan mismatches raise instead of reporting."""

    mode: str
    lifecycle: str                  # "planned" or "terminal"
    a_run_id: str
    b_run_id: str
    a_plan_digest: str
    b_plan_digest: str
    training_partition: str
    n_train: int
    issues: tuple                   # visible problems; any issue blocks certification
    notes: tuple                    # informational (non-consequential deviations)
    measured_differences: tuple     # (field, a_value, b_value) for expected arm differences
    valid_completed_comparison: bool
    primary_records_compatible: bool  # record-level n=40 compatibility only; not eligibility
    disclaimer: str = PAIR_DISCLAIMER

    @property
    def summary(self):
        if self.lifecycle == "planned":
            state = "plans match; no execution evidence yet"
        elif self.valid_completed_comparison:
            state = "completed runs with matched declared conditions and equal recorded budgets"
        else:
            state = "plans match, but the completed comparison has %d issue(s)" % len(self.issues)
        return "%s pair (%s): %s. %s" % (self.mode, self.training_partition, state,
                                         self.disclaimer)


def _diff(a, b, path, out):
    if type(a) is dict and type(b) is dict:
        for k in sorted(set(a) | set(b)):
            sub = path + "." + k if path else k
            if k not in a or k not in b:
                out.append(sub)
            else:
                _diff(a[k], b[k], sub, out)
    elif a != b or type(a) is not type(b):
        out.append(path)


def _strip_allowed(plan):
    plan = copy.deepcopy(plan)
    plan.pop("run_id")
    for k in ("arm", "input_channels", "feature_set", "feature_definitions_version",
              "input_width_adaptation"):
        plan["model"].pop(k)
    plan["model"]["config"].pop("input_width", None)
    return plan


def _evidence_issues(name, r):
    """Per-record reasons a completed training comparison cannot be certified."""
    issues = []
    if not any(u["status"] == "pinned" for u in r["code"]["upstream"]):
        issues.append("%s upstream identity is a placeholder or missing (incomplete "
                      "declaration, not an actual OctreeNCA run)" % name)
    if r["record_status"] != "completed":
        if r["record_status"] == "failed":
            issues.append("%s run failed (%s)" % (name, r["failure_code"]))
        return issues
    o, t = r["outcome"], r["training"]
    steps = o["steps_completed"]["value"]
    if steps < t["max_steps"]:
        issues.append("%s stopped early: outcome.steps_completed is below training.max_steps"
                      % name)
    if o["samples_seen"]["value"] != steps * t["sampler"]["samples_per_step"]:
        issues.append("%s outcome.samples_seen does not equal steps_completed x "
                      "sampler.samples_per_step" % name)
    if t["planned_epochs"] is not None and _observed(o["epochs_completed"]) and \
            o["epochs_completed"]["value"] != t["planned_epochs"]:
        issues.append("%s outcome.epochs_completed differs from training.planned_epochs" % name)
    return issues


def check_ab_pair(a, b, mode="exploratory", split_manifest=None):
    """Check that Arm A record ``a`` and Arm B record ``b`` declare compatible conditions.

    This is a preflight compatibility check on unsigned records. It is not a
    provenance, authorization or scientific gate and confers no confirmatory
    eligibility. ``mode="primary"`` requires train40 (n=40), the B-A contrast
    of plan v1.2; ``mode="exploratory"`` allows any equal protocol training
    partition. Both records must be planned (pre-registration check) or both
    terminal. Any plan difference outside PAIR_ALLOWED_DIFFERENCES raises
    PairingError naming field paths only.

    ``split_manifest`` is an optional ``(manifest_bytes, sidecar_bytes,
    archive_sha256)`` triple from trusted private storage and the authorized
    dataset record. Without it, cohort membership is unverified and reported
    as an issue. Terminal pairs also report, as issues, failed runs, early
    termination, budgets inconsistent with the declared schedule or between
    arms, missing evidence, placeholder upstream identity and consequential
    deviations. A pair with any issue is never a valid completed comparison.
    """
    if mode not in PAIR_MODES:
        raise PairingError("mode must be one of %s" % (list(PAIR_MODES),))
    if type(a) is not RunRecord or type(b) is not RunRecord:
        raise PairingError("a and b must be RunRecord instances")
    ra, rb = a.as_dict(), b.as_dict()
    errors = []
    if ra["model"]["arm"] != "A":
        errors.append("a must be an Arm A record")
    if rb["model"]["arm"] != "B":
        errors.append("b must be an Arm B record")
    if ra["run_id"] == rb["run_id"]:
        errors.append("run IDs must be distinct")
    sa, sb = ra["record_status"], rb["record_status"]
    if sa == "planned" and sb == "planned":
        lifecycle = "planned"
    elif sa in TERMINAL_STATUSES and sb in TERMINAL_STATUSES:
        lifecycle = "terminal"
    else:
        lifecycle = None
        errors.append("both records must be planned, or both terminal (got %s and %s)" % (sa, sb))
    if mode == "primary":
        for name, r in (("a", ra), ("b", rb)):
            if r["data"]["training_partition"] != PRIMARY_TRAIN_PARTITION:
                errors.append("primary mode requires %s (n=40) for %s"
                              % (PRIMARY_TRAIN_PARTITION, name))
    diffs = []
    _diff(_strip_allowed(_plan_object(ra)), _strip_allowed(_plan_object(rb)), "", diffs)
    if diffs:
        errors.append("plan fields differ: %s" % ", ".join(diffs))
    if errors:
        raise PairingError("; ".join(errors))

    if split_manifest is not None:
        if type(split_manifest) is not tuple or len(split_manifest) != 3:
            raise PairingError("split_manifest must be (manifest_bytes, sidecar_bytes, "
                               "archive_sha256)")
        for name, rec in (("a", a), ("b", b)):
            try:
                verify_cohort(rec, *split_manifest)
            except RunRecordValidationError:
                raise PairingError("cohort verification failed for %s" % name) from None

    issues, notes, measured = [], [], []
    if split_manifest is None:
        issues.append("cohort membership not verified against a trusted split manifest")
    if not ra["evaluation"]["policy_frozen"]:
        notes.append("evaluation policy not yet frozen (D28: freeze before final testing)")
    for name, r in (("A", ra), ("B", rb)):
        for dv in r["deviations"]:
            (issues if dv["consequential"] else notes).append(
                "%s deviation %s (%s)" % (name, dv["code"],
                                          "consequential" if dv["consequential"] else
                                          "declared non-consequential"))
    if lifecycle == "terminal":
        oa, ob = ra["outcome"], rb["outcome"]
        issues.extend(_evidence_issues("A", ra) + _evidence_issues("B", rb))
        for k in OUTCOME_FIELDS:
            for name, o in (("A", oa), ("B", ob)):
                if _observed(o[k]):
                    continue
                reason = o[k]["unavailable"]
                if reason == "not_applicable":   # validated: CPU-only GPU memory or no epochs
                    notes.append("%s outcome.%s is not applicable" % (name, k))
                else:
                    issues.append("missing evidence: %s outcome.%s is %s" % (name, k, reason))
        for k in BUDGET_FIELDS:
            if _observed(oa[k]) and _observed(ob[k]) and oa[k]["value"] != ob[k]["value"]:
                issues.append("unequal recorded training budget: outcome.%s" % k)
        for k in MEASURED_FIELDS:
            if _observed(oa[k]) and _observed(ob[k]) and oa[k]["value"] != ob[k]["value"]:
                measured.append((k, oa[k]["value"], ob[k]["value"]))
    else:
        issues.extend(i for i in _evidence_issues("A", ra) + _evidence_issues("B", rb))
    valid = lifecycle == "terminal" and not issues
    return PairReport(
        mode=mode, lifecycle=lifecycle, a_run_id=ra["run_id"], b_run_id=rb["run_id"],
        a_plan_digest=ra["plan_digest_sha256"], b_plan_digest=rb["plan_digest_sha256"],
        training_partition=ra["data"]["training_partition"],
        n_train=len(ra["data"]["train_case_ids"]), issues=tuple(issues), notes=tuple(notes),
        measured_differences=tuple(measured), valid_completed_comparison=valid,
        primary_records_compatible=valid and mode == "primary")


# --------------------------------------------------------------------------
# Write-once publication (single lifecycle writer per run; trusted local dirs)
# --------------------------------------------------------------------------

# Indirection points so tests can inject failures.
_link = os.link
_fsync = os.fsync
_write = os.write

_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def record_filename(run_id, slot):
    """``<run_id>.<slot>.json``; completed and failed share the ``terminal`` slot."""
    if type(run_id) is not str or not _RUN_ID_RE.match(run_id):
        raise RunManifestError("invalid run_id")
    if slot not in SLOTS:
        raise RunManifestError("slot must be one of %s" % (list(SLOTS),))
    return "%s.%s.json" % (run_id, slot)


def _check_parent(parent, error):
    if not _splits._normalized_parent(parent):
        raise error("parent must be a normalized str path (no trailing slash, '.' or '..')")
    try:
        st = os.lstat(parent)
    except OSError:
        raise error("parent directory does not exist")
    if not stat.S_ISDIR(st.st_mode):
        raise error("parent must be a real directory, not a symlink or file")
    if _splits._inside_git_tree(parent):
        raise error("refusing to use a directory inside a Git work tree")


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | _O_DIRECTORY | _O_CLOEXEC)
    try:
        _fsync(fd)
    finally:
        os.close(fd)


def _same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _existing(parent, run_id):
    found = {}
    for slot in SLOTS:
        try:
            found[slot] = read_run_record(parent, run_id, slot)
        except RunRecordNotFoundError:
            pass
    return found


def publish_run_record(parent, record):
    """Publish ``record`` as ``parent/<run_id>.<slot>.json``, never overwriting.

    The record is written to a private temporary file, fsynced, and made
    visible with one ``os.link`` that fails if the name exists. A linked final
    file is never removed, even if later cleanup or the directory fsync fails.
    The lifecycle precondition (a valid transition from the run's existing
    records) is checked before writing. That check and the link are not one
    atomic step across different slots, so concurrent writers of different
    statuses for one run are unsupported: one lifecycle writer per run.
    Concurrent publication of the same slot is safe (exactly one wins).
    Returns the final path.
    """
    if type(record) is not RunRecord:
        raise RunRecordWriteError("record must be a RunRecord")
    _check_parent(parent, RunRecordWriteError)
    run_id, status = record.run_id, record.status
    slot = SLOT_OF_STATUS[status]
    name = record_filename(run_id, slot)
    final = os.path.join(parent, name)
    existing = _existing(parent, run_id)
    if slot in existing or os.path.lexists(final):
        raise RunRecordExistsError("%s record for this run already exists; nothing was written"
                                   % slot)
    if status == "planned":
        if existing:
            raise LifecycleError("later records exist without a planned record")
    else:
        if "planned" not in existing:
            raise LifecycleError("a %s record needs a published planned record" % status)
        if "terminal" in existing:
            raise LifecycleError("the run already has a terminal record")
        if status == "running":
            prev = existing["planned"]
        else:
            prev = existing.get("running", existing["planned"])
        check_transition(prev, record)
        if status != "running" and "running" in existing:
            check_transition(existing["planned"], existing["running"])

    tmp = os.path.join(parent, ".%s.%s.tmp-%s" % (run_id, slot, secrets.token_hex(8)))
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC, 0o600)
    except OSError as exc:
        # Nothing was created by this attempt, so nothing is removed.
        raise RunRecordWriteError("could not create a private temporary file: %s"
                                  % exc.strerror) from None
    try:
        try:
            view = memoryview(record.data)
            while view:
                n = _write(fd, view)
                if n <= 0:
                    raise OSError(errno.EIO, "short write")
                view = view[n:]
            _fsync(fd)
        finally:
            os.close(fd)
    except BaseException as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        if isinstance(exc, OSError):
            raise RunRecordWriteError("publication failed before commit: %s" % exc.strerror)
        raise

    try:
        _link(tmp, final)
    except BaseException as exc:
        published = _same_file(tmp, final)
        try:
            os.unlink(tmp)
        except OSError:
            pass
        if published:
            if isinstance(exc, OSError):
                raise RunRecordWriteError("the commit reported an error but the record is "
                                          "published; durability is not confirmed")
            raise
        if isinstance(exc, FileExistsError):
            raise RunRecordExistsError("%s record for this run already exists; nothing was "
                                       "written" % slot)
        if isinstance(exc, OSError):
            raise RunRecordWriteError("publication failed: %s" % exc.strerror)
        raise

    problems = []
    try:
        os.unlink(tmp)
    except OSError as exc:
        problems.append("temporary file cleanup failed (%s)" % exc.strerror)
    try:
        _fsync_dir(parent)
    except OSError as exc:
        problems.append("parent directory fsync failed (%s)" % exc.strerror)
    if problems:
        raise RunRecordWriteError("record published at %s, but %s; durability is not confirmed"
                                  % (name, "; ".join(problems)))
    return final


def read_run_record(parent, run_id, slot):
    """Read and strictly validate one published record; fail closed otherwise."""
    name = record_filename(run_id, slot)
    _check_parent(parent, RunRecordNotFoundError)
    try:
        dfd = os.open(parent, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    except OSError:
        raise RunRecordNotFoundError("parent is missing or not a real directory")
    try:
        try:
            fd = os.open(name, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC, dir_fd=dfd)
        except FileNotFoundError:
            raise RunRecordNotFoundError("no published %s record for this run" % slot)
        except OSError:
            raise RunRecordValidationError("%s is a symlink or cannot be opened safely" % name)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise RunRecordValidationError("%s is not a regular file" % name)
            if st.st_size > MAX_RECORD_BYTES:
                raise RunRecordValidationError("%s exceeds %d bytes" % (name, MAX_RECORD_BYTES))
            chunks, total = [], 0
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_RECORD_BYTES:
                    raise RunRecordValidationError("%s exceeds %d bytes"
                                                   % (name, MAX_RECORD_BYTES))
                chunks.append(chunk)
        finally:
            os.close(fd)
    finally:
        os.close(dfd)
    record = RunRecord(b"".join(chunks))
    if record.run_id != run_id or SLOT_OF_STATUS[record.status] != slot:
        raise RunRecordValidationError("%s holds a record for a different run or slot" % name)
    return record


def read_run_lifecycle(parent, run_id):
    """Read every published record of a run and validate the lifecycle order."""
    found = _existing(parent, run_id)
    if "planned" not in found:
        raise RunRecordNotFoundError("no planned record for this run")
    return validate_lifecycle(found[s] for s in SLOTS if s in found)


__all__ = [
    "ARMS", "ARM_CONTRACT", "BUDGET_FIELDS", "COMPLETED_REQUIRED", "CohortMismatchError",
    "NOT_APPLICABLE_OUTCOME_FIELDS",
    "LifecycleError", "MAX_RECORD_BYTES", "OUTCOME_FIELDS", "OUTCOME_INT_BOUNDS",
    "PAIR_ALLOWED_DIFFERENCES", "PAIR_DISCLAIMER", "PAIR_MODES", "PLAN_SECTIONS", "PLAN_VERSION",
    "PairReport", "PairingError", "RUNS_VERSION", "RunManifestError", "RunRecord",
    "RunRecordExistsError", "RunRecordNotFoundError", "RunRecordValidationError",
    "RunRecordWriteError", "SCHEMA_VERSION", "SLOTS", "STATUSES", "TRAIN_PARTITIONS",
    "TRANSITIONS", "UNAVAILABLE_REASONS", "LICENSED_UPSTREAM_REVISIONS", "advance",
    "build_run_record", "check_ab_pair", "check_transition", "cohort_section",
    "evaluation_section", "observed", "parse_run_record", "publish_run_record",
    "read_run_lifecycle", "read_run_record", "record_filename", "unavailable",
    "validate_lifecycle", "verify_cohort",
]
