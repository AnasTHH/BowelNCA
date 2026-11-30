"""Tests for bowelnca.runs (D19 P8). Synthetic records only; files only in tmp_path."""

import copy
import functools
import hashlib
import json
import os
import subprocess
import threading

import pytest

from bowelnca import inverse as INV
from bowelnca import labels as LAB
from bowelnca import metrics as MET
from bowelnca import runs as R
from bowelnca import splits as S
from bowelnca import synthetic as P1

FP = hashlib.sha256(b"bowelnca-p8-synthetic-fixture").hexdigest()
H = lambda s: hashlib.sha256(s.encode("ascii")).hexdigest()  # noqa: E731
COMMIT = "0123456789abcdef0123456789abcdef01234567"
LICENSED = "0131eeb7282dd07651a59f336deaeddfbb1b53b7"


# --------------------------------------------------------------------------
# Builders (synthetic placeholders only)
# --------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def split_result():
    return S.make_splits(S.synthetic_audit_from_cohort(P1.synthetic_cohort(102, 7), "syn-p8", FP))


def environment():
    return {
        "python": R.observed("3.10.20"), "numpy": R.observed("1.24.4"),
        "torch": R.unavailable("not_applicable"), "cuda": R.unavailable("not_applicable"),
        "cudnn": R.unavailable("not_applicable"), "jetpack": R.unavailable("not_applicable"),
        "os": R.observed("synthetic-os"), "gpu_type": R.unavailable("not_applicable"),
        "power_mode": R.unavailable("not_applicable"),
        "system_memory_bytes": R.observed(16 * 2 ** 30),
        "gpu_memory_bytes": R.unavailable("not_applicable"),
    }


def model(arm):
    spec = R.ARM_CONTRACT[arm]
    feat = spec["features"]
    return {
        "arm": arm, "input_channels": spec["input_channels"],
        "output_classes": spec["output_classes"], "feature_set": spec["feature_set"],
        "feature_definitions_version": "syn-features/0" if feat else None,
        "input_width_adaptation": "first layer widened from 1 to 4 input channels" if feat
        else None,
        "config": {"architecture": "synthetic-placeholder", "levels": 3,
                   "steps_per_level": [10, 10, 20], "input_width": spec["input_channels"]},
    }


def training():
    return {
        "seed": 0, "max_steps": 1000, "planned_epochs": 25,
        "sampler": {"name": "patient-uniform", "samples_per_step": 1,
                    "epoch_definition": "one pass over every training patient"},
        "batch_size": 1, "patch_size_voxels": [64, 64, 16], "loss": "dice+bce",
        "optimizer": "adam", "learning_rate": "0.0016",
        "checkpoint_selection_rule": "last step (synthetic placeholder)",
    }


def plan(arm="A", run_id=None, partition="train40", purpose="synthetic", pinned=False):
    stage = "synthetic" if purpose == "synthetic" else "4"
    up = ({"name": "octreenca", "revision": LICENSED, "status": "pinned"} if pinned else
          {"name": "octreenca", "revision": "PLACEHOLDER", "status": "placeholder"})
    return dict(
        run_id=run_id or "syn-%s-%s" % (arm.lower(), partition),
        protocol={"plan_version": "v1.2", "stage": stage, "purpose": purpose},
        code={"repo_commit": COMMIT, "repo_tree_clean": True, "upstream": [up]},
        data=R.cohort_section(split_result(), partition, H("synthetic-archive")),
        environment=environment(), model=model(arm),
        pipeline={"preprocessing_version": "syn-pre/0", "preprocessing_config_sha256": H("pre"),
                  "augmentation_version": "syn-aug/0", "augmentation_config_sha256": H("aug"),
                  "label_mapping_version": LAB.LABEL_MAPPING_VERSION,
                  "postprocessing": "none"},
        evaluation=R.evaluation_section(arm),
        training=training(),
    )


def outcome(**over):
    o = {
        "steps_completed": R.observed(1000), "samples_seen": R.observed(1000),
        "epochs_completed": R.observed(25), "wall_clock_ms": R.observed(123456),
        "peak_gpu_memory_bytes": R.unavailable("not_applicable"),
        "peak_system_memory_bytes": R.observed(17 * 2 ** 30),
        "parameter_count": R.observed(12000), "checkpoint_sha256": R.observed(H("ckpt")),
        "checkpoint_bytes": R.observed(48000), "checkpoint_selected_step": R.observed(1000),
        "checkpoint_selected_utc": R.observed("2026-11-30T03:00:00Z"),
    }
    o.update(over)
    return o


def planned(arm="A", **kw):
    return R.build_run_record(record_status="planned", status_time_utc="2026-11-30T01:00:00Z",
                              **plan(arm, **kw))


def lifecycle(arm="A", final="completed", out=None, **kw):
    p = planned(arm, **kw)
    r = R.advance(p, record_status="running", status_time_utc="2026-11-30T02:00:00Z")
    if final == "completed":
        t = R.advance(r, record_status="completed", status_time_utc="2026-11-30T04:00:00Z",
                      outcome=out or outcome())
    else:
        t = R.advance(r, record_status="failed", status_time_utc="2026-11-30T04:00:00Z",
                      outcome=out or outcome(checkpoint_sha256=R.unavailable("not_reached")),
                      failure_code="oom")
    return p, r, t


def rebuild(record, mutate):
    """Mutate a record dict and rebuild it (the plan digest is recomputed)."""
    d = record.as_dict()
    mutate(d)
    d.pop("schema_version")
    d.pop("plan_digest_sha256")
    return R.build_run_record(**d)


def trusted():
    res = split_result()
    return (res.manifest_bytes(), res.sidecar_bytes(), H("synthetic-archive"))


def full(arm, out=None, final="completed", partition="train40"):
    """A terminal record with complete declared identity (pinned licensed upstream)."""
    return lifecycle(arm, final=final, out=out, partition=partition, purpose="exploratory",
                     pinned=True)[2]


def raw(d):
    return S.canonical_json_bytes(d)


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------

def test_round_trip_every_status():
    for rec in lifecycle("A") + lifecycle("B", final="failed")[2:]:
        again = R.parse_run_record(rec.data)
        assert again == rec and again.data == rec.data
        assert R.parse_run_record(R.build_run_record(
            **{k: v for k, v in rec.as_dict().items()
               if k not in ("schema_version", "plan_digest_sha256")}).data) == rec


def test_standalone_arm_a_needs_no_pair():
    # Image-only baseline: valid on its own at every protocol size, exploratory purpose.
    for part in R.TRAIN_PARTITIONS:
        recs = lifecycle("A", partition=part, purpose="exploratory")
        assert R.validate_lifecycle(recs) == recs
        assert recs[2].status == "completed"


def test_record_is_immutable():
    rec = planned()
    d = rec.as_dict()
    d["training"]["seed"] = 99
    assert rec.as_dict()["training"]["seed"] == 0
    with pytest.raises(Exception):
        rec.data = b"x"


def test_plan_digest_recomputed_not_supplied():
    d = planned().as_dict()
    d["plan_digest_sha256"] = H("forged")
    with pytest.raises(R.RunRecordValidationError, match="plan_digest"):
        R.parse_run_record(raw(d))
    d = planned().as_dict()
    d["training"]["seed"] = 1    # plan change without a new digest
    with pytest.raises(R.RunRecordValidationError, match="plan_digest"):
        R.parse_run_record(raw(d))


@pytest.mark.parametrize("path", [
    "run_id", "protocol.stage", "code.repo_commit", "data.split_seed", "environment.torch",
    "model.config", "pipeline.preprocessing_config_sha256", "evaluation.policy_frozen",
    "training.sampler.epoch_definition", "deviations", "outcome", "failure_code",
])
def test_missing_required_field(path):
    d = planned().as_dict()
    *head, last = path.split(".")
    obj = d
    for k in head:
        obj = obj[k]
    del obj[last]
    with pytest.raises(R.RunRecordValidationError):
        R.parse_run_record(raw(d))


@pytest.mark.parametrize("path,value", [
    ("extra", 1), ("protocol.extra", 1), ("training.sampler.extra", 1),
    ("environment.python", "3.10"), ("environment.python", {"value": "3.10", "unavailable":
                                                            "lost"}),
    ("environment.python", {"unavailable": "because"}),
    ("code.repo_commit", "ABC"), ("code.repo_tree_clean", False),
    ("protocol.purpose", "confirmatory"), ("protocol.plan_version", "v1.3"),
    ("training.seed", -1), ("training.seed", True), ("training.max_steps", 0),
    ("training.learning_rate", "0"), ("training.learning_rate", "1e5"),
    ("training.patch_size_voxels", [64, 64]), ("training.batch_size", 5000),
    ("training.loss", " padded"), ("training.loss", "x" * 501),
    ("model.input_channels", 4), ("model.feature_set", "mri+hessian3"),
    ("model.feature_definitions_version", "v1"), ("model.input_width_adaptation", "none"),
    ("model.config", {"a": {"b": {"c": {"d": 1}}}}), ("model.config", {"bad key": 1}),
    ("pipeline.label_mapping_version", "bowelnca.labels/0.9.0"),
    ("evaluation.metrics_version", "bowelnca.metrics/1.0.0"),
    ("evaluation.hd95_convention_digest", "0" * 64),
    ("evaluation.inverse_mapping_version", "bowelnca.inverse/0"),
    ("evaluation.discretization", {"kind": "argmax"}),
    ("data.training_partition", "test52"), ("data.validation_partition", "selection30"),
    ("status_time_utc", "2026-02-30T00:00:00Z"), ("status_time_utc", "2026-11-30 01:00:00"),
    ("record_status", "done"), ("deviations", [{"code": "x", "description": "y"}]),
])
def test_invalid_field(path, value):
    d = planned().as_dict()
    *head, last = path.split(".")
    obj = d
    for k in head:
        obj = obj[k]
    obj[last] = value
    with pytest.raises(R.RunRecordValidationError):
        R.parse_run_record(raw(d))


@pytest.mark.parametrize("data", [
    b'{"a":1.5}\n', b'{"a":NaN}\n', b'{"a":1,"a":2}\n', b'{"a":' + b"9" * 20 + b"}\n",
    b"[" * 7 + b"]" * 7 + b"\n", "{\"a\":\"é\"}\n".encode("utf-8"), b'{"a": 1}\n',
    b"not json", "text",
])
def test_strict_json(data):
    with pytest.raises(R.RunRecordValidationError):
        R.parse_run_record(data)


def test_oversize_rejected():
    with pytest.raises(R.RunRecordValidationError, match="exceeds"):
        R.parse_run_record(b" " * (R.MAX_RECORD_BYTES + 1))


def test_field_specific_integer_bounds():
    # 16 GiB in bytes has 11 digits: accepted (P7's 10-digit token limit would refuse it).
    rec = planned()
    assert rec.as_dict()["environment"]["system_memory_bytes"]["value"] == 16 * 2 ** 30
    _, _, t = lifecycle(out=outcome(peak_system_memory_bytes=R.observed(2 ** 50)))
    assert t.status == "completed"
    with pytest.raises(R.RunRecordValidationError, match="peak_system_memory_bytes"):
        lifecycle(out=outcome(peak_system_memory_bytes=R.observed(2 ** 50 + 1)))
    with pytest.raises(R.RunRecordValidationError, match="parameter_count"):
        lifecycle(out=outcome(parameter_count=R.observed(0)))


def test_upstream_pinning_limited_to_licensed_revision():
    assert R.LICENSED_UPSTREAM_REVISIONS == {"octreenca": LICENSED}
    pin = lambda rev: lambda d: d["code"]["upstream"][0].update(  # noqa: E731
        status="pinned", revision=rev)
    with pytest.raises(R.RunRecordValidationError, match="synthetic"):
        rebuild(planned(), pin(LICENSED))
    expl = planned(purpose="exploratory")
    assert rebuild(expl, pin(LICENSED)).as_dict()["code"]["upstream"][0]["status"] == "pinned"
    for rev in (COMMIT, "70f774232305b76330a75edef9fddda8ec960cab"):
        with pytest.raises(R.RunRecordValidationError, match="D12/D17"):
            rebuild(expl, pin(rev))
    with pytest.raises(R.RunRecordValidationError, match="D12/D17"):
        rebuild(expl, lambda d: d["code"]["upstream"][0].update(
            name="other", status="pinned", revision=LICENSED))


def test_unavailable_helper_reasons():
    with pytest.raises(R.RunRecordValidationError):
        R.unavailable("forgot")


# --------------------------------------------------------------------------
# Lifecycle
# --------------------------------------------------------------------------

def test_no_observations_before_terminal():
    for status in ("planned", "running"):
        with pytest.raises(R.RunRecordValidationError, match="outcome"):
            R.build_run_record(record_status=status, status_time_utc="2026-11-30T01:00:00Z",
                               outcome=outcome(), **plan())


@pytest.mark.parametrize("field", R.COMPLETED_REQUIRED)
def test_completed_requires_observed_evidence(field):
    with pytest.raises(R.RunRecordValidationError, match=field):
        lifecycle(out=outcome(**{field: R.unavailable("lost")}))


def test_failed_allows_unavailable_but_requires_code():
    _, _, t = lifecycle(final="failed")
    assert t.as_dict()["failure_code"] == "oom"
    r = lifecycle()[1]
    with pytest.raises(R.RunRecordValidationError, match="failure_code"):
        R.advance(r, record_status="failed", status_time_utc="2026-11-30T04:00:00Z",
                  outcome=outcome())
    with pytest.raises(R.RunRecordValidationError, match="failure_code"):
        R.advance(r, record_status="completed", status_time_utc="2026-11-30T04:00:00Z",
                  outcome=outcome(), failure_code="oom")


@pytest.mark.parametrize("over,match", [
    (dict(steps_completed=R.observed(1001)), "max_steps"),
    (dict(checkpoint_selected_step=R.observed(999), steps_completed=R.observed(998)),
     "checkpoint_selected_step"),
    (dict(checkpoint_selected_utc=R.observed("2026-11-30T05:00:00Z")), "checkpoint_selected_utc"),
])
def test_outcome_consistency(over, match):
    with pytest.raises(R.RunRecordValidationError, match=match):
        lifecycle(out=outcome(**over))


def test_transitions():
    p, r, t = lifecycle()
    R.check_transition(p, r)
    R.check_transition(r, t)
    pf = R.advance(p, record_status="failed", status_time_utc="2026-11-30T01:30:00Z",
                   outcome=outcome(checkpoint_sha256=R.unavailable("not_reached"),
                                   checkpoint_selected_utc=R.unavailable("not_reached")),
                   failure_code="aborted")
    R.validate_lifecycle((p, pf))
    for a, b in ((p, t), (r, p), (t, r), (p, p)):
        with pytest.raises(R.LifecycleError):
            R.check_transition(a, b)
    with pytest.raises(R.LifecycleError):
        R.validate_lifecycle((r, t))


def test_plan_change_across_transition_rejected():
    p, r, _ = lifecycle()
    changed = rebuild(r, lambda d: d["training"].update(max_steps=2000))
    with pytest.raises(R.LifecycleError, match="plan"):
        R.check_transition(p, changed)
    other = rebuild(r, lambda d: d.update(run_id="other-run"))
    with pytest.raises(R.LifecycleError, match="different runs"):
        R.check_transition(p, other)


def test_time_monotone_and_deviations_append_only():
    p = planned()
    with pytest.raises(R.LifecycleError, match="backwards"):
        R.advance(p, record_status="running", status_time_utc="2026-11-30T00:00:00Z")
    dev = {"code": "late-start", "description": "started two hours late",
           "consequential": False}
    r = R.advance(p, record_status="running", status_time_utc="2026-11-30T02:00:00Z",
                  new_deviations=[dev])
    t = R.advance(r, record_status="completed", status_time_utc="2026-11-30T04:00:00Z",
                  outcome=outcome())
    assert t.as_dict()["deviations"] == [dev]
    dropped = rebuild(t, lambda d: d.update(deviations=[]))
    with pytest.raises(R.LifecycleError, match="append-only"):
        R.check_transition(r, dropped)


# --------------------------------------------------------------------------
# Cohort binding to P7
# --------------------------------------------------------------------------

def test_cohort_from_p7_result():
    res = split_result()
    for part, n in R.TRAIN_PARTITIONS.items():
        d = R.cohort_section(res, part, H("a"))
        assert d["train_case_ids"] == list(res.partitions[part]) and len(d["train_case_ids"]) == n
        assert d["validation_case_ids"] == list(res.partitions["validation10"])
        assert d["split_manifest_sha256"] == hashlib.sha256(res.manifest_bytes()).hexdigest()
    with pytest.raises(R.RunRecordValidationError):
        R.cohort_section(res, "test52", H("a"))
    with pytest.raises(R.RunRecordValidationError):
        R.cohort_section(res.manifest_object(), "train40", H("a"))


def test_verify_cohort_against_manifest():
    res = split_result()
    rec = planned()
    R.verify_cohort(rec, *trusted())
    test_id = res.partitions["test52"][0]

    def swap(d):
        ids = d["data"]["train_case_ids"]
        ids[0] = test_id
        ids.sort()
    swapped = rebuild(rec, swap)
    with pytest.raises(R.CohortMismatchError) as exc:
        R.verify_cohort(swapped, *trusted())
    assert test_id not in str(exc.value)
    with pytest.raises(R.CohortMismatchError, match="strict P7 validation"):
        R.verify_cohort(rec, res.manifest_bytes(), b"0" * 64 + b"  splits.json\n",
                        H("synthetic-archive"))
    # The archive digest is checked against the caller's trusted value, not the record.
    with pytest.raises(R.CohortMismatchError, match="archive_sha256"):
        R.verify_cohort(rec, res.manifest_bytes(), res.sidecar_bytes(), H("authorized-archive"))
    with pytest.raises(R.RunRecordValidationError):
        R.verify_cohort(rec, res.manifest_bytes(), res.sidecar_bytes(), None)


def test_verify_cohort_never_forwards_p7_error_text():
    # A malformed but digest-consistent manifest: P7 names the case in its error.
    res = split_result()
    obj = res.manifest_object()
    sentinel = obj["records"][0]["case_id"]
    obj["records"][0]["stratum"] = "wrong-stratum"
    manifest = S.canonical_json_bytes(obj)
    sidecar = ("%s  splits.json\n" % hashlib.sha256(manifest).hexdigest()).encode("ascii")
    with pytest.raises(S.SplitError) as p7:
        S.validate_split_manifest(manifest, sidecar)
    assert sentinel in str(p7.value)          # P7 itself is identifying here
    with pytest.raises(R.CohortMismatchError) as exc:
        R.verify_cohort(planned(), manifest, sidecar, H("synthetic-archive"))
    assert sentinel not in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__


@pytest.mark.parametrize("mutate", [
    lambda d: d["train_case_ids"].pop(),
    lambda d: d.update(train_case_ids=d["train_case_ids"][:-1] + d["validation_case_ids"][:1]),
    lambda d: d.update(train_case_ids=list(reversed(d["train_case_ids"]))),
    lambda d: d.update(train_case_ids=d["train_case_ids"][:-1] + d["train_case_ids"][:1]),
    lambda d: d.update(training_partition="train30"),
])
def test_cohort_shape_rejected(mutate):
    with pytest.raises(R.RunRecordValidationError):
        rebuild(planned(), lambda d: mutate(d["data"]))


# --------------------------------------------------------------------------
# Evaluator binding
# --------------------------------------------------------------------------

def test_evaluation_bound_to_running_code():
    ev = R.evaluation_section("A")
    assert ev["metrics_version"] == MET.METRICS_VERSION
    assert ev["hd95_convention_digest"] == MET.HD95_CONVENTION_DIGEST
    assert ev["inverse_mapping_version"] == INV.INVERSE_MAPPING_VERSION
    assert ev["discretization"] == {"kind": "threshold", "threshold": "0.5", "comparison": ">",
                                    "version": INV.ThresholdPolicy().version}
    assert R.evaluation_section("D")["discretization"] == {"kind": "argmax"}
    t = R.evaluation_section("B", INV.ThresholdPolicy(0.35, ">="))["discretization"]
    assert (t["threshold"], t["comparison"]) == ("0.35", ">=")
    with pytest.raises(R.RunRecordValidationError):
        R.evaluation_section("D", INV.ThresholdPolicy())
    with pytest.raises(R.RunRecordValidationError):
        R.evaluation_section("A", INV.ThresholdPolicy(0.1234567))


def test_arm_contracts():
    for arm in R.ARMS:
        assert planned(arm).as_dict()["model"]["arm"] == arm
    with pytest.raises(R.RunRecordValidationError, match="input_width_adaptation"):
        rebuild(planned("B"), lambda d: d["model"].update(input_width_adaptation=None))
    with pytest.raises(R.RunRecordValidationError, match="output_classes"):
        rebuild(planned("D"), lambda d: d["model"].update(output_classes=2))


# --------------------------------------------------------------------------
# A/B pairing
# --------------------------------------------------------------------------

def test_planned_pair_matches_before_compute():
    rep = R.check_ab_pair(planned("A"), planned("B"), mode="primary")
    assert rep.lifecycle == "planned" and rep.n_train == 40
    assert not rep.valid_completed_comparison and not rep.primary_records_compatible
    assert "no execution evidence" in rep.summary and R.PAIR_DISCLAIMER in rep.summary
    assert any("not yet frozen" in n for n in rep.notes)
    assert any("placeholder" in i for i in rep.issues)


def test_completed_pair_valid_only_with_complete_identity_and_verified_cohort():
    b_out = outcome(parameter_count=R.observed(12345), wall_clock_ms=R.observed(200000))
    rep = R.check_ab_pair(full("A"), full("B", out=b_out), split_manifest=trusted())
    assert rep.mode == "exploratory" and rep.lifecycle == "terminal"
    assert rep.issues == () and rep.valid_completed_comparison
    assert not rep.primary_records_compatible          # exploratory mode
    assert ("parameter_count", 12000, 12345) in rep.measured_differences
    assert any("peak_gpu_memory_bytes is not applicable" in n for n in rep.notes)
    # Without the trusted split manifest, membership is unverified.
    rep = R.check_ab_pair(full("A"), full("B"))
    assert rep.issues == ("cohort membership not verified against a trusted split manifest",)
    assert not rep.valid_completed_comparison
    # Synthetic placeholder records are incomplete declarations, never valid comparisons.
    rep = R.check_ab_pair(lifecycle("A")[2], lifecycle("B")[2], split_manifest=trusted())
    assert sum("placeholder" in i for i in rep.issues) == 2 and not rep.valid_completed_comparison


def test_primary_compatibility_is_narrow_and_not_eligibility():
    rep = R.check_ab_pair(full("A"), full("B"), mode="primary", split_manifest=trusted())
    assert rep.valid_completed_comparison and rep.primary_records_compatible
    assert not hasattr(rep, "confirmatory_eligible")
    assert "confers no confirmatory eligibility" in rep.disclaimer
    # A frozen policy or a confirmatory purpose changes nothing here.
    frozen = [rebuild(full(arm), lambda d: d["evaluation"].update(policy_frozen=True))
              for arm in ("A", "B")]
    rep2 = R.check_ab_pair(*frozen, mode="primary", split_manifest=trusted())
    assert (rep2.valid_completed_comparison, rep2.primary_records_compatible) == (True, True)
    assert rep2.notes == tuple(n for n in rep.notes if "not yet frozen" not in n)


def test_cohort_verification_failure_in_pair_raises_without_ids():
    res = split_result()
    test_id = res.partitions["test52"][0]

    def swap(d):
        ids = d["data"]["train_case_ids"]
        ids[0] = test_id
        ids.sort()
    a, b = rebuild(full("A"), swap), rebuild(full("B"), swap)
    # Identical hand-edited cohorts pass structural pairing but are not verified...
    rep = R.check_ab_pair(a, b)
    assert not rep.valid_completed_comparison
    # ...and fail against the trusted manifest.
    with pytest.raises(R.PairingError, match="cohort verification failed") as exc:
        R.check_ab_pair(a, b, split_manifest=trusted())
    assert test_id not in str(exc.value)
    with pytest.raises(R.PairingError):
        R.check_ab_pair(full("A"), full("B"), split_manifest=trusted()[:2])


def test_exploratory_pairing_any_equal_size():
    rep = R.check_ab_pair(planned("A", partition="train20"), planned("B", partition="train20"))
    assert rep.n_train == 20 and rep.training_partition == "train20"
    rep = R.check_ab_pair(full("A", partition="train20"), full("B", partition="train20"),
                          split_manifest=trusted())
    assert rep.valid_completed_comparison and not rep.primary_records_compatible
    with pytest.raises(R.PairingError, match="train40"):
        R.check_ab_pair(planned("A", partition="train20"), planned("B", partition="train20"),
                        mode="primary")
    with pytest.raises(R.PairingError, match="data"):
        R.check_ab_pair(planned("A", partition="train20"), planned("B", partition="train30"))


@pytest.mark.parametrize("mutate", [
    lambda d: d["training"].update(seed=1),
    lambda d: d["training"].update(max_steps=999),
    lambda d: d["training"].update(batch_size=2),
    lambda d: d["training"].update(patch_size_voxels=[32, 64, 16]),
    lambda d: d["training"].update(optimizer="sgd"),
    lambda d: d["training"].update(learning_rate="0.001"),
    lambda d: d["training"].update(checkpoint_selection_rule="best validation Dice"),
    lambda d: d["training"]["sampler"].update(samples_per_step=2),
    lambda d: d["data"].update(split_manifest_sha256=H("other")),
    lambda d: d["data"].update(split_seed=43),
    lambda d: d["data"].update(archive_sha256=H("other")),
    lambda d: d["pipeline"].update(augmentation_version="syn-aug/1"),
    lambda d: d["pipeline"].update(preprocessing_config_sha256=H("other")),
    lambda d: d["pipeline"].update(postprocessing="largest component"),
    lambda d: d["evaluation"]["discretization"].update(threshold="0.4"),
    lambda d: d["evaluation"].update(policy_frozen=True),
    lambda d: d["environment"].update(torch=R.observed("2.1.0")),
    lambda d: d["environment"].update(gpu_type=R.observed("synthetic-gpu")),
    lambda d: d["code"].update(repo_commit="f" * 40),
    lambda d: d["protocol"].update(stage="4", purpose="exploratory"),
    lambda d: d["model"]["config"].update(levels=4),
])
def test_pair_rejects_each_non_allowed_difference(mutate):
    b = rebuild(planned("B"), mutate)
    with pytest.raises(R.PairingError, match="plan fields differ"):
        R.check_ab_pair(planned("A"), b)


def test_pair_rejects_single_case_id_change_without_leaking_ids():
    res = split_result()
    extra = res.partitions["train40"][0]

    def swap(d):
        ids = d["data"]["validation_case_ids"]
        ids[0] = res.partitions["test52"][0]
        ids.sort()
    b = rebuild(planned("B"), swap)
    with pytest.raises(R.PairingError) as exc:
        R.check_ab_pair(planned("A"), b)
    assert "data.validation_case_ids" in str(exc.value)
    assert extra not in str(exc.value) and res.partitions["test52"][0] not in str(exc.value)


def test_pair_allows_declared_arm_differences_only():
    a, b = planned("A"), planned("B")
    da, db = a.as_dict(), b.as_dict()
    diffs = []
    R._diff(R._plan_object(da), R._plan_object(db), "", diffs)
    assert sorted(diffs) == sorted(R.PAIR_ALLOWED_DIFFERENCES)
    R.check_ab_pair(a, b)


@pytest.mark.parametrize("a,b,match", [
    (lambda: planned("B"), lambda: planned("B", run_id="b2"), "Arm A"),
    (lambda: planned("A"), lambda: planned("A", run_id="a2"), "Arm B"),
    (lambda: planned("A"), lambda: planned("D"), "Arm B"),
    (lambda: planned("A", run_id="same"), lambda: planned("B", run_id="same"), "distinct"),
    (lambda: planned("A"), lambda: lifecycle("B")[2], "both"),
    (lambda: lifecycle("A")[1], lambda: lifecycle("B")[1], "both"),
])
def test_pair_structural_errors(a, b, match):
    with pytest.raises(R.PairingError, match=match):
        R.check_ab_pair(a(), b())


@pytest.mark.parametrize("b_out,match", [
    (outcome(steps_completed=R.observed(900), samples_seen=R.observed(900),
             checkpoint_selected_step=R.observed(900)), "budget: outcome.steps_completed"),
    (outcome(steps_completed=R.observed(900), samples_seen=R.observed(900),
             checkpoint_selected_step=R.observed(900)), "B stopped early"),
    (outcome(samples_seen=R.observed(999)), "budget: outcome.samples_seen"),
    (outcome(samples_seen=R.observed(999)), "B outcome.samples_seen does not equal"),
    (outcome(epochs_completed=R.observed(24)), "budget: outcome.epochs_completed"),
    (outcome(epochs_completed=R.observed(24)), "differs from training.planned_epochs"),
    (outcome(epochs_completed=R.unavailable("not_measured")), "missing evidence"),
    (outcome(wall_clock_ms=R.unavailable("lost")), "missing evidence: B outcome.wall_clock_ms"),
])
def test_completed_pair_issues_visible(b_out, match):
    rep = R.check_ab_pair(full("A"), full("B", out=b_out), split_manifest=trusted())
    assert any(match in i for i in rep.issues), rep.issues
    assert not rep.valid_completed_comparison and not rep.primary_records_compatible
    assert "issue" in rep.summary


def test_both_runs_short_is_still_not_certified():
    short = outcome(steps_completed=R.observed(10), samples_seen=R.observed(10),
                    epochs_completed=R.observed(1), checkpoint_selected_step=R.observed(10))
    rep = R.check_ab_pair(full("A", out=short), full("B", out=short), split_manifest=trusted())
    assert sum("stopped early" in i for i in rep.issues) == 2
    assert not rep.valid_completed_comparison


@pytest.mark.parametrize("over,match", [
    (dict(steps_completed=R.observed(0), samples_seen=R.observed(0),
          checkpoint_selected_step=R.observed(0)), "at least one step"),
    (dict(samples_seen=R.observed(0)), "at least one step"),
    (dict(parameter_count=R.unavailable("not_applicable")), "parameter_count"),
    (dict(checkpoint_selected_utc=R.unavailable("not_applicable")), "checkpoint_selected_utc"),
    (dict(wall_clock_ms=R.unavailable("not_applicable")), "wall_clock_ms"),
    (dict(peak_system_memory_bytes=R.unavailable("not_applicable")), "peak_system_memory"),
    (dict(epochs_completed=R.unavailable("not_applicable")), "epochs_completed"),
])
def test_core_evidence_cannot_be_hidden(over, match):
    with pytest.raises(R.RunRecordValidationError, match=match):
        lifecycle(out=outcome(**over))


def test_not_applicable_only_where_genuinely_inapplicable():
    # GPU memory: allowed only for a declared CPU-only run.
    gpu = lambda d: d["environment"].update(gpu_type=R.observed("synthetic-gpu"))  # noqa: E731
    with pytest.raises(R.RunRecordValidationError, match="peak_gpu_memory_bytes"):
        rebuild(lifecycle()[2], gpu)
    # Epochs: not_applicable required when the sampler has no epoch concept.
    no_ep = lambda d: d["training"].update(planned_epochs=None)  # noqa: E731
    ok = rebuild(lifecycle()[2], lambda d: (no_ep(d), d["outcome"].update(
        epochs_completed=R.unavailable("not_applicable"))))
    assert ok.as_dict()["outcome"]["epochs_completed"] == {"unavailable": "not_applicable"}
    with pytest.raises(R.RunRecordValidationError, match="planned_epochs"):
        rebuild(lifecycle()[2], no_ep)


def test_failed_run_and_consequential_deviation_block_certification():
    rep = R.check_ab_pair(full("A"), full("B", final="failed"), split_manifest=trusted())
    assert any("B run failed (oom)" in i for i in rep.issues)
    assert not rep.valid_completed_comparison
    p = planned("B", purpose="exploratory", pinned=True)
    r = R.advance(p, record_status="running", status_time_utc="2026-11-30T02:00:00Z",
                  new_deviations=[{"code": "restart", "description": "resumed after crash",
                                   "consequential": True}])
    t = R.advance(r, record_status="completed", status_time_utc="2026-11-30T04:00:00Z",
                  outcome=outcome())
    rep = R.check_ab_pair(full("A"), t, split_manifest=trusted())
    assert any("consequential" in i for i in rep.issues) and not rep.valid_completed_comparison


# --------------------------------------------------------------------------
# Publication (tmp_path only)
# --------------------------------------------------------------------------

def _read(path):
    with open(path, "rb") as fh:
        return fh.read()


def _listing(path):
    return sorted(os.listdir(str(path)))


def test_publish_lifecycle_and_read(tmp_path):
    p, r, t = lifecycle()
    parent = str(tmp_path)
    for rec in (p, r, t):
        final = R.publish_run_record(parent, rec)
        assert _read(final) == rec.data
        assert oct(os.stat(final).st_mode & 0o777) == oct(0o600)
    assert _listing(tmp_path) == sorted(R.record_filename(p.run_id, s) for s in R.SLOTS)
    assert R.read_run_lifecycle(parent, p.run_id) == (p, r, t)
    assert R.read_run_record(parent, p.run_id, "terminal") == t


def test_no_overwrite_and_single_terminal(tmp_path):
    p, r, t = lifecycle()
    parent = str(tmp_path)
    for rec in (p, r, t):
        R.publish_run_record(parent, rec)
    before = {n: _read(os.path.join(parent, n)) for n in _listing(tmp_path)}
    failed = R.advance(r, record_status="failed", status_time_utc="2026-11-30T04:00:00Z",
                       outcome=outcome(), failure_code="oom")
    for rec in (p, r, t, failed):
        with pytest.raises(R.RunRecordExistsError):
            R.publish_run_record(parent, rec)
    assert {n: _read(os.path.join(parent, n)) for n in _listing(tmp_path)} == before


def test_invalid_transitions_refused_before_any_file(tmp_path):
    p, r, t = lifecycle()
    parent = str(tmp_path)
    with pytest.raises(R.LifecycleError):
        R.publish_run_record(parent, r)        # running without planned
    with pytest.raises(R.LifecycleError):
        R.publish_run_record(parent, t)        # terminal without planned
    assert _listing(tmp_path) == []
    R.publish_run_record(parent, p)
    with pytest.raises(R.LifecycleError):
        R.publish_run_record(parent, t)        # completed straight after planned
    changed = rebuild(r, lambda d: d["training"].update(seed=5))
    with pytest.raises(R.LifecycleError):
        R.publish_run_record(parent, changed)  # plan changed
    assert _listing(tmp_path) == [R.record_filename(p.run_id, "planned")]


def test_concurrent_same_slot_writers_exactly_one_wins(tmp_path):
    parent = str(tmp_path)
    recs = [planned() for _ in range(8)]
    results = []
    barrier = threading.Barrier(len(recs))

    def go(rec):
        barrier.wait()
        try:
            R.publish_run_record(parent, rec)
            results.append("ok")
        except (R.RunRecordExistsError, R.LifecycleError):
            results.append("lost")
    threads = [threading.Thread(target=go, args=(rec,)) for rec in recs]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert results.count("ok") == 1
    assert _listing(tmp_path) == [R.record_filename(recs[0].run_id, "planned")]


def test_linked_record_survives_cleanup_and_fsync_errors(tmp_path, monkeypatch):
    parent = str(tmp_path)
    p = planned()

    def bad_fsync(fd):
        if os.path.isdir("/proc/self/fd/%d" % fd):
            raise OSError(5, "injected")
        return os.fsync(fd)
    monkeypatch.setattr(R, "_fsync", bad_fsync)
    with pytest.raises(R.RunRecordWriteError, match="published"):
        R.publish_run_record(parent, p)
    monkeypatch.undo()
    assert R.read_run_record(parent, p.run_id, "planned") == p
    assert _listing(tmp_path) == [R.record_filename(p.run_id, "planned")]


def test_link_error_after_commit_keeps_record(tmp_path, monkeypatch):
    parent = str(tmp_path)
    p = planned()

    def link_then_fail(src, dst):
        os.link(src, dst)
        raise OSError(5, "injected after link")
    monkeypatch.setattr(R, "_link", link_then_fail)
    with pytest.raises(R.RunRecordWriteError, match="published"):
        R.publish_run_record(parent, p)
    assert R.read_run_record(parent, p.run_id, "planned") == p
    assert _listing(tmp_path) == [R.record_filename(p.run_id, "planned")]


def test_failure_before_commit_leaves_nothing(tmp_path, monkeypatch):
    parent = str(tmp_path)
    monkeypatch.setattr(R, "_write", lambda fd, b: (_ for _ in ()).throw(OSError(28, "full")))
    with pytest.raises(R.RunRecordWriteError, match="before commit"):
        R.publish_run_record(parent, planned())
    monkeypatch.undo()
    monkeypatch.setattr(R, "_link", lambda s, d: (_ for _ in ()).throw(OSError(1, "denied")))
    with pytest.raises(R.RunRecordWriteError, match="failed"):
        R.publish_run_record(parent, planned())
    assert _listing(tmp_path) == []


def test_temp_name_collision_never_removes_foreign_file(tmp_path, monkeypatch):
    parent = str(tmp_path)
    p = planned()
    monkeypatch.setattr(R.secrets, "token_hex", lambda n: "0" * (2 * n))
    foreign = tmp_path / (".%s.planned.tmp-%s" % (p.run_id, "0" * 16))
    foreign.write_bytes(b"not ours")
    with pytest.raises(R.RunRecordWriteError, match="temporary file"):
        R.publish_run_record(parent, p)
    assert foreign.read_bytes() == b"not ours"
    assert _listing(tmp_path) == [foreign.name]


def test_refuses_git_work_tree(tmp_path):
    repo = tmp_path / "checkout"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    inner = repo / "records"
    inner.mkdir()
    for parent in (str(repo), str(inner)):
        with pytest.raises(R.RunRecordWriteError, match="Git"):
            R.publish_run_record(parent, planned())
        with pytest.raises(R.RunManifestError):
            R.read_run_record(parent, "x", "planned")
    assert sorted(os.listdir(str(inner))) == []


def test_refuses_unsafe_parents(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    for parent in (str(link), str(real) + "/", str(real) + "/.", str(tmp_path / "missing"),
                   str(real / ".." / "real"), "", b"/tmp"):
        with pytest.raises(R.RunRecordWriteError):
            R.publish_run_record(parent, planned())
    assert _listing(real) == []


def test_reader_fails_closed(tmp_path):
    parent = str(tmp_path)
    p = planned()
    name = R.record_filename(p.run_id, "planned")
    target = tmp_path / "elsewhere.json"
    target.write_bytes(p.data)
    (tmp_path / name).symlink_to(target)
    with pytest.raises(R.RunRecordValidationError, match="symlink"):
        R.read_run_record(parent, p.run_id, "planned")
    os.unlink(str(tmp_path / name))
    os.mkfifo(str(tmp_path / name))
    with pytest.raises(R.RunRecordValidationError, match="regular"):
        R.read_run_record(parent, p.run_id, "planned")
    os.unlink(str(tmp_path / name))
    (tmp_path / name).write_bytes(p.data[:-2] + b"\n")
    with pytest.raises(R.RunRecordValidationError):
        R.read_run_record(parent, p.run_id, "planned")
    os.unlink(str(tmp_path / name))
    (tmp_path / name).write_bytes(planned(run_id="other").data)
    with pytest.raises(R.RunRecordValidationError, match="different run"):
        R.read_run_record(parent, p.run_id, "planned")
    with pytest.raises(R.RunRecordNotFoundError):
        R.read_run_record(parent, "absent", "planned")
    with pytest.raises(R.RunManifestError):
        R.read_run_record(parent, "../x", "planned")
    with pytest.raises(R.RunManifestError):
        R.read_run_record(parent, p.run_id, "completed")


def test_lifecycle_read_detects_tampered_sequence(tmp_path):
    parent = str(tmp_path)
    p, r, t = lifecycle()
    R.publish_run_record(parent, p)
    # A record dropped in by another writer with a different plan is detected on read.
    alien = rebuild(r, lambda d: d["training"].update(seed=9))
    (tmp_path / R.record_filename(p.run_id, "running")).write_bytes(alien.data)
    with pytest.raises(R.LifecycleError):
        R.read_run_lifecycle(parent, p.run_id)
    with pytest.raises(R.RunRecordNotFoundError):
        R.read_run_lifecycle(parent, "absent")


def test_no_metric_fields_in_schema():
    text = json.dumps(lifecycle()[2].as_dict()).lower()
    for word in ("dice", "hd95_value", "hausdorff", "score"):
        assert word not in text.replace("dice+bce", "")


def test_module_is_independent_of_real_data_paths():
    src = _read(R.__file__).decode("utf-8")
    for word in ("/data/", "nnUNet_raw", "locked_test", "subprocess", "socket", "urllib"):
        assert word not in src
    assert copy.deepcopy(R.PAIR_ALLOWED_DIFFERENCES) == R.PAIR_ALLOWED_DIFFERENCES
