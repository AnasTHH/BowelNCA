"""S2-2 real-split builder, P7 schema 2 and allowed-transfer manifest (synthetic records only).

Standard library only: runs in every CI job. The dataset-audit records here
are hand-built synthetic schema-2 dicts; the end-to-end test that consumes a
real ``run_audit`` output lives in test_audit_volumes.py (audit environment).
Nothing here is real data or a research result.
"""

import copy
import hashlib
import json
import os

import pytest

from bowelnca import runs as R
from bowelnca import splits as P7
from bowelnca import stage2 as S


def H(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _affine(sx, sy, sz):
    m = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, sz, 0.0], [0.0, 0.0, 0.0, 1.0]]
    return [[float(v).hex() for v in row] for row in m]


def make_audit(n=103, groups=((1, 2),), spacing=lambda i: (0.78125 if i % 3 else 1.5, 0.78125 if i % 3 else 1.5, 3.0),
               patient=lambda i: "P%03d" % i, group_patient=None):
    """A synthetic schema-2 dataset audit with ``n`` cases (case IDs 1..n)."""
    group_patient = group_patient or {}
    extracted = {}
    cases = []
    member_group = {m: "dup%03d" % (k + 1) for k, g in enumerate(groups) for m in g}
    for i in range(1, n + 1):
        img_path, lab_path = "images/%d.nii.gz" % i, "labels/%d.nii.gz" % i
        extracted[img_path] = H("img%d" % i)
        extracted[lab_path] = H("lab%d" % i)
        g = member_group.get(i)
        pid = group_patient.get(g, patient(min(m for m in groups[int(g[3:]) - 1]))) if g else patient(i)
        cases.append({
            "case_id": str(i), "numeric_id": i,
            "image": {"path": img_path, "file_sha256": extracted[img_path], "opened_ok": True,
                      "geometry_verified_mm": True, "canonical_affine_native_units": _affine(*spacing(i))},
            "label": {"path": lab_path, "file_sha256": extracted[lab_path], "opened_ok": True,
                      "alignment": {"verified": True, "canonical_grid_equal": True, "stored_grid_equal": True}},
            "alternate_labels": [], "patient_id": pid})
    extracted["README.txt"] = H("readme")
    cases[0]["alternate_labels"].append({"path": "second_labels/1_v2.nii.gz", "version": "v2"})
    extracted["second_labels/1_v2.nii.gz"] = H("alt")
    dup = [{"group_id": "dup%03d" % (k + 1), "members": [str(m) for m in g], "classification": "exact",
            "candidate_canonical": str(min(g))} for k, g in enumerate(groups)]
    return {
        "schema_version": "bowelnca.dataset-audit/2", "tool_version": "bowelnca.audit/1.3.0",
        "data_class": "synthetic", "status": "ready_for_human_review", "eligibility_established": False,
        "archive": {"sha256": H("archive"), "md5": "0" * 32, "md5_matches_published": True,
                    "extracted_files": extracted},
        "extraction_binding": {"verified": True},
        "coverage": {"layout_complete": True},
        "counts_match_report": {"image_label_pairs": False, "duplicate_image_groups": False,
                                "excluded_files": False, "unique_images": True},
        "identity": {"status": "complete", "group_status": [
            {"group_id": g["group_id"], "status": "same_patient"} for g in dup]},
        "cases": cases, "duplicate_groups": dup, "decoded_equal_candidates": [], "near_duplicates": [],
        "findings": [],
    }


def B(audit):
    return P7.canonical_json_bytes(audit)


def REC(**kw):
    d = dict(reference="recon-1", dataset_version="synthetic-v1", canonical_rule="lowest_numeric_case_id",
             canonical_of_group={"dup001": "1"}, in_plane_axes="RA",
             accepted_count_exceptions=("image_label_pairs", "duplicate_image_groups", "excluded_files"))
    d.update(kw)
    return S.Reconciliation(**d)


def build(audit=None, **kw):
    return S.build_real_split(B(audit or make_audit()), REC(**kw), allow_synthetic_audit=True)


def TM(res, audit, rec=None):
    return S.build_transfer_manifest(res, B(audit), rec or REC(), allow_synthetic_audit=True)


def VT(root, data, sidecar, res, audit):
    return S.verify_transfer_tree(root, data, sidecar, res, B(audit), REC(), allow_synthetic_audit=True)


# --------------------------------------------------------------------------
# P7 schema 2 and P8 compatibility
# --------------------------------------------------------------------------


def test_real_split_is_schema_2_and_validates():
    res = build()
    m = json.loads(res.manifest_bytes())
    assert m["schema_version"] == "bowelnca.splits-manifest/2" and m["synthetic"] is False
    assert m["source"]["dataset_audit_sha256"] == hashlib.sha256(B(make_audit())).hexdigest()
    assert m["source"]["status"].startswith("provisional")
    assert m["stratum_policy"]["status"].startswith("provisional")
    again = P7.validate_split_manifest(res.manifest_bytes(), res.sidecar_bytes())
    assert again.manifest_bytes() == res.manifest_bytes() and again.source == res.source
    alias = next(r for r in m["records"] if r["case_id"] == "2")
    assert alias["status"] == "excluded" and alias["canonical_case_id"] == "1"
    assert all("2" not in v for v in m["partitions"].values())
    spacings = {tuple(r["in_plane_spacing_mm"]) for r in m["records"]}
    assert spacings == {("0.78125", "0.78125"), ("1.5", "1.5")}


def test_schema_1_unchanged_and_same_allocation():
    res = build()
    v1 = P7.make_splits(res.audit, policy=res.policy)
    assert json.loads(v1.manifest_bytes())["schema_version"] == "bowelnca.splits-manifest/1"
    assert dict(v1.partitions) == dict(res.partitions)
    assert v1.source is None


def _resign(m):
    data = P7.canonical_json_bytes(m)
    return data, ("%s  splits.json\n" % hashlib.sha256(data).hexdigest()).encode("ascii")


@pytest.mark.parametrize("mutate, match", [
    (lambda m: m.__setitem__("synthetic", True), "synthetic must be false"),
    (lambda m: m.pop("source"), "exactly keys"),
    (lambda m: m["source"].__setitem__("status", "approved"), "fixed provisional"),
    (lambda m: m["source"].__setitem__("dataset_audit_schema_version", "bowelnca.dataset-audit/1"),
     "dataset audit schema"),
    (lambda m: m["source"].__setitem__("in_plane_axes", "AR"), "in_plane_axes"),
    (lambda m: m["notes"].__setitem__("stratum_policy", "approved"), "notes changed"),
    (lambda m: m.__setitem__("schema_version", "bowelnca.splits-manifest/3"), "schema"),
    (lambda m: m["source"].__setitem__("dataset_audit_sha256", "A" * 64), "64 lowercase hex"),
    (lambda m: m["source"].__setitem__("reconciliation_reference", "../x"), "reconciliation_reference"),
])
def test_schema_2_tampering_is_refused(mutate, match):
    m = json.loads(build().manifest_bytes())
    mutate(m)
    with pytest.raises(P7.ManifestValidationError, match=match):
        P7.validate_split_manifest(*_resign(m))


def test_consistent_source_rewrite_is_not_detected():
    """Documented limit: the source block is recorded, not authenticated. A
    consistent rewrite with a recomputed sidecar validates (as in P7 v1)."""
    m = json.loads(build().manifest_bytes())
    m["source"]["reconciliation_reference"] = "other-ref"
    assert P7.validate_split_manifest(*_resign(m)).source["reconciliation_reference"] == "other-ref"


def test_schema_1_manifest_cannot_carry_a_source():
    res = build()
    m = json.loads(P7.make_splits(res.audit, policy=res.policy).manifest_bytes())
    m["source"] = dict(res.source)
    with pytest.raises(P7.ManifestValidationError, match="exactly keys"):
        P7.validate_split_manifest(*_resign(m))


def test_p8_verify_cohort_accepts_schema_2_and_still_schema_1():
    res = build()
    v1 = P7.make_splits(res.audit, policy=res.policy)
    for result in (res, v1):
        data = R.cohort_section(result, "train40", H("authorized-archive"))
        assert data["split_manifest_sha256"] == hashlib.sha256(result.manifest_bytes()).hexdigest()
    # The two versions are different manifests: a record bound to one fails against the other.
    assert hashlib.sha256(res.manifest_bytes()).digest() != hashlib.sha256(v1.manifest_bytes()).digest()


def test_p8_verify_cohort_with_schema_2_records(monkeypatch):
    import test_runs as TR   # P8's own record builder, bound here to a schema-2 split
    res = build()
    v1 = P7.make_splits(res.audit, policy=res.policy)
    monkeypatch.setattr(TR, "split_result", lambda: res)
    rec = TR.planned()
    R.verify_cohort(rec, res.manifest_bytes(), res.sidecar_bytes(), TR.H("synthetic-archive"))
    with pytest.raises(R.CohortMismatchError, match="split_manifest_sha256"):
        R.verify_cohort(rec, v1.manifest_bytes(), v1.sidecar_bytes(), TR.H("synthetic-archive"))
    m = json.loads(res.manifest_bytes())
    m["schema_version"] = "bowelnca.splits-manifest/9"
    with pytest.raises(R.CohortMismatchError, match="strict P7 validation"):
        R.verify_cohort(rec, *_resign(m), TR.H("synthetic-archive"))
    monkeypatch.setattr(TR, "split_result", lambda: v1)
    R.verify_cohort(TR.planned(), v1.manifest_bytes(), v1.sidecar_bytes(), TR.H("synthetic-archive"))


# --------------------------------------------------------------------------
# Builder refusals (fail closed)
# --------------------------------------------------------------------------


def _with(**changes):
    a = make_audit()
    for path, value in changes.items():
        cur = a
        keys = path.split("__")
        for k in keys[:-1]:
            cur = cur[int(k)] if isinstance(cur, list) else cur[k]
        last = keys[-1]
        if isinstance(cur, list):
            cur[int(last)] = value
        else:
            cur[last] = value
    return a


@pytest.mark.parametrize("audit, match", [
    (_with(status="blocked"), "blocked"),
    (_with(schema_version="bowelnca.dataset-audit/1"), "schema must be"),
    (_with(data_class="restricted", archive__md5_matches_published=None), "published MD5"),
    (_with(extraction_binding={"verified": False}), "re-verified"),
    (_with(coverage={"layout_complete": False}), "layout"),
    (_with(coverage={}), "layout"),
    (_with(findings=[{"severity": "fatal", "code": "x"}]), "fatal"),
    (_with(counts_match_report__unique_images=None), "unique_images is not established"),
    (_with(counts_match_report__unique_images=False), "unique_images is different"),
    (_with(identity={"status": "partial", "group_status": []}), "identity"),
    (_with(identity__group_status=[{"group_id": "dup001", "status": "conflict"}]), "conflicting"),
    (_with(duplicate_groups__0__classification="voxels_equal_geometry_differs"), "amendment"),
    (_with(decoded_equal_candidates=[{"cases": ["3", "4"]}]), "acknowledged"),
    (_with(cases__5__label__alignment={"verified": False}), "alignment"),
    (_with(cases__5__image__geometry_verified_mm=False), "geometry"),
    (_with(cases__5__image__opened_ok=False), "validated image"),
    (_with(cases__5__patient_id=None), "patient evidence"),
])
def test_builder_refuses(audit, match):
    with pytest.raises(S.ReconciliationError, match=match):
        build(audit)


def test_restricted_audit_builds_without_the_test_flag():
    res = S.build_real_split(B(_with(data_class="restricted")), REC())
    assert res.source["dataset_audit_data_class"] == "restricted"


def test_synthetic_audit_needs_explicit_test_flag():
    with pytest.raises(S.ReconciliationError, match="restricted"):
        S.build_real_split(B(make_audit()), REC())


def test_non_canonical_or_duplicate_key_audit_bytes_are_refused():
    data = B(make_audit())
    with pytest.raises(S.ReconciliationError, match="canonical"):
        S.build_real_split(data.replace(b",", b", ", 1), REC(), allow_synthetic_audit=True)
    with pytest.raises(S.ReconciliationError, match="duplicate"):
        S.parse_dataset_audit(b'{"a":1,"a":2}')
    with pytest.raises(S.ReconciliationError):
        S.parse_dataset_audit(b'{"a":NaN}')


def test_count_exceptions_must_be_exact():
    with pytest.raises(S.ReconciliationError, match="not accepted"):
        build(accepted_count_exceptions=("image_label_pairs",))
    with pytest.raises(S.ReconciliationError, match="matches the report"):
        build(accepted_count_exceptions=("image_label_pairs", "duplicate_image_groups",
                                         "excluded_files", "unique_images"))


def test_canonical_choices_are_explicit_and_follow_the_rule():
    with pytest.raises(S.ReconciliationError, match="lowest_numeric"):
        build(canonical_of_group={"dup001": "2"})
    res = build(canonical_of_group={"dup001": "2"}, canonical_rule="explicit_per_group")
    assert json.loads(res.manifest_bytes())["source"]["canonical_rule"] == "explicit_per_group"
    with pytest.raises(S.ReconciliationError, match="exactly the audit's duplicate groups"):
        build(canonical_of_group={})
    with pytest.raises(S.ReconciliationError, match="not a member"):
        build(canonical_of_group={"dup001": "7"}, canonical_rule="explicit_per_group")


def test_acknowledged_candidates_stay_distinct():
    a = _with(decoded_equal_candidates=[{"cases": ["3", "4"]}], near_duplicates=[{"cases": ["5", "6"]}])
    a["counts_match_report"]["unique_images"] = None
    res = build(a, distinct_candidates=(("3", "4"), ("6", "5")),
                accepted_count_exceptions=("image_label_pairs", "duplicate_image_groups",
                                           "excluded_files", "unique_images"))
    m = json.loads(res.manifest_bytes())
    assert {r["status"] for r in m["records"] if r["case_id"] in "3456"} == {"canonical"}
    with pytest.raises(S.ReconciliationError, match="acknowledged"):
        build(a, distinct_candidates=(("3", "4"), ("5", "6"), ("7", "8")),
              accepted_count_exceptions=("image_label_pairs", "duplicate_image_groups",
                                         "excluded_files", "unique_images"))


def test_p7_rules_still_apply_through_the_builder():
    with pytest.raises(S.ReconciliationError, match="P7 refused.*102"):
        build(make_audit(n=104))                    # 103 canonical
    with pytest.raises(S.ReconciliationError, match="P7 refused"):
        build(make_audit(patient=lambda i: "P%03d" % (i // 2)))   # repeated patients


def test_in_plane_axes_choose_the_canonical_pair():
    m = json.loads(build(in_plane_axes="RS").manifest_bytes())
    assert {tuple(r["in_plane_spacing_mm"]) for r in m["records"]} == {("0.78125", "3"), ("1.5", "3")}


@pytest.mark.parametrize("kw", [
    dict(reference="../x"), dict(dataset_version=""), dict(canonical_rule="newest"),
    dict(in_plane_axes="XY"), dict(accepted_count_exceptions=("pairs",)),
    dict(accepted_count_exceptions=("unique_images", "unique_images")),
    dict(distinct_candidates=(("3",),)), dict(distinct_candidates=(("3", "4"), ("4", "3"))),
    dict(canonical_of_group={"dup001": 1}),
])
def test_reconciliation_validation(kw):
    with pytest.raises(S.ReconciliationError):
        REC(**kw)


def test_decimal_spacing_conversion():
    assert S._decimal_mm(0.78125) == "0.78125"
    assert S._decimal_mm(3.0) == "3"
    assert S._decimal_mm(0.7812500000001) == "0.78125"
    assert S._decimal_mm(1.0000005) == "1.000001"
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(S.ReconciliationError):
            S._decimal_mm(bad)


# --------------------------------------------------------------------------
# Approved amendment: merged decoded-equal sets and the unique_image rule
# --------------------------------------------------------------------------


def make_amended_audit(n=106, decoded=(("1", "2", "3"), ("10", "11"), ("20", "21")), shape=(64, 64, 32)):
    """Audit like the real reconciliation case: one exact pair inside a
    decoded-equal triple, two more decoded-equal pairs, no identity evidence."""
    grouped = {int(c) for d in decoded for c in d}
    a = make_audit(n=n, spacing=lambda i: (1.5, 1.5, 3.0) if i in grouped
                   else (0.78125 if i % 3 else 1.5, 0.78125 if i % 3 else 1.5, 3.0))
    for c in a["cases"]:
        c["patient_id"] = None
        c["image"]["canonical_shape"] = list(shape)
    a["identity"] = {"status": "unknown", "cases_with_patient": 0, "repeated_patient_sets": 0,
                     "group_status": [{"group_id": "dup001", "status": "unknown"}]}
    a["decoded_equal_candidates"] = [{"cases": list(d)} for d in decoded]
    a["counts_match_report"] = {"image_label_pairs": True, "duplicate_image_groups": False,
                                "excluded_files": False, "unique_images": None}
    a["reported_counts"] = {"image_label_pairs": n, "duplicate_image_groups": 3, "excluded_files": 4,
                            "unique_images": n - 4}
    return a


def AREC(**kw):
    d = dict(canonical_of_group={"mrg001": "1", "mrg002": "10", "mrg003": "20"},
             merged_candidates=(("1", "2", "3"), ("10", "11"), ("20", "21")),
             patient_rule="unique_image", amendment_reference="amend-1",
             accepted_count_exceptions=())
    d.update(kw)
    return REC(**d)


def abuild(audit=None, **kw):
    return S.build_real_split(B(audit or make_amended_audit()), AREC(**kw), allow_synthetic_audit=True)


def test_duplicate_units_merge_exact_groups_into_decoded_sets():
    units = S.duplicate_units(make_amended_audit(), (("3", "1", "2"), ("11", "10"), ("20", "21")))
    assert units == [
        {"group_id": "mrg001", "members": ["1", "2", "3"], "candidate_canonical": "1"},
        {"group_id": "mrg002", "members": ["10", "11"], "candidate_canonical": "10"},
        {"group_id": "mrg003", "members": ["20", "21"], "candidate_canonical": "20"}]
    # Without merges the exact groups are unchanged.
    assert S.duplicate_units(make_amended_audit(), ()) == [
        {"group_id": "dup001", "members": ["1", "2"], "candidate_canonical": "1"}]
    # A decoded set that touches no exact group, and an untouched exact group, both survive.
    a = make_amended_audit(decoded=(("10", "11"),))
    assert [u["group_id"] for u in S.duplicate_units(a, (("10", "11"),))] == ["dup001", "mrg001"]


def test_amended_split_merges_aliases_and_counts_one_patient_per_image():
    res = abuild()
    m = json.loads(res.manifest_bytes())
    recs = {r["case_id"]: r for r in m["records"]}
    assert [c for c, r in sorted(recs.items()) if r["status"] == "excluded"] == ["11", "2", "21", "3"]
    assert recs["3"]["canonical_case_id"] == "1" and recs["3"]["duplicate_group"] == "mrg001"
    assert recs["3"]["patient_id"] == recs["1"]["patient_id"] == "img-1"
    assert recs["50"]["patient_id"] == "img-50"
    canonical = [r for r in recs.values() if r["status"] == "canonical"]
    assert len(canonical) == 102 and len({r["patient_id"] for r in canonical}) == 102
    assert m["source"]["canonical_rule"] == "lowest_numeric_case_id"
    # No excluded alias is anywhere in a partition, and the transfer lists none of them.
    flat = {c for part in m["partitions"].values() for c in part}
    assert len(flat) == 102 and not flat & {"2", "3", "11", "21"}
    data, _ = S.build_transfer_manifest(res, B(make_amended_audit()), AREC(), allow_synthetic_audit=True)
    listed = {f["case_id"] for f in json.loads(data)["files"]}
    assert len(listed) == 50 and not listed & {"2", "3", "11", "21"}


@pytest.mark.parametrize("kw, match", [
    (dict(canonical_of_group={"mrg001": "2", "mrg002": "10", "mrg003": "20"}), "lowest_numeric"),
    (dict(canonical_of_group={"dup001": "1"}), "exactly the audit's duplicate groups"),
    (dict(merged_candidates=(("1", "2", "3"), ("10", "11"))), "acknowledged"),
    (dict(merged_candidates=(("1", "2", "3"), ("10", "11")), distinct_candidates=(("20", "21"),),
          canonical_of_group={"mrg001": "1", "mrg002": "10"}), "duplicate_image_groups is 2"),
    (dict(accepted_count_exceptions=("duplicate_image_groups",)), "matches the report"),
    (dict(patient_rule="audit_evidence"), "identity evidence is not complete"),
])
def test_amended_builder_refuses(kw, match):
    with pytest.raises(S.ReconciliationError, match=match):
        abuild(**kw)


def test_merging_needs_same_grid_decoded_sets_and_no_identity_evidence():
    a = make_amended_audit()
    a["cases"][10]["image"]["canonical_shape"] = [64, 64, 31]          # case 11
    with pytest.raises(S.ReconciliationError, match="same canonical grid"):
        abuild(a)
    a = make_amended_audit()
    a["cases"][20]["image"]["canonical_affine_native_units"] = _affine(0.8, 0.8, 3.0)   # case 21
    with pytest.raises(S.ReconciliationError, match="same canonical grid"):
        abuild(a)
    a = make_amended_audit()
    a["near_duplicates"] = [{"cases": ["30", "31"]}]
    with pytest.raises(S.ReconciliationError, match="never near-duplicate"):
        abuild(a, merged_candidates=(("1", "2", "3"), ("10", "11"), ("20", "21"), ("30", "31")))
    a = make_amended_audit()
    a["cases"][40]["patient_id"] = "P041"
    with pytest.raises(S.ReconciliationError, match="no identity evidence"):
        abuild(a)
    a = make_amended_audit()
    a["identity"]["status"] = "partial"
    with pytest.raises(S.ReconciliationError, match="no identity evidence"):
        abuild(a)


@pytest.mark.parametrize("kw", [
    dict(merged_candidates=(("3", "4"),)),                                   # no amendment_reference
    dict(patient_rule="unique_image"),                                      # no amendment_reference
    dict(amendment_reference="amend-1"),                                    # reference without amendment
    dict(patient_rule="guess", amendment_reference="amend-1"),
    dict(merged_candidates=(("3",),), amendment_reference="amend-1"),
    dict(merged_candidates=(("3", "4"), ("4", "3")), amendment_reference="amend-1"),
    dict(merged_candidates=(("3", "4"),), distinct_candidates=(("3", "4"),), amendment_reference="amend-1"),
    dict(patient_rule="unique_image", amendment_reference="../x"),
])
def test_amendment_inputs_are_validated(kw):
    with pytest.raises(S.ReconciliationError):
        REC(**kw)


def test_unamended_behaviour_is_unchanged():
    # The original fixture still builds byte for byte the same with default amendment fields.
    assert build().manifest_bytes() == S.build_real_split(
        B(make_audit()), REC(merged_candidates=(), patient_rule="audit_evidence", amendment_reference=None),
        allow_synthetic_audit=True).manifest_bytes()


# --------------------------------------------------------------------------
# Allowed-transfer manifest
# --------------------------------------------------------------------------


def test_transfer_manifest_lists_exactly_development50():
    audit = make_audit()
    res = build(audit)
    data, sidecar = TM(res, audit)
    t = json.loads(data)
    assert t["schema_version"] == "bowelnca.transfer-manifest/1" and t["n_cases"] == 50
    dev = set(res.partitions["development50"])
    assert {f["case_id"] for f in t["files"]} == dev and len(t["files"]) == 100
    assert {f["role"] for f in t["files"]} == {"image", "label"}
    paths = {f["path"] for f in t["files"]}
    test_paths = {"%s/%s.nii.gz" % (k, c) for c in res.partitions["test52"] for k in ("images", "labels")}
    assert not paths & test_paths
    assert not {p for p in paths if p.startswith("second_labels/") or p == "README.txt"}
    assert not {"images/2.nii.gz", "labels/2.nii.gz"} & paths       # duplicate alias
    for f in t["files"]:
        assert audit["archive"]["extracted_files"][f["path"]] == f["sha256"]
    assert t["split_manifest_sha256"] == hashlib.sha256(res.manifest_bytes()).hexdigest()
    assert sidecar == ("%s  transfer.json\n" % hashlib.sha256(data).hexdigest()).encode()


def test_transfer_requires_the_bound_audit_and_a_real_split():
    audit = make_audit()
    res = build(audit)
    other = copy.deepcopy(audit)
    other["findings"] = []
    other["tool_version"] = "bowelnca.audit/1.3.1"
    with pytest.raises(S.TransferError, match="bound"):
        TM(res, other)
    v1 = P7.make_splits(res.audit, policy=res.policy)
    with pytest.raises(S.TransferError, match="schema-2"):
        TM(v1, audit)


def test_transfer_refuses_digest_drift_and_unsafe_paths():
    audit = make_audit()
    res = build(audit)
    dev = res.partitions["development50"][0]
    bad = copy.deepcopy(audit)
    bad["archive"]["extracted_files"]["images/%s.nii.gz" % dev] = H("changed")
    # The split is bound to the original audit bytes; rebind to the modified audit for this check.
    res2 = build(bad)
    assert dev in res2.partitions["development50"]   # allocation does not depend on digests
    with pytest.raises(S.TransferError, match="digest"):
        TM(res2, bad)
    assert not S._safe_relpath("../x") and not S._safe_relpath("/abs") and not S._safe_relpath("a//b")
    assert not S._safe_relpath("a/./b") and not S._safe_relpath("a\\b") and S._safe_relpath("a/b.nii.gz")


def _deliver(tmp_path, audit, res, mutate=None):
    data, _ = TM(res, audit)
    root = tmp_path / "delivered"
    for f in json.loads(data)["files"]:
        p = root / f["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    return str(root)


def test_verify_transfer_tree(tmp_path, monkeypatch):
    audit = make_audit()
    res = build(audit)
    data, sidecar = TM(res, audit)
    root = _deliver(tmp_path, audit, res)
    # The synthetic digests are H("img%d"); make the delivered contents hash to them.
    want = {f["path"]: f["sha256"] for f in json.loads(data)["files"]}
    monkeypatch.setattr(S, "_hash_regular", lambda p: want.get(os.path.relpath(p, root), H("other")))
    assert VT(root, data, sidecar, res, audit) == 100
    # Extra file, missing file, symlink, digest difference, foreign manifest.
    extra = os.path.join(root, "labels", "extra.nii.gz")
    open(extra, "wb").close()
    with pytest.raises(S.TransferMismatchError, match="0 missing, 1 extra"):
        VT(root, data, sidecar, res, audit)
    os.remove(extra)
    victim = os.path.join(root, *sorted(want)[0].split("/"))
    os.remove(victim)
    os.symlink("/etc/hostname", victim)
    with pytest.raises(S.TransferMismatchError, match="symlink"):
        VT(root, data, sidecar, res, audit)
    os.remove(victim)
    with pytest.raises(S.TransferMismatchError, match="1 missing"):
        VT(root, data, sidecar, res, audit)
    open(victim, "wb").close()
    monkeypatch.setattr(S, "_hash_regular", lambda p: H("tampered"))
    with pytest.raises(S.TransferMismatchError, match="100 delivered file"):
        VT(root, data, sidecar, res, audit)
    t = json.loads(data)
    t["files"] = t["files"][:-1]
    forged = P7.canonical_json_bytes(t)
    with pytest.raises(S.TransferMismatchError, match="trusted"):
        VT(root, forged, sidecar, res, audit)
    with pytest.raises(S.TransferMismatchError, match="normalized"):
        VT(root + "/", data, sidecar, res, audit)


# --------------------------------------------------------------------------
# Review round 1: re-derivation, fail-closed traversal, two-sided check
# --------------------------------------------------------------------------


def test_transfer_refuses_direct_p7_split_bound_to_a_blocked_audit():
    audit = make_audit()
    res = build(audit)
    blocked = copy.deepcopy(audit)
    blocked["status"] = "blocked"
    source = dict(res.source, dataset_audit_sha256=hashlib.sha256(B(blocked)).hexdigest())
    direct = P7.make_splits(res.audit, policy=res.policy, source=source)
    P7.validate_split_manifest(direct.manifest_bytes(), direct.sidecar_bytes())   # P7 replays it
    with pytest.raises(S.TransferError, match="blocked"):
        TM(direct, blocked)
    with pytest.raises(S.TransferError, match="blocked"):
        S.verify_transfer_tree("/nonexistent", b"", b"", direct, B(blocked), REC(),
                               allow_synthetic_audit=True)


def test_transfer_refuses_replayable_split_with_inconsistent_canonical_choice():
    audit = make_audit()
    res = build(audit)
    swapped = []
    for r in res.audit.records:
        if r.case_id == "1":
            r = P7.CaseRecord(case_id="1", patient_id=r.patient_id, duplicate_group=r.duplicate_group,
                              status="excluded", canonical_case_id="2",
                              in_plane_spacing_mm=r.in_plane_spacing_mm)
        elif r.case_id == "2":
            r = P7.CaseRecord(case_id="2", patient_id=r.patient_id, duplicate_group=r.duplicate_group,
                              status="canonical", canonical_case_id=None,
                              in_plane_spacing_mm=r.in_plane_spacing_mm)
        swapped.append(r)
    alt_audit = P7.SplitAudit(dataset_version=res.audit.dataset_version,
                              source_fingerprint_sha256=res.audit.source_fingerprint_sha256,
                              audit_verified=True, records=tuple(swapped))
    alt = P7.make_splits(alt_audit, policy=res.policy, source=dict(res.source))
    P7.validate_split_manifest(alt.manifest_bytes(), alt.sidecar_bytes())       # claims lowest ID
    with pytest.raises(S.TransferError, match="re-derived"):
        TM(alt, audit)
    # A different reconciliation than the one the split came from is refused too.
    with pytest.raises(S.TransferError, match="re-derived"):
        TM(res, audit, REC(reference="recon-2"))
    # A split made under another policy needs that policy stated explicitly.
    other_policy = P7.StratumPolicy(min_stratum_size=4)
    res4 = S.build_real_split(B(audit), REC(), policy=other_policy, allow_synthetic_audit=True)
    with pytest.raises(S.TransferError, match="re-derived"):
        TM(res4, audit)
    assert S.build_transfer_manifest(res4, B(audit), REC(), policy=other_policy,
                                     allow_synthetic_audit=True)


def _deliver_real(tmp_path, data):
    """Write the listed files with contents whose SHA-256 equals the synthetic digests."""
    root = tmp_path / "delivered"
    for f in json.loads(data)["files"]:
        p = root / f["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        num = f["path"].split("/")[1].split(".")[0]
        p.write_bytes(("img%s" if f["role"] == "image" else "lab%s").encode("ascii") % num.encode())
    return str(root)


def test_traversal_error_fails_closed_without_naming_paths(tmp_path, monkeypatch):
    audit = make_audit()
    res = build(audit)
    data, sidecar = TM(res, audit)
    root = _deliver_real(tmp_path, data)
    assert VT(root, data, sidecar, res, audit) == 100
    hidden = os.path.join(root, "labels", "unreadable")
    os.mkdir(hidden)
    open(os.path.join(hidden, "extra.nii.gz"), "wb").close()
    real_scandir = os.scandir

    def scandir(path):
        if os.path.basename(path) == "unreadable":
            raise PermissionError(13, "Permission denied", path)
        return real_scandir(path)

    monkeypatch.setattr(S.os, "scandir", scandir)
    with pytest.raises(S.TransferMismatchError, match="could not be fully traversed") as e:
        VT(root, data, sidecar, res, audit)
    assert "unreadable" not in str(e.value) and root not in str(e.value)
    with pytest.raises(S.TransferMismatchError, match="could not be fully traversed"):
        S.measure_delivered_tree(root)
    monkeypatch.setattr(S.os, "scandir", real_scandir)
    with pytest.raises(S.TransferMismatchError, match="0 missing, 1 extra"):
        VT(root, data, sidecar, res, audit)


def test_unreadable_directory_fails_closed(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("permission bits do not restrict root")
    d = tmp_path / "t"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "x").write_bytes(b"x")
    os.chmod(str(d / "sub"), 0)
    try:
        with pytest.raises(S.TransferMismatchError, match="could not be fully traversed"):
            S.measure_delivered_tree(str(d))
    finally:
        os.chmod(str(d / "sub"), 0o700)


def test_measurement_refuses_special_entries_and_unsafe_names(tmp_path):
    d = tmp_path / "t"
    d.mkdir()
    os.mkfifo(str(d / "fifo"))
    with pytest.raises(S.TransferMismatchError, match="special"):
        S.measure_delivered_tree(str(d))
    os.remove(str(d / "fifo"))
    (d / "a b").write_bytes(b"x")
    with pytest.raises(S.TransferMismatchError, match="unsafe name"):
        S.measure_delivered_tree(str(d))
    os.remove(str(d / "a b"))
    os.symlink(str(tmp_path), str(d / "dirlink"))
    with pytest.raises(S.TransferMismatchError, match="symlink"):
        S.measure_delivered_tree(str(d))


def test_destination_measurement_needs_only_the_tree(tmp_path):
    """The destination process gets the delivered tree path and nothing else."""
    import subprocess
    import sys
    audit = make_audit()
    res = build(audit)
    data, sidecar = TM(res, audit)
    root = _deliver_real(tmp_path, data)
    src = os.path.dirname(os.path.dirname(os.path.abspath(S.__file__)))
    work = tmp_path / "destination-cwd"
    work.mkdir()
    proc = subprocess.run([sys.executable, "-I", "-B", "-c",
                           "import sys; sys.path.insert(0, sys.argv[1]); "
                           "from bowelnca import stage2; sys.exit(stage2.main(sys.argv[2:]))",
                           src, "measure-tree", root],
                          cwd=str(work), env={}, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr
    evidence = proc.stdout
    assert evidence == S.measure_delivered_tree(root)
    # The evidence holds no restricted digest, test path, alias, alternate or case identity.
    for secret in (res.source["dataset_audit_sha256"], res.audit.source_fingerprint_sha256,
                   hashlib.sha256(res.manifest_bytes()).hexdigest()):
        assert secret.encode() not in evidence
    ev = json.loads(evidence)
    assert set(ev) == {"schema_version", "tool_version", "n_files", "files"} and ev["n_files"] == 100
    assert all(set(f) == {"path", "sha256"} for f in ev["files"])
    test_paths = {"%s/%s.nii.gz" % (k, c) for c in res.partitions["test52"] for k in ("images", "labels")}
    assert not {f["path"] for f in ev["files"]} & test_paths
    # Restricted side: engineering comparison, then operational acceptance.
    assert S.compare_transfer_evidence(evidence, data, sidecar) == 100
    approval = S.OwnerTransferApproval(reference="approval-1",
                                       frozen_split_sha256=hashlib.sha256(res.manifest_bytes()).hexdigest(),
                                       authorized_transfer_sha256=hashlib.sha256(data).hexdigest())
    assert S.accept_transfer_evidence(evidence, data, sidecar, approval, allow_synthetic_audit=True) == 100
    with pytest.raises(S.TransferMismatchError, match="synthetic"):
        S.accept_transfer_evidence(evidence, data, sidecar, approval)
    with pytest.raises(S.TransferMismatchError, match="recorded approval"):
        S.accept_transfer_evidence(evidence, data, sidecar, None, allow_synthetic_audit=True)
    for kw, msg in (({"authorized_transfer_sha256": H("other")}, "authorized"),
                    ({"frozen_split_sha256": H("other")}, "frozen")):
        other = S.OwnerTransferApproval(**dict(dataclasses_asdict(approval), **kw))
        with pytest.raises(S.TransferMismatchError, match=msg):
            S.accept_transfer_evidence(evidence, data, sidecar, other, allow_synthetic_audit=True)
    with pytest.raises(S.TransferError):
        S.OwnerTransferApproval(reference="approval-1", frozen_split_sha256="x", authorized_transfer_sha256="y")
    # Tampered evidence: an extra file, a digest change, non-canonical bytes.
    extra = dict(ev, n_files=101, files=sorted(ev["files"] + [{"path": "zz/extra", "sha256": H("x")}],
                                               key=lambda f: f["path"]))
    with pytest.raises(S.TransferMismatchError, match="0 missing, 1 extra"):
        S.compare_transfer_evidence(P7.canonical_json_bytes(extra), data, sidecar)
    changed = copy.deepcopy(ev)
    changed["files"][0]["sha256"] = H("changed")
    with pytest.raises(S.TransferMismatchError, match="1 delivered file"):
        S.compare_transfer_evidence(P7.canonical_json_bytes(changed), data, sidecar)
    with pytest.raises(S.TransferMismatchError, match="non-canonical"):
        S.compare_transfer_evidence(evidence + b" ", data, sidecar)
    with pytest.raises(S.TransferMismatchError, match="sidecar"):
        S.compare_transfer_evidence(evidence, data, sidecar.replace(b"a", b"b", 1))
    assert S.main(["measure-tree"]) == 2
    assert S.main(["measure-tree", root + "/"]) == 1


def dataclasses_asdict(obj):
    import dataclasses
    return dataclasses.asdict(obj)


def test_real_file_hashing_is_regular_only(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert S._hash_regular(str(p)) == hashlib.sha256(b"abc").hexdigest()
    os.mkfifo(str(tmp_path / "fifo"))
    with pytest.raises(OSError):
        S._hash_regular(str(tmp_path / "fifo"))
    os.symlink(str(p), str(tmp_path / "link"))
    with pytest.raises(OSError):
        S._hash_regular(str(tmp_path / "link"))


def test_publish_and_read_transfer_manifest(tmp_path):
    audit = make_audit()
    res = build(audit)
    data, sidecar = TM(res, audit)
    out = tmp_path / "private"
    out.mkdir()
    final = S.publish_transfer_manifest(str(out), "t1", data, sidecar)
    assert os.path.islink(final)
    assert S.read_transfer_manifest(str(out), "t1") == (data, sidecar)
    target = os.path.join(str(out), os.readlink(final))
    assert oct(os.stat(target).st_mode & 0o777) == "0o700"
    assert oct(os.stat(os.path.join(target, "transfer.json")).st_mode & 0o777) == "0o600"
    with pytest.raises(S.TransferError, match="never overwritten"):
        S.publish_transfer_manifest(str(out), "t1", data, sidecar)
    with pytest.raises(S.TransferError, match="sidecar"):
        S.publish_transfer_manifest(str(out), "t2", data + b" ", sidecar)
    assert not os.path.lexists(os.path.join(str(out), "t2"))
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(S.TransferError, match="Git"):
        S.publish_transfer_manifest(str(repo), "t1", data, sidecar)
    with pytest.raises(S.TransferError, match="normalized"):
        S.publish_transfer_manifest(str(out) + "/", "t3", data, sidecar)
    os.chmod(os.path.join(target, "transfer.json"), 0o600)
    with open(os.path.join(target, "transfer.json"), "ab") as f:
        f.write(b" ")
    with pytest.raises(S.TransferError, match="sidecar"):
        S.read_transfer_manifest(str(out), "t1")
    with pytest.raises(S.TransferError, match="no published"):
        S.read_transfer_manifest(str(out), "missing")


def test_stage2_is_standard_library_only():
    import ast
    import bowelnca.stage2 as mod
    with open(mod.__file__) as f:
        tree = ast.parse(f.read())
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "numpy" not in names and "nibabel" not in names
