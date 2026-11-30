"""Tests for bowelnca.splits (D19 P7). Synthetic metadata only; files only in tmp_path."""

import ast
import dataclasses
import errno
import hashlib
import json
import os
import random
import subprocess
import sys
import threading

import pytest
from hypothesis import given
from hypothesis import strategies as st

import p7_reference as ref
from bowelnca import splits as S
from bowelnca import synthetic as P1

FP = hashlib.sha256(b"bowelnca-p7-synthetic-fixture").hexdigest()

# Regression pin: manifest SHA-256 for P1 synthetic_cohort(102, seed=7) under
# the default provisional policy. Must be identical on all CI platforms.
PINNED_P1_SEED7_MANIFEST_SHA256 = "d2f82201dd74734719eaf19f1b7d72bd1b86b661b0076ad5fc311429d8172b3c"


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------

def rec(cid, pid, sp=("1.25", "1.25"), group=None, status="canonical", canon=None):
    return S.CaseRecord(case_id=cid, patient_id=pid, duplicate_group=group, status=status,
                        canonical_case_id=canon, in_plane_spacing_mm=sp)


def cohort(spacings):
    """Canonical records SYN-C0001.. with unique patients; spacings: list of (pair, count)."""
    out = []
    i = 0
    for pair, count in spacings:
        for _ in range(count):
            i += 1
            out.append(rec("SYN-C%04d" % i, "SYN-P%04d" % i, pair))
    return out


DEFAULT_MIX = [(("1.25", "1.25"), 61), (("1.40", "1.40"), 31), (("0.90", "0.90"), 10)]


def audit(records, version="syn-v1"):
    return S.SplitAudit(dataset_version=version, source_fingerprint_sha256=FP,
                        audit_verified=True, records=records)


def p1_audit(seed=7, n=102):
    return S.synthetic_audit_from_cohort(P1.synthetic_cohort(n, seed), "syn-p1", FP)


def with_aliases(records, n_groups=6):
    """Add resolved duplicate groups: the first n_groups canonical cases each get
    excluded aliases (alternating one and two aliases) with the same patient."""
    out = list(records)
    k = 0
    for g in range(n_groups):
        base = records[g]
        out[g] = dataclasses.replace(base, duplicate_group="SYN-D%03d" % (g + 1))
        for _ in range(1 + g % 2):
            k += 1
            out.append(rec("SYN-X%04d" % k, base.patient_id, base.in_plane_spacing_mm,
                           group="SYN-D%03d" % (g + 1), status="excluded", canon=base.case_id))
    return out


def sets(result):
    return {k: set(v) for k, v in result.partitions.items()}


def check_invariants(result):
    p = sets(result)
    canonical = {r.case_id for r in result.audit.records if r.status == "canonical"}
    for name, size in S.PARTITION_SIZES.items():
        assert len(result.partitions[name]) == size
        assert list(result.partitions[name]) == sorted(result.partitions[name])
    assert p["test52"] | p["development50"] == canonical
    assert not p["test52"] & p["development50"]
    assert p["validation10"] | p["train40"] == p["development50"]
    assert not p["validation10"] & p["train40"]
    assert p["train20"] <= p["train30"] <= p["train40"]
    assert p["selection30"] == p["validation10"] | (p["train40"] - p["train20"])
    assert not p["selection30"] & (p["train20"] | p["test52"])
    by_id = {r.case_id: r for r in result.audit.records}
    homes = {}
    for name in ("test52", "validation10", "train40"):
        for c in p[name]:
            homes[by_id[c].patient_id] = homes.get(by_id[c].patient_id, set()) | {name}
    assert all(len(v) == 1 for v in homes.values())
    total = {name: 0 for name in S.PARTITION_NAMES}
    for row in result.strata:
        for name in S.PARTITION_NAMES:
            total[name] += row[name]
    assert total == dict(S.PARTITION_SIZES)
    assert sum(row["n"] for row in result.strata) == 102


def resign(obj):
    data = S.canonical_json_bytes(obj)
    side = ("%s  splits.json\n" % hashlib.sha256(data).hexdigest()).encode("ascii")
    return data, side


def redigest(obj):
    plain = [{k: v for k, v in r.items() if k != "stratum"} for r in obj["records"]]
    d = obj["dataset"]
    obj["dataset"]["audit_digest_sha256"] = hashlib.sha256(S.canonical_json_bytes({
        "schema_version": S.AUDIT_SCHEMA_VERSION, "dataset_version": d["version"],
        "source_fingerprint_sha256": d["source_fingerprint_sha256"], "audit_verified": True,
        "records": sorted(plain, key=lambda r: r["case_id"])})).hexdigest()
    return obj


# --------------------------------------------------------------------------
# Valid cohorts
# --------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 7, 2026])
def test_p1_cohorts_three_strata(seed):
    a = p1_audit(seed)
    r = S.make_splits(a)
    check_invariants(r)
    assert {row["stratum"] for row in r.strata} <= {"ip0.90x0.90", "ip1.25x1.25", "ip1.40x1.40",
                                                    "other"}
    expected = ref.partitions([(x.case_id, x.in_plane_spacing_mm) for x in a.records])
    assert {k: list(v) for k, v in r.partitions.items()} == expected


def test_single_stratum():
    r = S.make_splits(audit(cohort([(("1.25", "1.25"), 102)])))
    check_invariants(r)
    assert len(r.strata) == 1
    row = r.strata[0]
    assert (row["stratum"], row["n"], row["pooled"], row["below_min_size"]) == (
        "ip1.25x1.25", 102, False, False)
    assert row["test52"] == 52 and row["train20"] == 20


def test_extreme_imbalance_pools_into_undersized_other():
    recs = cohort([(("1.25", "1.25"), 100), (("0.90", "0.90"), 1), (("1.40", "1.40"), 1)])
    r = S.make_splits(audit(recs))
    check_invariants(r)
    rows = {row["stratum"]: dict(row) for row in r.strata}
    assert set(rows) == {"ip1.25x1.25", "other"}
    other = rows["other"]
    assert other["n"] == 2 and other["pooled"] and other["below_min_size"]
    assert other["source_strata"] == ("ip0.90x0.90", "ip1.40x1.40")
    assert other["test52"] + other["development50"] == 2


def test_rare_strata_pooled():
    recs = cohort([(("1.25", "1.25"), 95), (("1.40", "1.40"), 3), (("0.90", "0.90"), 2),
                   (("0.80", "0.80"), 2)])
    r = S.make_splits(audit(recs))
    check_invariants(r)
    rows = {row["stratum"]: dict(row) for row in r.strata}
    assert set(rows) == {"ip1.25x1.25", "ip1.40x1.40", "other"}
    assert rows["other"]["n"] == 4 and not rows["other"]["below_min_size"]
    assert rows["ip1.40x1.40"]["pooled"] is False


def test_resolved_duplicates_with_aliases():
    recs = with_aliases(cohort(DEFAULT_MIX), n_groups=8)
    assert len(recs) == 114
    r = S.make_splits(audit(recs))
    check_invariants(r)
    aliases = {x.case_id for x in r.audit.records if x.status == "excluded"}
    assert len(aliases) == 12
    for members in r.partitions.values():
        assert not aliases & set(members)
    m = r.manifest_object()
    assert sum(1 for x in m["records"] if x["stratum"] is None) == 12
    S.validate_split_manifest(r.manifest_bytes(), r.sidecar_bytes())


def test_input_order_independent_and_repeatable():
    recs = with_aliases(cohort(DEFAULT_MIX))
    first = S.make_splits(audit(recs)).manifest_bytes()
    for s in range(5):
        shuffled = list(recs)
        random.Random(s).shuffle(shuffled)
        assert S.make_splits(audit(shuffled)).manifest_bytes() == first
        assert S.make_splits(audit(tuple(shuffled))).manifest_bytes() == first


def test_axis_order_irrelevant():
    a = cohort(DEFAULT_MIX)
    b = [dataclasses.replace(x, in_plane_spacing_mm=x.in_plane_spacing_mm[::-1]) for x in a]
    b = [dataclasses.replace(x, in_plane_spacing_mm=("1.40", "1.25")) if i < 50 else x
         for i, x in enumerate(b)]
    a = [dataclasses.replace(x, in_plane_spacing_mm=("1.25", "1.40")) if i < 50 else x
         for i, x in enumerate(a)]
    ra, rb = S.make_splits(audit(a)), S.make_splits(audit(b))
    assert dict(ra.partitions) == dict(rb.partitions)


def test_pinned_manifest_digest():
    r = S.make_splits(p1_audit(7))
    assert hashlib.sha256(r.manifest_bytes()).hexdigest() == PINNED_P1_SEED7_MANIFEST_SHA256


def test_result_is_immutable():
    r = S.make_splits(p1_audit())
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.seed = 1
    with pytest.raises(TypeError):
        r.partitions["test52"] = ()
    assert isinstance(r.partitions["test52"], tuple)


def test_inputs_not_modified():
    recs = with_aliases(cohort(DEFAULT_MIX))
    before = list(recs)
    S.make_splits(audit(recs))
    assert recs == before


# --------------------------------------------------------------------------
# Strata keys and policy
# --------------------------------------------------------------------------

@pytest.mark.parametrize("pair,policy,key", [
    (("1.25", "1.25"), {}, "ip1.25x1.25"),
    (("1.40", "1.25"), {}, "ip1.25x1.40"),
    (("1.245", "1.3"), {}, "ip1.25x1.30"),
    (("1.245", "1.3"), {"rounding_mode": "ROUND_HALF_EVEN"}, "ip1.24x1.30"),
    (("1.255", "1.255"), {"rounding_mode": "ROUND_HALF_EVEN"}, "ip1.26x1.26"),
    (("0.9375", "0.9375"), {"rounding_mm": "0.1"}, "ip0.9x0.9"),
    (("0.9375", "0.9"), {"rounding_mm": "0.001"}, "ip0.900x0.938"),
    (("1.7", "2.2"), {"rounding_mm": "1"}, "ip2x2"),
    (("1.25", "001.25"), {}, "ip1.25x1.25"),
])
def test_stratum_keys(pair, policy, key):
    assert S.StratumPolicy(**policy).raw_key(pair) == key
    assert ref.spacing_key(pair, policy.get("rounding_mm", "0.01"),
                           policy.get("rounding_mode", "ROUND_HALF_UP")) == key


@pytest.mark.parametrize("kwargs", [
    {"rounding_mm": 0.01}, {"rounding_mm": "0.0001"}, {"rounding_mm": "2"},
    {"rounding_mm": "-0.01"}, {"rounding_mm": "1e-2"},
    {"rounding_mode": "ROUND_DOWN"}, {"rounding_mode": None},
    {"min_stratum_size": 0}, {"min_stratum_size": 103}, {"min_stratum_size": True},
    {"min_stratum_size": 3.0},
    {"pooled_name": "ip-other"}, {"pooled_name": "IPX"}, {"pooled_name": ""},
    {"pooled_name": "has space"}, {"pooled_name": "-x"}, {"pooled_name": 3},
    {"use_through_plane": True}, {"use_through_plane": 0},
])
def test_policy_bounds(kwargs):
    with pytest.raises(S.PolicyError):
        S.StratumPolicy(**kwargs)


@pytest.mark.parametrize("policy", [
    {}, {"rounding_mode": "ROUND_HALF_EVEN"}, {"rounding_mm": "0.1"}, {"min_stratum_size": 1},
    {"min_stratum_size": 12, "pooled_name": "pool"},
])
def test_reference_parity_policies(policy):
    recs = cohort([(("1.25", "1.25"), 50), (("1.245", "1.25"), 20), (("1.40", "1.40"), 15),
                   (("0.94", "0.94"), 11), (("0.90", "0.90"), 4), (("2.00", "1.95"), 2)])
    r = S.make_splits(audit(recs), policy=S.StratumPolicy(**policy))
    check_invariants(r)
    kw = {"rounding": policy.get("rounding_mm", "0.01"),
          "mode": policy.get("rounding_mode", "ROUND_HALF_UP"),
          "min_size": policy.get("min_stratum_size", 3),
          "pooled": policy.get("pooled_name", "other")}
    expected = ref.partitions([(x.case_id, x.in_plane_spacing_mm) for x in recs], **kw)
    assert {k: list(v) for k, v in r.partitions.items()} == expected
    S.validate_split_manifest(r.manifest_bytes(), r.sidecar_bytes())


# --------------------------------------------------------------------------
# Ranking and allocation, with literal hand-worked expectations
# --------------------------------------------------------------------------

def test_hand_worked_test_level():
    # 61*52 = 31*102 + 10; 31*52 = 15*102 + 82; 10*52 = 5*102 + 10.
    # Floors 31+15+5 = 51; the one leftover seat goes to the largest remainder (82).
    assert S.hamilton_quotas({"a": 61, "b": 31, "c": 10}, 52, 42, "test") == {
        "a": 31, "b": 16, "c": 5}
    assert ref.quotas({"a": 61, "b": 31, "c": 10}, 52, 42, "test") == {"a": 31, "b": 16, "c": 5}


def test_hand_worked_tie():
    # 5*5 = 2*10 + 5; 3*5 = 1*10 + 5; 2*5 = 1*10 + 0. Floors 2+1+1 = 4, one seat
    # left, tied remainders 5 and 5: the lower stratum rank key wins.
    first = min("ab", key=lambda s: S.stratum_rank_key(42, "test", s))
    q = S.hamilton_quotas({"a": 5, "b": 3, "c": 2}, 5, 42, "test")
    assert q == {"a": 2 + (first == "a"), "b": 1 + (first == "b"), "c": 1}
    assert q == {"a": 2, "b": 2, "c": 1}   # literal for seed 42, level "test"
    assert ref.quotas({"a": 5, "b": 3, "c": 2}, 5, 42, "test") == q


def test_rank_key_literal():
    h = hashlib.sha256(b"bowelnca.splits/1|seed=42|level=test|case=SYN-C0001").hexdigest()
    assert S.rank_key(42, "test", "SYN-C0001") == int(h, 16)
    h = hashlib.sha256(b"bowelnca.splits/1|seed=42|level=test|stratum=other").hexdigest()
    assert S.stratum_rank_key(42, "test", "other") == int(h, 16)


@pytest.mark.parametrize("counts,k,expected", [
    ({"a": 0, "b": 10}, 3, {"a": 0, "b": 3}),
    ({"a": 4, "b": 6}, 10, {"a": 4, "b": 6}),
    ({"a": 4, "b": 6}, 0, {"a": 0, "b": 0}),
    ({"a": 1, "b": 1, "c": 100}, 52, {"a": 1, "b": 1, "c": 50}),
    ({}, 0, {}),
])
def test_quota_edges(counts, k, expected):
    got = S.hamilton_quotas(counts, k, 42, "test")
    assert sum(got.values()) == k
    assert all(got[s] <= counts[s] for s in counts)
    if counts == {"a": 1, "b": 1, "c": 100}:
        # remainders 52, 52, 100*52 mod 102 = 100: c first, then one of a/b by rank.
        assert got["c"] == 50 or got["c"] == 51
        assert got == ref.quotas(counts, k, 42, "test")
    else:
        assert got == expected


@pytest.mark.parametrize("counts,k", [({"a": 2}, 3), ({"a": 2}, -1), ({}, 1), ({"a": -1}, 0),
                                      ({"a": 2.0}, 1), ({"a": 2}, True)])
def test_quota_infeasible(counts, k):
    with pytest.raises(S.AllocationError):
        S.hamilton_quotas(counts, k, 42, "test")


@given(st.lists(st.integers(0, 40), min_size=1, max_size=6), st.integers(0, 2 ** 31),
       st.data())
def test_quota_reference_parity(sizes, seed, data):
    counts = {"s%d" % i: n for i, n in enumerate(sizes)}
    k = data.draw(st.integers(0, sum(sizes)))
    got = S.hamilton_quotas(counts, k, seed, "test")
    assert got == ref.quotas(counts, k, seed, "test")
    total = sum(sizes)
    for s, n in counts.items():
        if total:
            assert n * k // total <= got[s] <= n * k // total + 1


@pytest.mark.parametrize("seed", [1, 42, 99])
def test_internal_partitions_reference_parity_other_seeds(seed):
    recs = cohort(DEFAULT_MIX)
    strata, _ = S.assign_strata(recs, S.StratumPolicy())
    got = S._partitions([r.case_id for r in recs], strata, seed)
    expected = ref.partitions([(x.case_id, x.in_plane_spacing_mm) for x in recs], seed=seed)
    assert {k: list(v) for k, v in got.items()} == expected


# --------------------------------------------------------------------------
# Fail-closed audit inputs
# --------------------------------------------------------------------------

def _variant(name):
    base = cohort(DEFAULT_MIX)
    if name == "n101":
        return base[:101]
    if name == "n103":
        return base + [rec("SYN-C9999", "SYN-P9999")]
    if name == "n0":
        return []
    if name == "n114":
        return cohort([(("1.25", "1.25"), 114)])
    if name == "duplicate_case_id":
        return base[:101] + [rec(base[0].case_id, "SYN-P9999")]
    if name == "unknown_patient":
        return base[:101] + [rec("SYN-C9999", None)]
    if name == "repeated_patient":
        return base[:101] + [rec("SYN-C9999", base[0].patient_id)]
    if name == "unresolved_group_two_canonical":
        b = list(base)
        b[0] = dataclasses.replace(b[0], duplicate_group="SYN-D001")
        b[1] = dataclasses.replace(b[1], duplicate_group="SYN-D001", patient_id=b[0].patient_id)
        return b
    if name == "zero_canonical_group":
        return base + [rec("SYN-X0001", "SYN-P0001", group="SYN-D001", status="excluded",
                           canon="SYN-C0001")]
    if name == "alias_points_to_non_canonical":
        b = list(base)
        b[0] = dataclasses.replace(b[0], duplicate_group="SYN-D001")
        return b + [rec("SYN-X0001", b[0].patient_id, group="SYN-D001", status="excluded",
                        canon="SYN-C0002")]
    if name == "alias_points_to_missing":
        b = list(base)
        b[0] = dataclasses.replace(b[0], duplicate_group="SYN-D001")
        return b + [rec("SYN-X0001", b[0].patient_id, group="SYN-D001", status="excluded",
                        canon="SYN-C9999")]
    raise AssertionError(name)


@pytest.mark.parametrize("name,error", [
    ("n101", S.CohortSizeError), ("n103", S.CohortSizeError), ("n0", S.CohortSizeError),
    ("n114", S.CohortSizeError), ("duplicate_case_id", S.AuditValidationError),
    ("unknown_patient", S.AuditValidationError), ("repeated_patient", S.AuditValidationError),
    ("unresolved_group_two_canonical", S.AuditValidationError),
    ("zero_canonical_group", S.AuditValidationError),
    ("alias_points_to_non_canonical", S.AuditValidationError),
    ("alias_points_to_missing", S.AuditValidationError),
])
def test_invalid_audits(name, error):
    with pytest.raises(error):
        audit(_variant(name))


def test_count_error_names_count():
    with pytest.raises(S.CohortSizeError, match="got 101"):
        audit(cohort(DEFAULT_MIX)[:101])


def _conflict(kind):
    b = list(cohort(DEFAULT_MIX))
    b[0] = dataclasses.replace(b[0], duplicate_group="SYN-D001")
    if kind == "cross_patient":
        return b + [rec("SYN-X0001", "SYN-P7777", group="SYN-D001", status="excluded",
                        canon="SYN-C0001")]
    if kind == "alias_unknown_patient":
        return b + [rec("SYN-X0001", None, group="SYN-D001", status="excluded",
                        canon="SYN-C0001")]
    if kind == "three_member_one_divergent":
        return b + [rec("SYN-X0001", b[0].patient_id, group="SYN-D001", status="excluded",
                        canon="SYN-C0001"),
                    rec("SYN-X0002", "SYN-P7777", group="SYN-D001", status="excluded",
                        canon="SYN-C0001")]
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["cross_patient", "alias_unknown_patient",
                                  "three_member_one_divergent"])
def test_identity_conflicts_fail_closed(kind):
    with pytest.raises(S.IdentityConflictError) as exc:
        audit(_conflict(kind))
    assert "SYN-P" not in str(exc.value)   # names groups and cases, never patients
    assert "SYN-D001" in str(exc.value)


@pytest.mark.parametrize("kwargs", [
    {"case_id": "-bad"}, {"case_id": "a" * 65}, {"case_id": "SYN C1"}, {"case_id": b"SYN"},
    {"case_id": "SYN/../x"}, {"patient_id": ""}, {"patient_id": 7}, {"duplicate_group": "x y"},
    {"status": "CANONICAL"}, {"status": "duplicate"}, {"canonical_case_id": "SYN-C0002"},
    {"in_plane_spacing_mm": (1.25, 1.25)}, {"in_plane_spacing_mm": ["1.25", "1.25"]},
    {"in_plane_spacing_mm": ("1.25",)}, {"in_plane_spacing_mm": ("1.25", "1.25", "4.8")},
    {"in_plane_spacing_mm": ("-1.25", "1.25")}, {"in_plane_spacing_mm": ("1e0", "1.25")},
    {"in_plane_spacing_mm": ("NaN", "1.25")}, {"in_plane_spacing_mm": ("0.04", "1.25")},
    {"in_plane_spacing_mm": ("50.01", "1.25")}, {"in_plane_spacing_mm": ("1.2500001", "1")},
    {"in_plane_spacing_mm": (" 1.25", "1.25")},
])
def test_invalid_records(kwargs):
    base = {"case_id": "SYN-C0001", "patient_id": "SYN-P0001", "duplicate_group": None,
            "status": "canonical", "canonical_case_id": None,
            "in_plane_spacing_mm": ("1.25", "1.25")}
    base.update(kwargs)
    with pytest.raises(S.AuditValidationError):
        S.CaseRecord(**base)


@pytest.mark.parametrize("kwargs", [
    {"status": "excluded", "duplicate_group": None, "canonical_case_id": "SYN-C0002"},
    {"status": "excluded", "duplicate_group": "SYN-D001", "canonical_case_id": None},
    {"status": "excluded", "duplicate_group": "SYN-D001", "canonical_case_id": "SYN-C0001"},
])
def test_invalid_excluded_records(kwargs):
    base = {"case_id": "SYN-C0001", "patient_id": "SYN-P0001", "duplicate_group": None,
            "status": "canonical", "canonical_case_id": None,
            "in_plane_spacing_mm": ("1.25", "1.25")}
    base.update(kwargs)
    with pytest.raises(S.AuditValidationError):
        S.CaseRecord(**base)


@pytest.mark.parametrize("kwargs", [
    {"audit_verified": 1}, {"audit_verified": False}, {"audit_verified": "true"},
    {"source_fingerprint_sha256": FP.upper()}, {"source_fingerprint_sha256": FP[:-1]},
    {"dataset_version": ""}, {"records": "x"}, {"records": [("SYN-C0001",)]},
])
def test_invalid_audit_fields(kwargs):
    base = {"dataset_version": "v1", "source_fingerprint_sha256": FP, "audit_verified": True,
            "records": cohort(DEFAULT_MIX)}
    base.update(kwargs)
    with pytest.raises(S.AuditValidationError):
        S.SplitAudit(**base)


@pytest.mark.parametrize("seed", [True, 42.0, 41, "42", None])
def test_seed_is_protocol_42_only(seed):
    with pytest.raises(S.SplitError):
        S.make_splits(audit(cohort(DEFAULT_MIX)), seed=seed)


def test_make_splits_type_checks():
    with pytest.raises(S.AuditValidationError):
        S.make_splits(cohort(DEFAULT_MIX))
    with pytest.raises(S.PolicyError):
        S.make_splits(audit(cohort(DEFAULT_MIX)), policy={"min_stratum_size": 3})


# --------------------------------------------------------------------------
# Synthetic adapter
# --------------------------------------------------------------------------

def test_adapter_maps_first_two_tokens():
    a = p1_audit(7)
    pairs = {r.in_plane_spacing_mm for r in a.records}
    assert pairs <= {("1.25", "1.25"), ("1.40", "1.40"), ("0.90", "0.90")}
    assert all(r.status == "canonical" and r.duplicate_group is None for r in a.records)


def test_adapter_rejects_p1_duplicate_groups_as_identity_conflict():
    cases = P1.synthetic_cohort(104, 3, n_duplicate_groups=2)
    with pytest.raises(S.IdentityConflictError, match="SYN-D001"):
        S.synthetic_audit_from_cohort(cases, "v", FP)


def test_adapter_rejects_same_patient_unresolved_group():
    cases = list(P1.synthetic_cohort(102, 3))
    cases[1] = dataclasses.replace(cases[1], patient_id=cases[0].patient_id,
                                   duplicate_group="SYN-D001")
    cases[0] = dataclasses.replace(cases[0], duplicate_group="SYN-D001")
    with pytest.raises(S.AuditValidationError, match="unresolved"):
        S.synthetic_audit_from_cohort(cases, "v", FP)


def test_adapter_rejects_unknown_and_multi_scan_patients():
    with pytest.raises(S.AuditValidationError, match="unknown"):
        S.synthetic_audit_from_cohort(P1.synthetic_cohort(102, 3, n_unknown_patient=1), "v", FP)
    with pytest.raises(S.AuditValidationError, match="repeats a patient"):
        S.synthetic_audit_from_cohort(P1.synthetic_cohort(102, 3, n_multi_scan_patients=1),
                                      "v", FP)


@pytest.mark.parametrize("group", ["1.25x1.25", "1.25X1.25x4.80", "-1.25x1.25x4.80",
                                   "1.25x1.25x4.80x1.00", "1.25 x1.25x4.80", "1.2x1.25x4.80",
                                   "1.250x1.25x4.80", "1.25x1.25x4.80\n", "1,25x1.25x4.80"])
def test_adapter_rejects_malformed_spacing_group(group):
    cases = list(P1.synthetic_cohort(102, 3))
    cases[0] = dataclasses.replace(cases[0], spacing_group=group)
    with pytest.raises(S.AuditValidationError, match="P1 grammar"):
        S.synthetic_audit_from_cohort(cases, "v", FP)


def test_adapter_rejects_non_p1_inputs():
    with pytest.raises(S.AuditValidationError):
        S.synthetic_audit_from_cohort(iter(P1.synthetic_cohort(102, 3)), "v", FP)
    with pytest.raises(S.AuditValidationError):
        S.synthetic_audit_from_cohort(list(cohort(DEFAULT_MIX)), "v", FP)


# --------------------------------------------------------------------------
# Audit digest and manifest validation
# --------------------------------------------------------------------------

def test_audit_digest_binds_every_field():
    recs = with_aliases(cohort(DEFAULT_MIX))
    base = S.audit_digest(audit(recs))
    assert S.audit_digest(audit(list(reversed(recs)))) == base
    assert S.audit_digest(audit(recs, version="syn-v2")) != base
    other_fp = S.SplitAudit("syn-v1", "0" * 64, True, recs)
    assert S.audit_digest(other_fp) != base
    alias = [i for i, r in enumerate(recs) if r.status == "excluded"][0]
    changed = list(recs)
    changed[alias] = dataclasses.replace(changed[alias], in_plane_spacing_mm=("1.26", "1.25"))
    assert S.audit_digest(audit(changed)) != base
    dropped = recs[:alias] + recs[alias + 1:]
    assert S.audit_digest(audit(dropped)) != base


def test_manifest_round_trip_and_format():
    r = S.make_splits(audit(with_aliases(cohort(DEFAULT_MIX))))
    mb, sb = r.manifest_bytes(), r.sidecar_bytes()
    assert mb.endswith(b"\n") and mb.count(b"\n") == 1
    assert sb == ("%s  splits.json\n" % hashlib.sha256(mb).hexdigest()).encode()
    back = S.validate_split_manifest(mb, sb)
    assert back.manifest_bytes() == mb
    obj = json.loads(mb)
    assert obj["synthetic"] is True and obj["seed"] == 42
    assert obj["dataset"]["audit_digest_sha256"] == S.audit_digest(r.audit)
    assert obj["stratum_policy"]["status"].startswith("provisional")
    assert "not an independent validation cohort" in obj["notes"]["selection30"]

    def no_floats(o):
        if isinstance(o, dict):
            return all(no_floats(v) for v in o.values())
        if isinstance(o, list):
            return all(no_floats(v) for v in o)
        return not isinstance(o, float)
    assert no_floats(obj)


@pytest.fixture(scope="module")
def good():
    r = S.make_splits(audit(with_aliases(cohort(DEFAULT_MIX))))
    return r.manifest_bytes(), r.sidecar_bytes()


def _obj(good):
    return json.loads(good[0])


def _tamper(good, fn, digest=False):
    obj = _obj(good)
    fn(obj)
    if digest:
        redigest(obj)
    return resign(obj)


def _alias(obj):
    return [r for r in obj["records"] if r["status"] == "excluded"][0]


def _swap_train20(obj, same_stratum):
    p = obj["partitions"]
    stratum = {r["case_id"]: r["stratum"] for r in obj["records"]}
    rest = sorted(set(p["train30"]) - set(p["train20"]))
    for x in p["train20"]:
        for y in rest:
            if (stratum[x] == stratum[y]) == same_stratum:
                p["train20"] = sorted(set(p["train20"]) - {x} | {y})
                p["selection30"] = sorted(set(p["selection30"]) - {y} | {x})
                return
    raise AssertionError("no swap candidate")


def _alias_into_test(obj):
    p = obj["partitions"]
    a = _alias(obj)["case_id"]
    out = p["test52"][0]
    p["test52"] = sorted(set(p["test52"]) - {out} | {a})


TAMPERS = [
    ("audit_digest_changed", lambda o: o["dataset"].update(audit_digest_sha256="0" * 64), False,
     "audit digest"),
    ("fingerprint_changed", lambda o: o["dataset"].update(source_fingerprint_sha256="1" * 64),
     False, "audit digest"),
    ("alias_canonical_changed", lambda o: _alias(o).update(canonical_case_id="SYN-C0050"), True,
     "audit invariant"),
    ("alias_canonical_changed_no_digest",
     lambda o: _alias(o).update(canonical_case_id="SYN-C0050"), False, "audit digest"),
    ("alias_patient_changed", lambda o: _alias(o).update(patient_id="SYN-P7777"), True,
     "identity conflict"),
    ("excluded_record_dropped",
     lambda o: o["records"].remove(_alias(o)), False, "audit digest"),
    ("spacing_edit_no_digest",
     lambda o: o["records"][5].update(in_plane_spacing_mm=["0.90", "0.90"]), False,
     "audit digest"),
    ("spacing_edit_changes_stratum",
     lambda o: o["records"][5].update(in_plane_spacing_mm=["2.00", "2.00"]), True,
     "partition invariant"),
    ("stratum_count_edit", lambda o: o["strata"][0].update(test52=o["strata"][0]["test52"] + 1),
     False, "partition invariant"),
    ("partition_move", lambda o: o["partitions"]["test52"].pop(), False, "partition invariant"),
    ("swap_breaks_selection30",
     lambda o: o["partitions"].update(train20=sorted(
         set(o["partitions"]["train20"]) - {o["partitions"]["train20"][0]}
         | {sorted(set(o["partitions"]["train30"]) - set(o["partitions"]["train20"]))[0]})),
     False, "partition invariant"),
    ("swap_across_strata", lambda o: _swap_train20(o, False), False, "partition invariant"),
    ("swap_consistent_only_replay_detects", lambda o: _swap_train20(o, True), False, "replay"),
    ("alias_in_partition", _alias_into_test, False, "partition invariant"),
    ("cross_patient_case_moved", lambda o: o["records"][0].update(patient_id="SYN-P0002"),
     True, "audit invariant"),
    ("unsorted_partition", lambda o: o["partitions"]["train20"].reverse(), False,
     "partition invariant"),
    ("version_bump", lambda o: o.update(schema_version="bowelnca.splits-manifest/2"), False,
     "schema"),
    ("algorithm_bump", lambda o: o.update(algorithm_version="bowelnca.splits/1.0.1"), False,
     "schema"),
    ("policy_version_bump",
     lambda o: o["stratum_policy"].update(version="bowelnca.stratum-policy/1"), False, "schema"),
    ("policy_marked_approved", lambda o: o["stratum_policy"].update(status="approved"), False,
     "schema"),
    ("policy_param_changed", lambda o: o["stratum_policy"].update(rounding_mm="0.1"), False,
     "partition invariant"),
    ("policy_param_bool", lambda o: o["stratum_policy"].update(min_stratum_size=True), False,
     "audit invariant"),
    ("seed_changed", lambda o: o.update(seed=41), False, "schema"),
    ("seed_bool", lambda o: o.update(seed=True), False, "schema"),
    ("synthetic_false", lambda o: o.update(synthetic=False), False, "schema"),
    ("extra_top_field", lambda o: o.update(extra=1), False, "schema"),
    ("extra_record_field", lambda o: o["records"][0].update(note="x"), False, "schema"),
    ("missing_partition", lambda o: o["partitions"].pop("selection30"), False, "schema"),
    ("notes_changed", lambda o: o["notes"].update(selection30="independent"), False, "schema"),
    ("records_unsorted", lambda o: o["records"].reverse(), True, "audit invariant"),
    ("audit_verified_false", lambda o: o["dataset"].update(audit_verified=False), False,
     "schema"),
    ("spacing_number", lambda o: o["records"][0].update(in_plane_spacing_mm=[1, 1]), False,
     "schema"),
]


@pytest.mark.parametrize("name,fn,digest,layer", TAMPERS, ids=[t[0] for t in TAMPERS])
def test_resigned_tampers_detected_at_layer(good, name, fn, digest, layer):
    mb, sb = _tamper(good, fn, digest)
    with pytest.raises(S.ManifestValidationError, match=layer):
        S.validate_split_manifest(mb, sb)


def test_consistently_forged_audit_is_not_provenance_checked(good):
    # Documented limitation: dropping an alias AND recomputing the audit digest
    # and sidecar is internally consistent, so it validates. No provenance claim.
    mb, sb = _tamper(good, lambda o: o["records"].remove(_alias(o)), digest=True)
    S.validate_split_manifest(mb, sb)


def _raw_resign(text):
    data = text.encode("ascii")
    return data, ("%s  splits.json\n" % hashlib.sha256(data).hexdigest()).encode()


@pytest.mark.parametrize("edit", [
    lambda t: t.replace('"seed":42', '"seed":42,"seed":42'),
    lambda t: t.replace('"seed":42', '"seed":42.0'),
    lambda t: t.replace('"seed":42', '"seed":NaN'),
    lambda t: t.replace('"seed":42', '"seed":Infinity'),
    lambda t: t.replace('"seed":42', '"seed": 42'),
    lambda t: t.replace('"seed":42', '"seed":4.2e1'),
    lambda t: t.rstrip("\n"),
    lambda t: t + "\n",
    lambda t: "﻿" + t if False else " " + t,
    lambda t: t.replace('{"audit_digest_sha256"', '{ "audit_digest_sha256"'),
    lambda t: t.replace('"synthetic":true', '"synthetic":true,"Synthetic":true'),
], ids=["duplicate_key", "float", "nan", "infinity", "space", "exponent", "no_newline",
        "two_newlines", "leading_space", "inner_space", "extra_key"])
def test_non_canonical_or_strict_json_rejected(good, edit):
    mb, sb = _raw_resign(edit(good[0].decode("ascii")))
    with pytest.raises(S.ManifestValidationError, match="not canonical JSON|schema"):
        S.validate_split_manifest(mb, sb)


def test_non_ascii_rejected(good):
    data = good[0].replace(b'"seed":42', b'"seed":42,"\xc3\xa9":1')
    with pytest.raises(S.ManifestValidationError, match="not ASCII"):
        S.validate_split_manifest(data, ("%s  splits.json\n" % hashlib.sha256(data).hexdigest())
                                  .encode())


@pytest.mark.parametrize("make", [
    lambda h: ("%s  splits.json\n" % ("0" * 64)).encode(),
    lambda h: ("%s  splits.json\n" % h.upper()).encode(),
    lambda h: ("%s splits.json\n" % h).encode(),
    lambda h: ("%s  splits.json" % h).encode(),
    lambda h: ("%s  splits.json\n\n" % h).encode(),
    lambda h: ("%s  other.json\n" % h).encode(),
    lambda h: ("%s *splits.json\n" % h).encode(),
    lambda h: b"",
    lambda h: "x",
], ids=["wrong_digest", "uppercase", "one_space", "no_newline", "extra_newline", "wrong_name",
        "binary_marker", "empty", "str"])
def test_sidecar_strict(good, make):
    with pytest.raises(S.ManifestValidationError, match="sidecar|bytes"):
        S.validate_split_manifest(good[0], make(hashlib.sha256(good[0]).hexdigest()))


def test_one_byte_tamper_without_resign(good):
    data = bytearray(good[0])
    data[100] ^= 1
    with pytest.raises(S.ManifestValidationError, match="sidecar"):
        S.validate_split_manifest(bytes(data), good[1])


def test_oversize_manifest_rejected(good):
    big = b" " * (S.MAX_MANIFEST_BYTES + 1)
    with pytest.raises(S.ManifestValidationError, match="exceeds"):
        S.validate_split_manifest(big, good[1])


# --------------------------------------------------------------------------
# Publication and reading (tmp_path only)
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def result():
    return S.make_splits(audit(with_aliases(cohort(DEFAULT_MIX))))


def _listing(path):
    return sorted(os.listdir(str(path)))


def test_publish_and_read(tmp_path, result):
    final = S.publish_split_manifest(str(tmp_path), "run1", result)
    assert os.path.islink(final)
    target = os.readlink(final)
    assert target.startswith(S.STAGING_PREFIX) and "/" not in target
    staged = tmp_path / target
    assert _listing(staged) == ["splits.json", "splits.json.sha256"]
    assert (staged / "splits.json").read_bytes() == result.manifest_bytes()
    assert oct(os.stat(str(staged)).st_mode & 0o777) == oct(0o700)
    assert oct(os.stat(str(staged / "splits.json")).st_mode & 0o777) == oct(0o600)
    back = S.read_split_manifest(str(tmp_path), "run1")
    assert back.manifest_bytes() == result.manifest_bytes()
    assert _listing(tmp_path) == sorted(["run1", target])


def test_no_clobber(tmp_path, result):
    S.publish_split_manifest(str(tmp_path), "run1", result)
    before = _listing(tmp_path)
    with pytest.raises(S.ManifestExistsError):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    assert _listing(tmp_path) == before


@pytest.mark.parametrize("make", ["file", "dir", "dangling", "symlink_to_dir"])
def test_refuses_any_existing_name(tmp_path, result, make):
    p = tmp_path / "run1"
    if make == "file":
        p.write_bytes(b"x")
    elif make == "dir":
        p.mkdir()
        (p / "splits.json").write_bytes(b"{}")
    elif make == "dangling":
        os.symlink(".splits-staging-gone", str(p))
    else:
        (tmp_path / "elsewhere").mkdir()
        os.symlink("elsewhere", str(p))
    before = _listing(tmp_path)
    with pytest.raises(S.ManifestExistsError):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    assert _listing(tmp_path) == before
    with pytest.raises(S.ManifestNotReadyError):
        S.read_split_manifest(str(tmp_path), "run1")


def test_concurrent_writers_exactly_one_wins(tmp_path, result):
    n = 8
    barrier = threading.Barrier(n)
    outcomes = []
    lock = threading.Lock()

    def worker():
        barrier.wait()
        try:
            S.publish_split_manifest(str(tmp_path), "run1", result)
            out = "ok"
        except S.ManifestExistsError:
            out = "exists"
        with lock:
            outcomes.append(out)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcomes.count("ok") == 1 and outcomes.count("exists") == n - 1
    names = _listing(tmp_path)
    assert len(names) == 2 and "run1" in names   # losers left no staging directory
    assert S.read_split_manifest(str(tmp_path), "run1").manifest_bytes() == \
        result.manifest_bytes()


def test_symlink_race_loser_cleans_up(tmp_path, result, monkeypatch):
    def racing_symlink(src, dst):
        os.symlink(".splits-staging-other", dst)   # another publisher wins first
        raise FileExistsError(errno.EEXIST, "File exists")

    monkeypatch.setattr(S, "_symlink", racing_symlink)
    with pytest.raises(S.ManifestExistsError):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    assert _listing(tmp_path) == ["run1"]
    assert os.readlink(str(tmp_path / "run1")) == ".splits-staging-other"


def _fail_on(nth):
    calls = {"n": 0}

    def fail(*args):
        calls["n"] += 1
        if calls["n"] == nth:
            raise OSError(errno.EIO, "injected failure")
        return ORIG[fail.which](*args)
    return fail


ORIG = {"_fsync": S._fsync, "_write": S._write, "_symlink": S._symlink}


@pytest.mark.parametrize("which,nth", [
    ("_write", 1),     # first file's write
    ("_fsync", 1),     # first file fsync
    ("_write", 2),     # sidecar write: after the manifest is complete in staging
    ("_fsync", 2),     # sidecar fsync
    ("_fsync", 3),     # staging directory fsync
    ("_symlink", 1),   # the commit itself
], ids=["write_manifest", "fsync_manifest", "write_sidecar", "fsync_sidecar", "fsync_staging",
        "commit"])
def test_injected_failures_leave_nothing(tmp_path, result, monkeypatch, which, nth):
    fn = _fail_on(nth)
    fn.which = which
    monkeypatch.setattr(S, which, fn)
    with pytest.raises(S.ManifestWriteError, match="injected"):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    assert _listing(tmp_path) == []
    with pytest.raises(S.ManifestNotReadyError):
        S.read_split_manifest(str(tmp_path), "run1")


def test_parent_fsync_failure_after_commit_is_reported(tmp_path, result, monkeypatch):
    fn = _fail_on(4)
    fn.which = "_fsync"
    monkeypatch.setattr(S, "_fsync", fn)
    with pytest.raises(S.ManifestWriteError, match="durability"):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    monkeypatch.setattr(S, "_fsync", ORIG["_fsync"])
    S.read_split_manifest(str(tmp_path), "run1")   # complete pair is visible


def test_orphan_staging_is_inert(tmp_path, result):
    orphan = tmp_path / ".splits-staging-orphan1"
    orphan.mkdir()
    (orphan / "splits.json").write_bytes(result.manifest_bytes())
    with pytest.raises(S.ManifestNotReadyError):
        S.read_split_manifest(str(tmp_path), "run1")
    S.publish_split_manifest(str(tmp_path), "run1", result)
    assert orphan.is_dir() and _listing(orphan) == ["splits.json"]   # never touched
    S.read_split_manifest(str(tmp_path), "run1")


def _publish_then(tmp_path, result, mutate):
    S.publish_split_manifest(str(tmp_path), "run1", result)
    staged = tmp_path / os.readlink(str(tmp_path / "run1"))
    mutate(tmp_path, staged)


@pytest.mark.parametrize("mutate", [
    lambda root, d: (d / "splits.json.sha256").unlink(),
    lambda root, d: (d / "splits.json").unlink(),
    lambda root, d: (d / "extra.txt").write_bytes(b"x"),
    lambda root, d: ((d / "splits.json").unlink(),
                     os.symlink(str(root / "elsewhere.json"), str(d / "splits.json"))),
    lambda root, d: ((d / "splits.json.sha256").unlink(), os.mkfifo(str(d / "splits.json.sha256"))),
    lambda root, d: ((d / "splits.json").unlink(), (d / "splits.json").mkdir()),
], ids=["lone_manifest", "lone_sidecar", "extra_file", "manifest_symlink", "fifo", "dir"])
def test_reader_fails_closed_on_incomplete_targets(tmp_path, result, mutate):
    (tmp_path / "elsewhere.json").write_bytes(result.manifest_bytes())
    _publish_then(tmp_path, result, mutate)
    with pytest.raises(S.ManifestNotReadyError):
        S.read_split_manifest(str(tmp_path), "run1")


def test_post_publication_modification_detected(tmp_path, result):
    def flip(root, d):
        data = bytearray((d / "splits.json").read_bytes())
        data[50] ^= 1
        (d / "splits.json").write_bytes(bytes(data))
    _publish_then(tmp_path, result, flip)
    with pytest.raises(S.ManifestValidationError, match="sidecar"):
        S.read_split_manifest(str(tmp_path), "run1")


def test_oversize_published_file_rejected(tmp_path, result):
    def grow(root, d):
        with open(str(d / "splits.json"), "ab") as fh:
            fh.write(b" " * S.MAX_MANIFEST_BYTES)
    _publish_then(tmp_path, result, grow)
    with pytest.raises(S.ManifestValidationError, match="exceeds"):
        S.read_split_manifest(str(tmp_path), "run1")


@pytest.mark.parametrize("target", ["../escape", "/abs/path", ".splits-staging-x/sub",
                                    "plain_dir", ".splits-staging-..", ".splits-staging-a b",
                                    ".splits-staging-link"])
def test_reader_rejects_untrusted_symlink_targets(tmp_path, result, target):
    good = S.publish_split_manifest(str(tmp_path), "real", result)
    real_dir = tmp_path / os.readlink(good)
    (tmp_path / "plain_dir").mkdir()
    os.symlink(real_dir.name, str(tmp_path / ".splits-staging-link"))   # symlinked target
    os.symlink(target, str(tmp_path / "run1"))
    with pytest.raises(S.ManifestNotReadyError):
        S.read_split_manifest(str(tmp_path), "run1")


def test_reader_rejects_plain_directory_name(tmp_path, result):
    d = tmp_path / "run1"
    d.mkdir()
    (d / "splits.json").write_bytes(result.manifest_bytes())
    (d / "splits.json.sha256").write_bytes(result.sidecar_bytes())
    with pytest.raises(S.ManifestNotReadyError, match="symlink"):
        S.read_split_manifest(str(tmp_path), "run1")


def test_parent_symlink_refused(tmp_path, result):
    (tmp_path / "real").mkdir()
    os.symlink("real", str(tmp_path / "link"))
    with pytest.raises(S.ManifestWriteError, match="real directory"):
        S.publish_split_manifest(str(tmp_path / "link"), "run1", result)
    S.publish_split_manifest(str(tmp_path / "real"), "run1", result)
    with pytest.raises(S.ManifestNotReadyError):
        S.read_split_manifest(str(tmp_path / "link"), "run1")
    assert "run1" in _listing(tmp_path / "real")


def test_git_work_tree_refused(tmp_path, result):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    (tmp_path / "repo" / "out").mkdir()
    with pytest.raises(S.ManifestWriteError, match="Git work tree"):
        S.publish_split_manifest(str(tmp_path / "repo" / "out"), "run1", result)
    assert _listing(tmp_path / "repo" / "out") == []


@pytest.mark.parametrize("name", ["", "../x", "/abs", "a/b", ".hidden", "a" * 65, "a b",
                                  ".splits-staging-x"])
def test_bad_names_refused(tmp_path, result, name):
    with pytest.raises(S.ManifestWriteError):
        S.publish_split_manifest(str(tmp_path), name, result)
    with pytest.raises(S.ManifestNotReadyError):
        S.read_split_manifest(str(tmp_path), name)
    assert _listing(tmp_path) == []


def test_publish_argument_checks(tmp_path, result):
    with pytest.raises(S.ManifestWriteError):
        S.publish_split_manifest(str(tmp_path), "run1", result.manifest_bytes())
    with pytest.raises(S.ManifestWriteError, match="does not exist"):
        S.publish_split_manifest(str(tmp_path / "missing"), "run1", result)
    (tmp_path / "f").write_bytes(b"")
    with pytest.raises(S.ManifestWriteError):
        S.publish_split_manifest(str(tmp_path / "f"), "run1", result)


# --------------------------------------------------------------------------
# Module boundaries
# --------------------------------------------------------------------------

def test_splits_module_is_numpy_free():
    code = ("import sys; import bowelnca.splits; "
            "sys.exit(1 if 'numpy' in sys.modules else 0)")
    env = dict(os.environ)
    src = os.path.join(os.path.dirname(__file__), "..", "..", "src")
    env["PYTHONPATH"] = os.path.abspath(src)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == 0


def test_reference_is_independent():
    path = os.path.join(os.path.dirname(__file__), "p7_reference.py")
    with open(path) as fh:
        tree = ast.parse(fh.read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module.split(".")[0])
    assert imported <= {"hashlib", "decimal"}


# --------------------------------------------------------------------------
# Code review round 1 regressions
# --------------------------------------------------------------------------

def test_result_strata_deeply_immutable():
    r = S.make_splits(p1_audit(7))
    before = r.manifest_bytes()
    with pytest.raises((AttributeError, TypeError)):
        r.strata[0]["source_strata"].append("unexpected")
    assert isinstance(r.strata[0]["source_strata"], tuple)
    assert r.manifest_bytes() == before


def test_manifest_object_export_is_a_fresh_copy():
    r = S.make_splits(audit(with_aliases(cohort(DEFAULT_MIX))))
    before, side = r.manifest_bytes(), r.sidecar_bytes()
    obj = r.manifest_object()
    obj["strata"][0]["source_strata"].append("unexpected")
    obj["strata"][0]["n"] = -1
    obj["partitions"]["test52"].append("x")
    obj["records"][0]["in_plane_spacing_mm"].append("9")
    obj["dataset"]["version"] = "changed"
    obj["notes"]["selection30"] = "changed"
    obj["stratum_policy"]["status"] = "changed"
    assert r.manifest_bytes() == before and r.sidecar_bytes() == side
    assert hashlib.sha256(S.make_splits(p1_audit(7)).manifest_bytes()).hexdigest() == \
        PINNED_P1_SEED7_MANIFEST_SHA256
    assert S.validate_split_manifest(before, side).manifest_bytes() == before


def _commit_then(exc):
    real = ORIG["_symlink"]

    def commit(src, dst):
        real(src, dst)   # the symlink really exists ...
        raise exc        # ... and then the call is interrupted
    return commit


def test_interrupt_after_commit_keeps_published_pair(tmp_path, result, monkeypatch):
    monkeypatch.setattr(S, "_symlink", _commit_then(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    monkeypatch.setattr(S, "_symlink", ORIG["_symlink"])
    assert S.read_split_manifest(str(tmp_path), "run1").manifest_bytes() == \
        result.manifest_bytes()


def test_error_after_commit_reports_published(tmp_path, result, monkeypatch):
    monkeypatch.setattr(S, "_symlink", _commit_then(OSError(errno.EIO, "injected")))
    with pytest.raises(S.ManifestWriteError, match="published"):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    monkeypatch.setattr(S, "_symlink", ORIG["_symlink"])
    S.read_split_manifest(str(tmp_path), "run1")


def test_interrupt_before_commit_cleans_up(tmp_path, result, monkeypatch):
    def interrupted(src, dst):
        raise KeyboardInterrupt()
    monkeypatch.setattr(S, "_symlink", interrupted)
    with pytest.raises(KeyboardInterrupt):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    assert _listing(tmp_path) == []


@pytest.mark.parametrize("spelling", ["link/", "link//", "link/.", "link/./", "./link",
                                      "real/../link", "link/../link"])
def test_symlinked_parent_equivalent_spellings_refused(tmp_path, result, spelling, monkeypatch):
    (tmp_path / "real").mkdir()
    os.symlink("real", str(tmp_path / "link"))
    monkeypatch.chdir(str(tmp_path))
    with pytest.raises(S.ManifestWriteError):
        S.publish_split_manifest(spelling, "run1", result)
    assert _listing(tmp_path / "real") == []
    S.publish_split_manifest("real", "run1", result)
    with pytest.raises(S.ManifestNotReadyError):
        S.read_split_manifest(spelling, "run1")


@pytest.mark.parametrize("spelling", ["real/", "real/.", "./real", "real/../real", ""])
def test_non_normalized_parent_refused(tmp_path, result, spelling, monkeypatch):
    (tmp_path / "real").mkdir()
    monkeypatch.chdir(str(tmp_path))
    with pytest.raises(S.ManifestWriteError):
        S.publish_split_manifest(spelling, "run1", result)
    assert _listing(tmp_path / "real") == []
    S.publish_split_manifest("real", "run1", result)
    with pytest.raises(S.ManifestNotReadyError):
        S.read_split_manifest(spelling, "run1")
    S.read_split_manifest("real", "run1")
    S.read_split_manifest(str(tmp_path / "real"), "run1")


@pytest.mark.parametrize("payload", [
    "[" * 50000 + "]" * 50000,
    "[" * 9 + "]" * 9,
    "{\"a\":" * 9 + "1" + "}" * 9,
], ids=["very_deep", "depth_9_array", "depth_9_object"])
def test_excessive_nesting_rejected(good, payload):
    text = good[0].decode("ascii").replace('"seed":42', '"seed":42,"x":' + payload, 1)
    mb, sb = _raw_resign(text)
    with pytest.raises(S.ManifestValidationError, match="not canonical JSON"):
        S.validate_split_manifest(mb, sb)


def test_brackets_inside_strings_do_not_count(good):
    obj = _obj(good)
    obj["dataset"]["version"] = "[" * 20   # invalid identifier, but depth is fine
    mb, sb = resign(obj)
    with pytest.raises(S.ManifestValidationError, match="audit digest|audit invariant"):
        S.validate_split_manifest(mb, sb)


@pytest.mark.parametrize("token", ["12345678901", "-12345678901", "9" * 5000],
                         ids=["11_digits", "negative_11_digits", "5000_digits"])
def test_oversized_integer_tokens_rejected(good, token):
    text = good[0].decode("ascii").replace('"seed":42', '"seed":' + token, 1)
    mb, sb = _raw_resign(text)
    with pytest.raises(S.ManifestValidationError, match="not canonical JSON: integer"):
        S.validate_split_manifest(mb, sb)


def test_ten_digit_integer_reaches_schema(good):
    text = good[0].decode("ascii").replace('"seed":42', '"seed":1234567890', 1)
    mb, sb = _raw_resign(text)
    with pytest.raises(S.ManifestValidationError, match="schema"):
        S.validate_split_manifest(mb, sb)


def test_interrupt_after_losing_race_removes_only_own_staging(tmp_path, result, monkeypatch):
    def lost_then_interrupted(src, dst):
        os.symlink(".splits-staging-winner", dst)   # another writer committed first
        raise KeyboardInterrupt()
    monkeypatch.setattr(S, "_symlink", lost_then_interrupted)
    with pytest.raises(KeyboardInterrupt):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    assert _listing(tmp_path) == ["run1"]
    assert os.readlink(str(tmp_path / "run1")) == ".splits-staging-winner"


def _transient_lstat_on(path, exc):
    real = os.lstat

    def lstat(p, *args, **kwargs):
        if p == path:
            raise exc
        return real(p, *args, **kwargs)
    return lstat


@pytest.mark.parametrize("commit_exc", [OSError(errno.EIO, "injected"), KeyboardInterrupt()],
                         ids=["oserror", "interrupt"])
def test_unknown_commit_outcome_keeps_published_pair(tmp_path, result, monkeypatch, commit_exc):
    # The real symlink is created, the commit call then fails, and the real
    # classifier's lstat of the final name hits a transient EIO.
    final = os.path.join(str(tmp_path), "run1")
    monkeypatch.setattr(S, "_symlink", _commit_then(commit_exc))
    monkeypatch.setattr(S, "_lstat", _transient_lstat_on(final, OSError(errno.EIO, "transient")))
    if isinstance(commit_exc, OSError):
        with pytest.raises(S.ManifestWriteError, match="outcome unknown"):
            S.publish_split_manifest(str(tmp_path), "run1", result)
    else:
        with pytest.raises(KeyboardInterrupt):
            S.publish_split_manifest(str(tmp_path), "run1", result)
    monkeypatch.setattr(S, "_lstat", os.lstat)
    monkeypatch.setattr(S, "_symlink", ORIG["_symlink"])
    assert S.read_split_manifest(str(tmp_path), "run1").manifest_bytes() == \
        result.manifest_bytes()


def test_readlink_failure_is_unknown_and_keeps_pair(tmp_path, result, monkeypatch):
    def failing_readlink(p, *args, **kwargs):
        raise OSError(errno.EIO, "transient")
    monkeypatch.setattr(S, "_symlink", _commit_then(OSError(errno.EIO, "injected")))
    monkeypatch.setattr(S, "_readlink", failing_readlink)
    with pytest.raises(S.ManifestWriteError, match="outcome unknown"):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    monkeypatch.setattr(S, "_readlink", os.readlink)
    monkeypatch.setattr(S, "_symlink", ORIG["_symlink"])
    S.read_split_manifest(str(tmp_path), "run1")


def test_commit_state_classifier(tmp_path):
    final = str(tmp_path / "run1")
    assert S._commit_state(final, ".splits-staging-a") == "not_ours"       # absent
    os.symlink(".splits-staging-a", final)
    assert S._commit_state(final, ".splits-staging-a") == "ours"
    assert S._commit_state(final, ".splits-staging-b") == "not_ours"       # different target
    os.unlink(final)
    os.mkdir(final)
    assert S._commit_state(final, ".splits-staging-a") == "not_ours"       # not a symlink


def test_commit_failure_with_absent_destination_cleans_up(tmp_path, result, monkeypatch):
    def failed(src, dst):
        raise OSError(errno.EIO, "injected")
    monkeypatch.setattr(S, "_symlink", failed)
    with pytest.raises(S.ManifestWriteError, match="publication failed"):
        S.publish_split_manifest(str(tmp_path), "run1", result)
    assert _listing(tmp_path) == []
