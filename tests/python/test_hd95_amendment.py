"""Acceptance tests for the D33 HD95 amendment in bowelnca.metrics (issue #15).

Synthetic in-memory masks only. Covers the worst-case diagonal (C1), the
empty-case statuses (C2 to C4), the per-case consistency contract, median
and IQR aggregation with denominator reconciliation (C6), the provisional
guard (C7), the convention digest and the shared-cohort check. Expected
values are hand-calculated or come from ``p4_reference``, which enumerates
the field-of-view corners instead of using the body-diagonal formula.
"""

import dataclasses
import hashlib
import json
import math

import numpy as np
import pytest

import p4_reference as ref
from bowelnca import inverse as inv
from bowelnca import metrics as met


def diag_affine(spacing, origin=(0.0, 0.0, 0.0)):
    a = np.eye(4)
    a[0, 0], a[1, 1], a[2, 2] = spacing
    a[0:3, 3] = origin
    return a


def rotation(angles_deg):
    az, ay, ax = (math.radians(t) for t in angles_deg)
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    r = np.eye(4)
    r[0:3, 0:3] = rx @ ry @ rz
    return r


def with_linear(affine, m):
    a = affine.copy()
    a[0:3, 0:3] = a[0:3, 0:3] @ np.asarray(m, dtype=float)
    return a


def mask(shape, voxels):
    m = np.zeros(shape, dtype=bool)
    for v in voxels:
        m[v] = True
    return m


def as_dict(m):
    return {v: bool(m[v]) for v in np.ndindex(m.shape)}


def as_list(a):
    return [[float(v) for v in row] for row in a]


ANISO = inv.Grid((6, 5, 4), diag_affine((1.25, 1.25, 4.8), (3.0, -2.0, 7.0)))
ANISO_DIAGONAL = math.sqrt((6 * 1.25) ** 2 + (5 * 1.25) ** 2 + (4 * 4.8) ** 2)


# --------------------------------------------------------------------------
# 1. Worst-case diagonal (C1)
# --------------------------------------------------------------------------

def test_diagonal_orthogonal_anisotropic_hand_value():
    assert met.worst_case_diagonal(ANISO) == pytest.approx(ANISO_DIAGONAL, rel=1e-15)


def test_diagonal_is_translation_free():
    moved = inv.Grid(ANISO.shape, diag_affine((1.25, 1.25, 4.8), (-9e5, 4e5, 1e5)))
    assert met.worst_case_diagonal(moved) == pytest.approx(ANISO_DIAGONAL, rel=1e-15)


@pytest.mark.parametrize("perm", [(0, 1, 2), (2, 0, 1), (1, 2, 0), (0, 2, 1)])
@pytest.mark.parametrize("flips", [(1, 1, 1), (-1, 1, 1), (1, -1, -1), (-1, -1, -1)])
def test_diagonal_invariant_under_flips_and_permutations(perm, flips):
    """Flipping or permuting world axes changes no lengths."""
    a = np.eye(4)
    a[0:3, 0:3] = np.diag(flips)[list(perm)] @ np.diag((1.25, 1.25, 4.8))
    assert met.worst_case_diagonal(inv.Grid(ANISO.shape, a)) == pytest.approx(ANISO_DIAGONAL, rel=1e-14)


def test_diagonal_invariant_under_rotation():
    a = rotation((33, -21, 12)) @ ANISO.affine
    assert met.worst_case_diagonal(inv.Grid(ANISO.shape, a)) == pytest.approx(ANISO_DIAGONAL, rel=1e-14)


def test_diagonal_singleton_axis_keeps_its_voxel_extent():
    g = inv.Grid((1, 1, 1), diag_affine((2.0, 3.0, 6.0)))
    assert met.worst_case_diagonal(g) == pytest.approx(7.0, rel=1e-15)  # sqrt(4 + 9 + 36)


def test_diagonal_sheared_grid_uses_the_longest_mixed_sign_diagonal():
    """With a negative shear the all-positive body diagonal is the shortest, not the longest."""
    g = inv.Grid((10, 10, 2), with_linear(np.eye(4), [[1, -0.8, 0], [0, 1, 0], [0, 0, 1]]))
    all_positive = float(np.linalg.norm(g.affine[0:3, 0:3] @ np.array([10.0, 10.0, 2.0])))
    mixed = float(np.linalg.norm(g.affine[0:3, 0:3] @ np.array([10.0, -10.0, 2.0])))
    assert mixed > all_positive + 1.0
    assert met.worst_case_diagonal(g) == pytest.approx(mixed, rel=1e-15)
    assert met.worst_case_diagonal(g) == pytest.approx(ref.worst_case_diagonal(g.shape, as_list(g.affine)),
                                                       rel=1e-14)


@pytest.mark.parametrize("seed", range(12))
def test_diagonal_matches_independent_corner_enumeration(seed):
    rng = np.random.default_rng(seed)
    shape = tuple(int(n) for n in rng.integers(1, 30, size=3))
    m = rotation(tuple(rng.uniform(-180, 180, size=3))) @ diag_affine(tuple(rng.uniform(0.3, 6.0, size=3)),
                                                                     tuple(rng.uniform(-500, 500, size=3)))
    if seed % 2:
        m = with_linear(m, np.eye(3) + np.triu(rng.uniform(-0.6, 0.6, size=(3, 3)), 1))  # sheared
    g = inv.Grid(shape, m)
    value = met.worst_case_diagonal(g)
    assert math.isfinite(value) and value > 0.0
    assert value == pytest.approx(ref.worst_case_diagonal(shape, as_list(g.affine)), rel=1e-12)


@pytest.mark.parametrize("shear", [0.0, 0.5, -0.7])
def test_computed_hd95_never_reaches_the_diagonal(shear):
    """Opposite-corner single voxels give the largest possible HD95, still below the diagonal."""
    g = inv.Grid((7, 6, 3), with_linear(diag_affine((1.1, 0.9, 3.0)), [[1, shear, 0], [0, 1, 0], [0, 0, 1]]))
    diagonal = met.worst_case_diagonal(g)
    worst = 0.0
    for a, b in [((0, 0, 0), (6, 5, 2)), ((0, 5, 0), (6, 0, 2)), ((6, 0, 0), (0, 5, 2)), ((0, 0, 2), (6, 5, 0))]:
        h = met.hd95(mask(g.shape, [a]), mask(g.shape, [b]), g)
        assert h.status == met.HD95_COMPUTED and h.value < diagonal
        worst = max(worst, h.value)
    centre_span = max(float(np.linalg.norm(g.affine[0:3, 0:3] @ np.array([si * 6.0, sj * 5.0, 2.0])))
                      for si in (1, -1) for sj in (1, -1))
    assert worst == pytest.approx(centre_span, rel=1e-12)  # the largest reachable value is the centre span


@pytest.mark.parametrize("seed", range(4))
def test_empty_prediction_is_worse_than_every_computed_value(seed):
    rng = np.random.default_rng(100 + seed)
    g = inv.Grid((8, 7, 5), with_linear(rotation((seed * 20, 5, -9)) @ diag_affine((1.3, 0.8, 4.0)),
                                        [[1, 0.3 * (seed - 1.5), 0], [0, 1, 0], [0, 0, 1]]))
    r = rng.random(g.shape) < 0.2
    r[0, 0, 0] = True
    empty = met.hd95(np.zeros(g.shape, dtype=bool), r, g).value
    for _ in range(10):
        p = rng.random(g.shape) < rng.uniform(0.01, 0.5)
        p[tuple(rng.integers(0, n) for n in g.shape)] = True
        assert met.hd95(p, r, g).value < empty


# --------------------------------------------------------------------------
# 2. Statuses and per-case contract (C2 to C5)
# --------------------------------------------------------------------------

Z = np.zeros(ANISO.shape, dtype=bool)
A = mask(ANISO.shape, [(1, 1, 1)])
B = mask(ANISO.shape, [(1, 1, 2)])


def test_case_statuses_values_and_evaluator_tags():
    cases = {
        "c": met.evaluate_case("syn-c", A, B, ANISO),
        "p": met.evaluate_case("syn-p", Z, B, ANISO),
        "r": met.evaluate_case("syn-r", A, Z, ANISO),
        "b": met.evaluate_case("syn-b", Z, Z, ANISO),
    }
    assert [c.hd95_status for c in cases.values()] == [
        met.HD95_COMPUTED, met.HD95_ASSIGNED_EMPTY_PREDICTION, met.HD95_EMPTY_REFERENCE, met.HD95_BOTH_EMPTY]
    assert cases["c"].hd95 == pytest.approx(4.8, abs=1e-12)
    assert cases["p"].hd95 == met.worst_case_diagonal(ANISO)
    assert cases["r"].hd95 is None and cases["b"].hd95 is None
    for c in cases.values():
        assert c.hd95_worst_case_diagonal == met.worst_case_diagonal(ANISO)
        assert c.metrics_version == met.METRICS_VERSION == "bowelnca.metrics/2.0.0"
        assert c.hd95_convention_digest == met.HD95_CONVENTION_DIGEST
    assert set(met.HD95_STATUSES) == set(met.HD95_DENOMINATOR_STATUSES) | set(met.HD95_UNRESOLVED_STATUSES)


def test_d95_percentile_counts_each_boundary_voxel_once():
    """The directed sample is the source boundary voxels, unweighted (C5)."""
    g = inv.Grid((10, 1, 1), diag_affine((1.0, 1.0, 1.0)))
    p = mask(g.shape, [(i, 0, 0) for i in range(10)])  # every voxel is boundary on a 1-voxel-thick rod
    r = mask(g.shape, [(0, 0, 0)])
    h = met.hd95(p, r, g)
    assert h.n_boundary_prediction == 10
    assert h.d95_prediction_to_reference == pytest.approx(float(np.percentile(np.arange(10.0), 95)), abs=1e-12)


VALID = met.evaluate_case("syn-valid", A, B, ANISO)
EMPTY_P = met.evaluate_case("syn-empty-p", Z, B, ANISO)
EMPTY_R = met.evaluate_case("syn-empty-r", A, Z, ANISO)


@pytest.mark.parametrize("base, changes", [
    (VALID, {"hd95_status": "not_computed_empty_prediction"}),  # the retired v1 status
    (VALID, {"hd95_status": "mystery"}),
    (VALID, {"hd95": None}),
    (VALID, {"hd95": float("nan")}),
    (VALID, {"hd95": float("inf")}),
    (VALID, {"hd95": -1.0, "d95_prediction_to_reference": -1.0, "d95_reference_to_prediction": -2.0}),
    (VALID, {"hd95": 1.0}),
    (VALID, {"d95_prediction_to_reference": None}),
    (VALID, {"hd95": 1e6, "d95_prediction_to_reference": 1e6}),  # above the diagonal
    (VALID, {"hd95": True}),
    (VALID, {"prediction_empty": True}),
    (VALID, {"n_prediction": True}),
    (VALID, {"n_intersection": 5}),
    (VALID, {"dice": 1.5}),
    (VALID, {"dice": float("nan")}),
    (VALID, {"hd95_worst_case_diagonal": 0.0}),
    (VALID, {"metrics_version": "bowelnca.metrics/1.0.0"}),
    (VALID, {"hd95_convention_digest": "0" * 64}),
    (VALID, {"case_id": ""}),
    (EMPTY_P, {"hd95": None}),
    (EMPTY_P, {"hd95": 3.0}),
    (EMPTY_P, {"hd95_status": met.HD95_COMPUTED}),
    (EMPTY_P, {"d95_prediction_to_reference": 0.0}),
    (EMPTY_P, {"dice": 0.5}),
    (EMPTY_R, {"hd95": met.worst_case_diagonal(ANISO)}),
    (EMPTY_R, {"hd95_status": met.HD95_BOTH_EMPTY}),
])
def test_inconsistent_case_results_are_rejected(base, changes):
    with pytest.raises(met.MetricInputError):
        dataclasses.replace(base, **changes)
    tampered = dataclasses.replace(base)
    for k, v in changes.items():
        object.__setattr__(tampered, k, v)
    with pytest.raises(met.MetricInputError):
        met.summarize([tampered])


# --------------------------------------------------------------------------
# 3. Aggregation: counts, denominators, median (IQR), guard (C6, C7)
# --------------------------------------------------------------------------

def _rod_case(case_id, shift):
    """Single voxels ``shift`` slices apart: HD95 = 4.8 mm * shift on ANISO."""
    return met.evaluate_case(case_id, mask(ANISO.shape, [(2, 2, 0)]), mask(ANISO.shape, [(2, 2, shift)]), ANISO)


def test_summary_counts_reconcile_and_quartiles_are_hand_worked():
    cases = [_rod_case("syn-0", 0), _rod_case("syn-1", 1), _rod_case("syn-2", 2), _rod_case("syn-3", 3),
             met.evaluate_case("syn-empty-p", Z, B, ANISO),
             met.evaluate_case("syn-empty-r", A, Z, ANISO),
             met.evaluate_case("syn-both", Z, Z, ANISO)]
    s = met.summarize(cases)
    assert s.n_cases == 7 and s.dice_denominator == 7
    assert (s.n_hd95_computed, s.n_hd95_assigned_worst_case, s.n_hd95_empty_reference,
            s.n_hd95_both_empty) == (4, 1, 1, 1)
    assert (s.n_empty_prediction, s.n_empty_reference, s.n_both_empty) == (2, 2, 1)  # overlapping flags
    assert s.hd95_denominator == 5 and s.hd95_unresolved_cases == 2
    assert s.hd95_denominator + s.hd95_unresolved_cases == s.n_cases
    # Primary: [0, 4.8, 9.6, 14.4, D]; type 7 on n=5 puts Q1, median, Q3 at ranks 1, 2, 3.
    st = s.hd95_statistics
    assert st.available and st.n == 5
    assert (st.q1, st.median, st.q3) == pytest.approx((4.8, 9.6, 14.4), abs=1e-12)
    # Supplementary: computed only [0, 4.8, 9.6, 14.4]; h = 0.75, 1.5, 2.25.
    sc = s.hd95_statistics_computed_only
    assert sc.n == 4 and (sc.q1, sc.median, sc.q3) == pytest.approx((3.6, 7.2, 10.8), abs=1e-12)
    expected = ref.quartiles([c.hd95 for c in cases if c.hd95 is not None])
    assert (st.q1, st.median, st.q3) == pytest.approx(expected, abs=1e-12)
    assert s.hd95_cohort_status == "contains_unresolved_cases"
    assert s.hd95_reporting_status == "provisional"


def test_zero_denominator_gives_unavailable_statistics_not_nan():
    s = met.summarize([met.evaluate_case("syn-r", A, Z, ANISO), met.evaluate_case("syn-b", Z, Z, ANISO)])
    for st in (s.hd95_statistics, s.hd95_statistics_computed_only):
        assert st == met.HD95Statistics(0, False, None, None, None)
    assert s.hd95_denominator == 0 and s.hd95_unresolved_cases == 2


def test_assigned_only_cohort_has_primary_but_no_computed_statistics():
    s = met.summarize([met.evaluate_case("syn-p", Z, B, ANISO)])
    assert s.hd95_statistics.available and s.hd95_statistics.median == met.worst_case_diagonal(ANISO)
    assert not s.hd95_statistics_computed_only.available


def test_no_unresolved_cases_is_still_provisional_while_rules_are_pending():
    s = met.summarize([_rod_case("syn-1", 1), _rod_case("syn-2", 2)])
    assert s.hd95_cohort_status == "no_unresolved_cases"
    assert s.hd95_convention_status == "provisional" and s.hd95_reporting_status == "provisional"


@pytest.mark.parametrize("bad", [[float("nan")], [float("inf")], [-0.5]])
def test_statistics_reject_nonfinite_or_negative_values(bad):
    with pytest.raises(met.MetricComputationError):
        met.hd95_statistics(bad)


@pytest.mark.parametrize("seed", range(4))
def test_summary_parity_with_independent_reference(seed):
    rng = np.random.default_rng(200 + seed)
    g = inv.Grid((5, 4, 3), with_linear(rotation((seed * 30, -10, 4)) @ diag_affine((1.2, 0.7, 3.5)),
                                        [[1, 0.25, 0], [0, 1, 0], [0, 0, 1]]))
    cases, values = [], []
    for k in range(6):
        p = rng.random(g.shape) < (0.0 if k == 0 else 0.3)
        r = rng.random(g.shape) < 0.3
        r[0, 0, 0] = True
        c = met.evaluate_case("syn-%d" % k, p, r, g)
        value, status = ref.hd95(as_dict(p), as_dict(r), g.shape, as_list(g.affine))
        assert status == c.hd95_status and value == pytest.approx(c.hd95, abs=1e-9)
        cases.append(c)
        values.append(value)
    st = met.summarize(cases).hd95_statistics
    assert (st.q1, st.median, st.q3) == pytest.approx(ref.quartiles(values), abs=1e-9)


# --------------------------------------------------------------------------
# 4. Convention identity and shared evaluator
# --------------------------------------------------------------------------

def _plain(obj):
    if hasattr(obj, "items"):
        return {k: _plain(v) for k, v in obj.items()}
    return obj


def test_convention_digest_is_the_canonical_json_hash_and_is_pinned():
    conv = _plain(met.HD95_CONVENTION)
    status, digest = conv.pop("status"), conv.pop("digest")
    canonical = json.dumps(conv, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert hashlib.sha256(canonical.encode("ascii")).hexdigest() == digest == met.HD95_CONVENTION_DIGEST
    assert status == met.HD95_CONVENTION_STATUS == "provisional"
    # Pinned: changing any convention text must be a deliberate, reviewed edit.
    assert met.HD95_CONVENTION_DIGEST == "bb770b4a4c6a7be9b319ce6dfd136621be8a6eabe895e9d18c695b8742f0b217"


def test_convention_is_read_only_and_records_pending_items():
    with pytest.raises(TypeError):
        met.HD95_CONVENTION["status"] = "final"
    with pytest.raises(TypeError):
        met.HD95_CONVENTION["approval"]["empty_reference_rule"] = "approved"
    approval = met.HD95_CONVENTION["approval"]
    pending = sorted(k for k, v in approval.items() if v.startswith("pending"))
    assert pending == ["both_empty_rule", "empty_reference_rule", "worst_case_diagonal_convention"]
    assert all(v.startswith(("approved", "pending")) for v in approval.values())


def test_same_cohort_check():
    s1 = met.summarize([_rod_case("syn-a", 1), _rod_case("syn-b", 2)])
    s2 = met.summarize([_rod_case("syn-b", 3), _rod_case("syn-a", 0)])
    met.assert_same_cohort(s1, s2)
    with pytest.raises(met.MetricInputError):
        met.assert_same_cohort(s1, met.summarize([_rod_case("syn-a", 1)]))
    with pytest.raises(met.MetricInputError):
        met.assert_same_cohort(s1, dataclasses.replace(s2, hd95_convention_digest="0" * 64))
    with pytest.raises(met.MetricInputError):
        met.assert_same_cohort(s1)
