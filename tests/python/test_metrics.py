"""Acceptance tests for bowelnca.metrics (D19 package P4, issue #13, D26, D27, D33).

Synthetic in-memory masks only. HD95 follows the surface, distance and
percentile convention accepted under D33; the tests pin it so any later
change is deliberate and visible. The D33 empty-case, diagonal and
aggregation rules are tested in ``test_hd95_amendment.py``. Expected values
are hand-calculated or come from ``p4_reference``.
"""

import math

import numpy as np
import pytest

import p4_reference as ref
from bowelnca import inverse as inv
from bowelnca import labels as lab
from bowelnca import metrics as met
from bowelnca import synthetic as syn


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
RNG = np.random.default_rng(42)


# --------------------------------------------------------------------------
# 1. Dice (D26)
# --------------------------------------------------------------------------

def test_dice_empty_case_rules():
    z = np.zeros(ANISO.shape, dtype=bool)
    one = mask(ANISO.shape, [(1, 1, 1)])
    assert met.dice(z, z, ANISO) == 1.0
    assert met.dice(one, z, ANISO) == 0.0
    assert met.dice(z, one, ANISO) == 0.0


def test_dice_hand_values():
    p = mask(ANISO.shape, [(0, 0, 0), (0, 0, 1), (0, 0, 2)])
    r = mask(ANISO.shape, [(0, 0, 1), (0, 0, 2), (0, 0, 3), (1, 1, 1)])
    assert met.dice(p, r, ANISO) == pytest.approx(2 * 2 / 7, abs=1e-15)
    assert met.dice(p, p, ANISO) == 1.0
    assert met.dice(p, mask(ANISO.shape, [(5, 4, 3)]), ANISO) == 0.0


# --------------------------------------------------------------------------
# 2. Boundary convention (accepted under D33)
# --------------------------------------------------------------------------

def test_boundary_of_solid_cube_and_edge_voxels():
    m = np.zeros((6, 6, 6), dtype=bool)
    m[1:5, 1:5, 1:5] = True
    b = met.boundary_mask(m)
    assert int(b.sum()) == 64 - 8
    assert not b[2, 2, 2] and b[1, 2, 2]
    full = np.ones((3, 3, 3), dtype=bool)  # outside the array counts as background
    bf = met.boundary_mask(full)
    assert int(bf.sum()) == 26 and not bf[1, 1, 1]
    single = mask((3, 3, 3), [(1, 1, 1)])
    assert np.array_equal(met.boundary_mask(single), single)


def test_boundary_uses_face_connectivity_only():
    m = np.ones((5, 5, 5), dtype=bool)
    m[0, 0, 0] = False  # only a corner (vertex) neighbour of (1, 1, 1) is background
    assert not met.boundary_mask(m)[1, 1, 1]


def test_boundary_matches_reference():
    for _ in range(5):
        m = RNG.random((5, 6, 4)) < 0.6
        expected = ref.boundary(as_dict(m), m.shape)
        got = {tuple(int(x) for x in v) for v in np.argwhere(met.boundary_mask(m))}
        assert got == expected


# --------------------------------------------------------------------------
# 3. HD95 analytic cases
# --------------------------------------------------------------------------

def test_hd95_identical_masks_is_zero():
    m = RNG.random(ANISO.shape) < 0.4
    m[0, 0, 0] = True
    h = met.hd95(m, m, ANISO)
    assert h.value == 0.0 and h.status == met.HD95_COMPUTED


def test_hd95_single_voxels_three_slices_apart():
    p = mask(ANISO.shape, [(2, 2, 0)])
    r = mask(ANISO.shape, [(2, 2, 3)])
    assert met.hd95(p, r, ANISO).value == pytest.approx(14.4, abs=1e-12)


def test_hd95_parallel_rods_across_slices():
    g = inv.Grid((3, 1, 3), diag_affine((1.0, 1.0, 4.8)))
    p = mask(g.shape, [(i, 0, 0) for i in range(3)])
    r = mask(g.shape, [(i, 0, 2) for i in range(3)])
    assert met.hd95(p, r, g).value == pytest.approx(9.6, abs=1e-12)


def test_hd95_anisotropy_matters():
    p = mask(ANISO.shape, [(0, 0, 0)])
    along_i = met.hd95(p, mask(ANISO.shape, [(2, 0, 0)]), ANISO).value
    along_k = met.hd95(p, mask(ANISO.shape, [(0, 0, 2)]), ANISO).value
    assert along_i == pytest.approx(2.5, abs=1e-12)
    assert along_k == pytest.approx(9.6, abs=1e-12)


def test_hd95_directed_asymmetry_and_linear_percentile():
    """A = {x}, B = {x, y}: d95(A->B) = 0, d95(B->A) = 0.95 |x - y| (linear rule)."""
    g = inv.Grid((1, 1, 6), diag_affine((1.0, 1.0, 4.8)))
    a = mask(g.shape, [(0, 0, 0)])
    b = mask(g.shape, [(0, 0, 0), (0, 0, 5)])
    h = met.hd95(a, b, g)
    assert h.d95_prediction_to_reference == 0.0
    assert h.d95_reference_to_prediction == pytest.approx(0.95 * 24.0, abs=1e-12)
    assert h.value == pytest.approx(22.8, abs=1e-12)  # nearest-rank would give 24.0


def test_hd95_is_max_of_directed_not_pooled():
    """P: 4 voxels, R: 2 voxels along i at 2 mm.

    d(P->R) = [0, 0, 2, 4] -> linear 95th = 2 + 0.85 * 2 = 3.7
    d(R->P) = [0, 0]       -> 0
    HD95 = 3.7. Pooling both directions first (as medpy's hd95 does) gives
    [0, 0, 0, 0, 2, 4] -> 3.5; nearest-rank gives 4.0. Both differ from D27.
    """
    g = inv.Grid((4, 1, 1), diag_affine((2.0, 1.0, 1.0)))
    p = mask(g.shape, [(i, 0, 0) for i in range(4)])
    r = mask(g.shape, [(0, 0, 0), (1, 0, 0)])
    h = met.hd95(p, r, g)
    assert h.d95_prediction_to_reference == pytest.approx(3.7, abs=1e-12)
    assert h.d95_reference_to_prediction == 0.0
    assert h.value == pytest.approx(3.7, abs=1e-12)
    pooled = float(np.percentile([0, 0, 2, 4, 0, 0], 95))
    assert pooled == pytest.approx(3.5) and abs(h.value - pooled) > 0.1


def test_hd95_empty_cases_d33():
    """Empty prediction: worst-case diagonal; empty reference and both empty: unresolved (D33)."""
    z = np.zeros(ANISO.shape, dtype=bool)
    one = mask(ANISO.shape, [(1, 1, 1)])
    diagonal = met.worst_case_diagonal(ANISO)
    for p, r, status, value in [(z, one, met.HD95_ASSIGNED_EMPTY_PREDICTION, diagonal),
                                (one, z, met.HD95_EMPTY_REFERENCE, None),
                                (z, z, met.HD95_BOTH_EMPTY, None)]:
        h = met.hd95(p, r, ANISO)
        assert h.value == value and h.status == status and h.worst_case_diagonal == diagonal
        assert h.d95_prediction_to_reference is None and h.d95_reference_to_prediction is None


def test_hd95_invariant_under_rigid_motion_of_the_grid():
    """Rotating and translating the whole original grid leaves mm distances unchanged."""
    p = RNG.random(ANISO.shape) < 0.3
    r = RNG.random(ANISO.shape) < 0.3
    p[0, 0, 0] = r[5, 4, 3] = True
    moved_affine = rotation((33, -21, 12)) @ ANISO.affine
    moved_affine[0:3, 3] += (100.0, -50.0, 25.0)
    moved = inv.Grid(ANISO.shape, moved_affine)
    assert met.hd95(p, r, moved).value == pytest.approx(met.hd95(p, r, ANISO).value, abs=1e-9)


@pytest.mark.parametrize("seed", range(6))
def test_hd95_and_dice_parity_with_independent_reference(seed):
    rng = np.random.default_rng(seed)
    a = rotation((10 * seed, 5, -7)) @ diag_affine((1.25, 0.9, 4.8), (1.0, 2.0, 3.0))
    a[0:3, 0:3] = a[0:3, 0:3] @ np.array([[1, 0.2, 0], [0, 1, 0], [0, 0, 1]])  # sheared too
    g = inv.Grid((6, 5, 4), a)
    p = rng.random(g.shape) < 0.25 + 0.05 * seed
    r = rng.random(g.shape) < 0.3
    p[0, 0, 0] = r[5, 4, 3] = True
    h = met.hd95(p, r, g)
    value, status = ref.hd95(as_dict(p), as_dict(r), g.shape, as_list(g.affine))
    assert status == h.status and value == pytest.approx(h.value, abs=1e-9)
    assert met.dice(p, r, g) == pytest.approx(ref.dice(as_dict(p), as_dict(r), g.shape), abs=1e-15)


# --------------------------------------------------------------------------
# 4. Input validation and limits
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    np.zeros((6, 5, 4), dtype=np.uint8),
    np.zeros((6, 5, 4), dtype=np.float64),
    np.zeros((6, 5, 3), dtype=bool),
    [[[True]]],
    np.ma.zeros((6, 5, 4), dtype=bool),
])
def test_metric_inputs_validated(bad):
    ok = np.zeros(ANISO.shape, dtype=bool)
    for fn in (met.dice, met.hd95):
        with pytest.raises(met.MetricInputError):
            fn(bad, ok, ANISO)
        with pytest.raises(met.MetricInputError):
            fn(ok, bad, ANISO)


def test_grid_must_be_a_grid():
    ok = np.zeros(ANISO.shape, dtype=bool)
    with pytest.raises(met.MetricInputError):
        met.dice(ok, ok, np.eye(4))


def test_reference_on_another_grid_is_rejected():
    ok = mask(ANISO.shape, [(1, 1, 1)])
    other = inv.Grid(ANISO.shape, diag_affine((1.25, 1.25, 4.8), (3.0, -2.0, 7.1)))
    with pytest.raises(met.MetricInputError):
        met.evaluate_case("syn-0", ok, ok, ANISO, reference_grid=other)
    assert met.evaluate_case("syn-0", ok, ok, ANISO, reference_grid=ANISO).dice == 1.0


def test_max_pairs_guard_raises_instead_of_running_unbounded():
    p = np.zeros((8, 8, 8), dtype=bool)
    p[1:7, 1:7, 1:7] = True
    with pytest.raises(met.MetricComputationError):
        met.hd95(p, p, inv.Grid(p.shape, np.eye(4)), max_pairs=100)


def test_blocked_distance_search_matches_single_block(monkeypatch):
    src = RNG.random((50, 3)) * 10
    dst = RNG.random((40, 3)) * 10
    whole = met.directed_distances(src, dst)
    monkeypatch.setattr(met, "_BLOCK_ELEMENTS", 7)
    assert np.array_equal(met.directed_distances(src, dst), whole)


def scalar_directed(src, dst):
    return [min(math.sqrt(sum((float(a[c]) - float(b[c])) ** 2 for c in range(3))) for b in dst) for a in src]


@pytest.mark.parametrize("n,m,block", [(1, 1, 1), (1, 40, 5), (3, 40, 5), (40, 3, 5), (7, 13, 1),
                                       (5, 5, 25), (5, 5, 1000), (2, 9, 4)])
def test_tiles_cover_every_pair_once_within_the_block_limit(n, m, block):
    seen = np.zeros((n, m), dtype=np.int64)
    for r0, r1, c0, c1 in met._tiles(n, m, block):
        assert 0 < (r1 - r0) * (c1 - c0) <= block
        seen[r0:r1, c0:c1] += 1
    assert np.all(seen == 1)


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_invalid_block_size_rejected(bad):
    with pytest.raises(met.MetricComputationError):
        list(met._tiles(3, 3, bad))


def test_destination_larger_than_block_is_tiled_and_exact(monkeypatch):
    """Regression (review round 1): len(dst) > _BLOCK_ELEMENTS must stay within the block limit."""
    src = RNG.random((3, 3)) * 20
    dst = RNG.random((41, 3)) * 20
    whole = met.directed_distances(src, dst)
    monkeypatch.setattr(met, "_BLOCK_ELEMENTS", 5)
    sizes = []
    real_tiles = met._tiles

    def recording_tiles(n, m, block):
        for t in real_tiles(n, m, block):
            sizes.append((t[1] - t[0]) * (t[3] - t[2]))
            yield t

    monkeypatch.setattr(met, "_tiles", recording_tiles)
    tiled = met.directed_distances(src, dst)
    assert sizes and max(sizes) <= 5 and sum(sizes) == 3 * 41
    assert np.array_equal(tiled, whole)
    assert tiled.tolist() == pytest.approx(scalar_directed(src, dst), abs=1e-12)
    single = met.directed_distances(src[:1], dst)  # one source point, many destinations
    assert single.tolist() == pytest.approx(scalar_directed(src[:1], dst), abs=1e-12)


def test_hd95_with_tiny_tiles_matches_reference(monkeypatch):
    monkeypatch.setattr(met, "_BLOCK_ELEMENTS", 3)
    p = np.zeros(ANISO.shape, dtype=bool)
    p[1, 1, 1] = True  # one boundary point against many
    r = RNG.random(ANISO.shape) < 0.5
    r[0, 0, 0] = True
    h = met.hd95(p, r, ANISO)
    value, status = ref.hd95(as_dict(p), as_dict(r), ANISO.shape, as_list(ANISO.affine))
    assert status == h.status and h.value == pytest.approx(value, abs=1e-9)


def test_asymmetric_pair_limit_raises():
    with pytest.raises(met.MetricComputationError):
        met.directed_distances(np.zeros((1, 3)), np.zeros((101, 3)), max_pairs=100)


# --------------------------------------------------------------------------
# 5. Per-case results and aggregation (D26 counts and denominators)
# --------------------------------------------------------------------------

def test_summary_counts_and_denominators():
    z = np.zeros(ANISO.shape, dtype=bool)
    a = mask(ANISO.shape, [(1, 1, 1)])
    b = mask(ANISO.shape, [(1, 1, 2)])
    cases = [
        met.evaluate_case("syn-both-empty", z, z, ANISO),
        met.evaluate_case("syn-empty-pred", z, a, ANISO),
        met.evaluate_case("syn-empty-ref", a, z, ANISO),
        met.evaluate_case("syn-overlap", a, a, ANISO),
        met.evaluate_case("syn-shift", a, b, ANISO),
    ]
    s = met.summarize(cases)
    assert (s.n_cases, s.n_empty_prediction, s.n_empty_reference, s.n_both_empty) == (5, 2, 2, 1)
    assert (s.n_hd95_computed, s.n_hd95_assigned_worst_case, s.n_hd95_empty_reference,
            s.n_hd95_both_empty) == (2, 1, 1, 1)
    assert s.dice_denominator == 5 and s.hd95_denominator == 3 and s.hd95_unresolved_cases == 2
    assert [c.dice for c in s.cases] == [1.0, 0.0, 0.0, 1.0, 0.0]
    assert [c.hd95 for c in s.cases][:3] == [None, met.worst_case_diagonal(ANISO), None]
    assert s.cases[4].hd95 == pytest.approx(4.8, abs=1e-12)
    assert s.metrics_version == met.METRICS_VERSION
    assert s.hd95_convention["status"] == "provisional" and s.hd95_reporting_status == "provisional"


def test_case_result_fields():
    p = mask(ANISO.shape, [(1, 1, 1), (1, 1, 2)])
    r = mask(ANISO.shape, [(1, 1, 2)])
    c = met.evaluate_case("syn-1", p, r, ANISO)
    assert (c.n_prediction, c.n_reference, c.n_intersection) == (2, 1, 1)
    assert c.dice == pytest.approx(2 / 3, abs=1e-15)
    assert c.hd95_status == met.HD95_COMPUTED and not c.prediction_empty and not c.reference_empty


@pytest.mark.parametrize("bad", [[], ["x"]])
def test_summarize_rejects_empty_or_foreign_entries(bad):
    with pytest.raises(met.MetricInputError):
        met.summarize(bad)


def test_summarize_rejects_duplicate_case_ids():
    a = mask(ANISO.shape, [(1, 1, 1)])
    c = met.evaluate_case("syn-dup", a, a, ANISO)
    with pytest.raises(met.MetricInputError):
        met.summarize([c, c])


@pytest.mark.parametrize("case_id", ["", None, 3])
def test_case_id_required(case_id):
    a = mask(ANISO.shape, [(1, 1, 1)])
    with pytest.raises(met.MetricInputError):
        met.evaluate_case(case_id, a, a, ANISO)


def test_metrics_do_not_modify_read_only_inputs_and_are_deterministic():
    p = RNG.random(ANISO.shape) < 0.4
    r = RNG.random(ANISO.shape) < 0.4
    p[0, 0, 0] = r[1, 1, 1] = True
    p.setflags(write=False)
    r.setflags(write=False)
    pc, rc = p.copy(), r.copy()
    c1 = met.evaluate_case("syn-a", p, r, ANISO)
    c2 = met.evaluate_case("syn-a", p, r, ANISO)
    assert c1 == c2
    assert np.array_equal(p, pc) and np.array_equal(r, rc)


# --------------------------------------------------------------------------
# 6. End to end on P1 phantoms (mapping -> metrics, kept separate)
# --------------------------------------------------------------------------

def test_end_to_end_identity_on_p1_preset():
    vol = syn.preset("tube_blob_ras")
    g = inv.Grid(vol.labels.shape, vol.affine)
    reference = inv.reference_target_mask(vol.labels, g, g)
    pred = inv.map_binary_prediction(lab.map_binary(vol.labels).astype(np.float32), g, g)
    c = met.evaluate_case("syn-tube", np.array(pred.target_mask), reference, g)
    assert c.dice == 1.0 and c.hd95 == 0.0


def test_end_to_end_empty_target_preset():
    vol = syn.preset("empty_target")
    g = inv.Grid(vol.labels.shape, vol.affine)
    reference = inv.reference_target_mask(vol.labels, g, g)
    pred = inv.map_binary_prediction(np.zeros(vol.labels.shape), g, g)
    c = met.evaluate_case("syn-empty", np.array(pred.target_mask), reference, g)
    assert c.dice == 1.0 and c.hd95 is None and c.hd95_status == met.HD95_BOTH_EMPTY


def test_end_to_end_coarse_prediction_grid_vs_reference():
    """A prediction made on a coarser grid is mapped back and scored on the original grid."""
    original = inv.Grid((10, 9, 5), diag_affine((1.25, 1.25, 4.8)))
    coarse = inv.Grid((6, 6, 5), diag_affine((2.5, 2.5, 4.8), (-1.25, -1.25, 0.0)))
    ci, cj, ck = np.meshgrid(*[np.arange(n) for n in coarse.shape], indexing="ij")
    prob = np.where((ci >= 2) & (ci <= 3) & (cj >= 2) & (cj <= 3) & (ck >= 1) & (ck <= 3), 0.9, 0.1)
    pred = inv.map_binary_prediction(prob, coarse, original)
    labels = np.zeros(original.shape, dtype=np.uint8)
    labels[4:7, 4:7, 1:4] = 3
    reference = inv.reference_target_mask(labels, original, original)
    c = met.evaluate_case("syn-coarse", np.array(pred.target_mask), reference, original)
    value, status = ref.hd95(as_dict(np.array(pred.target_mask)), as_dict(reference), original.shape,
                             as_list(original.affine))
    assert status == met.HD95_COMPUTED and c.hd95 == pytest.approx(value, abs=1e-9)
    assert c.dice == pytest.approx(ref.dice(as_dict(np.array(pred.target_mask)), as_dict(reference),
                                            original.shape), abs=1e-15)
