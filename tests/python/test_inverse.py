"""Acceptance tests for bowelnca.inverse (D19 package P4, issue #13, D28).

Synthetic in-memory data only. Expected values come from hand calculation,
analytic identities (trilinear interpolation reproduces affine functions
exactly) or the independent pure-Python reference ``p4_reference``.
"""

import math

import numpy as np
import pytest

import p4_reference as ref
from bowelnca import inverse as inv
from bowelnca import labels as lab
from bowelnca import synthetic as syn


def affine(rows):
    return np.array(rows, dtype=np.float64)


def diag_affine(spacing, origin=(0.0, 0.0, 0.0)):
    a = np.eye(4)
    a[0, 0], a[1, 1], a[2, 2] = spacing
    a[0:3, 3] = origin
    return a


def oblique_affine(spacing, origin, angles_deg):
    """Rotation (z, then y, then x) times anisotropic scaling, plus origin."""
    az, ay, ax = (math.radians(t) for t in angles_deg)
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    a = np.eye(4)
    a[0:3, 0:3] = (rx @ ry @ rz) @ np.diag(spacing)
    a[0:3, 3] = origin
    return a


def as_dict(arr):
    return {v: float(arr[v]) for v in np.ndindex(arr.shape)}


def as_list(a):
    return [[float(v) for v in row] for row in a]


def world_of(grid):
    a = grid.affine
    i, j, k = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in grid.shape], indexing="ij")
    return [a[w, 0] * i + a[w, 1] * j + a[w, 2] * k + a[w, 3] for w in range(3)]


def linear_field(grid, coef, const):
    x, y, z = world_of(grid)
    return const + coef[0] * x + coef[1] * y + coef[2] * z


RNG = np.random.default_rng(20261129)

# --------------------------------------------------------------------------
# 1. Grid and affine validation
# --------------------------------------------------------------------------

BAD_AFFINES = [
    ("list", [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
    ("shape", np.eye(3)),
    ("nan", affine([[np.nan, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])),
    ("inf", affine([[1, 0, 0, np.inf], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])),
    ("last row", affine([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1e-12, 1]])),
    ("singular", affine([[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])),
    ("zero spacing", diag_affine((1.0, 0.0, 1.0))),
    ("tiny spacing", diag_affine((1.0, 1e-4, 1.0))),
    ("huge spacing", diag_affine((1.0, 1e4, 1.0))),
    ("translation", diag_affine((1.0, 1.0, 1.0), (2e6, 0, 0))),
    ("ill-conditioned", affine([[1, 1, 0, 0], [0, 1e-9 + 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])),
    ("bool", np.eye(4, dtype=bool)),
    ("complex", np.eye(4, dtype=complex)),
    ("matrix subclass", np.eye(4).view(type("Sub", (np.ndarray,), {}))),
]


@pytest.mark.parametrize("name,a", BAD_AFFINES, ids=[n for n, _ in BAD_AFFINES])
def test_invalid_affines_rejected(name, a):
    with pytest.raises(inv.GeometryError):
        inv.Grid((2, 2, 2), a)


@pytest.mark.parametrize("shape", [(2, 2), (2, 2, 2, 2), (0, 2, 2), (2, -1, 2), (2.0, 2, 2),
                                   (True, 2, 2), "222", (5000, 5000, 5000)])
def test_invalid_shapes_rejected(shape):
    with pytest.raises(inv.GeometryError):
        inv.Grid(shape, np.eye(4))


def test_grid_is_immutable_and_copies_affine():
    a = diag_affine((1.25, 1.25, 4.8))
    g = inv.Grid((3, 4, 5), a)
    a[0, 0] = 99.0
    assert g.affine[0, 0] == 1.25
    assert not g.affine.flags.writeable
    assert g.spacing_mm() == pytest.approx((1.25, 1.25, 4.8), abs=1e-15)
    with pytest.raises(Exception):
        g.shape = (1, 1, 1)


def test_same_grid_tolerance():
    a = diag_affine((1.0, 1.0, 1.0))
    b = a.copy()
    b[0, 3] += 5e-7
    c = a.copy()
    c[0, 3] += 2e-6
    assert inv.same_grid(inv.Grid((2, 2, 2), a), inv.Grid((2, 2, 2), b))
    assert not inv.same_grid(inv.Grid((2, 2, 2), a), inv.Grid((2, 2, 2), c))
    assert not inv.same_grid(inv.Grid((2, 2, 2), a), inv.Grid((2, 2, 3), a))
    with pytest.raises(inv.GeometryError):
        inv.require_same_grid(inv.Grid((2, 2, 2), a), inv.Grid((2, 2, 2), c))


# --------------------------------------------------------------------------
# 2. Coordinate mapping and trilinear interpolation
# --------------------------------------------------------------------------

def test_identity_mapping_is_exact():
    g = inv.Grid((4, 5, 3), oblique_affine((1.25, 0.9, 4.8), (3.0, -7.0, 11.0), (20, 10, 5)))
    p = RNG.random(g.shape)
    out = inv.map_binary_prediction(p, g, g)
    assert np.array_equal(out.probabilities, p)
    assert np.array_equal(out.target_mask, p > 0.5)
    assert out.n_outside == 0 and out.support_mask.all()


def test_integer_shift_copies_subblock():
    src = inv.Grid((6, 5, 4), diag_affine((1.25, 1.25, 4.8), (10.0, 20.0, 30.0)))
    tgt = inv.Grid((3, 2, 2), diag_affine((1.25, 1.25, 4.8), (10.0 + 2 * 1.25, 20.0 + 1 * 1.25, 30.0 + 4.8)))
    p = RNG.random(src.shape)
    out = inv.map_binary_prediction(p, src, tgt)
    assert np.array_equal(out.probabilities, p[2:5, 1:3, 1:3])


def test_half_voxel_shift_hand_values():
    # Source k-lattice at z = 0, 4.8, 9.6 with values 0.2, 0.6, 1.0; target at z = 2.4, 7.2.
    src = inv.Grid((1, 1, 3), diag_affine((1.0, 1.0, 4.8)))
    tgt = inv.Grid((1, 1, 2), diag_affine((1.0, 1.0, 4.8), (0.0, 0.0, 2.4)))
    p = np.array([[[0.2, 0.6, 1.0]]])
    out = inv.map_binary_prediction(p, src, tgt)
    assert out.probabilities[0, 0, :] == pytest.approx([0.4, 0.8], abs=1e-15)
    assert out.target_mask[0, 0, :].tolist() == [False, True]


def test_trilinear_hand_value_in_cell():
    # f(i,j,k) = i + 10 j + 100 k on a 2x2x2 lattice, scaled to [0, 1].
    src = inv.Grid((2, 2, 2), np.eye(4))
    p = np.array([[[(i + 10 * j + 100 * k) / 111.0 for k in range(2)] for j in range(2)] for i in range(2)])
    tgt = inv.Grid((1, 1, 1), diag_affine((1, 1, 1), (0.25, 0.5, 0.75)))
    out = inv.map_binary_prediction(p, src, tgt)
    assert out.probabilities[0, 0, 0] == pytest.approx((0.25 + 5.0 + 75.0) / 111.0, abs=1e-15)


GRID_PAIRS = {
    "anisotropic shifted": (
        diag_affine((1.25, 1.25, 4.8), (0.0, 0.0, 0.0)),
        diag_affine((0.7, 0.9, 3.0), (-1.1, 0.4, 2.2))),
    "permuted flipped": (
        syn.orientation_affine("RAS", (1.25, 1.25, 4.8), (0.0, 0.0, 0.0)),
        syn.orientation_affine("SLP", (2.0, 1.0, 1.5), (12.0, 8.0, 7.0))),
    "oblique to oblique": (
        oblique_affine((1.25, 1.25, 4.8), (0.0, 0.0, 0.0), (25, -10, 5)),
        oblique_affine((1.0, 1.6, 2.5), (2.0, 3.0, 4.0), (-15, 20, 30))),
    "sheared": (
        affine([[1.25, 0.3, 0, 0], [0, 1.25, 0.5, 0], [0, 0, 4.8, 0], [0, 0, 0, 1]]),
        diag_affine((1.0, 1.0, 2.0), (-2.0, 2.0, 6.0))),
}


@pytest.mark.parametrize("name", sorted(GRID_PAIRS))
def test_affine_fields_reproduced_exactly(name):
    """Trilinear interpolation is exact for fields linear in world coordinates."""
    a_src, a_tgt = GRID_PAIRS[name]
    src = inv.Grid((9, 8, 6), a_src)
    tgt = inv.Grid((7, 6, 5), a_tgt)
    coef, const = (0.004, -0.003, 0.002), 0.5
    p = linear_field(src, coef, const)
    assert p.min() >= 0.0 and p.max() <= 1.0
    out = inv.map_binary_prediction(p, src, tgt, outside="fill", fill=0.0)
    assert out.n_outside > 0  # the test covers partial overlap
    expected = linear_field(tgt, coef, const)
    s = out.support_mask
    assert np.max(np.abs(out.probabilities[s] - expected[s])) < 1e-12
    assert np.all(out.probabilities[~s] == 0.0)


@pytest.mark.parametrize("orientation", syn.all_orientations())
def test_all_48_orientations_of_the_same_lattice(orientation):
    """Re-expressing one physical lattice in any axis order maps exactly."""
    spec = syn.PhantomSpec(shape=(5, 4, 3), spacing_mm=(1.25, 1.0, 4.8), orientation="RAS",
                           origin_mm=(1.0, 2.0, 3.0), structures=())
    new, perm, flips = syn.reorient_spec(spec, orientation)
    p = RNG.random(spec.shape)
    p_new = syn.reorient_array(p, perm, flips)
    out = inv.map_binary_prediction(p_new, inv.Grid(new.shape, new.affine), inv.Grid(spec.shape, spec.affine))
    assert np.array_equal(out.probabilities, p)
    assert out.n_outside == 0


@pytest.mark.parametrize("name", sorted(GRID_PAIRS))
def test_parity_with_independent_reference(name):
    a_src, a_tgt = GRID_PAIRS[name]
    src = inv.Grid((6, 5, 4), a_src)
    tgt = inv.Grid((5, 4, 4), a_tgt)
    p = RNG.random(src.shape)
    out = inv.map_binary_prediction(p, src, tgt, outside="fill", fill=0.25)
    expected = ref.resample(as_dict(p), src.shape, as_list(src.affine), tgt.shape, as_list(tgt.affine))
    for v, e in expected.items():
        assert bool(out.support_mask[v]) == (e is not None)
        if e is None:
            assert out.probabilities[v] == 0.25
        else:
            assert abs(out.probabilities[v] - e) < 1e-12
            if abs(e - 0.5) > 1e-9:
                assert bool(out.target_mask[v]) == (e > 0.5)


def test_composed_mapping_matches_reference_solve():
    a_src, a_tgt = GRID_PAIRS["oblique to oblique"]
    src, tgt = inv.Grid((4, 4, 4), a_src), inv.Grid((3, 3, 3), a_tgt)
    coords = inv.source_index_coordinates(src, tgt)
    m = ref.solve4(as_list(src.affine), as_list(tgt.affine))
    for v in np.ndindex(tgt.shape):
        e = ref.mapped_index(m, v)
        assert [float(coords[a][v]) for a in range(3)] == pytest.approx(e, abs=1e-11)


# --------------------------------------------------------------------------
# 3. Support and the outside policy
# --------------------------------------------------------------------------

def test_outside_raises_by_default_with_count():
    src = inv.Grid((3, 3, 3), np.eye(4))
    tgt = inv.Grid((4, 3, 3), np.eye(4))  # i = 3 is outside the hull [0, 2]
    with pytest.raises(inv.OutsideSupportError) as err:
        inv.map_binary_prediction(np.zeros((3, 3, 3)), src, tgt)
    assert err.value.n_outside == 9


def test_outer_half_voxel_shell_is_outside_no_clamping():
    src = inv.Grid((3, 1, 1), np.eye(4))
    tgt = inv.Grid((2, 1, 1), diag_affine((1.0, 1.0, 1.0), (1.6, 0.0, 0.0)))  # i = 1.6, 2.6
    out = inv.map_binary_prediction(np.array([0.0, 0.5, 1.0]).reshape(3, 1, 1), src, tgt,
                                    outside="fill", fill=0.0)
    assert out.support_mask.ravel().tolist() == [True, False]
    assert out.probabilities[0, 0, 0] == pytest.approx(0.8, abs=1e-15)
    assert out.probabilities[1, 0, 0] == 0.0


def test_hull_tolerance_clamps_tiny_excursions():
    src = inv.Grid((3, 1, 1), np.eye(4))
    tgt = inv.Grid((1, 1, 1), diag_affine((1.0, 1.0, 1.0), (2.0 + 5e-7, 0.0, 0.0)))
    out = inv.map_binary_prediction(np.array([0.0, 0.5, 1.0]).reshape(3, 1, 1), src, tgt)
    assert out.support_mask.all() and out.probabilities[0, 0, 0] == 1.0


def test_size_one_axis_supports_only_its_centre():
    src = inv.Grid((1, 2, 2), np.eye(4))
    tgt_ok = inv.Grid((1, 2, 2), np.eye(4))
    tgt_off = inv.Grid((1, 2, 2), diag_affine((1, 1, 1), (0.25, 0, 0)))
    p = np.full((1, 2, 2), 0.7)
    assert inv.map_binary_prediction(p, src, tgt_ok).support_mask.all()
    with pytest.raises(inv.OutsideSupportError):
        inv.map_binary_prediction(p, src, tgt_off)


@pytest.mark.parametrize("kw", [
    {"outside": "fill"},                       # fill value missing
    {"outside": "error", "fill": 0.0},         # fill without fill policy
    {"outside": "clamp"},                      # unknown policy
    {"outside": "fill", "fill": 1.5},
    {"outside": "fill", "fill": float("nan")},
    {"outside": "fill", "fill": (0.0, 0.0)},
])
def test_outside_policy_arguments_validated(kw):
    g = inv.Grid((2, 2, 2), np.eye(4))
    with pytest.raises(inv.InverseMappingError):
        inv.map_binary_prediction(np.zeros((2, 2, 2)), g, g, **kw)


# --------------------------------------------------------------------------
# 4. Thresholds, ties and probability validation
# --------------------------------------------------------------------------

def test_threshold_tie_goes_to_background_by_default():
    g = inv.Grid((1, 1, 3), np.eye(4))
    p = np.array([[[0.5, 0.5 + 1e-12, 0.5 - 1e-12]]])
    assert inv.map_binary_prediction(p, g, g).target_mask.ravel().tolist() == [False, True, False]
    ge = inv.ThresholdPolicy(0.5, ">=")
    assert inv.map_binary_prediction(p, g, g, policy=ge).target_mask.ravel().tolist() == [True, True, False]


def test_threshold_policy_is_explicit_and_recorded():
    g = inv.Grid((1, 1, 2), np.eye(4))
    out = inv.map_binary_prediction(np.array([[[0.3, 0.35]]]), g, g, policy=inv.ThresholdPolicy(0.32))
    assert out.target_mask.ravel().tolist() == [False, True]
    meta = out.metadata
    assert meta["threshold_policy"]["threshold"] == 0.32
    assert meta["threshold_policy"]["comparison"] == ">"
    assert meta["threshold_policy"]["version"] == "bowelnca.threshold-policy/1"
    assert meta["inverse_mapping_version"] == inv.INVERSE_MAPPING_VERSION
    assert meta["scored_class"] == 1 and meta["scored_source_label"] == 3
    with pytest.raises(TypeError):
        meta["kind"] = "x"


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, float("nan"), True, "0.5", None])
def test_threshold_policy_validation(bad):
    with pytest.raises(inv.InverseMappingError):
        inv.ThresholdPolicy(bad)
    with pytest.raises(inv.InverseMappingError):
        inv.ThresholdPolicy(0.5, "<")


BAD_BINARY = [
    ("list", [[[0.5]]]),
    ("int", np.zeros((2, 2, 2), dtype=np.int64)),
    ("bool", np.zeros((2, 2, 2), dtype=bool)),
    ("float16", np.zeros((2, 2, 2), dtype=np.float16)),
    ("nan", np.full((2, 2, 2), np.nan)),
    ("above one", np.full((2, 2, 2), 1.0 + 1e-9)),
    ("negative", np.full((2, 2, 2), -1e-12)),
    ("shape", np.zeros((2, 2, 3))),
    ("four-d", np.zeros((2, 2, 2, 2))),
    ("masked", np.ma.zeros((2, 2, 2))),
]


@pytest.mark.parametrize("name,p", BAD_BINARY, ids=[n for n, _ in BAD_BINARY])
def test_invalid_binary_probabilities_rejected(name, p):
    g = inv.Grid((2, 2, 2), np.eye(4))
    with pytest.raises(inv.ProbabilityError):
        inv.map_binary_prediction(p, g, g)


def test_float32_input_accepted_and_computed_in_float64():
    g = inv.Grid((2, 2, 2), np.eye(4))
    p = np.full((2, 2, 2), 0.7, dtype=np.float32)
    out = inv.map_binary_prediction(p, g, g)
    assert out.probabilities.dtype == np.float64
    assert np.array_equal(out.probabilities, p.astype(np.float64))


# --------------------------------------------------------------------------
# 5. Arm D
# --------------------------------------------------------------------------

def one_hot(classes):
    out = np.zeros((4,) + classes.shape)
    for c in range(4):
        out[c] = classes == c
    return out


def test_arm_d_argmax_tie_picks_lowest_class():
    g = inv.Grid((1, 1, 3), np.eye(4))
    p = np.zeros((4, 1, 1, 3))
    p[:, 0, 0, 0] = [0.25, 0.25, 0.25, 0.25]   # tie: class 0
    p[:, 0, 0, 1] = [0.1, 0.4, 0.1, 0.4]       # tie 1 vs 3: class 1
    p[:, 0, 0, 2] = [0.1, 0.2, 0.3, 0.4]       # class 3 (upper GI) is not scored
    out = inv.map_arm_d_prediction(p, g, g)
    assert out.classes.ravel().tolist() == [0, 1, 3]
    assert out.target_mask.ravel().tolist() == [False, True, False]


def test_arm_d_channels_interpolated_before_argmax_vs_reference():
    a_src, a_tgt = GRID_PAIRS["oblique to oblique"]
    src, tgt = inv.Grid((5, 4, 4), a_src), inv.Grid((4, 4, 3), a_tgt)
    raw = RNG.random((4,) + src.shape)
    p = raw / raw.sum(axis=0)
    fill = (1.0, 0.0, 0.0, 0.0)
    out = inv.map_arm_d_prediction(p, src, tgt, outside="fill", fill=fill)
    chans = [ref.resample(as_dict(p[c]), src.shape, as_list(src.affine), tgt.shape, as_list(tgt.affine))
             for c in range(4)]
    for v in np.ndindex(tgt.shape):
        vals = [chans[c][v] for c in range(4)]
        if vals[0] is None:
            vals = list(fill)
            assert not out.support_mask[v]
        for c in range(4):
            assert abs(out.probabilities[(c,) + v] - vals[c]) < 1e-12
        top = sorted(vals)
        if top[-1] - top[-2] > 1e-9:
            assert int(out.classes[v]) == ref.argmax_lowest(vals)
            assert bool(out.target_mask[v]) == (ref.argmax_lowest(vals) == 1)
    assert np.allclose(out.probabilities.sum(axis=0), 1.0, atol=1e-12)


@pytest.mark.parametrize("name,shape,scale", [
    ("three channels", (3, 2, 2, 2), 1 / 3),
    ("five channels", (5, 2, 2, 2), 1 / 5),
    ("channel last", (2, 2, 2, 4), 1 / 4),
    ("three-d", (2, 2, 2), 1.0),
])
def test_arm_d_channel_layout_enforced(name, shape, scale):
    g = inv.Grid((2, 2, 2), np.eye(4))
    with pytest.raises(inv.ProbabilityError):
        inv.map_arm_d_prediction(np.full(shape, scale), g, g)


def test_arm_d_rejects_unnormalised_scores():
    g = inv.Grid((2, 2, 2), np.eye(4))
    with pytest.raises(inv.ProbabilityError):
        inv.map_arm_d_prediction(np.full((4, 2, 2, 2), 0.3), g, g)
    with pytest.raises(inv.InverseMappingError):
        inv.map_arm_d_prediction(np.full((4, 2, 2, 2), 0.25), g, g, outside="fill", fill=(0.5, 0.5, 0.5, 0.5))


@pytest.mark.parametrize("name", ["tube_blob_ras", "coronal_anisotropic", "all_source_labels", "empty_target"])
def test_p2_mappings_round_trip_on_identity_grid(name):
    vol = syn.preset(name)
    g = inv.Grid(vol.labels.shape, vol.affine)
    binary = inv.map_binary_prediction(lab.map_binary(vol.labels).astype(np.float32), g, g)
    assert np.array_equal(binary.target_mask, lab.target_mask(vol.labels))
    arm_d = inv.map_arm_d_prediction(one_hot(lab.map_arm_d(vol.labels)), g, g)
    assert np.array_equal(arm_d.classes, lab.map_arm_d(vol.labels))
    assert np.array_equal(arm_d.target_mask, lab.target_mask(vol.labels))
    duodenum = vol.labels == 2
    assert not np.any(binary.target_mask & duodenum) and not np.any(arm_d.target_mask & duodenum)


# --------------------------------------------------------------------------
# 6. D28 ordering: interpolate probabilities, then discretize
# --------------------------------------------------------------------------

def test_falsification_threshold_then_resample_differs():
    """Resample-then-threshold is not equivalent to threshold-then-resample."""
    src = inv.Grid((2, 1, 1), np.eye(4))
    tgt = inv.Grid((1, 1, 1), diag_affine((1, 1, 1), (0.6, 0.0, 0.0)))
    p = np.array([0.3, 0.6]).reshape(2, 1, 1)
    d28 = inv.map_binary_prediction(p, src, tgt)
    assert d28.probabilities[0, 0, 0] == pytest.approx(0.48, abs=1e-15)
    assert not d28.target_mask[0, 0, 0]
    # The forbidden order: threshold on the prediction grid, then interpolate the mask.
    pre = (p > 0.5).astype(np.float64)
    wrong = inv.map_binary_prediction(pre, src, tgt)
    assert wrong.probabilities[0, 0, 0] == pytest.approx(0.6, abs=1e-15)
    assert wrong.target_mask[0, 0, 0]


def test_falsification_on_a_smooth_volume():
    src = inv.Grid((10, 10, 6), diag_affine((1.25, 1.25, 4.8)))
    tgt = inv.Grid((14, 14, 8), diag_affine((0.8, 0.8, 3.0), (0.3, 0.2, 0.7)))
    x, y, z = world_of(src)
    p = np.clip(0.5 + 0.08 * np.sin(x / 2.0) + 0.06 * np.cos(y / 3.0) + 0.01 * (z - 12.0), 0.0, 1.0)
    d28 = inv.map_binary_prediction(p, src, tgt)
    wrong = inv.map_binary_prediction((p > 0.5).astype(np.float64), src, tgt)
    assert np.count_nonzero(d28.target_mask != wrong.target_mask) > 0


# --------------------------------------------------------------------------
# 7. Determinism, non-mutation, read-only inputs and outputs
# --------------------------------------------------------------------------

def test_inputs_not_modified_read_only_accepted_outputs_read_only():
    a_src, a_tgt = GRID_PAIRS["anisotropic shifted"]
    src, tgt = inv.Grid((6, 5, 4), a_src), inv.Grid((5, 4, 3), a_tgt)
    p = RNG.random(src.shape)
    p.setflags(write=False)
    before = p.copy()
    r1 = inv.map_binary_prediction(p, src, tgt, outside="fill", fill=0.0)
    r2 = inv.map_binary_prediction(p, src, tgt, outside="fill", fill=0.0)
    assert np.array_equal(p, before)
    for arr in (r1.target_mask, r1.classes, r1.probabilities, r1.support_mask):
        assert not arr.flags.writeable
    assert np.array_equal(r1.probabilities, r2.probabilities)
    assert np.array_equal(r1.target_mask, r2.target_mask)
    assert not np.shares_memory(r1.probabilities, p)
    q = np.full((4,) + src.shape, 0.25)
    q.setflags(write=False)
    d = inv.map_arm_d_prediction(q, src, tgt, outside="fill", fill=(0, 1, 0, 0))
    assert np.array_equal(q, np.full((4,) + src.shape, 0.25))
    assert not d.classes.flags.writeable


def test_noncontiguous_and_big_endian_inputs():
    g = inv.Grid((3, 4, 5), np.eye(4))
    base = RNG.random((5, 4, 3)).transpose(2, 1, 0)
    be = base.astype(">f8")
    a = inv.map_binary_prediction(base, g, g)
    b = inv.map_binary_prediction(be, g, g)
    assert np.array_equal(a.probabilities, b.probabilities)


# --------------------------------------------------------------------------
# 8. Reference labels (nearest neighbour only)
# --------------------------------------------------------------------------

def test_nearest_neighbour_half_up_rounding():
    src = inv.Grid((3, 1, 1), np.eye(4))
    labels = np.array([4, 3, 2], dtype=np.uint8).reshape(3, 1, 1)
    tgt = inv.Grid((4, 1, 1), diag_affine((0.5, 1, 1)))  # i = 0, 0.5, 1.0, 1.5
    out = inv.resample_labels_nearest(labels, src, tgt)
    assert out.ravel().tolist() == [4, 3, 3, 2]
    assert out.dtype == np.uint8 and not out.flags.writeable


def test_nearest_neighbour_matches_reference_and_never_invents_labels():
    a_src, a_tgt = GRID_PAIRS["oblique to oblique"]
    src = inv.Grid((6, 6, 5), a_src)
    # Target lattice expressed in source index space: index 0.3 + 0.65 n (no exact .5 ties).
    t = np.diag([0.65, 0.65, 0.65, 1.0])
    t[0:3, 3] = 0.3
    tgt = inv.Grid((7, 7, 6), a_src @ t)
    labels = RNG.integers(0, 11, size=src.shape).astype(np.int16)
    out = inv.resample_labels_nearest(labels, src, tgt)
    expected = ref.nearest_labels({v: int(labels[v]) for v in np.ndindex(src.shape)}, src.shape,
                                  as_list(src.affine), tgt.shape, as_list(tgt.affine))
    for v, e in expected.items():
        assert e is not None and int(out[v]) == e
    assert set(np.unique(out)) <= set(np.unique(labels))


def test_labels_outside_support_raise_never_filled():
    src = inv.Grid((2, 2, 2), np.eye(4))
    tgt = inv.Grid((3, 2, 2), np.eye(4))
    with pytest.raises(inv.OutsideSupportError):
        inv.resample_labels_nearest(np.zeros((2, 2, 2), dtype=np.uint8), src, tgt)


@pytest.mark.parametrize("bad", [
    np.zeros((2, 2, 2), dtype=np.float32),
    np.full((2, 2, 2), 11, dtype=np.uint8),
    np.full((2, 2, 2), -1, dtype=np.int8),
    [[[0]]],
])
def test_labels_validated_with_p2(bad):
    g = inv.Grid((2, 2, 2), np.eye(4))
    with pytest.raises(lab.LabelMappingError):
        inv.resample_labels_nearest(bad, g, g)
    with pytest.raises(lab.LabelMappingError):
        inv.reference_target_mask(bad, g, g)


@pytest.mark.parametrize("orientation", ["LPS", "LSA", "SRP", "AIL"])
def test_reference_mask_from_reoriented_p1_labels(orientation):
    vol = syn.preset("all_source_labels")
    new, perm, flips = syn.reorient_spec(vol.spec, orientation)
    labels_new = syn.reorient_array(vol.labels, perm, flips)
    original = inv.Grid(vol.labels.shape, vol.affine)
    mask = inv.reference_target_mask(labels_new, inv.Grid(new.shape, new.affine), original)
    assert np.array_equal(mask, vol.labels == 3)
    assert not np.any(mask & (vol.labels == 2))


def test_reference_mask_same_grid_is_p2_target_mask():
    vol = syn.preset("tube_blob_ras")
    g = inv.Grid(vol.labels.shape, vol.affine)
    assert np.array_equal(inv.reference_target_mask(vol.labels, g, g), lab.target_mask(vol.labels))
    with pytest.raises(inv.GeometryError):
        inv.reference_target_mask(vol.labels[:, :, :-1].copy(), g, g)
