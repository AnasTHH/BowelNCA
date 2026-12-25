"""Plan v1.2 section 4 preprocessing on synthetic volumes (no real data)."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from bowelnca import inverse as INV
from bowelnca import preprocess as PP


def coronal_case(shape=(96, 24, 80), spacing=(0.78125, 4.8, 0.78125), seed=0):
    """Canonical-RAS synthetic 'abdomen': an ellipsoid body with a bright tube (label 3)
    and another organ (label 1); A is the thick axis, as in coronal MR enterography."""
    rng = np.random.default_rng(seed)
    i, j, k = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    x, y, z = i * spacing[0], j * spacing[1], k * spacing[2]
    cx, cy, cz = [(n - 1) * s / 2 for n, s in zip(shape, spacing)]
    body = ((x - cx) / (0.4 * shape[0] * spacing[0])) ** 2 + ((y - cy) / (0.45 * shape[1] * spacing[1])) ** 2 \
        + ((z - cz) / (0.4 * shape[2] * spacing[2])) ** 2 <= 1
    tube = ((x - cx) ** 2 + (y - cy) ** 2 <= 12 ** 2) & body
    organ = ((x - cx - 15) ** 2 + (z - cz + 10) ** 2 <= 6 ** 2) & body & ~tube
    bias = 1.0 + 0.2 * (z / z.max())
    img = (np.where(body, 100.0, 5.0) + np.where(tube, 80.0, 0.0)) * bias + rng.normal(0, 3, shape)
    lab = np.zeros(shape, np.uint8)
    lab[tube] = 3
    lab[organ] = 1
    aff = np.diag(list(spacing) + [1.0])
    aff[:3, 3] = [-100.0, 50.0, -60.0]
    return img.astype(np.float32), lab, aff


def test_thick_axis_and_inplane_grid():
    _, _, aff = coronal_case()
    assert PP.thick_axis(aff) == 1
    shape, new_aff, steps = PP.inplane_grid((96, 24, 80), aff, 1)
    assert shape == (60, 24, 50) and steps[1] == 1.0
    assert np.allclose(PP.spacing_of(new_aff), (1.25, 4.8, 1.25))
    assert np.allclose(new_aff[:3, 3], aff[:3, 3])      # first voxel centre unchanged
    with pytest.raises(PP.PreprocessError, match="thick"):
        PP.thick_axis(np.diag([1.0, 1.2, 1.0, 1.0]))


def test_preprocess_shapes_ranges_and_binary_target():
    img, lab, aff = coronal_case()
    out = PP.preprocess_case(img, lab, aff, (64, 64, 32), n4=None)
    assert out.image.shape == out.label.shape == out.valid.shape == (64, 64, 32)
    assert out.image.dtype == np.float32 and 0.0 <= out.image.min() and out.image.max() <= 1.0
    assert set(np.unique(out.label)) == {0, 1}
    assert out.axis_order == (0, 2, 1)
    assert np.allclose(PP.spacing_of(out.affine), (1.25, 1.25, 4.8))
    assert out.history["thick_axis"] == "A" and out.history["n4"] is None
    assert out.valid[out.label > 0].all() and (out.valid == 0).any()


def test_context_label_reproduces_the_stored_target():
    img, lab, aff = coronal_case()
    lab = lab.copy()
    free = np.argwhere(lab == 0)
    for n, v in enumerate((1, 6)):
        i, j, k = free[len(free) // 2 + 200 * n]
        block = lab[i:i + 6, j:j + 2, k:k + 6]
        block[block == 0] = v
    for shape in ((64, 64, 32), PP.body_extent(img, aff)):
        out = PP.preprocess_case(img, lab, aff, shape, n4=None)
        ctx = PP.context_label(lab, aff, shape, out.history["crop_start"])
        assert np.array_equal(ctx == 1, out.label > 0) and ctx.dtype == np.uint8
        assert {0, 1} < set(np.unique(ctx)) <= {0, 1, 2, 3}


def test_affine_round_trip_to_the_original_grid():
    img, lab, aff = coronal_case()
    out = PP.preprocess_case(img, lab, aff, (64, 64, 32), n4=None)
    src = INV.Grid(out.image.shape, out.affine)
    tgt = INV.Grid(img.shape, aff)
    back = INV.map_binary_prediction(out.label.astype(np.float64), src, tgt, outside="fill", fill=0.0)
    ref = lab == 3
    pred = back.target_mask
    dice = 2.0 * np.logical_and(pred, ref).sum() / (pred.sum() + ref.sum())
    assert dice > 0.95


def test_refusals():
    img, lab, aff = coronal_case()
    with pytest.raises(PP.PreprocessError, match="exceeds"):
        PP.preprocess_case(img, lab, aff, (32, 32, 32), n4=None)
    with pytest.raises(PP.PreprocessError, match="uniform"):
        PP.preprocess_case(np.ones_like(img), lab, aff, (64, 64, 32), n4=None)
    bad = img.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(PP.PreprocessError, match="non-finite"):
        PP.preprocess_case(bad, lab, aff, (64, 64, 32), n4=None)


def test_body_extent_matches_preprocessing():
    img, lab, aff = coronal_case()
    ext = PP.body_extent(img, aff)
    assert len(ext) == 3 and ext[2] <= 24
    PP.preprocess_case(img, lab, aff, ext, n4=None)      # exactly fits


def test_n4_runs_when_simpleitk_is_available():
    pytest.importorskip("SimpleITK")
    img, lab, aff = coronal_case()
    out = PP.preprocess_case(img, lab, aff, (64, 64, 32))
    assert out.history["n4"] == PP.N4_SETTINGS
