"""Failure-analysis helpers on synthetic arrays."""

import numpy as np
import pytest

pytest.importorskip("scipy")
from bowelnca import failure_analysis as FA  # noqa: E402


def make():
    lab = np.zeros((40, 40, 12), np.int16)
    lab[5:15, 5:15, 2:8] = 3
    lab[25:30, 25:30, 2:8] = 5
    lab[25:30, 5:10, 2:8] = 2
    prob = np.where(lab == 3, 0.9, 0.0)
    return prob, lab


def test_perfect_prediction():
    prob, lab = make()
    s = FA.case_stats(prob, lab, (1.0, 1.0, 5.0), 2)
    assert s["dice"] == s["precision"] == s["recall"] == s["volume_ratio"] == 1.0
    assert s["dice_by_slice_third"] == [1.0, 1.0, 1.0] and s["n_components"] == 1
    assert s["fp_by_source"]["lower_gi"] is None                  # no false positives to attribute
    assert s["target_ml"] == pytest.approx(600 * 5 / 1000.0)


def test_errors_are_attributed():
    prob, lab = make()
    prob[lab == 5] = 0.6                                         # 150 lower-GI voxels, far from the target
    prob[5:15, 5:15, 6:8] = 0.0                                  # last third missed
    s = FA.case_stats(prob, lab, (1.0, 1.0, 5.0), 2)
    assert s["precision"] == pytest.approx(400 / 550) and s["recall"] == pytest.approx(400 / 600)
    assert s["fp_by_source"] == {"background": 0.0, "stomach_duodenum": 0.0, "lower_gi": 1.0}
    assert s["fp_far_fraction"]["10"] == 1.0 and s["n_components"] == 2
    assert s["dice_largest_component"] == pytest.approx(0.8) and s["dice"] < 0.8
    assert s["dice_by_slice_third"][2] == 0.0
    assert s["dice_by_threshold"]["0.7"] == pytest.approx(0.8)
    agg = FA.aggregate([s, s])
    assert agg["n"] == 2 and agg["fp_by_source"]["lower_gi"] == 1.0
    with pytest.raises(ValueError):
        FA.aggregate([])


def test_bad_inputs_are_refused():
    prob, lab = make()
    with pytest.raises(ValueError):
        FA.case_stats(prob[1:], lab, (1, 1, 1), 2)
    with pytest.raises(ValueError):
        FA.case_stats(prob, np.zeros_like(lab), (1, 1, 1), 2)


def test_montage_colours_and_orientation():
    prob, lab = make()
    pred = prob > 0.5
    pred[5:15, 5:15, :] = False
    img = np.zeros(lab.shape, np.float32)
    m = FA.overlay_montage(img, lab == 3, pred, n_slices=4, columns=2, scale=1)
    assert m.shape == (80, 80, 3) and m.dtype == np.uint8
    ys, xs = np.nonzero(m[:40, :40, 1] == 255)                   # low x, low y: lower right on screen
    assert xs.min() == 25 and ys.min() == 25 and not (m[..., 0] == 255).any()
