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


def body(flip=()):
    """Axis 0 grows toward the left, axis 1 toward superior, axis 2 toward anterior, unless flipped."""
    lab = np.zeros((30, 40, 12), np.int16)
    lab[14:17, 2:5, 1:3] = 10
    lab[18:22, 34:38, 5:8] = 1
    lab[3:6, 10:20, 4:6] = 6
    lab[24:27, 10:20, 4:6] = 8
    lab[8:22, 28:31, 9:11] = 7
    lab[8:22, 8:26, 3:9] = 3
    for a in flip:
        lab = np.flip(lab, a)
    return lab


def test_axes_come_from_organs_and_regions_follow_them():
    for flip in ((), (0,), (1, 2), (0, 1, 2)):
        lab = body(flip)
        axes = FA.infer_axes([FA.label_centroids(lab, (1.25, 1.25, 4.0))] * 3)
        assert [axes[n]["axis"] for n in ("left", "superior", "anterior")] == [0, 1, 2]
        assert [axes[n]["sign"] for n in ("left", "superior", "anterior")] == [
            -1 if a in flip else 1 for a in (0, 1, 2)]
        ref = lab == 3
        view = FA.coronal_view(lab, axes)
        assert view.shape == (12, 40, 30)
        assert np.array_equal(view, FA.coronal_view(body(), FA.infer_axes(
            [FA.label_centroids(body(), (1.25, 1.25, 4.0))])))
        rows, cols = np.nonzero((view == 1).any(axis=0))
        assert rows.max() < 10 and cols.min() > 15                # stomach: top, patient left at image right
        pred = ref.copy()
        full = FA.region_stats(pred, ref, axes)
        assert all(v["dice"] == 1.0 for v in full.values())
        hidden = FA.coronal_view(pred, axes)                      # a view, so this edits pred
        hidden[:, :20] = False                                    # drop the superior part
        part = FA.region_stats(pred, ref, axes)
        assert part["superior:superior"]["recall"] == 0.0 and part["superior:inferior"]["dice"] == 1.0
        assert FA.aggregate_regions([full, part])["superior:superior"]["recall"] == pytest.approx(0.5)


def test_inconsistent_axes_are_refused():
    c = [FA.label_centroids(body(f), (1, 1, 1)) for f in ((), (), (), (1,), (1,))]
    with pytest.raises(ValueError):
        FA.infer_axes(c)


def test_arm_d_class_map_is_scored_and_explains_missed_target():
    lab = np.zeros((10, 10, 6), np.int16)
    lab[2:8, 2:8, 1:5] = 3
    cls = np.where(lab == 3, 1, 0)
    cls[2:5, 2:8, 1:5] = 2                                     # half of the target called lower GI
    s = FA.case_stats(np.zeros(lab.shape), lab, (1.0, 1.0, 4.0), 2, classes=cls)
    assert s["recall"] == pytest.approx(0.5) and s["precision"] == 1.0
    assert s["fn_by_predicted_class"] == {"background": 0.0, "lower_gi": 1.0, "upper_gi": 0.0}
    assert FA.aggregate([s])["fn_by_predicted_class"]["lower_gi"] == 1.0


def test_slice_profile_uses_only_slices_with_target():
    ref = np.zeros((6, 8, 8), bool)
    ref[1:5, 2:6, 2:6] = True
    pred = ref.copy()
    pred[4] = False                                            # last target slice missed
    pred[5, 0, 0] = True                                       # prediction beyond the target is not a slice of it
    c = FA.slice_counts(pred, ref)
    prof = FA.slice_profile([c, c], [np.arange(6) + 1] * 2)
    assert sorted(prof) == [2, 3, 4, 5] and prof[2] == {"n": 2, "dice": 1.0, "recall": 1.0, "precision": 1.0}
    assert prof[5]["recall"] == 0.0 and prof[5]["precision"] is None


def test_isolated_components_chain_gaps_and_leave_the_mask_alone():
    m = np.zeros((60, 20, 6), bool)
    m[2:12, 2:12, 1:5] = True                                  # main bowel
    m[18:22, 2:6, 2] = True                                    # 7 mm away: linked
    m[29:32, 2:6, 2] = True                                    # 8 mm further: linked through the previous one
    m[50:54, 10:14, 2] = True                                  # isolated
    before = m.copy()
    lab, found = FA.isolated_components(m, (1.0, 1.0, 4.0))
    assert len(found) == 1 and found[0]["voxels"] == 16 and found[0]["distance_mm"] > 18
    assert lab[51, 11, 2] == found[0]["label"] and np.array_equal(m, before)
    assert FA.isolated_components(m[:14], (1.0, 1.0, 4.0))[1] == []


def test_rectangles_need_a_nearly_filled_box():
    m = np.zeros((4, 20, 20), bool)
    m[0, 2:8, 3:9] = True
    m[1, 2:8, 3:9] = True
    m[1, 2, 3] = False                                  # one missing corner is still a square
    m[2] = np.hypot(*(np.indices((20, 20)) - 9.5)) < 5  # a disc is not
    m[3, 2:5, 3:9] = True                               # too narrow
    assert FA.rectangles(m) == [(0, 2, 8, 3, 9), (1, 2, 8, 3, 9)]
    assert FA.rectangles(m, min_fill=1.0) == [(0, 2, 8, 3, 9)]


def test_paired_difference_uses_the_cases_as_pairs():
    base = np.linspace(0.3, 0.8, 30)
    d = FA.paired_difference(base + 0.05, base)
    assert d["mean"] == pytest.approx(0.05) and d["ci95"] == pytest.approx([0.05, 0.05]) and d["n_better"] == 30
    noisy = base + np.random.default_rng(0).normal(0, 0.1, 30)
    d = FA.paired_difference(noisy, base)
    assert d["ci95"][0] < d["mean"] < d["ci95"][1] and d == FA.paired_difference(noisy, base)
    for bad in (([0.5], [0.4]), ([0.5, np.nan], [0.4, 0.4])):
        with pytest.raises(ValueError):
            FA.paired_difference(*bad)


def test_brightness_splits_recall_at_one_fixed_limit():
    pytest.importorskip("scipy")
    img = np.full((20, 20, 3), 0.5)
    ref, pred, body = (np.zeros(img.shape, dtype=bool) for _ in range(3))
    body[1:19, 1:19] = True
    ref[4:8, 4:8, 1] = True
    img[4:6, 4:8, 1], img[6:8, 4:8, 1] = 0.2, 0.8                   # 8 dark and 8 bright voxels
    pred[5:8, 4:8, 1] = True                                        # finds 4 dark and all bright ones
    s = FA.brightness_stats(img, ref, pred, body, 0.4, ring_voxels=2)
    assert (s["dark_share"], s["recall_dark"], s["recall_bright"], s["recall"]) == (0.5, 0.5, 1.0, 0.75)
    assert abs(s["contrast"]) < 1e-9 and abs(s["intensity"] - 0.5) < 1e-9
    t = FA.brightness_stats(np.where(ref, 0.3, 0.5), ref, ref, body, 0.4, ring_voxels=2)
    assert abs(t["contrast"] + 0.2) < 1e-9 and abs(t["separation"] - 0.2) < 1e-9 and t["recall_bright"] is None
    out = FA.brightness_summary([s, t])
    assert out["recall_bright"] == 1.0 and out["recall_dark"] == 0.75
    assert out["intensity"]["low_half"]["dice"] == 1.0 and out["intensity"]["high_half"]["recall"] == 0.75
    with pytest.raises(ValueError):
        FA.brightness_stats(img, np.zeros_like(ref), pred, body, 0.4)
