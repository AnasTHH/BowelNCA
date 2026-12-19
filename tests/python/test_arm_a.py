"""Arm A helpers that need neither torch nor the upstream checkout (synthetic only)."""

import numpy as np
import pytest

from bowelnca import arm_a as AA


def test_hierarchy_follows_the_upstream_prostate_rules():
    res, patches = AA.hierarchy((320, 320, 24))
    assert res == [[[320, 320, 24], 10], [[160, 160, 12], 10], [[80, 80, 6], 10],
                   [[40, 40, 6], 10], [[20, 20, 6], 20]]          # upstream train_prostate2.py
    assert patches == [[80, 80, 6], [80, 80, 6], None, None, None]
    res, patches = AA.hierarchy((48, 32, 12))
    assert res[-1][0] == [3, 2, 3] and patches[0] == [48, 32, 6]
    for bad in ((330, 320, 24), (320, 320, 22)):
        with pytest.raises(AA.ArmAError):
            AA.hierarchy(bad)


def test_model_config_and_shape_choice():
    cfg = AA.model_config((320, 320, 24), "cpu")
    assert cfg["model.backbone_class"] == "BasicNCA3DFast" and cfg["model.input_channels"] == 1
    assert cfg["trainer.loss_weights"] == [1.0, 1.0]
    assert AA.model_shape_for([(301, 250, 30), (280, 290, 22)]) == (304, 304, 32)


def test_epoch_budget():
    epochs, spe = AA.epochs_within(20, 2.0, 20, 3)
    assert spe == 7 and epochs == min(2000, int(20 * 3600 // 14))
    assert AA.epochs_within(100, 0.1, 20, 3)[0] == 2000          # capped at upstream's 2000
    with pytest.raises(AA.ArmAError):
        AA.epochs_within(20, 0, 20, 3)


def test_augmentation_keeps_the_thick_axis_and_label_values():
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    img = np.zeros((64, 64, 8), np.float32)
    lab = np.zeros((64, 64, 8), np.uint8)
    img[20:44, 20:44, :] = 0.7
    lab[28:36, 28:36, 2:6] = 1
    val = np.ones_like(lab)
    p = AA.AugParams(angle_deg=10.0, scale=1.1, gamma=1.0, noise_sd=0.0, seed=1)
    a_img, a_lab, a_val = AA.augment(img, lab, val, p)
    assert a_img.shape == img.shape and set(np.unique(a_lab)) <= {0, 1}
    assert (a_lab[..., :2] == 0).all() and (a_lab[..., 6:] == 0).all()   # no mixing across slices
    assert 0.0 <= a_img.min() and a_img.max() <= 1.0
    assert not AA.crops_target(lab, a_lab)
    assert AA.crops_target(lab, np.zeros_like(lab))
    for _ in range(50):
        q = AA.sample_aug(rng)
        assert -10 <= q.angle_deg <= 10 and 0.9 <= q.scale <= 1.1


def test_upstream_loader_refuses_a_non_checkout(tmp_path):
    with pytest.raises(AA.ArmAError, match="checkout"):
        AA.load_upstream(str(tmp_path))
