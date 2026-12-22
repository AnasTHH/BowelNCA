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


def test_threaded_augmentation_does_not_depend_on_the_thread_count():
    pytest.importorskip("scipy")
    import importlib.util
    import pathlib
    from concurrent.futures import ThreadPoolExecutor
    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "arm_a" / "run_arm_a.py"
    spec = importlib.util.spec_from_file_location("run_arm_a", str(path))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    gen = np.random.default_rng(1)
    data = []
    for _ in range(7):
        lab = np.zeros((32, 32, 4), np.uint8)
        lab[12:20, 12:20, 1:3] = 1
        data.append({"image": gen.random((32, 32, 4)).astype(np.float32), "label": lab,
                     "valid": np.ones_like(lab)})
    runs = []
    for workers in (1, 4):
        with ThreadPoolExecutor(workers) as pool:
            runs.append(list(runner.epoch_batches(pool, np.random.default_rng(3), data, 3)))
    assert [len(b) for b in runs[0]] == [3, 3, 1]
    for one, four in zip(*runs):
        for (i1, l1), (i4, l4) in zip(one, four):
            assert np.array_equal(i1, i4) and np.array_equal(l1, l4)


def test_arm_d_loss_is_softmax_dice_plus_cross_entropy():
    torch = pytest.importorskip("torch")
    assert AA.model_config((320, 320, 24), "cpu", arm="D")["model.output_channels"] == 4
    lab = np.random.default_rng(0).integers(0, 4, (2, 6, 6, 4))
    y = torch.from_numpy(np.eye(4, dtype=np.float32)[lab])
    perfect, _ = AA.arm_d_loss(20 * y, y)
    flat, parts = AA.arm_d_loss(torch.zeros_like(y), y)
    assert float(perfect) < 1e-3 < float(flat)
    assert parts["ce"] == pytest.approx(np.log(4), abs=1e-5)
    absent = torch.zeros_like(y)
    absent[..., 0] = 1
    assert np.isfinite(float(AA.arm_d_loss(torch.zeros_like(y), absent)[0]))      # patch without any organ
    with pytest.raises(AA.ArmAError):
        AA.arm_d_loss(y[..., :1], y[..., :1])


def test_target_loss_check_ignores_context_classes():
    lab = np.zeros((4, 4, 4), np.uint8)
    lab[0], lab[1] = 1, 2
    kept = lab.copy()
    kept[1] = 0
    assert not AA.crops_target(lab, kept) and AA.crops_target(lab, np.where(lab == 1, 0, lab))
