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
        for a, b in zip(one, four):
            assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_slice_shift_moves_whole_slices_and_leaves_the_other_draws_alone():
    pytest.importorskip("scipy")
    a = np.arange(1, 7)[None, None, :] * np.ones((2, 2, 1), int)
    assert AA.shift_slices(a, 2)[0, 0].tolist() == [0, 0, 1, 2, 3, 4]
    assert AA.shift_slices(a, -1)[0, 0].tolist() == [2, 3, 4, 5, 6, 0]
    assert np.array_equal(AA.shift_slices(a, 0), a)
    with pytest.raises(AA.ArmAError):
        AA.shift_slices(a, 6)
    plain, moved = np.random.default_rng(5), np.random.default_rng(5)
    seen = set()
    for _ in range(200):
        p, q = AA.sample_aug(plain), AA.sample_aug(moved, 3)
        assert p.slice_shift == 0 and AA.dataclasses.replace(q, slice_shift=0) == p
        seen.add(q.slice_shift)
    assert seen == set(range(-3, 4))
    img = np.random.default_rng(0).random((16, 16, 8)).astype(np.float32)
    lab, val = (img > 0.5).astype(np.uint8), np.ones((16, 16, 8), np.uint8)
    base = AA.augment(img, lab, val, AA.AugParams(4.0, 1.0, 1.0, 0.0, 1))
    out = AA.augment(img, lab, val, AA.AugParams(4.0, 1.0, 1.0, 0.0, 1, slice_shift=3))
    for b, o in zip(base, out):
        assert np.array_equal(o[..., 3:], b[..., :5]) and not o[..., :3].any()


def test_loss_without_padding_ignores_padded_slices():
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    for classes in (1, 4):
        logits = torch.randn((2, 4, 4, 6, classes), generator=gen)
        lab = torch.randint(0, 2 if classes == 1 else 4, (2, 4, 4, 6), generator=gen)
        y = lab[..., None].float() if classes == 1 else torch.eye(4)[lab]

        def loss_f(logits, target, **_):
            if classes == 4:
                return AA.arm_d_loss(logits, target)
            p = torch.sigmoid(logits)
            dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
            return dice + torch.nn.functional.binary_cross_entropy_with_logits(logits, target), {}
        keep = torch.ones((2, 4, 4, 6, 1))
        full = AA.loss_without_padding(loss_f, {"logits": logits, "target": torch.cat([y, keep], -1)})[0]
        assert float(full) == pytest.approx(float(loss_f(logits, y)[0]), abs=1e-5)
        keep[..., :2, :] = 0
        part = AA.loss_without_padding(loss_f, {"logits": logits, "target": torch.cat([y, keep], -1)})[0]
        assert float(part) == pytest.approx(float(loss_f(logits[..., 2:, :], y[..., 2:, :])[0]), abs=1e-5)
        wild = logits.clone()
        wild[..., :2, :] = 50.0
        again = AA.loss_without_padding(loss_f, {"logits": wild, "target": torch.cat([y, keep], -1)})[0]
        assert float(again) == float(part)
        wild.requires_grad_()
        none = AA.loss_without_padding(loss_f, {"logits": wild, "target": torch.cat([y, 0 * keep], -1)})[0]
        none.backward()
        assert float(none) == 0.0 and not wild.grad.any()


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


def test_channel_count_keeps_the_hidden_state_comparable():
    a, d = AA.model_config((336, 368, 32), "cpu"), AA.model_config((336, 368, 32), "cpu", arm="D", channels=19)
    hidden = [c["model.channel_n"] - c["model.input_channels"] - c["model.output_channels"] for c in (a, d)]
    assert hidden == [14, 14]                                       # D38
    with pytest.raises(AA.ArmAError):
        AA.model_config((336, 368, 32), "cpu", arm="D", channels=5)


def test_clahe_raises_local_contrast_inside_each_slice_only():
    pytest.importorskip("skimage")
    rng = np.random.default_rng(0)
    img = np.zeros((96, 96, 8), dtype=np.float32)
    img[8:88, 4:92, 1:7] = np.clip(rng.normal(0.25, 0.01, (80, 88, 6)), 0, 1)
    img[30:40, 30:40, 1:7] += 0.05                                  # a faint structure in dark tissue
    img[60:70, 60:70, 1:7] = 1.0
    valid = np.zeros(img.shape, dtype=np.uint8)
    valid[8:88, 4:92, 1:7] = 1
    before = img.copy()
    out = AA.clahe_inplane(img, valid)
    assert out.dtype == np.float32 and out.shape == img.shape and np.array_equal(img, before)
    assert out.min() >= 0 and out.max() <= 1 and not out[valid == 0].any()

    def gap(v):
        return v[32:38, 32:38, 2].mean() - v[32:38, 44:50, 2].mean()
    def gap3(v):
        return v[32:38, 32:38, 3].mean() - v[32:38, 44:50, 3].mean()
    assert 1.2 * gap(img) < gap(out) < 4 * gap(img)                 # stronger, but limited
    other = img.copy()
    other[10:20, 10:20, 3] = 0.6                                    # changing one slice leaves the others alone
    new = AA.clahe_inplane(other, valid)
    assert np.allclose(np.delete(new, 3, axis=2), np.delete(out, 3, axis=2), atol=0.02)
    assert np.abs(new[..., 3] - out[..., 3]).max() > 0.1
    flat = np.where(valid > 0, 0.5, 0).astype(np.float32)           # one busy slice between flat ones
    flat[..., 3] = img[..., 3]
    assert abs(gap3(AA.clahe_inplane(flat, valid)) - gap3(out)) < 0.02
    with pytest.raises(AA.ArmAError):
        AA.clahe_inplane(img, np.zeros_like(valid))
