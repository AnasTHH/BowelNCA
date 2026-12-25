"""Networks and training helpers of the v2 phase (D39); synthetic only. Network tests need torch."""

import importlib.util
import pathlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bowelnca import nets_v2 as N2  # noqa: E402

# Gradient checkpointing makes torch look for einops, which warns when it cannot register with torch.compile.
pytestmark = pytest.mark.filterwarnings("ignore::ImportWarning")


def test_parameter_counts_match_the_design():
    assert sum(p.numel() for p in N2.TwoWayNCA().parameters()) == 189_369
    assert sum(p.numel() for p in N2.CompactUNet().parameters()) == 1_372_403


def _dense_step(rule, state, feat, mask):
    """The design as written: update every cell, then multiply by the random mask."""
    z = torch.cat([state, rule.perceive(state), feat], 1).movedim(1, -1)
    hidden, w = rule.fc0(z).chunk(rule.k, -1), rule.gate(z).softmax(-1)
    delta = sum(rule.fc1[i](torch.relu(rule.norm[i](hidden[i]))) * w[..., i:i + 1] for i in range(rule.k))
    return state + delta.movedim(-1, 1) * mask


@pytest.mark.parametrize("batch", [1, 2])
def test_updating_only_the_kept_cells_equals_the_masked_dense_update(batch, monkeypatch):
    torch.manual_seed(0)
    rule = N2.MultiRuleNCA(c=4, f=3, h=8, k=2, fire=0.5).double()
    for m in rule.fc1:
        torch.nn.init.normal_(m.weight)
    state, feat = torch.rand(batch, 4, 4, 6, 5).double(), torch.rand(batch, 3, 4, 6, 5).double()
    torch.manual_seed(1)
    mask = (torch.rand(batch * 120) < 0.5).double().reshape(batch, 1, 4, 6, 5)
    want = _dense_step(rule, state, feat, mask)
    torch.manual_seed(1)
    assert torch.allclose(rule(state, feat, 1), want)
    monkeypatch.setattr(N2, "CELLS_AT_ONCE", 7)                   # inference in small portions
    torch.manual_seed(1)
    with torch.no_grad():
        assert torch.allclose(rule(state, feat, 1), want)


def test_shapes_and_gradients(monkeypatch):
    monkeypatch.setitem(N2.PATCH, "v2", (16, 16))
    torch.manual_seed(0)
    net = N2.TwoWayNCA(c=4, f=2, h=8)
    for rule in net.rules:                                        # they start at zero; every gradient must be testable
        for m in rule.fc1:
            torch.nn.init.normal_(m.weight, std=0.01)
    image = torch.rand(1, 1, 8, 48, 32)
    out = net(image, (8, 4))
    assert [tuple(o.shape[2:]) for o in out] == [(8, 16, 16), (8, 24, 16), (8, 12, 8), (4, 6, 4), (2, 3, 2)]
    target = (torch.rand(1, 1, 8, 48, 32) > 0.7).float()
    N2.level_loss(out, target, torch.ones(1, 8, dtype=torch.bool), (8, 4)).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
    with torch.no_grad():
        assert N2.ChannelLast(net)(image.permute(0, 3, 4, 2, 1))["logits"].shape == (1, 48, 32, 8, 1)
    with pytest.raises(ValueError, match="even"):
        net(image, (7, 4))


def test_loss_ignores_padded_slices_and_reads_the_patch():
    torch.manual_seed(0)
    target = (torch.rand(1, 1, 8, 32, 32) > 0.6).float()
    real = torch.tensor([[False] * 3 + [True] * 5])
    sizes = [(8, 32, 32), (8, 16, 16), (8, 8, 8), (4, 4, 4), (2, 2, 2)]
    logits = [torch.randn((1, 1) + s) for s in sizes]
    base = N2.level_loss(logits, target, real)
    changed, other = [o.clone() for o in logits], target.clone()
    other[:, :, :3] = 1 - other[:, :, :3]
    for o in changed[:3]:
        o[:, :, :3] += 5.0
    changed[3][:, :, :1] += 5.0                                    # coarse slice 0 covers padded slices 0 and 1 only
    assert torch.allclose(N2.level_loss(changed, other, real), base)
    changed[0][:, :, 4] += 5.0
    assert not torch.allclose(N2.level_loss(changed, other, real), base)
    corner = (8, 4)
    patch = [logits[0][..., 8:24, 4:20]] + logits[1:]
    outside = target.clone()
    assert torch.isfinite(N2.level_loss(patch, target, real, corner))
    outside[..., 0, 0] = 1 - outside[..., 0, 0]
    assert torch.allclose(N2.level_loss(patch[:1], outside, real, corner), N2.level_loss(patch[:1], target, real, corner))
    perfect = N2.level_loss([(target * 2 - 1) * 50], target, torch.ones(1, 8, dtype=torch.bool))
    assert float(perfect) < 1e-3


def test_sliding_window_covers_the_volume_and_blends(monkeypatch):
    assert N2.window_starts(336, 160) == [0, 59, 117, 176] and N2.window_starts(368, 192) == [0, 88, 176]
    assert N2.window_starts(100, 160) == [0]
    monkeypatch.setitem(N2.PATCH, "unet", (16, 24))
    net = N2.CompactUNet()
    monkeypatch.setattr(net, "forward", lambda x: [x * 2])
    x = torch.rand(1, 1, 4, 40, 56)
    assert torch.allclose(net.predict_logits(x), x * 2, atol=1e-5)


def test_patch_corners_hold_the_target_and_stay_inside():
    label = np.zeros((40, 48, 6), np.uint8)
    label[33:36, 2:5, 3] = 1
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(200):
        a, b = N2.patch_corner(rng, label, (16, 24), centred=True)
        assert a % 2 == b % 2 == 0 and 0 <= a <= 24 and 0 <= b <= 24
        assert label[a:a + 16, b:b + 24].any()
        seen.add(N2.patch_corner(rng, label, (16, 24), centred=False))
    assert len(seen) > 50 and max(s[0] for s in seen) == 24 and min(s[1] for s in seen) == 0
    N2.patch_corner(rng, np.zeros_like(label), (16, 24), centred=True)            # no target: anywhere
    with pytest.raises(ValueError):
        N2.patch_corner(rng, label, (48, 24), centred=True)


def test_schedule_and_averaging():
    assert N2.learning_rate(0, 100) == pytest.approx(1e-3) and N2.learning_rate(99, 100) == pytest.approx(1e-5)
    assert N2.ema_decay(20_000) == pytest.approx(0.999)
    assert N2.ema_decay(2_000) ** 2_000 < 1e-8                     # a short run forgets its starting weights


def _runner():
    path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "arm_a" / "run_v2.py"
    spec = importlib.util.spec_from_file_location("run_v2", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_samples_do_not_depend_on_threads_or_on_where_a_run_resumes(monkeypatch):
    pytest.importorskip("scipy")
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setitem(N2.PATCH, "unet", (16, 16))
    runner, gen, data = _runner(), np.random.default_rng(1), []
    for _ in range(3):
        lab = np.zeros((32, 32, 8), np.uint8)
        lab[12:20, 12:20, 3:5] = 1
        data.append({"image": gen.random((32, 32, 8)).astype(np.float32), "label": lab, "valid": np.ones_like(lab)})
    with ThreadPoolExecutor(1) as one, ThreadPoolExecutor(4) as four:
        whole = list(runner.batches(one, "unet", data, 0, 6, True))
        rest = list(runner.batches(four, "unet", data, 2, 6, True))
    assert len(whole) == 6 and all(len(b) == 2 for b in whole)
    for a, b in zip(whole[2:], rest):
        for s, t in zip(a, b):
            assert all(np.array_equal(u, v) for u, v in zip(s, t))
    assert whole[0][0][0].shape == (8, 16, 16)


def test_precision_rule(tmp_path):
    import argparse
    import json
    runner, args = _runner(), argparse.Namespace(work=str(tmp_path))
    with pytest.raises(SystemExit):
        runner.choose(args, "v2")

    def store(precision, fits):
        with open(runner.probe_path(args, "v2", precision), "w") as f:
            json.dump({"fit_in_full_run": fits}, f)
    store("mixed", 30_000)
    assert runner.choose(args, "v2")[0] == "mixed"
    store("full", 19_999)
    assert runner.choose(args, "v2")[0] == "mixed"
    store("full", 20_000)
    assert runner.choose(args, "v2")[0] == "full"
