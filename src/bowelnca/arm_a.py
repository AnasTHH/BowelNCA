"""Arm A (image-only OctreeNCA) pilot on the Xavier: model setup, training and inference.

Also holds the image-only Arm D variant (D35): four exclusive classes, softmax, Dice + cross entropy.

Plan v1.2 sections 4 to 7, feasibility-first direction (17 Dec 2026). The
upstream OctreeNCA model is used from a separate checkout pinned at
``UPSTREAM_COMMIT`` (MIT, D12/D17); no upstream file is copied or patched.

Python 3.8 on the Xavier: upstream annotates with ``list[int]`` (3.9+), so its
``src.*`` modules are compiled with ``from __future__ import annotations``
semantics by a meta-path finder restricted to the checkout. Visualisation and
unused optional imports (matplotlib, torchio, torchvision, PIL, requests) are
replaced by stubs that fail loudly on any use, as in the accepted Stage 1B
CPU probe.

Defaults are upstream ``train_prostate2.py`` unless noted (``UPSTREAM_DEFAULTS``):
the 5-level hierarchy with 10/10/10/10/20 steps, training patches at the two
finest levels, BasicNCA3DFast, 16 channels, hidden 64, fire rate 0.5, Dice +
BCE (1:1), Adam 1.6e-3 (0.9, 0.99), exponential LR decay 0.9999**8 per epoch,
EMA 0.99 per epoch, batch 3. Plan-driven changes: the input grid is the
preprocessed 1.25 mm grid (not a resize to 320x320x24), and the plan's
augmentation (section 5.4) replaces upstream's.

Nothing here reads real data by itself; the runner passes arrays in.
"""

import __future__
import dataclasses
import importlib
import importlib.abc
import importlib.machinery
import math
import os
import sys
import types

ARM_A_VERSION = "bowelnca.arm_a/1.4.0"
UPSTREAM_COMMIT = "0131eeb7282dd07651a59f336deaeddfbb1b53b7"

UPSTREAM_DEFAULTS = {
    "steps": [10, 10, 10, 10, 20],
    "channel_n": 16,
    "hidden_size": 64,
    "fire_rate": 0.5,
    "lr": 0.0016,
    "betas": (0.9, 0.99),
    "lr_gamma_per_epoch": 0.9999 ** 8,
    "ema_decay": 0.99,
    "batch_size": 3,
    "n_epochs": 2000,
    "patch_inplane": 80,
    "patch_z": 6,
    "loss_weights": [1.0, 1.0],
}

#: Plan v1.2 section 5.4 (in-plane only; no flips).
AUGMENTATION = {"rotation_deg": 10.0, "scale": (0.9, 1.1), "gamma": (0.8, 1.25), "noise_sd": 0.02,
                "p_intensity": 0.5}

#: Contrast step of D37, fixed on 24 Dec 2026 before training: scikit-image's default clip limit and tile share.
CLAHE = {"clip_limit": 0.01, "tiles_per_side": 8, "nbins": 256}

STUBBED_MODULES = (
    "torchio", "torchvision", "torchvision.transforms", "torchvision.transforms.functional",
    "requests", "matplotlib", "matplotlib.pyplot", "PIL", "PIL.Image", "PIL.ImageDraw",
    "PIL.ImageFont",
)


class ArmAError(ValueError):
    """Refusal: the configuration or inputs do not fit the fixed rules."""


class StubUsed(RuntimeError):
    """An upstream code path touched a stubbed optional dependency."""


# --------------------------------------------------------------------------
# Hierarchy
# --------------------------------------------------------------------------

def hierarchy(model_shape, steps=None, levels=5, patch_inplane=None, patch_z=None):
    """Upstream prostate hierarchy shape rules applied to ``model_shape``.

    In-plane sizes halve at every level; z halves at the first two levels and
    then stays (upstream: 24, 12, 6, 6, 6). Training patches apply to the two
    finest levels only. Returns ``(res_and_steps, patch_sizes)``.
    """
    steps = list(UPSTREAM_DEFAULTS["steps"] if steps is None else steps)
    patch_inplane = UPSTREAM_DEFAULTS["patch_inplane"] if patch_inplane is None else patch_inplane
    patch_z = UPSTREAM_DEFAULTS["patch_z"] if patch_z is None else patch_z
    h, w, d = (int(v) for v in model_shape)
    if len(steps) != levels:
        raise ArmAError("steps must have one entry per level")
    if h % 2 ** (levels - 1) or w % 2 ** (levels - 1) or d % 4:
        raise ArmAError("model shape must be divisible by 16 in-plane and 4 in z")
    res = []
    for lvl in range(levels):
        res.append([[h >> lvl, w >> lvl, d >> min(lvl, 2)], int(steps[lvl])])
    patches = []
    for lvl in range(levels):
        if lvl < 2:
            r = res[lvl][0]
            p = [min(patch_inplane, r[0]), min(patch_inplane, r[1]), min(patch_z, r[2])]
            patches.append(p)
        else:
            patches.append(None)
    # Each patch must lie inside its grid and inside the upsampled patch of the level below.
    for lvl in (0, 1):
        r, p = res[lvl][0], patches[lvl]
        if any(pp > rr for pp, rr in zip(p, r)):
            raise ArmAError("a training patch is larger than its level")
    return res, patches


ARMS = {"A": 1, "D": 4}          # output channels: binary sigmoid, or the four softmax classes of plan 3.1


def model_config(model_shape, device, steps=None, patch_inplane=None, patch_z=None, arm="A", channels=None):
    if arm not in ARMS:
        raise ArmAError("arm must be A or D")
    channels = UPSTREAM_DEFAULTS["channel_n"] if channels is None else int(channels)
    if channels < 2 + ARMS[arm]:
        raise ArmAError("too few channels for the image, the outputs and a hidden state")
    res, patches = hierarchy(model_shape, steps, patch_inplane=patch_inplane, patch_z=patch_z)
    d = UPSTREAM_DEFAULTS
    return {
        "experiment.device": device,
        "performance.compile": False,
        "performance.inplace_operations": True,
        "model.input_channels": 1,
        "model.output_channels": ARMS[arm],
        "model.channel_n": channels,
        "model.hidden_size": d["hidden_size"],
        "model.fire_rate": d["fire_rate"],
        "model.kernel_size": [3] * len(res),
        "model.batchnorm_track_running_stats": False,
        "model.normalization": "none",
        "model.backbone_class": "BasicNCA3DFast",
        "model.octree.res_and_steps": res,
        "model.octree.separate_models": True,
        "model.train.patch_sizes": patches,
        "model.train.loss_weighted_patching": False,
        "model.vitca": False,
        "model.vitca.depth": 1,
        "model.vitca.heads": 4,
        "model.vitca.mlp_dim": 64,
        "model.vitca.dropout": 0.0,
        "model.vitca.embed_cells": True,
        "model.vitca.embed_dim": 128,
        "model.vitca.embed_dropout": 0.0,
        "trainer.losses": ["src.losses.DiceLoss.DiceLoss", "src.losses.BCELoss.BCELoss"],
        "trainer.losses.parameters": [{}, {}],
        "trainer.loss_weights": list(d["loss_weights"]),
    }


def arm_d_loss(logits, target, smooth=1.0, **_):
    """Dice + cross entropy (1:1) for Arm D, channel-last ``(b, h, w, d, 4)``; ``target`` is one-hot.

    Replaces upstream's sigmoid Dice + BCE, which has no exclusive classes. The Dice term keeps the Arm A form
    (whole batch, smooth 1, also on patches without the class) and averages the three foreground classes, as
    nnU-Net leaves background out. Returns ``(loss, parts)`` like the upstream losses."""
    import torch
    if logits.shape != target.shape or logits.shape[-1] != ARMS["D"]:
        raise ArmAError("Arm D logits and one-hot target must share a (..., 4) shape")
    logp = torch.log_softmax(logits, dim=-1)
    prob, dims = logp.exp(), tuple(range(logits.dim() - 1))
    inter = (prob * target).sum(dims)
    dice = 1 - (2 * inter + smooth) / (prob.sum(dims) + target.sum(dims) + smooth)
    ce = -(logp * target).sum(-1).mean()
    loss = dice[1:].mean() + ce
    return loss, {"dice": float(dice[1:].mean().detach()), "ce": float(ce.detach())}


def loss_without_padding(loss_f, out):
    """``loss_f`` on the voxels of real slices only (D36).

    The last target channel marks them; upstream crops it together with the target. The kept voxels go to the
    unchanged loss as one flat volume, so with nothing padded the value is the ordinary loss."""
    logits, keep = out["logits"], out["target"][..., -1] > 0.5
    if not bool(keep.any()):                           # every patch of the batch lies in padding
        return logits.sum() * 0.0, {}
    flat = {"logits": logits[keep], "target": out["target"][..., :-1][keep]}
    return loss_f(**{k: v.reshape(1, 1, 1, -1, v.shape[-1]) for k, v in flat.items()})


def model_shape_for(extents, multiple_inplane=16, multiple_z=4):
    """Smallest model shape holding every body extent (stored order), rounded up."""
    if not extents:
        raise ArmAError("no extents")
    mx = [max(e[k] for e in extents) for k in range(3)]
    up = lambda v, m: int(math.ceil(v / m) * m)        # noqa: E731
    return (up(mx[0], multiple_inplane), up(mx[1], multiple_inplane), up(mx[2], multiple_z))


def epochs_within(budget_hours, seconds_per_step, n_train, batch_size, cap=None):
    """Epochs that fit the wall-clock budget (training steps only)."""
    if seconds_per_step <= 0 or n_train <= 0 or batch_size <= 0:
        raise ArmAError("invalid timing inputs")
    steps_per_epoch = int(math.ceil(n_train / batch_size))
    epochs = int(budget_hours * 3600 // (seconds_per_step * steps_per_epoch))
    cap = UPSTREAM_DEFAULTS["n_epochs"] if cap is None else cap
    return max(0, min(epochs, cap)), steps_per_epoch


# --------------------------------------------------------------------------
# Upstream import (Python 3.8 compatible, no patching)
# --------------------------------------------------------------------------

class _FutureAnnotationsLoader(importlib.machinery.SourceFileLoader):
    def source_to_code(self, data, path, *, _optimize=-1):
        return compile(data, path, "exec", flags=__future__.annotations.compiler_flag,
                       dont_inherit=True, optimize=_optimize)

    def get_code(self, fullname):            # bypass bytecode caches written by other loaders
        path = self.get_filename(fullname)
        return self.source_to_code(self.get_data(path), path)


class _UpstreamFinder(importlib.abc.MetaPathFinder):
    def __init__(self, root):
        self.root = os.path.realpath(root)

    def find_spec(self, name, path, target=None):
        if name != "src" and not name.startswith("src."):
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path if path else [self.root])
        if spec is None or spec.origin is None:
            return spec
        if not os.path.realpath(spec.origin).startswith(self.root + os.sep):
            raise ArmAError("'src' resolved outside the upstream checkout")
        if spec.origin.endswith(".py"):
            spec.loader = _FutureAnnotationsLoader(name, spec.origin)
        return spec


STUB_TOUCHES = []


class _Unavailable:
    def __init__(self, name):
        self._name = name

    def _fail(self, *a, **k):
        STUB_TOUCHES.append(self._name)
        raise StubUsed("stubbed dependency used: %s" % self._name)

    __call__ = __iter__ = __getitem__ = __bool__ = _fail

    def __getattr__(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return _Unavailable("%s.%s" % (self._name, attr))


def _install_stubs():
    for name in STUBBED_MODULES:
        if name in sys.modules and getattr(sys.modules[name], "__file__", None) != "<bowelnca-stub>":
            raise ArmAError("a stub target is already imported: %s" % name)
    for name in STUBBED_MODULES:
        is_pkg = any(o.startswith(name + ".") for o in STUBBED_MODULES)
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=is_pkg)
        mod.__file__ = "<bowelnca-stub>"
        if is_pkg:
            mod.__path__ = []

        def _ga(attr, _n=name):
            if attr.startswith("__") and attr.endswith("__"):
                raise AttributeError(attr)
            return _Unavailable("%s.%s" % (_n, attr))
        mod.__getattr__ = _ga
        sys.modules[name] = mod
    for name in STUBBED_MODULES:
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, sys.modules[name])


def load_upstream(root):
    """Import ``OctreeNCA3DPatch2`` and ``WeightedLosses`` from the checkout at ``root``."""
    import builtins
    root = os.path.realpath(root)
    if not os.path.isfile(os.path.join(root, "src", "models", "Model_OctreeNCA_3d_patching2.py")):
        raise ArmAError("not an OctreeNCA checkout")
    import numpy  # noqa: F401  (real numpy and torch first, so they never see stubs)
    import torch  # noqa: F401
    _install_stubs()
    if not any(isinstance(f, _UpstreamFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _UpstreamFinder(root))

    def _no_input(*a, **k):
        raise EOFError("interactive input disabled")
    builtins.input = _no_input                 # upstream WeightedLosses may call input()
    model_mod = importlib.import_module("src.models.Model_OctreeNCA_3d_patching2")
    loss_mod = importlib.import_module("src.losses.WeightedLosses")
    return model_mod.OctreeNCA3DPatch2, loss_mod.WeightedLosses


# --------------------------------------------------------------------------
# Input contrast (D37)
# --------------------------------------------------------------------------

def clahe_inplane(image, valid):
    """Mild CLAHE inside each slice of a normalized ``(h, w, slice)`` volume (D37); padding stays zero.

    A call per slice would also stretch every slice to its own minimum and maximum, so the volume goes in at once
    with tiles one slice deep. At that depth scikit-image (0.21) maps slice k with the histograms of slice k - 1;
    every slice is therefore entered twice and the second copy kept. Tiles are an eighth of the model grid, so they
    have the same physical size in every case. Uses no label."""
    import numpy as np
    from skimage import exposure
    held = [np.flatnonzero((valid > 0).any(axis=tuple(a for a in range(3) if a != k))) for k in range(3)]
    if any(len(h) == 0 for h in held):
        raise ArmAError("the volume holds no image data")
    box = tuple(slice(int(h[0]), int(h[-1]) + 1) for h in held)
    if not (valid[box] > 0).all():
        raise ArmAError("the image data do not fill one box")
    kernel = tuple(int(n) // CLAHE["tiles_per_side"] for n in image.shape[:2]) + (1,)
    out = np.zeros_like(image, dtype=np.float32)
    twice = np.repeat(np.clip(image[box], 0.0, 1.0).astype(np.float32), 2, axis=2)
    out[box] = exposure.equalize_adapthist(twice, kernel_size=kernel, clip_limit=CLAHE["clip_limit"],
                                           nbins=CLAHE["nbins"])[..., 1::2]
    return out


# --------------------------------------------------------------------------
# Augmentation (plan section 5.4), NumPy/SciPy, applied per whole volume
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class AugParams:
    angle_deg: float
    scale: float
    gamma: float
    noise_sd: float
    seed: int
    slice_shift: int = 0       # whole slices along the thick axis (D36); 0 in the runs before it


def sample_aug(rng, max_slice_shift=0):
    """One draw. The slice shift comes from its own stream, so the other values match a run without it."""
    a = AUGMENTATION
    gamma = float(rng.uniform(*a["gamma"])) if rng.random() < a["p_intensity"] else 1.0
    noise = a["noise_sd"] if rng.random() < a["p_intensity"] else 0.0
    angle, scale = float(rng.uniform(-a["rotation_deg"], a["rotation_deg"])), float(rng.uniform(*a["scale"]))
    seed, shift = int(rng.integers(0, 2 ** 31 - 1)), 0
    if max_slice_shift:
        import numpy as np
        shift = int(np.random.default_rng([seed, 1]).integers(-max_slice_shift, max_slice_shift + 1))
    return AugParams(angle_deg=angle, scale=scale, gamma=gamma, noise_sd=noise, seed=seed, slice_shift=shift)


def shift_slices(a, s):
    """Move ``a`` by ``s`` whole slices along the last axis; the slices that open up are zero."""
    import numpy as np
    if abs(s) >= a.shape[-1]:
        raise ArmAError("the shift is larger than the volume")
    out, n = np.zeros_like(a), a.shape[-1] - abs(s)
    out[..., max(s, 0):max(s, 0) + n] = a[..., max(-s, 0):max(-s, 0) + n]
    return out


def augment(image, label, valid, p):
    """In-plane rotation and scaling about the volume centre, a whole-slice shift, then gamma and noise.

    Same geometric transform for image (linear) and label/validity (nearest);
    the thick (last) axis is never rotated. Arrays are (H, W, D)."""
    import numpy as np
    from scipy import ndimage
    th = math.radians(p.angle_deg)
    c, s = math.cos(th), math.sin(th)
    # Output index -> input index: inverse of rotate-then-scale.
    m = np.array([[c, s], [-s, c]]) / p.scale
    centre = (np.array(image.shape[:2]) - 1) / 2.0
    offset = centre - m @ centre
    mat = np.eye(3)
    mat[:2, :2] = m
    off = np.array([offset[0], offset[1], 0.0])
    img = ndimage.affine_transform(image, mat, off, order=1, mode="constant", cval=0.0)
    lab = ndimage.affine_transform(label, mat, off, order=0, mode="constant", cval=0)
    val = ndimage.affine_transform(valid, mat, off, order=0, mode="constant", cval=0)
    if p.slice_shift:
        img, lab, val = (shift_slices(v, p.slice_shift) for v in (img, lab, val))
    rng = np.random.default_rng(p.seed)
    img = np.clip(img, 0.0, 1.0) ** p.gamma
    if p.noise_sd > 0:
        img = img + rng.normal(0.0, p.noise_sd, img.shape).astype(np.float32)
    img = np.clip(img, 0.0, 1.0).astype(np.float32) * (val > 0)
    return img, lab.astype(np.uint8), val.astype(np.uint8)


def crops_target(label_before, label_after, min_kept=0.95):
    """True when augmentation dropped more than 5 % of the target, class 1 in every arm (plan: reject)."""
    b = int((label_before == 1).sum())
    return b > 0 and int((label_after == 1).sum()) < min_kept * b


# --------------------------------------------------------------------------
# EMA of model weights (upstream: per epoch, decay 0.99)
# --------------------------------------------------------------------------

class EMA:
    def __init__(self, model, decay):
        import copy
        import torch
        self.decay = float(decay)
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._torch = torch

    def update(self, model):
        with self._torch.no_grad():
            for e, p in zip(self.model.parameters(), model.parameters()):
                e.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
            for e, b in zip(self.model.buffers(), model.buffers()):
                e.copy_(b)
