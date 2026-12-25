"""Networks of the v2 phase (D39): the two-way NCA and the compact U-Net yardstick.

Follows the scientific lead's design of 25 Dec 2026. The NCA builds on ideas of OctreeNCA (Lemke et al. 2025,
https://arxiv.org/abs/2508.06993, MIT); no upstream code is used here.

Tensors are ``(batch, channel, slice, in-plane 1, in-plane 2)``. ``ChannelLast`` wraps a network for the evaluation
code of the pilot, which passes ``(batch, in-plane 1, in-plane 2, slice, 1)``.

One computational difference from a literal reading of the design, with the same result: an update is multiplied by
a random 0/1 mask, so the update rules are evaluated only at the cells the mask keeps. Every operation after the
3 x 3 x 3 neighbourhood works on one voxel at a time, so skipping the other cells changes nothing and saves about
half of the arithmetic and of the memory that a step needs while it is recomputed.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

NETS_V2_VERSION = "bowelnca.nets_v2/1.0.0"
NETS = ("v2", "unet")
#: (slice, in-plane, in-plane) reduction between levels 0>1, 1>2, 2>3, 3>4: slices stay until in-plane is 5 mm.
STRIDES = ((1, 2, 2), (1, 2, 2), (2, 2, 2), (2, 2, 2))
LEVEL_WEIGHTS = (1.0, 0.5, 0.25, 0.125, 0.0625)
#: In-plane training patch, (in-plane 1 = left-right, in-plane 2 = up-down), always with every slice.
PATCH = {"v2": (128, 128), "unet": (160, 192)}
BATCH = {"v2": 1, "unet": 2}
#: Inference evaluates at most this many cells at a time; it only bounds memory.
CELLS_AT_ONCE = 400_000


class ChannelNorm(nn.Module):
    """LayerNorm over the channels of each voxel: no patch or volume statistics."""

    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(x.movedim(1, -1)).movedim(-1, 1)


class ImagePyramid(nn.Module):
    """Per level: the averaged image (1 channel) and ``f`` learned features."""

    def __init__(self, f):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, f, (1, 3, 3), padding=(0, 1, 1)), ChannelNorm(f), nn.ReLU())
        self.down = nn.ModuleList([nn.Sequential(nn.Conv3d(f, f, 3, stride=s, padding=1), ChannelNorm(f), nn.ReLU())
                                   for s in STRIDES])

    def forward(self, image):
        out = [torch.cat([image, self.stem(image)], 1)]
        for conv, s in zip(self.down, STRIDES):
            image = F.avg_pool3d(image, s)
            out.append(torch.cat([image, conv(out[-1][:, 1:])], 1))
        return out


class MultiRuleNCA(nn.Module):
    """One NCA step: ``k`` update rules, mixed at every voxel by a softmax gate, applied to random cells."""

    def __init__(self, c, f, h, k, fire):
        super().__init__()
        self.k, self.fire = k, fire
        n_in = 2 * c + f
        self.perceive = nn.Conv3d(c, c, 3, padding=1, padding_mode="replicate", groups=c)
        self.fc0 = nn.Linear(n_in, h * k)
        self.norm = nn.ModuleList([nn.LayerNorm(h) for _ in range(k)])
        self.fc1 = nn.ModuleList([nn.Linear(h, c, bias=False) for _ in range(k)])
        self.gate = nn.Linear(n_in, k) if k > 1 else None
        for m in self.fc1:
            nn.init.zeros_(m.weight)

    def update(self, z):
        """State change for cells given as ``(cell, channel)``."""
        hidden = self.fc0(z).chunk(self.k, 1)
        w = self.gate(z).softmax(1) if self.gate is not None else None
        delta = 0
        for i in range(self.k):
            u = self.fc1[i](F.relu(self.norm[i](hidden[i])))
            delta = delta + (u if w is None else u * w[:, i:i + 1])
        return delta

    def step(self, state, feat, idx):
        def flat(t):                                          # (channel, cell)
            return t.transpose(0, 1).flatten(1)
        near, cells = self.perceive(state), flat(state)
        source = [cells, flat(near), flat(feat)]
        size = len(idx) if torch.is_grad_enabled() else CELLS_AT_ONCE
        out = cells if torch.is_grad_enabled() else cells.clone()
        for part in idx.split(max(size, 1)):
            z = torch.cat([s.index_select(1, part) for s in source]).t()
            delta = self.update(z).t().to(out.dtype)
            out = out.index_add(1, part, delta) if torch.is_grad_enabled() else out.index_add_(1, part, delta)
        return out.unflatten(1, (state.shape[0],) + tuple(state.shape[2:])).transpose(0, 1)

    def forward(self, state, feat, steps):
        n = state.shape[0] * state.shape[2] * state.shape[3] * state.shape[4]
        for _ in range(steps):
            idx = (torch.rand(n, device=state.device) < self.fire).nonzero().squeeze(1)
            if torch.is_grad_enabled():                       # nothing random inside: no RNG state to keep
                state = checkpoint(self.step, state, feat, idx, use_reentrant=False, preserve_rng_state=False)
            else:
                state = self.step(state, feat, idx)
        return state


def _link(c):
    m = nn.Conv3d(c, c, 1)
    nn.init.zeros_(m.bias)
    with torch.no_grad():
        m.weight.copy_(0.5 * torch.eye(c)[:, :, None, None, None])
    return m


class TwoWayNCA(nn.Module):
    """Five levels; ``cycles`` passes fine-to-coarse and back on levels 1 to 4, then level 0 once."""

    def __init__(self, c=32, f=16, h=128, k=2, cycles=2, fire=0.5):
        super().__init__()
        self.c, self.cycles = c, cycles
        self.pyramid = ImagePyramid(f)
        self.rules = nn.ModuleList([MultiRuleNCA(c, f + 1, h, k, fire) for _ in range(5)])
        self.to_coarse = nn.ModuleList([_link(c) for _ in range(3)])                   # 1>2, 2>3, 3>4
        self.to_fine = nn.ModuleList([_link(c) for _ in range(4)])                     # into 0, 1, 2, 3
        self.heads = nn.ModuleList([nn.Conv3d(c, 1, 1) for _ in range(5)])

    def _coarse_levels(self, feat):
        s = [None] + [f.new_zeros((f.shape[0], self.c) + tuple(f.shape[2:])) for f in feat[1:]]
        for _ in range(self.cycles):
            for i in (1, 2, 3):
                s[i] = self.rules[i](s[i], feat[i], 4)
                s[i + 1] = s[i + 1] + self.to_coarse[i - 1](F.avg_pool3d(s[i], STRIDES[i]))
            s[4] = self.rules[4](s[4], feat[4], 8)
            for i in (3, 2, 1):
                up = F.interpolate(s[i + 1], size=feat[i].shape[2:], mode="trilinear", align_corners=False)
                s[i] = self.rules[i](s[i] + self.to_fine[i](up), feat[i], 4)
        return s

    def forward(self, image, corner=None):
        """Logits of levels 0 to 4. ``corner`` (even in-plane start) limits level 0 to one training patch."""
        feat = self.pyramid(image)
        s = self._coarse_levels(feat)
        f0, s1 = feat[0], s[1]
        if corner is not None:
            a, b = corner
            p, q = PATCH["v2"][0], PATCH["v2"][1]
            if a % 2 or b % 2:
                raise ValueError("the patch must start on an even voxel")
            f0 = f0[..., a:a + p, b:b + q]
            s1 = s1[..., a // 2:(a + p) // 2, b // 2:(b + q) // 2]
        s0 = F.interpolate(s1, size=f0.shape[2:], mode="trilinear", align_corners=False)
        s0 = self.rules[0](self.to_fine[0](s0), f0, 8)
        return [self.heads[0](s0)] + [self.heads[i](s[i]) for i in range(1, 5)]

    def predict_logits(self, image):
        return self(image)[0]


def _conv_block(i, o, k):
    layers = []
    for a in (i, o):
        layers += [nn.Conv3d(a, o, k, padding=tuple(v // 2 for v in k), bias=False),
                   nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.01)]
    return nn.Sequential(*layers)


def window_starts(size, window):
    """Evenly spread window starts with at least half a window of overlap (nnU-Net's rule)."""
    if size <= window:
        return [0]
    n = int(math.ceil((size - window) / (window * 0.5))) + 1
    return [int(round(i * (size - window) / (n - 1))) for i in range(n)]


class CompactUNet(nn.Module):
    """Yardstick. Logits at 1.25, 2.5 and 5 mm in-plane."""

    def __init__(self, w=(16, 32, 64, 128)):
        super().__init__()
        k = [(1, 3, 3), (3, 3, 3), (3, 3, 3), (3, 3, 3)]
        self.enc = nn.ModuleList([_conv_block(1 if i == 0 else w[i - 1], w[i], k[i]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(w[i + 1], w[i], STRIDES[i], STRIDES[i]) for i in range(3)])
        self.dec = nn.ModuleList([_conv_block(2 * w[i], w[i], k[i]) for i in range(3)])
        self.heads = nn.ModuleList([nn.Conv3d(w[i], 1, 1) for i in range(3)])

    def forward(self, x):
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x if i == 0 else F.max_pool3d(x, STRIDES[i - 1]))
            skips.append(x)
        out = [None] * 3
        for i in (2, 1, 0):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
            out[i] = self.heads[i](x)
        return out

    def predict_logits(self, image):
        """Sliding in-plane window of the training size: instance normalization depends on what it sees, so a
        whole volume would not match training. Gaussian weights with a sigma of an eighth, as nnU-Net."""
        size = [min(p, n) for p, n in zip(PATCH["unet"], image.shape[3:])]
        g = [torch.exp(-0.5 * ((torch.arange(n, device=image.device) - (n - 1) / 2) / (n / 8)) ** 2) for n in size]
        weight = (g[0][:, None] * g[1][None, :]).clamp_min(1e-4)
        total, norm = torch.zeros_like(image), torch.zeros_like(image)
        for a in window_starts(image.shape[3], size[0]):
            for b in window_starts(image.shape[4], size[1]):
                at = (Ellipsis, slice(a, a + size[0]), slice(b, b + size[1]))
                total[at] += self(image[at])[0].float() * weight
                norm[at] += weight
        return total / norm


class ChannelLast(nn.Module):
    """The interface of the pilot's evaluation: ``(b, in-plane, in-plane, slice, 1)`` in, ``{"logits"}`` out."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return {"logits": self.net.predict_logits(x.permute(0, 4, 3, 1, 2)).permute(0, 3, 4, 2, 1)}


def autocast(device_type, precision):
    """Training precision. Predictions always run in full precision."""
    if precision not in ("full", "mixed"):
        raise ValueError("precision must be full or mixed")
    return torch.autocast(device_type, dtype=torch.float16 if device_type == "cuda" else torch.bfloat16,
                          enabled=precision == "mixed")


def build(name):
    return ChannelLast({"v2": TwoWayNCA, "unet": CompactUNet}[name]())


def level_loss(logits, target, real, corner=None):
    """Dice + BCE at every level, weighted 1, 1/2, 1/4, ... and divided by the sum of the weights.

    ``target`` is the binary mask ``(b, 1, slice, in-plane, in-plane)`` on the 1.25 mm grid and ``real`` the slices
    that hold image data, ``(b, slice)``. At a coarser level the target is the mask averaged over the real voxels of
    each coarse voxel, and a coarse voxel counts by its share of real voxels; padded slices therefore never enter
    the loss (D36). The Dice term keeps the form of Arm A: whole batch, smooth 1. ``corner`` places a level 0 patch."""
    share = real[:, None, :, None, None].to(target.dtype).expand_as(target)
    mass, total, weights = target * share, 0.0, LEVEL_WEIGHTS[:len(logits)]
    for i, (out, w) in enumerate(zip(logits, weights)):
        if i:
            mass, share = F.avg_pool3d(mass, STRIDES[i - 1]), F.avg_pool3d(share, STRIDES[i - 1])
        t, s = mass / share.clamp_min(1e-6), share
        if i == 0 and corner is not None:
            at = (Ellipsis,) + tuple(slice(a, a + n) for a, n in zip(corner, out.shape[3:]))
            t, s = t[at], s[at]
        out = out.float()
        p = torch.sigmoid(out)
        dice = 1 - (2 * (s * p * t).sum() + 1) / ((s * p).sum() + (s * t).sum() + 1)
        bce = (F.binary_cross_entropy_with_logits(out, t, reduction="none") * s).sum() / s.sum().clamp_min(1e-6)
        total = total + w * (dice + bce)
    return total / sum(weights)


def patch_corner(rng, label, patch, centred, step=2):
    """In-plane start of a training patch on ``label`` (in-plane, in-plane, slice), a multiple of ``step``.

    ``centred``: around a random target voxel, moved inside the volume where needed; otherwise anywhere."""
    room = [n - p for n, p in zip(label.shape[:2], patch)]
    if min(room) < 0:
        raise ValueError("the patch is larger than the volume")
    if centred:
        cells = (label > 0).reshape(-1).nonzero()[0]
        if len(cells):
            i, j = divmod(int(cells[rng.integers(len(cells))]) // label.shape[2], label.shape[1])
            return tuple(min(max(c - p // 2, 0), r) // step * step for c, p, r in zip((i, j), patch, room))
    return tuple(int(rng.integers(0, r // step + 1)) * step for r in room)


def ema_decay(iterations, share=0.05):
    """Per-iteration decay whose averaging window is ``share`` of the run.

    Arm A averages 0.99 per epoch over 2,000 epochs, a window of 5 % of its run. A fixed 0.99 per epoch would leave
    the starting weights in the average of a short run, so the share is kept instead."""
    return 1.0 - 1.0 / max(1.0, share * iterations)


def learning_rate(i, iterations, first=1e-3, last=1e-5):
    """Cosine from ``first`` at iteration 0 to ``last`` at the final one."""
    return last + 0.5 * (first - last) * (1 + math.cos(math.pi * i / max(1, iterations - 1)))
