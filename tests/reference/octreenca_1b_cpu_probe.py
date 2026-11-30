#!/usr/bin/env python3
"""Stage 1B CPU probe for the licensed upstream OctreeNCA (issue #20, D18).

Run by hand only, in ONE isolated, ephemeral, CPU-only environment installed
from env/reference/requirements-octreenca-1b.lock (CPython 3.11, Linux x86_64).
Not part of pytest's testpaths, the dev lock or CI.

It imports the actual OctreeNCA model class (OctreeNCA3DPatch2) and the
Dice+BCE loss path (WeightedLosses) from a SEPARATE upstream checkout pinned at
UPSTREAM_COMMIT. No upstream code is copied into BowelNCA and no upstream file
is modified. Imports that the model and loss modules pull in only for
visualisation, ViTCA, downloads or logging are replaced by fail-loudly stubs
(STUBBED_MODULES); touching one aborts the probe.

What it does, on one synthetic phantom only (no datasets, no checkpoints, no
network, no GPU):
  1. preflight: Python/torch versions, CPU only, pinned and clean upstream
     checkout, output path outside both checkouts;
  2. builds the model at a reduced, explicitly validated octree hierarchy;
  3. one training step: finite forward and loss, finite and nonzero gradients
     in every level's NCA, optimizer update changes the parameters;
  4. a bounded single-phantom overfit (STEPS total training steps) with
     evaluation Dice before and after;
  5. writes a sanitized JSON evidence record (no hostnames, user names or
     absolute paths) to --out.

Outcome (predeclared, see docs/STAGE_1B_CPU_PROBE.md):
  PASS     every plumbing check passes, mean loss of the last 10 steps is at
           most 0.7 x the mean of the first 10, and final evaluation Dice >= 0.5;
  PARTIAL  every plumbing check passes but an overfit criterion is not met;
  FAIL     any plumbing check, budget or numerical check fails.
Exit status: 0 PASS, 1 PARTIAL, 2 FAIL, 3 preflight refusal.

A CPU-only reduced-shape result is plumbing and optimisation evidence only. It
is not full-size CUDA evidence, not a reproduction and not bowel feasibility.
"""
import argparse
import hashlib
import json
import os
import platform
import random
import resource
import socket
import subprocess
import sys
import time
import types

UPSTREAM_COMMIT = "0131eeb7282dd07651a59f336deaeddfbb1b53b7"
EXPECTED_PYTHON = (3, 11)
EXPECTED_TORCH = "2.14.1+cpu"
SEED = 42
STEPS = 100                      # total training steps, including step 1
LR = 0.0016                      # upstream nca trainer config
BETAS = (0.9, 0.99)              # upstream nca trainer config
MAX_SECONDS = 30 * 60            # whole probe, preflight to evidence
MAX_RSS_BYTES = 4 * 1024 ** 3    # peak resident set size
MAX_THREADS = 4
PASS_LOSS_RATIO = 0.7
PASS_DICE = 0.5

# Upstream train_prostate2.py hierarchy is
#   [[320,320,24],10] [[160,160,12],10] [[80,80,6],10] [[40,40,6],10] [[20,20,6],20]
# with training patches [[80,80,6],[80,80,6],None,None,None].
# Reduced here by 4 in-plane only; z, steps and ratios are unchanged.
RES_AND_STEPS = [[[80, 80, 24], 10], [[40, 40, 12], 10], [[20, 20, 6], 10],
                 [[10, 10, 6], 10], [[5, 5, 6], 20]]
PATCH_SIZES = [[20, 20, 6], [20, 20, 6], None, None, None]

STUBBED_MODULES = [
    "torchio", "torchvision", "torchvision.transforms",
    "torchvision.transforms.functional", "requests", "matplotlib",
    "matplotlib.pyplot", "PIL", "PIL.Image", "PIL.ImageDraw", "PIL.ImageFont",
]


class ProbeRefused(Exception):
    pass


class StubUsed(Exception):
    pass


STUB_TOUCHES = []


class _Unavailable:
    def __init__(self, name):
        self._name = name

    def _fail(self, *args, **kwargs):
        STUB_TOUCHES.append(self._name)
        raise StubUsed(f"stubbed dependency used: {self._name}")

    __call__ = _fail

    def __getattr__(self, attr):
        return _Unavailable(f"{self._name}.{attr}")


def install_stubs():
    for name in STUBBED_MODULES:
        if name in sys.modules:
            raise ProbeRefused(f"{name} already imported before stubbing")
        mod = types.ModuleType(name)
        mod.__dict__["__getattr__"] = (lambda n: (lambda attr: _Unavailable(f"{n}.{attr}")))(name)
        if "." not in name:
            mod.__path__ = []          # behave as a package for submodule imports
        sys.modules[name] = mod
    for name in STUBBED_MODULES:
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, sys.modules[name])


def block_network():
    def refuse(*args, **kwargs):
        raise ProbeRefused("network access attempted")
    socket.socket = refuse            # type: ignore[assignment]
    socket.create_connection = refuse  # type: ignore[assignment]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(upstream, *args):
    return subprocess.run(["git", "-C", upstream, *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([path, root]) == root


def preflight(args, repo_root):
    if sys.version_info[:2] != EXPECTED_PYTHON:
        raise ProbeRefused(f"Python {EXPECTED_PYTHON} required")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ProbeRefused("Linux x86_64 required")
    upstream = os.path.realpath(args.upstream)
    if git(upstream, "rev-parse", "HEAD") != UPSTREAM_COMMIT:
        raise ProbeRefused("upstream checkout is not at the pinned commit")
    if git(upstream, "status", "--porcelain", "--untracked-files=all"):
        raise ProbeRefused("upstream checkout is modified or has untracked files")
    out = os.path.realpath(args.out)
    for root in (upstream, repo_root):
        if inside(out, root):
            raise ProbeRefused("--out must be outside both checkouts")
    if os.path.exists(out):
        raise ProbeRefused("--out already exists; refusing to overwrite")
    return upstream, out


def peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux: KiB


def validate_hierarchy():
    res = [tuple(r) for r, _ in RES_AND_STEPS]
    for i in range(len(res) - 1):
        for a in range(3):
            if res[i][a] % res[i + 1][a]:
                raise ProbeRefused(f"non-integer scale between levels {i} and {i + 1}")
    for lvl, p in enumerate(PATCH_SIZES):
        if p is None:
            continue
        if any(p[a] > res[lvl][a] for a in range(3)):
            raise ProbeRefused(f"patch larger than grid at level {lvl}")
        if lvl + 1 < len(res):
            scale = [res[lvl][a] // res[lvl + 1][a] for a in range(3)]
            below = PATCH_SIZES[lvl + 1] or list(res[lvl + 1])
            if any(p[a] > below[a] * scale[a] for a in range(3)):
                raise ProbeRefused(f"patch at level {lvl} exceeds the upsampled level below")
    if PATCH_SIZES[-1] is not None:
        raise ProbeRefused("coarsest level must be unpatched in this probe")
    return res


def model_config():
    return {
        "experiment.device": "cpu",
        "performance.compile": False,
        "model.input_channels": 1,
        "model.output_channels": 1,
        "model.channel_n": 16,
        "model.hidden_size": 64,
        "model.fire_rate": 0.5,
        "model.kernel_size": [3, 3, 3, 3, 3],
        "model.batchnorm_track_running_stats": False,
        "model.normalization": "none",
        "model.backbone_class": "BasicNCA3DFast",
        "model.octree.res_and_steps": RES_AND_STEPS,
        "model.octree.separate_models": True,
        "model.train.patch_sizes": PATCH_SIZES,
        "model.train.loss_weighted_patching": False,
        "model.vitca": False,
        "trainer.losses": ["src.losses.DiceLoss.DiceLoss", "src.losses.BCELoss.BCELoss"],
        "trainer.losses.parameters": [{}, {}],
        "trainer.loss_weights": [1.0, 1.0],
    }


def phantom(np, shape):
    """Bright ellipsoid plus a tube on a dim noisy background (synthetic)."""
    rng = np.random.default_rng(SEED)
    h, w, d = shape
    zz, yy, xx = np.meshgrid(np.arange(h), np.arange(w), np.arange(d), indexing="ij")
    ell = (((zz - 0.45 * h) / (0.22 * h)) ** 2 + ((yy - 0.5 * w) / (0.18 * w)) ** 2
           + ((xx - 0.5 * d) / (0.3 * d)) ** 2) <= 1.0
    tube = (((zz - 0.75 * h) / (0.06 * h)) ** 2 + ((yy - 0.3 * w) / (0.06 * w)) ** 2) <= 1.0
    label = (ell | tube).astype(np.float32)
    image = np.where(label > 0, 0.8, 0.2).astype(np.float32)
    image = np.clip(image + rng.normal(0.0, 0.05, size=shape).astype(np.float32), 0.0, 1.0)
    return image, label


def dice(np, pred, ref):
    inter = float(np.logical_and(pred, ref).sum())
    total = float(pred.sum() + ref.sum())
    return 1.0 if total == 0 else 2.0 * inter / total


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", required=True, help="separate upstream checkout")
    ap.add_argument("--out", required=True, help="evidence JSON path outside both checkouts")
    args = ap.parse_args()
    t0 = time.monotonic()
    here = os.path.dirname(os.path.realpath(__file__))
    repo_root = os.path.realpath(os.path.join(here, "..", ".."))
    try:
        upstream, out = preflight(args, repo_root)
        res = validate_hierarchy()
    except (ProbeRefused, subprocess.CalledProcessError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    block_network()
    import numpy as np
    import torch
    # Stubs go in only after numpy and torch are imported, so neither library's
    # own optional-import probes can see them; only upstream modules do.
    try:
        install_stubs()
    except ProbeRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    if torch.__version__ != EXPECTED_TORCH:
        print(f"REFUSED: torch {EXPECTED_TORCH} required", file=sys.stderr)
        return 3
    if torch.cuda.is_available():
        print("REFUSED: CUDA must not be visible", file=sys.stderr)
        return 3
    torch.set_num_threads(min(MAX_THREADS, os.cpu_count() or 1))
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    sys.path.append(upstream)          # appended: never shadows stdlib or site-packages
    record = {
        "probe": "octreenca-1b-cpu", "schema": 1, "synthetic": True,
        "upstream_commit": UPSTREAM_COMMIT, "upstream_tree_clean": True,
        "harness_sha256": sha256_file(os.path.realpath(__file__)),
        "lock_sha256": sha256_file(os.path.join(repo_root, "env", "reference",
                                                "requirements-octreenca-1b.lock")),
        "python": platform.python_version(), "machine": platform.machine(),
        "torch": torch.__version__, "numpy": np.__version__,
        "threads": torch.get_num_threads(), "cpu_count": os.cpu_count(),
        "seed": SEED, "steps_planned": STEPS, "lr": LR, "betas": list(BETAS),
        "res_and_steps": RES_AND_STEPS, "patch_sizes": PATCH_SIZES,
        "stubbed_modules": STUBBED_MODULES,
        "deviations": [
            "in-plane resolution reduced 4x (z, steps and level ratios unchanged)",
            "batch size 1, one synthetic phantom, no augmentation or data loader",
            "no learning-rate scheduler, EMA, checkpointing, logging or evaluation loop",
            "CPU only; the optional CUDA inference extension is not used",
        ],
        "checks": {}, "outcome": "FAIL",
    }
    checks = record["checks"]

    def budget(stage):
        if time.monotonic() - t0 > MAX_SECONDS:
            raise ProbeRefused(f"time budget exceeded at {stage}")
        if peak_rss_bytes() > MAX_RSS_BYTES:
            raise ProbeRefused(f"memory budget exceeded at {stage}")

    try:
        import src  # noqa: F401
        if not inside(os.path.dirname(sys.modules["src"].__file__), upstream):
            raise ProbeRefused("'src' did not resolve to the upstream checkout")
        try:
            import nca_cuda3d  # noqa: F401
            raise ProbeRefused("optional CUDA extension is importable; refusing")
        except ImportError:
            pass
        from src.models.Model_OctreeNCA_3d_patching2 import OctreeNCA3DPatch2
        from src.losses.WeightedLosses import WeightedLosses

        cfg = model_config()
        model = OctreeNCA3DPatch2(cfg)
        loss_f = WeightedLosses(cfg)
        record["model_class"] = type(model).__name__
        record["backbone_class"] = type(model.backbone_ncas[0]).__name__
        record["parameters"] = int(sum(p.numel() for p in model.parameters()))
        checks["instantiated"] = True
        budget("instantiate")

        img, lab = phantom(np, res[0])
        x = torch.from_numpy(img)[None, ..., None]        # BHWDC
        y = torch.from_numpy(lab)[None, ..., None]
        record["phantom"] = {"shape": list(res[0]), "foreground_fraction": float(lab.mean())}

        def evaluate():
            model.eval()
            with torch.no_grad():
                logits = model(x.clone())["logits"]
            model.train()
            if tuple(logits.shape) != tuple(y.shape) or not torch.isfinite(logits).all():
                raise ProbeRefused("evaluation output has the wrong shape or is nonfinite")
            pred = (torch.sigmoid(logits) > 0.5).numpy()
            return dice(np, pred, lab[None, ..., None] > 0.5)

        record["dice_start"] = evaluate()
        budget("evaluate-start")

        opt = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS)
        losses, step_seconds = [], []
        model.train()
        for step in range(1, STEPS + 1):
            ts = time.monotonic()
            opt.zero_grad()
            out = model(x.clone(), y.clone(), 1)
            loss, _ = loss_f(**out)
            if not torch.isfinite(loss):
                raise ProbeRefused(f"nonfinite loss at step {step}")
            loss.backward()
            if step == 1:
                checks["finite_forward_and_loss"] = True
                grads = []
                for lvl, nca in enumerate(model.backbone_ncas):
                    g = [p.grad for p in nca.parameters() if p.requires_grad]
                    if any(t is None or not torch.isfinite(t).all() for t in g):
                        raise ProbeRefused(f"missing or nonfinite gradient at level {lvl}")
                    norm = float(torch.sqrt(sum((t.double() ** 2).sum() for t in g)))
                    if norm == 0.0:
                        raise ProbeRefused(f"zero gradient at level {lvl}")
                    grads.append(norm)
                record["grad_norms_step1"] = grads
                checks["finite_nonzero_gradients_every_level"] = True
                before = [p.detach().clone() for p in model.parameters()]
            opt.step()
            if step == 1:
                changed = any(not torch.equal(a, b.detach()) for a, b in zip(before, model.parameters()))
                if not changed:
                    raise ProbeRefused("optimizer step did not change the parameters")
                checks["optimizer_update"] = True
                del before
            losses.append(float(loss.detach()))
            step_seconds.append(time.monotonic() - ts)
            budget(f"step {step}")
        record["steps_completed"] = len(losses)
        record["losses"] = losses
        record["seconds_per_step_median"] = sorted(step_seconds)[len(step_seconds) // 2]
        record["dice_end"] = evaluate()
        first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
        record["loss_first10_mean"], record["loss_last10_mean"] = first, last
        record["loss_ratio"] = last / first if first > 0 else None
        overfit = (record["loss_ratio"] is not None and record["loss_ratio"] <= PASS_LOSS_RATIO
                   and record["dice_end"] >= PASS_DICE)
        record["outcome"] = "PASS" if overfit else "PARTIAL"
    except (ProbeRefused, StubUsed, RuntimeError, ValueError, AssertionError) as e:
        record["error"] = f"{type(e).__name__}: {e}"
        record["outcome"] = "FAIL"
    record["stub_touches"] = sorted(set(STUB_TOUCHES))
    record["peak_rss_bytes"] = peak_rss_bytes()
    record["wall_seconds"] = time.monotonic() - t0
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(record, f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: record.get(k) for k in ("outcome", "steps_completed", "dice_start",
                      "dice_end", "loss_ratio", "peak_rss_bytes", "wall_seconds", "error")}))
    return {"PASS": 0, "PARTIAL": 1}.get(record["outcome"], 2)


if __name__ == "__main__":
    sys.exit(main())
