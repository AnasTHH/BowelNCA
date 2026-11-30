#!/usr/bin/env python3
"""Stage 1B CPU probe for the licensed upstream OctreeNCA (issue #20, D18).

Run ONCE, only through .github/workflows/stage1b-cpu-probe.yml: a fresh
GitHub-hosted runner with the probe under a transient systemd service that
supplies the isolation (no network, no devices, dynamic unprivileged user,
4 GiB memory without swap, 1800 s hard limit). The checks in this file are
cooperative and exist for reporting; they are not the isolation. The
"verify" subcommand is the supervisor-side final outcome check. Not part of
pytest's testpaths, the dev lock or CI (its helpers are tested, without
torch, by tests/python/test_octreenca_probe_harness.py).

The probe imports the actual OctreeNCA model class (OctreeNCA3DPatch2) and the
Dice+BCE loss path (WeightedLosses) from a SEPARATE upstream checkout pinned at
UPSTREAM_COMMIT. No upstream code is copied into BowelNCA and no upstream file
is modified. Imports that those modules pull in only for visualisation, ViTCA,
downloads or torchio are replaced by fail-loudly stubs (STUBBED_MODULES): any
real use raises, and any recorded use makes the outcome FAIL even if upstream
code swallowed the exception.

Outcome (predeclared, see docs/STAGE_1B_CPU_PROBE.md):
  PASS     every plumbing check passes, mean loss of the last 10 steps is at
           most 0.7 x the mean of the first 10, and final evaluation Dice >= 0.5;
  PARTIAL  every plumbing check passes but an overfit criterion is not met;
  FAIL     any plumbing check, budget, numerical guard or stub check fails.
Exit status: 0 PASS, 1 PARTIAL, 2 FAIL, 3 preflight refusal (evidence is still
written when --out is usable).

A CPU-only reduced-shape result is plumbing and optimisation evidence only. It
is not full-size CUDA evidence, not a reproduction and not bowel feasibility.
"""
import argparse
import ast
import builtins
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
import platform
import random
import re
import resource
import stat
import subprocess
import sys
import time
import traceback
import types

UPSTREAM_COMMIT = "0131eeb7282dd07651a59f336deaeddfbb1b53b7"
EXPECTED_PYTHON = (3, 11)
EXPECTED_TORCH = "2.14.1+cpu"
SEED = 42
STEPS = 100                      # total training steps, including step 1
LR = 0.0016                      # upstream nca trainer config
BETAS = (0.9, 0.99)              # upstream nca trainer config
MAX_SECONDS = 29 * 60            # cooperative; systemd enforces 1800 s
MAX_RSS_BYTES = 4 * 1024 ** 3    # cooperative; systemd enforces MemoryMax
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

# Upstream files whose config[...] reads must all be satisfied by model_config().
CONFIG_READERS = ["src/models/Model_OctreeNCA_3D.py",
                  "src/models/Model_OctreeNCA_3d_patching2.py",
                  "src/losses/WeightedLosses.py"]
# Keys read only on branches this probe does not take (shared-model path with
# model.octree.separate_models False). Every other key read must be present.
BRANCH_ONLY_KEYS = {"device", "kernel_size"}


class ProbeRefused(Exception):
    pass


class StubUsed(Exception):
    pass


STUB_TOUCHES = []


class _Unavailable:
    """Placeholder for an attribute of a stubbed module: any use raises."""

    def __init__(self, name):
        self._name = name

    def _fail(self, *args, **kwargs):
        STUB_TOUCHES.append(self._name)
        raise StubUsed("stubbed dependency used")

    __call__ = _fail
    __iter__ = _fail
    __getitem__ = _fail
    __bool__ = _fail

    def __getattr__(self, attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)
        return _Unavailable(f"{self._name}.{attr}")


def _stub_getattr(modname):
    def __getattr__(attr):
        if attr.startswith("__") and attr.endswith("__"):
            raise AttributeError(attr)      # ordinary introspection, not use
        return _Unavailable(f"{modname}.{attr}")
    return __getattr__


def install_stubs(modules=None):
    """Insert stub modules with ordinary metadata (spec, file, path)."""
    names = list(STUBBED_MODULES if modules is None else modules)
    for name in names:
        if name in sys.modules:
            raise ProbeRefused("stub target already imported")
    for name in names:
        is_pkg = any(other.startswith(name + ".") for other in names)
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=is_pkg)
        mod.__file__ = "<bowelnca-probe-stub>"
        mod.__loader__ = None
        if is_pkg:
            mod.__path__ = []
        mod.__getattr__ = _stub_getattr(name)
        sys.modules[name] = mod
    for name in names:
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, sys.modules[name])


def disable_interactive_input():
    """Upstream WeightedLosses calls input() on a TypeError; never block."""
    def refuse(*args, **kwargs):
        raise EOFError("interactive input disabled in the probe")
    builtins.input = refuse
    try:
        sys.stdin = open(os.devnull, "r")
    except OSError:
        pass


def required_config_keys(upstream):
    """Statically collect config['...'] reads from the upstream path (no execution)."""
    keys = set()
    for rel in CONFIG_READERS:
        with open(os.path.join(upstream, rel), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                    and node.value.id == "config"):
                sl = node.slice
                index_cls = getattr(ast, "Index", None)  # Python 3.8 AST only
                if index_cls is not None and isinstance(sl, index_cls):
                    sl = sl.value                        # pragma: no cover
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    keys.add(sl.value)
    return keys - BRANCH_ONLY_KEYS


def missing_config_keys(cfg, required):
    return sorted(k for k in required if k not in cfg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lock_pins(lock_path):
    pins = {}
    with open(lock_path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^([A-Za-z0-9_.-]+)==([^ \\]+)", line)
            if m:
                pins[m.group(1).lower().replace("_", "-")] = m.group(2)
            m = re.match(r"^torch @ \S*/torch-([0-9.]+)%2B([a-z0-9]+)-", line)
            if m:
                pins["torch"] = f"{m.group(1)}+{m.group(2)}"
    return pins


def git(upstream, *args):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_OPTIONAL_LOCKS": "0",
           "HOME": os.environ.get("HOME", "/nonexistent"), "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", "-c", f"safe.directory={upstream}", "-C", upstream, *args],
                          check=True, capture_output=True, text=True, env=env,
                          stdin=subprocess.DEVNULL).stdout.strip()


def inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([path, root]) == root


def peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux: KiB


def validate_hierarchy(res_and_steps=None, patch_sizes=None):
    res_and_steps = RES_AND_STEPS if res_and_steps is None else res_and_steps
    patch_sizes = PATCH_SIZES if patch_sizes is None else patch_sizes
    res = [tuple(r) for r, _ in res_and_steps]
    if len(patch_sizes) != len(res):
        raise ProbeRefused("one patch entry per level required")
    for i in range(len(res) - 1):
        for a in range(3):
            if res[i][a] % res[i + 1][a]:
                raise ProbeRefused(f"non-integer scale between levels {i} and {i + 1}")
    for lvl, p in enumerate(patch_sizes):
        if p is None:
            continue
        if any(p[a] > res[lvl][a] for a in range(3)):
            raise ProbeRefused(f"patch larger than grid at level {lvl}")
        if lvl + 1 < len(res):
            scale = [res[lvl][a] // res[lvl + 1][a] for a in range(3)]
            below = patch_sizes[lvl + 1] or list(res[lvl + 1])
            if any(p[a] > below[a] * scale[a] for a in range(3)):
                raise ProbeRefused(f"patch at level {lvl} exceeds the upsampled level below")
    if patch_sizes[-1] is not None:
        raise ProbeRefused("coarsest level must be unpatched in this probe")
    return res


def model_config():
    """Upstream train_prostate2.py merged config, restricted to keys this path reads."""
    return {
        "experiment.device": "cpu",
        "performance.compile": False,
        "performance.inplace_operations": True,       # upstream configs/default.py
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
        # ViTCA keys (upstream prostate model config); unused because model.vitca is False.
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
        "trainer.loss_weights": [1.0, 1.0],
    }


def phantom(np, shape):
    """Bright ellipsoid plus a tube on a dim noisy background (synthetic)."""
    rng = np.random.default_rng(SEED)
    h, w, d = shape
    ih, iw, idd = np.meshgrid(np.arange(h), np.arange(w), np.arange(d), indexing="ij")
    ell = (((ih - 0.45 * h) / (0.22 * h)) ** 2 + ((iw - 0.5 * w) / (0.18 * w)) ** 2
           + ((idd - 0.5 * d) / (0.3 * d)) ** 2) <= 1.0
    tube = (((ih - 0.75 * h) / (0.06 * h)) ** 2 + ((iw - 0.3 * w) / (0.06 * w)) ** 2) <= 1.0
    label = (ell | tube).astype(np.float32)
    image = np.where(label > 0, 0.8, 0.2).astype(np.float32)
    image = np.clip(image + rng.normal(0.0, 0.05, size=shape).astype(np.float32), 0.0, 1.0)
    return image, label


def dice(np, pred, ref):
    inter = float(np.logical_and(pred, ref).sum())
    total = float(pred.sum() + ref.sum())
    return 1.0 if total == 0 else 2.0 * inter / total


def classify_error(exc):
    """Safe, path-free failure category for the public evidence."""
    if isinstance(exc, StubUsed):
        return "stub-used"
    if isinstance(exc, ProbeRefused):
        return "guard"
    if isinstance(exc, MemoryError):
        return "memory"
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return "import"
    if isinstance(exc, (KeyError, TypeError, AttributeError, ValueError, AssertionError, EOFError)):
        return "upstream-contract"
    if isinstance(exc, RuntimeError):
        return "runtime"
    return "other"


def finite_or_reject(obj, path="record"):
    """Raise ValueError naming the field if any float is NaN or infinite."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"nonfinite value at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            finite_or_reject(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            finite_or_reject(v, f"{path}[{i}]")


def decide_outcome(record):
    """Predeclared rule; any stub touch or failed plumbing check is FAIL."""
    if record.get("stub_touches") or record.get("error_category"):
        return "FAIL"
    plumbing = ["config_keys_complete", "instantiated", "finite_training_output",
                "finite_forward_and_loss", "finite_nonzero_gradients_every_level",
                "optimizer_update", "finite_parameters_every_step", "final_budget"]
    if not all(record.get("checks", {}).get(c) is True for c in plumbing):
        return "FAIL"
    if record.get("steps_completed") != STEPS:
        return "FAIL"
    ratio, dice_end = record.get("loss_ratio"), record.get("dice_end")
    if ratio is not None and dice_end is not None and ratio <= PASS_LOSS_RATIO and dice_end >= PASS_DICE:
        return "PASS"
    return "PARTIAL"


def finalize_record(record):
    """Return the one record that is written, printed and used for the exit status.

    The outcome is decided here. A NaN or infinite value anywhere replaces the
    record with a minimal FAIL record.
    """
    record = dict(record)
    record["outcome"] = decide_outcome(record)
    try:
        finite_or_reject(record)
    except ValueError as e:
        record = {k: record.get(k) for k in ("probe", "schema", "upstream_commit",
                                             "bowelnca_commit", "steps_completed")}
        record.update({"outcome": "FAIL", "error_stage": "evidence",
                       "error_category": "nonfinite-evidence", "error_detail": str(e)})
    return record


def exit_status_for(record):
    if record.get("outcome") == "FAIL" and record.get("error_stage") == "preflight":
        return 3
    return {"PASS": 0, "PARTIAL": 1}.get(record.get("outcome"), 2)


def write_evidence(out, record):
    """Finalize, then write strict JSON exclusively (mode 0600). Returns the final record."""
    final = finalize_record(record)
    text = json.dumps(final, indent=1, sort_keys=True, allow_nan=False) + "\n"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return final


MAX_EVIDENCE_BYTES = 1 << 20
TIME_LIMIT_SECONDS = 30 * 60


def _reject_constant(name):
    raise ValueError(f"non-standard JSON constant {name}")


def verify_result(evidence_path, exit_status, termination, wall_seconds):
    """Supervisor-side final outcome; the probe's output is untrusted data.

    PASS needs exit status 0 and PARTIAL needs 1; the supervisor must report a
    normal exit within the time limit; the evidence must be a regular, bounded,
    strict-JSON file whose recorded outcome matches the predeclared rule applied
    to its own fields and whose peak memory is within the limit. Anything
    else, including missing or malformed evidence, is FAIL.
    """
    reasons = []
    if termination != "exited":
        reasons.append(f"external termination: {termination}")
    if not isinstance(wall_seconds, (int, float)) or not 0 <= wall_seconds <= TIME_LIMIT_SECONDS:
        reasons.append("wall time outside the limit")
    record = None
    try:
        st = os.lstat(evidence_path)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("evidence is not a regular file")
        if st.st_size > MAX_EVIDENCE_BYTES:
            raise ValueError("evidence is too large")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(evidence_path, flags)
        with os.fdopen(fd, "rb") as f:
            raw = f.read(MAX_EVIDENCE_BYTES + 1)
        if len(raw) > MAX_EVIDENCE_BYTES:
            raise ValueError("evidence is too large")
        record = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
        if not isinstance(record, dict):
            raise ValueError("evidence is not a JSON object")
    except (OSError, ValueError, UnicodeDecodeError) as e:
        reasons.append(f"evidence unusable: {type(e).__name__}")
        record = None
    claimed = record.get("outcome") if record else None
    if record is not None:
        if claimed not in ("PASS", "PARTIAL", "FAIL"):
            reasons.append("unknown outcome")
        elif claimed != "FAIL" and decide_outcome(record) != claimed:
            reasons.append("outcome does not follow from the recorded checks")
        rss = record.get("peak_rss_bytes")
        if claimed in ("PASS", "PARTIAL") and (not isinstance(rss, int) or not 0 < rss <= MAX_RSS_BYTES):
            reasons.append("peak memory missing or above the limit")
        if claimed in ("PASS", "PARTIAL") and exit_status != exit_status_for(record):
            reasons.append("exit status does not match the outcome")
    final = claimed if (not reasons and claimed in ("PASS", "PARTIAL", "FAIL")) else "FAIL"
    return {"final_outcome": final, "claimed_outcome": claimed, "exit_status": exit_status,
            "termination": termination, "reasons": reasons,
            "summary": public_summary(record) if record is not None else None}


SUMMARY_KEYS = ("steps_completed", "dice_start", "dice_end", "loss_first10_mean",
                "loss_last10_mean", "loss_ratio", "parameters", "seconds_per_step_median",
                "peak_rss_bytes", "wall_seconds", "threads", "cpu_count", "python",
                "error_stage", "error_type", "error_category", "harness_sha256",
                "lock_sha256", "upstream_commit", "bowelnca_commit", "model_class",
                "backbone_class")


def _plain(v):
    if isinstance(v, bool) or v is None:
        return True
    if isinstance(v, (int, float)):
        return math.isfinite(v)
    return isinstance(v, str) and len(v) <= 80 and re.fullmatch(r"[A-Za-z0-9 ._+:/-]*", v) is not None


def public_summary(record):
    """Whitelisted, plain fields only: untrusted evidence never reaches a log verbatim."""
    out = {k: record[k] for k in SUMMARY_KEYS if k in record and _plain(record[k])}
    checks = record.get("checks")
    if isinstance(checks, dict):
        out["checks"] = {k: v for k, v in checks.items()
                         if isinstance(k, str) and _plain(k) and isinstance(v, bool)}
    touches = record.get("stub_touches")
    if isinstance(touches, list):
        out["stub_touch_count"] = len(touches)
    return out


def verify_main(argv):
    ap = argparse.ArgumentParser(prog="octreenca_1b_cpu_probe.py verify")
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--exit-status", required=True, type=int)
    ap.add_argument("--termination", required=True)
    ap.add_argument("--wall-seconds", required=True, type=float)
    a = ap.parse_args(argv)
    result = verify_result(a.evidence, a.exit_status, a.termination, a.wall_seconds)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return {"PASS": 0, "PARTIAL": 1}.get(result["final_outcome"], 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", required=True, help="separate upstream checkout")
    ap.add_argument("--out", required=True, help="evidence JSON path outside both checkouts")
    ap.add_argument("--diag", required=True, help="private diagnostic file (never published)")
    ap.add_argument("--bowelnca-commit", required=True, help="reviewed BowelNCA commit")
    args = ap.parse_args()
    t0 = time.monotonic()
    here = os.path.dirname(os.path.realpath(__file__))
    repo_root = os.path.realpath(os.path.join(here, "..", ".."))
    lock_path = os.path.join(repo_root, "env", "reference", "requirements-octreenca-1b.lock")
    upstream = os.path.realpath(args.upstream)
    out = os.path.realpath(args.out)
    for root in (upstream, repo_root):
        if inside(out, root) or inside(args.diag, root):
            print("REFUSED: --out and --diag must be outside both checkouts", file=sys.stderr)
            return 3
    if os.path.exists(out):
        print("REFUSED: --out already exists", file=sys.stderr)
        return 3
    if not re.fullmatch(r"[0-9a-f]{40}", args.bowelnca_commit):
        print("REFUSED: --bowelnca-commit must be a full SHA", file=sys.stderr)
        return 3

    record = {
        "probe": "octreenca-1b-cpu", "schema": 2, "synthetic": True,
        "upstream_commit": UPSTREAM_COMMIT, "bowelnca_commit": args.bowelnca_commit,
        "seed": SEED, "steps_planned": STEPS, "lr": LR, "betas": list(BETAS),
        "res_and_steps": RES_AND_STEPS, "patch_sizes": PATCH_SIZES,
        "stubbed_modules": STUBBED_MODULES, "steps_completed": 0,
        "deviations": [
            "in-plane resolution reduced 4x (z, steps and level ratios unchanged)",
            "batch size 1, one synthetic phantom, no augmentation or data loader",
            "no learning-rate scheduler, EMA, checkpointing, logging or evaluation loop",
            "CPU only; the optional CUDA inference extension is not used",
            "CPython 3.11 instead of upstream's 3.10.14",
        ],
        "checks": {}, "outcome": "FAIL",
    }
    checks = record["checks"]
    stage = "preflight"

    def budget(where):
        if time.monotonic() - t0 > MAX_SECONDS:
            raise ProbeRefused(f"time budget exceeded at {where}")
        if peak_rss_bytes() > MAX_RSS_BYTES:
            raise ProbeRefused(f"memory budget exceeded at {where}")

    try:
        disable_interactive_input()
        if sys.version_info[:2] != EXPECTED_PYTHON:
            raise ProbeRefused("unexpected Python version")
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise ProbeRefused("Linux x86_64 required")
        if git(upstream, "rev-parse", "HEAD") != UPSTREAM_COMMIT:
            raise ProbeRefused("upstream checkout is not at the pinned commit")
        if git(upstream, "status", "--porcelain", "--untracked-files=all"):
            raise ProbeRefused("upstream checkout is modified or has untracked files")
        record["upstream_tree_clean"] = True
        record["harness_sha256"] = sha256_file(os.path.realpath(__file__))
        record["lock_sha256"] = sha256_file(lock_path)
        pins = lock_pins(lock_path)
        from importlib import metadata
        installed = {}
        for name in sorted(pins):
            try:
                installed[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                installed[name] = None
        record["installed_versions"] = installed
        if installed != pins:
            raise ProbeRefused("installed versions differ from the reviewed lock")
        if importlib.util.find_spec("nca_cuda3d") is not None:
            raise ProbeRefused("optional CUDA extension is present")
        required = required_config_keys(upstream)
        cfg = model_config()
        missing = missing_config_keys(cfg, required)
        record["config_keys_required"] = sorted(required)
        if missing:
            record["config_keys_missing"] = missing
            raise ProbeRefused("model_config lacks keys the upstream path reads")
        checks["config_keys_complete"] = True
        res = validate_hierarchy()
        record["python"] = platform.python_version()
        record["machine"] = platform.machine()

        stage = "import"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import numpy as np
        import torch
        if torch.__version__ != EXPECTED_TORCH:
            raise ProbeRefused("unexpected torch build")
        if torch.cuda.is_available():
            raise ProbeRefused("CUDA must not be visible")
        torch.set_num_threads(min(MAX_THREADS, os.cpu_count() or 1))
        record["threads"], record["cpu_count"] = torch.get_num_threads(), os.cpu_count()
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        install_stubs()           # only after numpy/torch, so their probes never see stubs
        sys.path.append(upstream)  # appended: never shadows stdlib or site-packages
        src_pkg = importlib.import_module("src")
        if not inside(os.path.dirname(src_pkg.__file__), upstream):
            raise ProbeRefused("'src' did not resolve to the upstream checkout")
        from src.models.Model_OctreeNCA_3d_patching2 import OctreeNCA3DPatch2
        from src.losses.WeightedLosses import WeightedLosses
        budget("import")

        stage = "instantiate"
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
            if tuple(logits.shape) != tuple(y.shape) or not bool(torch.isfinite(logits).all()):
                raise ProbeRefused("evaluation output has the wrong shape or is nonfinite")
            pred = (torch.sigmoid(logits) > 0.5).numpy()
            return dice(np, pred, lab[None, ..., None] > 0.5)

        stage = "evaluate-start"
        record["dice_start"] = evaluate()
        budget("evaluate-start")

        stage = "train"
        opt = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS)
        losses, step_seconds = [], []
        model.train()
        for step in range(1, STEPS + 1):
            ts = time.monotonic()
            opt.zero_grad()
            out_t = model(x.clone(), y.clone(), 1)
            logits, target = out_t["logits"], out_t["target"]
            if tuple(logits.shape) != tuple(target.shape):
                raise ProbeRefused(f"training logits/target shape mismatch at step {step}")
            if not (bool(torch.isfinite(logits).all()) and bool(torch.isfinite(target).all())):
                raise ProbeRefused(f"nonfinite training output at step {step}")
            if step == 1:
                checks["finite_training_output"] = True
            loss, _ = loss_f(**out_t)
            if not torch.is_tensor(loss) or not bool(torch.isfinite(loss)):
                raise ProbeRefused(f"nonfinite or missing loss at step {step}")
            loss.backward()
            if step == 1:
                checks["finite_forward_and_loss"] = True
                grads = []
                for lvl, nca in enumerate(model.backbone_ncas):
                    g = [p.grad for p in nca.parameters() if p.requires_grad]
                    if not g or any(t is None or not bool(torch.isfinite(t).all()) for t in g):
                        raise ProbeRefused(f"missing or nonfinite gradient at level {lvl}")
                    norm = float(torch.sqrt(sum((t.double() ** 2).sum() for t in g)))
                    if norm == 0.0:
                        raise ProbeRefused(f"zero gradient at level {lvl}")
                    grads.append(norm)
                record["grad_norms_step1"] = grads
                checks["finite_nonzero_gradients_every_level"] = True
                before = [p.detach().clone() for p in model.parameters()]
            opt.step()
            if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
                raise ProbeRefused(f"nonfinite parameters after step {step}")
            if step == 1:
                if all(torch.equal(a, b.detach()) for a, b in zip(before, model.parameters())):
                    raise ProbeRefused("optimizer step did not change the parameters")
                checks["optimizer_update"] = True
                del before
            losses.append(float(loss.detach()))
            step_seconds.append(time.monotonic() - ts)
            record["steps_completed"] = step
            budget(f"step {step}")
        checks["finite_parameters_every_step"] = True
        record["losses"] = losses
        record["seconds_per_step_median"] = sorted(step_seconds)[len(step_seconds) // 2]

        stage = "evaluate-end"
        record["dice_end"] = evaluate()
        first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
        record["loss_first10_mean"], record["loss_last10_mean"] = first, last
        record["loss_ratio"] = last / first if first > 0 else None
        stage = "final-budget"
        budget("final")
        checks["final_budget"] = True
    except BaseException as e:   # noqa: B902 - every failure is reported, nothing retried
        if isinstance(e, KeyboardInterrupt):
            raise
        record["error_stage"] = stage
        record["error_type"] = type(e).__name__
        record["error_category"] = classify_error(e)
        if isinstance(e, ProbeRefused):
            record["error_detail"] = str(e)   # fixed, path-free probe messages only
        try:
            fd = os.open(args.diag, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                traceback.print_exc(file=f)
        except OSError:
            pass
    record["stub_touches"] = sorted(set(STUB_TOUCHES))
    record["peak_rss_bytes"] = peak_rss_bytes()
    record["wall_seconds"] = time.monotonic() - t0
    final = write_evidence(out, record)
    print(json.dumps({k: final.get(k) for k in ("outcome", "steps_completed", "dice_start",
                      "dice_end", "loss_ratio", "error_stage", "error_category")},
                     allow_nan=False))
    return exit_status_for(final)


if __name__ == "__main__":
    if sys.argv[1:2] == ["verify"]:
        sys.exit(verify_main(sys.argv[2:]))
    sys.exit(main())
