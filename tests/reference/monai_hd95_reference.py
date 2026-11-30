"""Generate the frozen MONAI HD95 reference values (D33, issue #15).

Run manually, only inside the isolated reference environment pinned by
``env/reference/requirements-hd95-reference.lock`` (CPython 3.11, Linux
x86_64). Never run in CI. This script does not import ``bowelnca``: masks
come from the frozen recipes in ``tests/python/hd95_reference_recipes.py``
and every value comes from MONAI.

It uses only tensors generated in memory: no file loading, no model or
bundle download, no checkpoint or pickle deserialization, no network and no
restricted data.

Fail-closed rules:

* Before generating, writing or checking, the running interpreter and the
  complete installed distribution set must match the approved environment:
  CPython 3.11, Linux x86_64, and exactly the packages and versions of the
  committed lock (plus ``pip`` itself). Otherwise nothing is generated or
  written.
* ``--check`` regenerates every value and requires **exact** equality with
  the committed file: same digest, metadata, environment record (including
  the Python patch version), case count, order and names, mask digests,
  compatibility flags, spacings (to a 1e-12 relative rounding allowance for
  libm differences) and every MONAI scalar bit for bit.

Usage, from the repository root::

    python -I tests/reference/monai_hd95_reference.py --check tests/python/hd95_monai_reference_values.py
    python -I tests/reference/monai_hd95_reference.py --write tests/python/hd95_monai_reference_values.py
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
RECIPES_PATH = os.path.join(HERE, os.pardir, "python", "hd95_reference_recipes.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("hd95_reference_recipes", RECIPES_PATH)

LOCK_PATH = os.path.join(HERE, os.pardir, os.pardir, "env", "reference", "requirements-hd95-reference.lock")

#: The approved interpreter and platform (owner approval, issue #15).
APPROVED_PYTHON_MINOR = "3.11"
APPROVED_IMPLEMENTATION = "CPython"
APPROVED_SYSTEM = "Linux"
APPROVED_MACHINE = "x86_64"
#: Installer tooling allowed besides the locked closure.
INSTALLER_ONLY = frozenset({"pip"})
SPACING_RTOL = 1e-12


class ReferenceCheckError(Exception):
    """The environment or the reference values do not match the approved record."""


def normalize(name):
    """PEP 503 normalized distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_pins(path=LOCK_PATH):
    """{normalized name: version} for every package in the hash-pinned lock."""
    pins = {}
    with open(path, encoding="ascii") as f:
        for line in f:
            m = re.match(r"^([A-Za-z0-9._-]+)==([^\s;\\]+)", line)
            if not m:
                m = re.match(r"^(torch) @ \S*/torch-([^-]+)-", line)
                if m:
                    pins["torch"] = m.group(2).replace("%2B", "+")
                continue
            pins[normalize(m.group(1))] = m.group(2)
    if not pins:
        raise ReferenceCheckError("no pins found in the reference lock")
    return pins


def environment_info():
    """Sanitized record of the running interpreter and every installed distribution."""
    packages = {}
    for dist in importlib.metadata.distributions():
        name = normalize(dist.metadata["Name"])
        if name in packages and packages[name] != dist.version:
            raise ReferenceCheckError("distribution %s is installed twice" % name)
        packages[name] = dist.version
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": {k: packages[k] for k in sorted(packages) if k not in INSTALLER_ONLY},
    }


def check_environment(info, pins):
    """Raise ``ReferenceCheckError`` unless ``info`` is the approved environment for ``pins``."""
    if info["implementation"] != APPROVED_IMPLEMENTATION:
        raise ReferenceCheckError("interpreter is %s, not CPython" % info["implementation"])
    if info["python"].rsplit(".", 1)[0] != APPROVED_PYTHON_MINOR:
        raise ReferenceCheckError("Python %s is not %s.x" % (info["python"], APPROVED_PYTHON_MINOR))
    if (info["system"], info["machine"]) != (APPROVED_SYSTEM, APPROVED_MACHINE):
        raise ReferenceCheckError("platform %s %s is not Linux x86_64" % (info["system"], info["machine"]))
    installed = info["packages"]
    missing = sorted(set(pins) - set(installed))
    extra = sorted(set(installed) - set(pins))
    wrong = sorted(k for k in set(pins) & set(installed) if installed[k] != pins[k])
    if missing or extra or wrong:
        raise ReferenceCheckError("installed packages differ from the lock (missing %s, extra %s, wrong version %s)"
                                  % (missing, extra, wrong))

#: The exact MONAI call (documented in docs/HD95_MONAI_REFERENCE.md).
MONAI_CALL = {
    "class": "monai.metrics.HausdorffDistanceMetric",
    "include_background": True,
    "distance_metric": "euclidean",
    "percentile": 95,
    "directed": False,
    "reduction": "none",
    "tensors": "y_pred, y: float32 {0, 1}, shape (1, 1, ni, nj, nk) = (batch, single scored channel, i, j, k)",
    "spacing": "affine column norms in array axis order (i, j, k), passed to __call__",
}


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def values_digest(reference):
    return hashlib.sha256(_canonical(reference).encode("ascii")).hexdigest()


def generate():
    import numpy as np
    import torch
    from monai.metrics import HausdorffDistanceMetric

    torch.set_num_threads(1)
    metric = HausdorffDistanceMetric(include_background=True, distance_metric="euclidean", percentile=95,
                                     directed=False, reduction="none")
    cases = []
    for recipe in R.RECIPES:
        p, r = R.masks(recipe)
        spacing = R.monai_spacing(recipe)
        yp = torch.from_numpy(p[None, None].astype(np.float32))
        yt = torch.from_numpy(r[None, None].astype(np.float32))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # MONAI-internal deprecation notices
            warnings.simplefilter("error", UserWarning)  # an empty-mask warning would mean a broken recipe
            out = metric(y_pred=yp, y=yt, spacing=spacing)
        metric.reset()
        value = float(out.reshape(-1)[0].item())
        if not math.isfinite(value) or tuple(out.shape) != (1, 1):
            raise SystemExit("MONAI returned %r for %s" % (out, recipe["name"]))
        cases.append({
            "name": recipe["name"],
            "mask_digest": R.mask_digest(recipe),
            "monai_spacing": spacing,
            "monai_compatible": R.monai_compatible(recipe),
            "monai_hd95": value,
        })
    return {
        "generator": "tests/reference/monai_hd95_reference.py",
        "recipe_version": R.RECIPE_VERSION,
        "recipe_digest": R.RECIPE_DIGEST,
        "tolerance": {"atol_mm": R.ATOL_MM, "rtol": R.RTOL},
        "monai_call": MONAI_CALL,
        "environment": environment_info(),
        "cases": cases,
    }


HEADER = '''"""GENERATED by tests/reference/monai_hd95_reference.py. Do not edit by hand.

Frozen MONAI HD95 values for the synthetic recipes in
``hd95_reference_recipes.py`` (D33, issue #15). ``test_hd95_monai_parity.py``
regenerates the masks, checks their digests and compares ``bowelnca.metrics``
with these values; CI verifies parity with this frozen fixture, not a live
MONAI run. See docs/HD95_MONAI_REFERENCE.md.
"""

'''


def write(path, reference):
    body = "REFERENCE = " + json.dumps(reference, indent=1, sort_keys=True, allow_nan=False)
    body = body.replace(": true", ": True").replace(": false", ": False").replace(": null", ": None")
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(HEADER + body + "\n\nVALUES_DIGEST = %r\n" % values_digest(reference))


def compare_references(frozen_reference, frozen_digest, regenerated):
    """Raise ``ReferenceCheckError`` unless the committed record equals the regenerated one.

    Dependency-free, so the normal test suite exercises it without MONAI.
    Returns the number of cases compared.
    """
    def fail(msg):
        raise ReferenceCheckError(msg)

    try:
        digest = values_digest(frozen_reference)
    except (TypeError, ValueError):  # non-finite or non-JSON content
        fail("committed values are not canonical JSON")
    if digest != frozen_digest:
        fail("committed values do not match their digest")
    if set(frozen_reference) != set(regenerated):
        fail("top-level fields differ")
    expected_meta = {
        "generator": "tests/reference/monai_hd95_reference.py",
        "recipe_version": R.RECIPE_VERSION,
        "recipe_digest": R.RECIPE_DIGEST,
        "tolerance": {"atol_mm": R.ATOL_MM, "rtol": R.RTOL},
        "monai_call": MONAI_CALL,
    }
    for key, value in expected_meta.items():
        if frozen_reference.get(key) != value or regenerated.get(key) != value:
            fail("metadata %r differs from the declared value" % key)
    if frozen_reference["environment"] != regenerated["environment"]:
        fail("environment record differs (interpreter or installed packages)")
    a, b = frozen_reference["cases"], regenerated["cases"]
    names = [r["name"] for r in R.RECIPES]
    if len(a) != len(names) or len(b) != len(names):
        fail("case count differs from the %d recipes" % len(names))
    for side in (a, b):
        if [c["name"] for c in side] != names or len({c["name"] for c in side}) != len(side):
            fail("case names, order or uniqueness differ from the recipes")
    for recipe, ca, cb in zip(R.RECIPES, a, b):
        if set(ca) != set(cb) or set(ca) != {"name", "mask_digest", "monai_spacing", "monai_compatible",
                                              "monai_hd95"}:
            fail("case fields differ at %s" % recipe["name"])
        digest = R.mask_digest(recipe)
        if not ca["mask_digest"] == cb["mask_digest"] == digest:
            fail("mask digest differs at %s" % recipe["name"])
        if not ca["monai_compatible"] is cb["monai_compatible"] is R.monai_compatible(recipe):
            fail("compatibility flag differs at %s" % recipe["name"])
        spacing = R.monai_spacing(recipe)
        for side in (ca, cb):
            if len(side["monai_spacing"]) != 3 or any(
                    abs(x - y) > SPACING_RTOL * abs(y) for x, y in zip(side["monai_spacing"], spacing)):
                fail("spacing differs at %s" % recipe["name"])
        for side in (ca, cb):
            v = side["monai_hd95"]
            if isinstance(v, bool) or not isinstance(v, float) or not math.isfinite(v) or v < 0.0:
                fail("MONAI value at %s is not a finite non-negative float" % recipe["name"])
        if ca["monai_hd95"] != cb["monai_hd95"]:
            fail("MONAI value differs at %s: committed %r, regenerated %r"
                 % (recipe["name"], ca["monai_hd95"], cb["monai_hd95"]))
    return len(a)


def check(path, reference):
    frozen = _load("hd95_monai_reference_values", path)
    n = compare_references(frozen.REFERENCE, frozen.VALUES_DIGEST, reference)
    print("| case | compatible | MONAI HD95 (mm) |")
    print("|---|---|---|")
    for c in reference["cases"]:
        print("| %s | %s | %.9f |" % (c["name"], c["monai_compatible"], c["monai_hd95"]))
    print("\nenvironment:", _canonical(reference["environment"]))
    print("PASS: %d cases regenerated bit for bit; metadata, environment and masks match" % n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", metavar="PATH")
    g.add_argument("--check", metavar="PATH")
    args = ap.parse_args(argv)
    try:
        check_environment(environment_info(), lock_pins())
    except ReferenceCheckError as exc:
        raise SystemExit("refusing to run outside the approved reference environment: %s" % exc)
    reference = generate()
    if args.write:
        write(args.write, reference)
        print("wrote %d cases, values digest %s" % (len(reference["cases"]), values_digest(reference)))
    else:
        try:
            check(args.check, reference)
        except ReferenceCheckError as exc:
            raise SystemExit("FAIL: %s" % exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
