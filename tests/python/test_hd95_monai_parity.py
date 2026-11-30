"""MONAI HD95 parity on frozen synthetic recipes (D33, issue #15).

CI verifies ``bowelnca.metrics`` against frozen MONAI scalars generated in
the isolated reference environment (``tests/reference/``); it does not run
MONAI. The masks are regenerated here from the recipe parameters and must
match the recorded digests, so the comparison is on identical inputs.
Tolerance is predeclared in ``hd95_reference_recipes`` (ATOL_MM, RTOL).
Shear is outside MONAI's spacing-only contract: that recipe is checked as a
documented limitation, never as a parity case. Empty-mask penalties are our
own policy (D33), so no recipe has an empty mask.
"""

import ast
import hashlib
import importlib.util
import json
import os
import re

import pytest

import hd95_monai_reference_values as frozen
import hd95_reference_recipes as rec
from bowelnca import inverse as inv
from bowelnca import metrics as met

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
REF = frozen.REFERENCE
CASES = {c["name"]: c for c in REF["cases"]}


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def test_frozen_values_match_their_digest_and_the_recipes():
    assert hashlib.sha256(_canonical(REF).encode("ascii")).hexdigest() == frozen.VALUES_DIGEST
    assert REF["recipe_version"] == rec.RECIPE_VERSION
    assert REF["recipe_digest"] == rec.RECIPE_DIGEST
    assert REF["tolerance"] == {"atol_mm": rec.ATOL_MM, "rtol": rec.RTOL}
    assert [c["name"] for c in REF["cases"]] == [r["name"] for r in rec.RECIPES]


def test_recipe_digest_is_pinned():
    """The recipe parameters are frozen; changing them needs regenerated MONAI values."""
    assert rec.RECIPE_DIGEST == "56afb5d8c7fa0b588b2fa4d40092d0abf782e7e19b9e7684c42073f3609ff143"


def test_monai_call_is_the_declared_one():
    call = REF["monai_call"]
    assert call["class"] == "monai.metrics.HausdorffDistanceMetric"
    assert (call["include_background"], call["distance_metric"], call["percentile"], call["directed"],
            call["reduction"]) == (True, "euclidean", 95, False, "none")


def _generator():
    spec = importlib.util.spec_from_file_location(
        "monai_hd95_reference", os.path.join(ROOT, "tests", "reference", "monai_hd95_reference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # standard library and the recipes only; MONAI is imported lazily
    return mod


def test_frozen_environment_is_the_full_locked_closure():
    """The frozen record names the approved interpreter and exactly the packages of the committed lock."""
    gen = _generator()
    env = REF["environment"]
    pins = gen.lock_pins()
    assert len(pins) == 13
    assert env["packages"] == pins
    assert {k: pins[k] for k in ("monai", "torch", "scipy", "numpy")} == {
        "monai": "1.6.1", "torch": "2.14.1+cpu", "scipy": "1.15.3", "numpy": "1.24.4"}
    gen.check_environment(env, pins)  # the recorded environment passes the generator's own gate
    assert env["python"].startswith("3.11.") and env["implementation"] == "CPython"
    assert (env["system"], env["machine"]) == ("Linux", "x86_64")


def test_lock_top_level_pins_match_the_input_file():
    pins = _generator().lock_pins()
    with open(os.path.join(ROOT, "env", "reference", "requirements-hd95-reference.in"), encoding="ascii") as f:
        text = f.read()
    for name in ("monai", "scipy", "numpy"):
        assert re.search(r"^%s==%s$" % (name, re.escape(pins[name])), text, re.M)
    assert "torch-%s-cp311-cp311-manylinux_2_28_x86_64.whl" % pins["torch"].replace("+", "%2B") in text


@pytest.mark.parametrize("recipe", rec.RECIPES, ids=lambda r: r["name"])
def test_regenerated_masks_match_and_are_non_empty(recipe):
    assert rec.mask_digest(recipe) == CASES[recipe["name"]]["mask_digest"]
    p, r = rec.masks(recipe)
    assert p.any() and r.any()
    # Rotated recipes build their affine with libm sin/cos, which may differ by an ulp between
    # platforms, so the recomputed column norms are compared to rounding, not bit for bit.
    assert rec.monai_spacing(recipe) == pytest.approx(CASES[recipe["name"]]["monai_spacing"], rel=1e-12, abs=0.0)


COMPATIBLE = [r for r in rec.RECIPES if rec.monai_compatible(r)]
INCOMPATIBLE = [r for r in rec.RECIPES if not rec.monai_compatible(r)]


def test_compatibility_split_is_by_orientation_kind():
    assert [r["name"] for r in INCOMPATIBLE] == ["sheared_limitation"]
    assert all(next(iter(r["orientation"])) in ("axis", "flip", "permutation", "rotation") for r in COMPATIBLE)
    assert all(CASES[r["name"]]["monai_compatible"] for r in COMPATIBLE)
    assert not any(CASES[r["name"]]["monai_compatible"] for r in INCOMPATIBLE)
    assert len(COMPATIBLE) == 26


def _bowelnca(recipe):
    p, r = rec.masks(recipe)
    h = met.hd95(p, r, inv.Grid(tuple(recipe["shape"]), rec.affine(recipe)))
    assert h.status == met.HD95_COMPUTED
    return h.value


@pytest.mark.parametrize("recipe", COMPATIBLE, ids=lambda r: r["name"])
def test_parity_with_monai_on_compatible_grids(recipe):
    expected = CASES[recipe["name"]]["monai_hd95"]
    got = _bowelnca(recipe)
    assert abs(got - expected) <= rec.ATOL_MM + rec.RTOL * abs(expected), (got, expected)


def test_shear_is_a_documented_limitation_not_a_parity_case():
    """On a sheared grid, spacing-only distances are wrong; the gap is recorded, not tolerated."""
    recipe = INCOMPATIBLE[0]
    got, spacing_only = _bowelnca(recipe), CASES[recipe["name"]]["monai_hd95"]
    assert abs(got - spacing_only) > 0.1  # about 0.40 mm on this recipe; see docs/HD95_MONAI_REFERENCE.md


@pytest.mark.parametrize("path", ["tests/reference/monai_hd95_reference.py", "tests/python/hd95_reference_recipes.py"])
def test_reference_side_does_not_import_bowelnca(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    assert not any(n == "bowelnca" or n.startswith("bowelnca.") for n in names)
