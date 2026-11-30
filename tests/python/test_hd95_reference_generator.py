"""Fail-closed regressions for the MONAI reference generator (D33, review F2).

Dependency-free: the generator module is loaded without MONAI (it imports
MONAI only inside ``generate``), and every check is exercised on copies of
the committed frozen record. No MONAI, torch or SciPy runs here.
"""

import copy
import importlib.util
import os

import pytest

import hd95_monai_reference_values as frozen

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))


def _load():
    spec = importlib.util.spec_from_file_location(
        "monai_hd95_reference", os.path.join(ROOT, "tests", "reference", "monai_hd95_reference.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load()
PINS = G.lock_pins()


def _compare(committed, regenerated=None):
    regenerated = copy.deepcopy(frozen.REFERENCE) if regenerated is None else regenerated
    try:
        digest = G.values_digest(committed)  # re-digest the tampered record self-consistently
    except ValueError:
        digest = "0" * 64  # a non-finite value cannot even be canonical JSON
    return G.compare_references(committed, digest, regenerated)


def test_committed_record_compares_equal_to_itself():
    assert G.compare_references(frozen.REFERENCE, frozen.VALUES_DIGEST, copy.deepcopy(frozen.REFERENCE)) == 27


def test_digest_mismatch_fails():
    with pytest.raises(G.ReferenceCheckError):
        G.compare_references(frozen.REFERENCE, "0" * 64, copy.deepcopy(frozen.REFERENCE))


def _mutated(fn):
    ref = copy.deepcopy(frozen.REFERENCE)
    fn(ref)
    return ref


MUTATIONS = {
    "truncated": lambda r: r["cases"].pop(),
    "extra_case": lambda r: r["cases"].append(copy.deepcopy(r["cases"][0])),
    "reordered": lambda r: r["cases"].reverse(),
    "duplicate_name": lambda r: r["cases"][1].update(name=r["cases"][0]["name"]),
    "mask_digest": lambda r: r["cases"][3].update(mask_digest="0" * 64),
    "compatibility": lambda r: r["cases"][-1].update(monai_compatible=True),
    "spacing": lambda r: r["cases"][2]["monai_spacing"].__setitem__(0, r["cases"][2]["monai_spacing"][0] * (1 + 1e-9)),
    "scalar": lambda r: r["cases"][5].update(monai_hd95=r["cases"][5]["monai_hd95"] + 1e-12),
    "nonfinite": lambda r: r["cases"][5].update(monai_hd95=float("inf")),
    "negative": lambda r: r["cases"][5].update(monai_hd95=-1.0),
    "extra_field": lambda r: r["cases"][0].update(note="x"),
    "recipe_digest": lambda r: r.update(recipe_digest="0" * 64),
    "recipe_version": lambda r: r.update(recipe_version="other"),
    "tolerance": lambda r: r.update(tolerance={"atol_mm": 1e-3, "rtol": 1e-2}),
    "monai_call": lambda r: r["monai_call"].update(directed=True),
    "python_patch": lambda r: r["environment"].update(python="3.11.0"),
    "package": lambda r: r["environment"]["packages"].update(torch="2.4.1+cpu"),
    "top_level_field": lambda r: r.update(extra=1),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_mutated_committed_record_fails_even_when_redigested(name):
    """A tampered or truncated record that was re-digested self-consistently is still rejected."""
    bad = _mutated(MUTATIONS[name])
    with pytest.raises(G.ReferenceCheckError):
        _compare(bad)                                            # tampered committed side
    with pytest.raises(G.ReferenceCheckError):
        _compare(copy.deepcopy(frozen.REFERENCE), regenerated=bad)  # tampered regenerated side


def test_spacing_rounding_allowance_is_tight():
    ok = _mutated(lambda r: r["cases"][2]["monai_spacing"].__setitem__(
        0, r["cases"][2]["monai_spacing"][0] * (1 + 1e-15)))
    assert _compare(ok) == 27


GOOD_ENV = copy.deepcopy(frozen.REFERENCE["environment"])


def test_recorded_environment_passes_the_gate():
    G.check_environment(GOOD_ENV, PINS)


@pytest.mark.parametrize("change", [
    {"python": "3.10.20"},
    {"python": "3.12.1"},
    {"implementation": "PyPy"},
    {"system": "Darwin"},
    {"machine": "aarch64"},
])
def test_wrong_interpreter_or_platform_is_refused(change):
    env = dict(GOOD_ENV, **change)
    with pytest.raises(G.ReferenceCheckError):
        G.check_environment(env, PINS)


@pytest.mark.parametrize("edit", ["missing", "extra", "wrong_torch", "wrong_monai"])
def test_wrong_installed_closure_is_refused(edit):
    env = copy.deepcopy(GOOD_ENV)
    pkgs = env["packages"]
    if edit == "missing":
        del pkgs["filelock"]
    elif edit == "extra":
        pkgs["packaging"] = "26.4"
    elif edit == "wrong_torch":
        pkgs["torch"] = "2.4.1+cpu"
    else:
        pkgs["monai"] = "1.3.2"
    with pytest.raises(G.ReferenceCheckError):
        G.check_environment(env, PINS)


def test_names_are_pep503_normalized():
    assert G.normalize("typing_extensions") == G.normalize("Typing.Extensions") == "typing-extensions"
    assert "typing-extensions" in PINS and "markupsafe" in PINS
