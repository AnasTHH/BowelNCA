"""Dependency-free checks of the Stage 1B CPU probe harness (issue #20, review F1/F3).

The harness imports torch, numpy and the upstream checkout only inside main(),
so its helpers load here without any of them. No upstream code is read: the
config-key scan runs on a synthetic fake upstream tree. Nothing here executes
the probe.
"""

import copy
import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))


def _load():
    spec = importlib.util.spec_from_file_location(
        "octreenca_1b_cpu_probe", os.path.join(ROOT, "tests", "reference", "octreenca_1b_cpu_probe.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H = _load()


def _passing_record():
    checks = {c: True for c in ["config_keys_complete", "instantiated", "finite_training_output",
                                "finite_forward_and_loss", "finite_nonzero_gradients_every_level",
                                "optimizer_update", "finite_parameters_every_step", "final_budget"]}
    return {"checks": checks, "steps_completed": H.STEPS, "loss_ratio": 0.5, "dice_end": 0.8,
            "stub_touches": []}


# --- predeclared outcome ---------------------------------------------------------

def test_outcome_pass():
    assert H.decide_outcome(_passing_record()) == "PASS"


@pytest.mark.parametrize("ratio,dice_end", [(0.71, 0.9), (0.5, 0.49), (None, 0.9), (0.5, None)])
def test_outcome_partial_when_only_overfit_missed(ratio, dice_end):
    rec = _passing_record()
    rec.update(loss_ratio=ratio, dice_end=dice_end)
    assert H.decide_outcome(rec) == "PARTIAL"


def test_outcome_boundaries_are_inclusive():
    rec = _passing_record()
    rec.update(loss_ratio=H.PASS_LOSS_RATIO, dice_end=H.PASS_DICE)
    assert H.decide_outcome(rec) == "PASS"


@pytest.mark.parametrize("check", sorted(_passing_record()["checks"]))
def test_outcome_fail_on_any_missing_plumbing_check(check):
    rec = _passing_record()
    del rec["checks"][check]
    assert H.decide_outcome(rec) == "FAIL"
    rec["checks"][check] = False
    assert H.decide_outcome(rec) == "FAIL"


def test_outcome_fail_on_stub_touch_even_if_metrics_pass():
    rec = _passing_record()
    rec["stub_touches"] = ["matplotlib.pyplot.figure"]
    assert H.decide_outcome(rec) == "FAIL"


def test_outcome_fail_on_error_or_incomplete_steps():
    rec = _passing_record()
    rec["error_category"] = "runtime"
    assert H.decide_outcome(rec) == "FAIL"
    rec = _passing_record()
    rec["steps_completed"] = H.STEPS - 1
    assert H.decide_outcome(rec) == "FAIL"


# --- numerical guard and evidence -----------------------------------------------

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_finite_or_reject_names_the_field(bad):
    rec = {"losses": [0.5, bad], "nested": {"ok": 1.0}}
    with pytest.raises(ValueError, match=r"losses\[1\]"):
        H.finite_or_reject(rec)
    H.finite_or_reject({"losses": [0.5, 0.4], "n": 3, "s": "x", "none": None})


def test_write_evidence_replaces_nonfinite_record_with_fail(tmp_path):
    out = tmp_path / "evidence.json"
    rec = dict(_passing_record(), probe="octreenca-1b-cpu", schema=2, outcome="PASS",
               dice_end=float("nan"))
    H.write_evidence(str(out), rec)
    data = json.loads(out.read_text())
    assert data["outcome"] == "FAIL"
    assert data["error_category"] == "nonfinite-evidence"
    assert "dice_end" in data["error_detail"]
    assert os.stat(out).st_mode & 0o777 == 0o600


def test_write_evidence_never_overwrites(tmp_path):
    out = tmp_path / "evidence.json"
    H.write_evidence(str(out), {"outcome": "FAIL"})
    with pytest.raises(FileExistsError):
        H.write_evidence(str(out), {"outcome": "PASS"})


# --- failure classification ------------------------------------------------------

@pytest.mark.parametrize("exc,cat", [
    (H.StubUsed("x"), "stub-used"), (H.ProbeRefused("x"), "guard"), (MemoryError(), "memory"),
    (ModuleNotFoundError("x"), "import"), (KeyError("k"), "upstream-contract"),
    (EOFError(), "upstream-contract"), (RuntimeError("x"), "runtime"), (OSError("x"), "other"),
])
def test_classify_error(exc, cat):
    assert H.classify_error(exc) == cat


# --- config keys -----------------------------------------------------------------

def _fake_upstream(tmp_path, extra_key=None):
    """Synthetic files at the upstream paths; NOT upstream code."""
    keys = sorted(H.model_config())
    if extra_key:
        keys.append(extra_key)
    for i, rel in enumerate(H.CONFIG_READERS):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["def f(config):"]
        lines += ["    x = config[%r]" % k for k in keys[i::len(H.CONFIG_READERS)]]
        lines += ["    y = config['device']", "    z = config.get('ignored')", "    return config[name]"]
        path.write_text("\n".join(lines) + "\n")
    return str(tmp_path)


def test_model_config_covers_every_scanned_key(tmp_path):
    required = H.required_config_keys(_fake_upstream(tmp_path))
    assert "performance.inplace_operations" in required
    assert "device" not in required          # branch-only key is excluded
    assert H.missing_config_keys(H.model_config(), required) == []


def test_missing_config_key_is_reported(tmp_path):
    required = H.required_config_keys(_fake_upstream(tmp_path, extra_key="model.new_upstream_key"))
    assert H.missing_config_keys(H.model_config(), required) == ["model.new_upstream_key"]


def test_model_config_matches_recipe():
    cfg = H.model_config()
    assert cfg["experiment.device"] == "cpu"
    assert cfg["model.octree.res_and_steps"] == H.RES_AND_STEPS
    assert cfg["model.train.patch_sizes"] == H.PATCH_SIZES
    assert cfg["model.vitca"] is False
    assert cfg["trainer.loss_weights"] == [1.0, 1.0]
    assert (H.LR, H.BETAS, H.STEPS, H.SEED) == (0.0016, (0.9, 0.99), 100, 42)


# --- hierarchy -------------------------------------------------------------------

def test_recipe_hierarchy_is_valid():
    assert H.validate_hierarchy()[0] == (80, 80, 24)


@pytest.mark.parametrize("mutate,msg", [
    (lambda r, p: r.__setitem__(1, [[30, 40, 12], 10]), "non-integer scale"),
    (lambda r, p: p.__setitem__(0, [100, 20, 6]), "larger than grid"),
    (lambda r, p: p.__setitem__(0, [80, 80, 24]) or p.__setitem__(1, [10, 10, 6]), "upsampled level below"),
    (lambda r, p: p.__setitem__(4, [5, 5, 6]), "coarsest level"),
    (lambda r, p: p.pop(), "one patch entry"),
])
def test_invalid_hierarchy_refused(mutate, msg):
    res, patches = copy.deepcopy(H.RES_AND_STEPS), copy.deepcopy(H.PATCH_SIZES)
    mutate(res, patches)
    with pytest.raises(H.ProbeRefused, match=msg):
        H.validate_hierarchy(res, patches)


# --- stubs -----------------------------------------------------------------------

@pytest.fixture
def stubs():
    names = ["bowelnca_fake_viz", "bowelnca_fake_viz.sub"]
    H.STUB_TOUCHES.clear()
    H.install_stubs(names)
    yield names
    for n in names:
        sys.modules.pop(n, None)
    H.STUB_TOUCHES.clear()


def test_stub_metadata_and_introspection(stubs):
    import bowelnca_fake_viz.sub as sub          # package-style import works
    assert sub is sys.modules["bowelnca_fake_viz.sub"]
    mod = sys.modules["bowelnca_fake_viz"]
    assert mod.__spec__.name == "bowelnca_fake_viz" and mod.__path__ == []
    assert importlib.util.find_spec("bowelnca_fake_viz") is not None
    assert not hasattr(mod, "__version__")       # dunder lookups are AttributeError, not use
    assert H.STUB_TOUCHES == []


@pytest.mark.parametrize("use", [lambda m: m.figure(), lambda m: list(m.thing), lambda m: m.x[0],
                                 lambda m: bool(m.flag)])
def test_stub_use_raises_and_is_recorded(stubs, use):
    with pytest.raises(H.StubUsed):
        use(sys.modules["bowelnca_fake_viz.sub"])
    assert H.STUB_TOUCHES and H.STUB_TOUCHES[0].startswith("bowelnca_fake_viz.sub.")


def test_stub_refuses_already_imported_module():
    with pytest.raises(H.ProbeRefused):
        H.install_stubs(["json"])


# --- lock parsing and input --------------------------------------------------------

def test_lock_pins_match_reviewed_lock():
    pins = H.lock_pins(os.path.join(ROOT, "env", "reference", "requirements-octreenca-1b.lock"))
    assert pins["torch"] == H.EXPECTED_TORCH
    assert pins["numpy"] == "1.24.4" and pins["scipy"] == "1.15.3" and pins["einops"] == "0.8.1"
    assert len(pins) == 13


def test_interactive_input_is_refused(monkeypatch):
    import builtins
    monkeypatch.setattr(builtins, "input", builtins.input)
    monkeypatch.setattr(sys, "stdin", sys.stdin)
    H.disable_interactive_input()
    with pytest.raises(EOFError):
        input("continue? ")
    sys.stdin.close()
