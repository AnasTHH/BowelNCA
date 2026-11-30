"""Dependency-free checks of the Stage 1B-2 GPU validation harness helpers (issue #20).

The harness imports torch and upstream code only inside main(); these tests load
its helpers without either and never execute a stage.
"""

import importlib.util
import json
import os

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))


def _load():
    spec = importlib.util.spec_from_file_location(
        "octreenca_1b_gpu_validation", os.path.join(ROOT, "tests", "reference", "octreenca_1b_gpu_validation.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load()
GiB = 1024 ** 3


# --- cgroup memory limit (the CPU-probe lesson) -------------------------------------

def test_parse_proc_cgroup_v2_and_v1():
    assert G.parse_proc_cgroup("0::/system.slice/job.scope\n") == ("v2", "/system.slice/job.scope")
    v1 = "12:pids:/a\n4:cpu,cpuacct:/a\n9:memory:/slurm/uid_1/job_7\n"
    assert G.parse_proc_cgroup(v1) == ("v1", "/slurm/uid_1/job_7")
    with pytest.raises(ValueError):
        G.parse_proc_cgroup("4:cpu:/a\n")


def _reader(files):
    return lambda p: files.get(p)


def test_v2_limit_is_minimum_over_ancestors_and_needs_swap_zero():
    files = {"/sys/fs/cgroup/job/memory.max": str(8 * GiB),
             "/sys/fs/cgroup/memory.max": "max",
             "/sys/fs/cgroup/job/memory.current": str(900 * 1024 ** 2),
             "/sys/fs/cgroup/job/memory.swap.max": "0"}
    info = G.effective_memory_limit("v2", "/job", _reader(files))
    assert info["limit_bytes"] == 8 * GiB and info["swap_limited"] is True
    assert G.memory_limit_ok(info, swap_total_kb=1024) == []


def test_v1_parent_limit_applies():
    base = "/sys/fs/cgroup/memory"
    files = {base + "/slurm/job/memory.limit_in_bytes": str(9223372036854771712),
             base + "/slurm/memory.limit_in_bytes": str(6 * GiB),
             base + "/slurm/memory.memsw.limit_in_bytes": str(6 * GiB),
             base + "/slurm/job/memory.usage_in_bytes": str(700 * 1024 ** 2)}
    info = G.effective_memory_limit("v1", "/slurm/job", _reader(files))
    assert info["limit_bytes"] == 6 * GiB and info["swap_limited"] is True
    assert G.memory_limit_ok(info, swap_total_kb=0) == []


@pytest.mark.parametrize("info,swap_kb,needle", [
    ({"limit_bytes": None, "usage_bytes": 10 ** 9, "swap_limited": True}, 0, "no effective"),
    ({"limit_bytes": 16 * GiB, "usage_bytes": 10 ** 9, "swap_limited": True}, 0, "no effective"),
    ({"limit_bytes": 8 * GiB, "usage_bytes": 970 * 1024, "swap_limited": True}, 0, "does not observe"),
    ({"limit_bytes": 8 * GiB, "usage_bytes": None, "swap_limited": True}, 0, "does not observe"),
    ({"limit_bytes": 8 * GiB, "usage_bytes": 10 ** 9, "swap_limited": False}, 2048, "swap"),
])
def test_memory_limit_refusals(info, swap_kb, needle):
    assert any(needle in r for r in G.memory_limit_ok(info, swap_kb))


def test_memory_limit_without_swap_needs_no_swap_limit():
    info = {"limit_bytes": 8 * GiB, "usage_bytes": 10 ** 9, "swap_limited": False}
    assert G.memory_limit_ok(info, swap_total_kb=0) == []


# --- predeclared configuration -------------------------------------------------------

def test_g3_matches_upstream_shape_and_is_valid():
    assert G.G3_RES_AND_STEPS[0] == [[320, 320, 24], 10] and G.G3_RES_AND_STEPS[-1] == [[20, 20, 6], 20]
    assert G.G3_PATCH_SIZES == [[80, 80, 6], [80, 80, 6], None, None, None]
    assert (G.G3_BATCH, G.G3_STEPS, G.G3_WARMUP_STEPS) == (3, 50, 5)
    assert G.CPU.validate_hierarchy(G.G3_RES_AND_STEPS, G.G3_PATCH_SIZES)[0] == (320, 320, 24)
    cfg = G.g3_config("cuda:0")
    assert cfg["experiment.device"] == "cuda:0" and cfg["model.train.patch_sizes"] == G.G3_PATCH_SIZES
    assert cfg["model.channel_n"] == 16 and cfg["model.hidden_size"] == 64
    assert G.CPU.model_config()["model.octree.res_and_steps"] == G.CPU.RES_AND_STEPS   # G2 unchanged


def test_lock_pins_cu126():
    pins = G.CPU.lock_pins(os.path.join(ROOT, "env", "reference", G.LOCK_NAME))
    assert pins["torch"] == G.EXPECTED_TORCH
    assert (pins["numpy"], pins["scipy"], pins["einops"]) == ("1.24.4", "1.15.3", "0.8.1")
    assert pins["nvidia-cudnn-cu12"] and len(pins) == 32


def test_phantom_batch_members_differ_only_in_noise():
    a_img, a_lab = G.phantom_seeded(np, (40, 40, 12), 42)
    b_img, b_lab = G.phantom_seeded(np, (40, 40, 12), 43)
    assert np.array_equal(a_lab, b_lab) and not np.array_equal(a_img, b_img)
    cpu_img, cpu_lab = G.CPU.phantom(np, (40, 40, 12))
    assert np.array_equal(cpu_img, a_img) and np.array_equal(cpu_lab, a_lab)   # seed 42 == accepted


# --- timing ----------------------------------------------------------------------

def test_timing_excludes_predeclared_warmup():
    secs = [9.0, 8.0, 7.0, 6.0, 5.0] + [1.0, 2.0, 3.0]
    t = G.timing_summary(secs, warmup=5)
    assert t["steady_steps"] == 3 and t["median_seconds"] == 2.0 and t["total_seconds"] == sum(secs)
    assert G.timing_summary([1.0, 3.0], warmup=0)["median_seconds"] == 2.0
    assert G.timing_summary([1.0], warmup=5)["median_seconds"] is None


# --- one consistent outcome ---------------------------------------------------------

def _rec(g1="PASS", g2="PASS", g3="COMPLETE", **extra):
    r = {"g1": {"outcome": g1}}
    if g2:
        r["g2"] = {"outcome": g2}
    if g3:
        r["g3"] = {"outcome": g3}
    r.update(extra)
    return r


@pytest.mark.parametrize("rec,want", [
    (_rec(), "COMPLETE"),
    (_rec(g2="PARTIAL", g3=None), "STOPPED-PARTIAL"),
    (_rec(g2="PARTIAL", g3="COMPLETE"), "FAIL"),          # G3 must not run after PARTIAL
    (_rec(g2="FAIL", g3=None), "FAIL"),
    (_rec(g1="FAIL", g2=None, g3=None), "FAIL"),
    (_rec(g3="FAIL"), "FAIL"),
    (_rec(stub_touches=["x"]), "FAIL"),
    (_rec(error_category="cuda-oom"), "FAIL"),
])
def test_overall_outcome(rec, want):
    assert G.overall_outcome(rec) == want


@pytest.mark.parametrize("outcome,stage,code", [("COMPLETE", None, 0), ("STOPPED-PARTIAL", None, 1),
                                                ("FAIL", "g3", 2), ("FAIL", "preflight", 3)])
def test_exit_status_for(outcome, stage, code):
    assert G.exit_status_for({"outcome": outcome, "error_stage": stage}) == code


def test_write_and_verify_round_trip(tmp_path):
    out = tmp_path / "ev.json"
    final = G.write_evidence(str(out), dict(_rec(), outcome="FAIL"))   # stale outcome ignored
    assert final["outcome"] == "COMPLETE" and json.loads(out.read_text()) == final
    assert os.stat(out).st_mode & 0o777 == 0o600
    assert G.verify_result(str(out), 0)["final_outcome"] == "COMPLETE"
    assert G.verify_result(str(out), 1)["final_outcome"] == "FAIL"    # exit status mismatch


def test_nonfinite_evidence_becomes_fail(tmp_path):
    out = tmp_path / "ev.json"
    final = G.write_evidence(str(out), _rec(wall_seconds=float("inf")))
    assert final["outcome"] == "FAIL" and G.exit_status_for(final) == 2


@pytest.mark.parametrize("content", ['{"outcome": "COMPLETE"}', '{"outcome": "COMPLETE", "x": NaN}',
                                     "[]", "nope", ""])
def test_verify_rejects_unsupported_or_malformed(tmp_path, content):
    p = tmp_path / "ev.json"
    p.write_text(content)
    assert G.verify_result(str(p), 0)["final_outcome"] == "FAIL"


def test_verify_rejects_symlink_and_missing(tmp_path):
    real = tmp_path / "ev.json"
    G.write_evidence(str(real), _rec())
    link = tmp_path / "link.json"
    link.symlink_to(real)
    assert G.verify_result(str(link), 0)["final_outcome"] == "FAIL"
    assert G.verify_result(str(tmp_path / "none.json"), 0)["final_outcome"] == "FAIL"
