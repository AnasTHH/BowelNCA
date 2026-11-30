"""Dependency-free checks of the Stage 1B-2 GPU validation harness helpers (issue #20).

The harness imports torch and upstream code only inside main(); these tests load
its helpers without either and never execute a stage.
"""

import copy
import importlib.util
import json
import os
import subprocess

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


# --- cgroup memory evidence (the CPU-probe lesson) --------------------------------------

def test_parse_proc_cgroup_v2_and_v1():
    assert G.parse_proc_cgroup("0::/system.slice/job.scope\n") == ("v2", "/system.slice/job.scope")
    v1 = "12:pids:/a\n4:cpu,cpuacct:/a\n9:memory:/slurm/uid_1/job_7\n"
    assert G.parse_proc_cgroup(v1) == ("v1", "/slurm/uid_1/job_7")
    assert G.parse_proc_cgroup("4:memory:/job\n0::/\n") == ("v1", "/job")     # hybrid host
    with pytest.raises(ValueError):
        G.parse_proc_cgroup("4:cpu:/a\n")


MOUNT_V2 = "30 25 0:26 / /sys/fs/cgroup rw,nosuid shared:4 - cgroup2 cgroup2 rw,nsdelegate\n"
MOUNT_V1 = ("40 25 0:30 / /sys/fs/cgroup/cpu rw - cgroup cgroup rw,cpu,cpuacct\n"
            "41 25 0:31 /docker/abc /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n")


def test_mountinfo_finds_the_memory_hierarchy_and_fails_closed():
    assert G.parse_mountinfo(MOUNT_V2, "v2") == ("/", "/sys/fs/cgroup")
    assert G.parse_mountinfo(MOUNT_V1, "v1") == ("/docker/abc", "/sys/fs/cgroup/memory")
    for text, version in [("", "v2"), (MOUNT_V2, "v1"),
                          (MOUNT_V2 + MOUNT_V2.replace("/sys/fs/cgroup", "/other"), "v2")]:
        with pytest.raises(ValueError):
            G.parse_mountinfo(text, version)
    assert G.parse_mountinfo(MOUNT_V2.replace("/sys/fs/cgroup", "/a\\040b"), "v2")[1] == "/a b"


def test_cgroup_relative_to_mount_root():
    assert G.cgroup_relative("/job", "/") == "/job"
    assert G.cgroup_relative("/docker/abc/x", "/docker/abc") == "/x"
    assert G.cgroup_relative("/docker/abc", "/docker/abc") == "/"
    for cg, root in [("/other", "/docker/abc"), ("/docker/abcd", "/docker/abc"), ("/a/../b", "/")]:
        with pytest.raises(ValueError):
            G.cgroup_relative(cg, root)


def _reader(files):
    return lambda p: files.get(p)


def test_v2_limit_is_minimum_over_ancestors_and_needs_swap_zero():
    files = {"/sys/fs/cgroup/job/memory.max": str(8 * GiB), "/sys/fs/cgroup/memory.max": "max",
             "/sys/fs/cgroup/job/memory.swap.max": "0"}
    info = G.effective_memory_limit("v2", "/job", _reader(files), "/sys/fs/cgroup")
    assert info["limit_bytes"] == 8 * GiB and info["swap_limited"] is True
    assert info["dir"] == "/sys/fs/cgroup/job" and info["usage_file"].endswith("/job/memory.current")


def test_v1_parent_limit_and_memsw_apply():
    base = "/sys/fs/cgroup/memory"
    files = {base + "/job/memory.limit_in_bytes": str(9223372036854771712),
             base + "/memory.limit_in_bytes": str(6 * GiB),
             base + "/memory.memsw.limit_in_bytes": str(6 * GiB)}
    info = G.effective_memory_limit("v1", "/job", _reader(files), base)
    assert info["limit_bytes"] == 6 * GiB and info["swap_limited"] is True
    files[base + "/memory.memsw.limit_in_bytes"] = str(9223372036854771712)
    assert G.effective_memory_limit("v1", "/job", _reader(files), base)["swap_limited"] is False


def test_pid_membership():
    assert G.pid_in_procs("12\n345\n", 345) and not G.pid_in_procs("1234\n", 345)
    assert not G.pid_in_procs(None, 1)


def _mem(**kw):
    m = {"version": "v2", "limit_bytes": 8 * GiB, "swap_limited": True, "member": True,
         "touch_bytes": G.TOUCH_BYTES, "usage_before_bytes": 500 * 1024 ** 2,
         "usage_after_bytes": 500 * 1024 ** 2 + G.TOUCH_BYTES, "touch_delta_bytes": G.TOUCH_BYTES,
         "swap_total_kb": 0}
    m.update(kw)
    return m


def test_memory_limit_accepts_demonstrated_limit():
    assert G.memory_limit_ok(_mem(), 0) == []
    assert G.memory_limit_ok(_mem(swap_limited=False), 0) == []      # no swap at all


@pytest.mark.parametrize("kw,swap_kb,needle", [
    ({"limit_bytes": None}, 0, "no effective"),
    ({"limit_bytes": 16 * GiB}, 0, "no effective"),
    ({"member": False}, 0, "not a member"),
    ({"touch_delta_bytes": 64 * 1024 ** 2 - 1}, 0, "does not observe"),   # under half the touch
    ({"touch_delta_bytes": None}, 0, "does not observe"),
    ({"touch_bytes": 1}, 0, "does not observe"),
    ({"swap_limited": False}, 2048, "swap"),
    ({}, None, "swap state unknown"),
])
def test_memory_limit_refusals(kw, swap_kb, needle):
    assert any(needle in r for r in G.memory_limit_ok(_mem(**kw), swap_kb))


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

def test_median_is_proper():
    assert G.median([3.0, 1.0, 2.0]) == 2.0 and G.median([4.0, 1.0, 2.0, 3.0]) == 2.5
    assert G.median([]) is None


def test_timing_separates_all_and_steady_state():
    secs = [9.0, 8.0, 7.0, 6.0, 5.0] + [1.0, 2.0, 3.0, 4.0]
    t = G.timing_summary(secs, warmup=5)
    assert t == {"all_steps": 9, "all_total_seconds": 45.0, "warmup_steps": 5, "steady_steps": 4,
                 "steady_total_seconds": 10.0, "median_seconds": 2.5}
    assert G.timing_summary([1.0], warmup=5)["median_seconds"] is None


# --- substantiated outcome -------------------------------------------------------------

H = "a" * 64
FULL = G.G3_RES_AND_STEPS[0][0]


def _g2(outcome_losses=None):
    losses = outcome_losses or [1.0 - 0.009 * i for i in range(G.CPU.STEPS)]
    secs = [0.01 + 0.0001 * i for i in range(G.CPU.STEPS)]
    g2 = {"checks": {c: True for c in G.G2_CHECKS}, "steps_completed": G.CPU.STEPS, "losses": losses,
          "step_seconds": secs, "seconds_per_step_median": G.median(secs), "dice_start": 0.0,
          "dice_end": 0.9, "loss_ratio": G._loss_ratio(losses), "parameters": 17600,
          "cpu_memory_recheck": {"where": "g2 start", "limit_bytes": 8 * GiB, "member": True}}
    g2["outcome"] = G.CPU.decide_outcome(dict(g2, stub_touches=[]))
    return g2


def _g3():
    secs = [0.5] * 5 + [0.2 + 0.001 * i for i in range(45)]
    timed = [0.3, 0.1, 0.2]
    rc = {"limit_bytes": 8 * GiB, "member": True}
    return {"outcome": "COMPLETE", "checks": {c: True for c in G.G3_CHECKS}, "batch": 3,
            "steps_planned": 50, "warmup_steps_excluded": 5, "seed": 42,
            "res_and_steps": G.G3_RES_AND_STEPS, "patch_sizes": G.G3_PATCH_SIZES,
            "input_shape": [3] + FULL + [1], "steps_completed": 50, "losses": [1.0] * 50,
            "step_seconds": secs, "train_timing": G.timing_summary(secs), "parameters": 17600,
            "device_total_bytes": 24 * GiB, "device_free_bytes_at_start": 23 * GiB,
            "train_peak_allocated_bytes": 5 * GiB, "train_peak_reserved_bytes": 6 * GiB,
            "cpu_memory_recheck_start": dict(rc, where="g3 start"),
            "cpu_memory_recheck_after_training": dict(rc, where="g3 after training"),
            "inference": {"batch": 1, "shape": [1] + FULL + [1], "output_shape": [1] + FULL + [1],
                          "passes_completed": 4, "timed_seconds": timed, "median_seconds": 0.2,
                          "peak_allocated_bytes": GiB, "peak_reserved_bytes": 2 * GiB}}


def _complete():
    return {"probe": "octreenca-1b-gpu", "schema": 2, "upstream_commit": G.CPU.UPSTREAM_COMMIT,
            "bowelnca_commit": "b" * 40, "harness_sha256": H, "cpu_helpers_sha256": H, "lock_sha256": H,
            "checkout_verified": True, "stub_touches": [], "cpu_peak_rss_bytes": 3 * GiB,
            "wall_seconds": 900.0,
            "g1": {"outcome": "PASS", "torch": G.EXPECTED_TORCH, "torch_cuda": "12.6", "device_count": 1,
                   "device_total_bytes": 24 * GiB, "matmul_rel_err": 1e-6, "allocation_check": True,
                   "tf32_disabled": True, "cpu_memory": _mem()},
            "g2": _g2(), "g3": _g3()}


EXPECTED = {"bowelnca_commit": "b" * 40, "harness_sha256": H, "cpu_helpers_sha256": H, "lock_sha256": H}


def test_complete_record_is_substantiated():
    assert G.assess(_complete()) == ("COMPLETE", [])


def test_stopped_partial_needs_complete_g2_and_no_g3():
    r = _complete()
    del r["g3"]
    r["g2"] = _g2([1.0] * G.CPU.STEPS)                 # ratio 1.0: the accepted rule gives PARTIAL
    assert r["g2"]["outcome"] == "PARTIAL" and G.overall_outcome(r) == "STOPPED-PARTIAL"
    r["g3"] = _g3()
    assert G.overall_outcome(r) == "FAIL"              # G3 must not run after PARTIAL


def _set(path, value):
    def f(r):
        obj = r
        for k in path[:-1]:
            obj = obj[k]
        if value is DEL:
            del obj[path[-1]]
        else:
            obj[path[-1]] = value
    return f


DEL = object()


@pytest.mark.parametrize("mutate", [
    # bare labels without measurements (the round-1 finding)
    lambda r: r.update(g1={"outcome": "PASS"}, g2={"outcome": "PASS"}, g3={"outcome": "COMPLETE"}),
    _set(["g1", "matmul_rel_err"], 1e-3),
    _set(["g1", "cpu_memory", "member"], False),
    _set(["g1", "cpu_memory", "touch_delta_bytes"], 0),
    _set(["g1", "torch_cuda"], "13.0"),
    _set(["g1", "allocation_check"], DEL),
    _set(["g2", "outcome"], "PARTIAL"),                # contradicts the accepted rule
    _set(["g2", "steps_completed"], 99),
    _set(["g2", "losses"], [0.5] * 99),
    _set(["g2", "loss_ratio"], 0.01),                  # does not follow from the losses
    _set(["g2", "dice_end"], 1.5),
    _set(["g2", "checks", "optimizer_update"], False),
    _set(["g2", "seconds_per_step_median"], 99.0),
    _set(["g2", "cpu_memory_recheck", "limit_bytes"], 16 * GiB),
    _set(["g3", "steps_completed"], 49),
    _set(["g3", "losses"], [1.0] * 49),
    _set(["g3", "batch"], 2),
    _set(["g3", "patch_sizes"], [[40, 40, 6], [80, 80, 6], None, None, None]),
    _set(["g3", "checks", "inference_shape"], DEL),
    _set(["g3", "train_timing", "median_seconds"], 0.0001),
    _set(["g3", "train_peak_reserved_bytes"], 1),      # below allocated
    _set(["g3", "train_peak_allocated_bytes"], -1),
    _set(["g3", "train_peak_allocated_bytes"], True),  # wrong type
    _set(["g3", "inference", "output_shape"], [1, 160, 160, 12, 1]),
    _set(["g3", "inference", "passes_completed"], 3),
    _set(["g3", "inference", "timed_seconds"], [0.1, 0.2]),
    _set(["g3", "cpu_memory_recheck_after_training", "member"], False),
    _set(["g3", "inference"], "x"),
    _set(["g3"], []),
    _set(["g2"], None),
    _set(["checkout_verified"], False),
    _set(["upstream_commit"], "0" * 40),
    _set(["cpu_peak_rss_bytes"], 9 * GiB),
    _set(["wall_seconds"], 4000.0),
    _set(["stub_touches"], ["x"]),
    _set(["stub_touches"], DEL),
    _set(["error_category"], "cuda-oom"),
    _set(["error_stage"], "g3"),
])
def test_unsubstantiated_or_contradictory_records_fail(mutate):
    r = copy.deepcopy(_complete())
    mutate(r)
    assert G.overall_outcome(r) == "FAIL"


def test_malformed_structure_is_a_clean_fail():
    assert G.assess([]) == ("FAIL", ["record is not an object"])
    r = _complete()
    r["g1"]["cpu_memory"] = 5
    assert G.overall_outcome(r) == "FAIL"


@pytest.mark.parametrize("outcome,stage,code", [("COMPLETE", None, 0), ("STOPPED-PARTIAL", None, 1),
                                                ("FAIL", "g3", 2), ("FAIL", "preflight", 3)])
def test_exit_status_for(outcome, stage, code):
    assert G.exit_status_for({"outcome": outcome, "error_stage": stage}) == code
    assert G.exit_status_for("x") == 2


# --- evidence file and supervisor verify ----------------------------------------------

def _verify(path, rc=0, termination="exited", wall=1000.0, expected=EXPECTED):
    return G.verify_result(str(path), rc, termination, wall, expected)


def test_write_and_verify_round_trip(tmp_path):
    out = tmp_path / "ev.json"
    final = G.write_evidence(str(out), dict(_complete(), outcome="FAIL"))   # stale outcome ignored
    assert final["outcome"] == "COMPLETE" and json.loads(out.read_text()) == final
    assert os.stat(out).st_mode & 0o777 == 0o600
    assert _verify(out)["final_outcome"] == "COMPLETE"


def test_labels_without_measurements_never_verify(tmp_path):
    out = tmp_path / "ev.json"
    bare = dict(_complete(), g1={"outcome": "PASS"}, g2={"outcome": "PASS"}, g3={"outcome": "COMPLETE"})
    assert G.write_evidence(str(out), bare)["outcome"] == "FAIL"
    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps(dict(bare, outcome="COMPLETE")))
    assert _verify(forged)["final_outcome"] == "FAIL"


@pytest.mark.parametrize("kw", [{"rc": 1}, {"termination": "timeout"}, {"termination": "oom-kill"},
                                {"wall": 3601.0}, {"wall": float("nan")},
                                {"expected": dict(EXPECTED, bowelnca_commit="c" * 40)},
                                {"expected": dict(EXPECTED, lock_sha256="d" * 64)}, {"expected": None}])
def test_verify_needs_host_report_and_reviewed_identity(tmp_path, kw):
    out = tmp_path / "ev.json"
    G.write_evidence(str(out), _complete())
    assert _verify(out, **kw)["final_outcome"] == "FAIL"


def test_nonfinite_evidence_becomes_fail(tmp_path):
    out = tmp_path / "ev.json"
    final = G.write_evidence(str(out), dict(_complete(), wall_seconds=float("inf")))
    assert final["outcome"] == "FAIL" and G.exit_status_for(final) == 2


@pytest.mark.parametrize("content", ['{"outcome": "COMPLETE"}', '{"outcome": "COMPLETE", "x": NaN}',
                                     '{"outcome": "COMPLETE", "x": 1e999}', '{"outcome": "COMPLETE", "x": -1e400}',
                                     "[" * 100000, "[]", "nope", "", '{"outcome": ' + "1" * 5000 + "}"])
def test_verify_rejects_unsupported_or_malformed(tmp_path, content):
    p = tmp_path / "ev.json"
    p.write_text(content)
    assert _verify(p)["final_outcome"] == "FAIL"


def test_verify_rejects_exponent_overflow_in_a_complete_record(tmp_path):
    p = tmp_path / "ev.json"
    p.write_text(json.dumps(_complete()).replace('"wall_seconds": 900.0', '"wall_seconds": 9e999'))
    assert _verify(p)["final_outcome"] == "FAIL"


def test_verify_rejects_oversize_symlink_and_missing(tmp_path):
    real = tmp_path / "ev.json"
    G.write_evidence(str(real), _complete())
    link = tmp_path / "link.json"
    link.symlink_to(real)
    assert _verify(link)["final_outcome"] == "FAIL"
    assert _verify(tmp_path / "none.json")["final_outcome"] == "FAIL"
    big = tmp_path / "big.json"
    big.write_text('{"pad": "' + "x" * G.CPU.MAX_EVIDENCE_BYTES + '"}')
    assert _verify(big)["final_outcome"] == "FAIL"


# --- actual checkout identity ------------------------------------------------------------

def _git(d, *a):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(d), "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    return subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    _git(d, "init", "-q")
    (d / ".gitignore").write_text("ignored/\n")
    (d / "f.py").write_text("x = 1\n")
    _git(d, "add", ".")
    _git(d, "commit", "-qm", "c")
    return d, _git(d, "rev-parse", "HEAD")


def test_checkout_identity_clean(repo):
    d, head = repo
    assert G.checkout_problems(str(d), head, ("f.py",)) == []
    assert G.checkout_problems(str(d), "0" * 40) == ["HEAD is not the expected commit"]


@pytest.mark.parametrize("dirty", ["modified", "untracked", "ignored", "assume", "skip"])
def test_checkout_identity_refuses_overrides(repo, dirty):
    d, head = repo
    if dirty == "modified":
        (d / "f.py").write_text("x = 2\n")
    elif dirty == "untracked":
        (d / "g.py").write_text("")
    elif dirty == "ignored":
        (d / "ignored").mkdir()
        (d / "ignored" / "sitecustomize.py").write_text("")
    else:
        _git(d, "update-index", "--assume-unchanged" if dirty == "assume" else "--skip-worktree", "f.py")
        (d / "f.py").write_text("x = 3\n")
    assert G.checkout_problems(str(d), head, ("f.py",))
