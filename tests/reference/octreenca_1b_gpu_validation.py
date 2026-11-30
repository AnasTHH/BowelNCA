#!/usr/bin/env python3
"""Stage 1B-2 synthetic GPU validation of the licensed upstream OctreeNCA (issue #20, D18).

Run ONCE, only in the owner-authorized G1 to G3 session described in
docs/STAGE_1B_GPU_VALIDATION.md, inside a host-enforced bound (scheduler job
or disposable VM/container) that supplies the hard wall-time limit, the CPU
memory limit and no network after setup. The checks here are cooperative,
except G1's memory check, which reads the limit the process actually runs
under. Not part of pytest's testpaths, the dev lock or CI (its helpers are
tested, without torch, by tests/python/test_octreenca_gpu_validation.py).

Stages, predeclared and run in order; each failure stops the session:
  G1  environment: before any CUDA work, an effective CPU memory limit
      <= 8 GiB on this process's own memory cgroup (membership checked, and
      its accounting must see a bounded touched allocation), swap absent or
      limited; then pinned versions, CUDA device, an independent FP32 matmul
      and an allocation check. The limit is rechecked during G2 and G3.
  G2  the accepted CPU recipe (reduced phantom, seed 42, FP32, 100 steps) on
      CUDA under the unchanged PASS rule. PARTIAL or FAIL stops the session.
  G3  fresh model, upstream full-size hierarchy and patches, batch 3, 50
      updates: completion, finiteness and cost only (no learning criterion).
Exit status: 0 all stages complete (G2 PASS, G3 COMPLETE); 1 stopped after a
G2 PARTIAL; 2 FAIL; 3 preflight refusal.

Preflight verifies the actual identity of both checkouts (HEAD, clean tree
including ignored files, no hidden index flags). Every claimed stage result
is substantiated by its own recorded fields (assess), both here and in the
supervisor's `verify`, which also compares the reviewed identities.

A result is synthetic fit-and-cost evidence only: not a reproduction, not
bowel feasibility, and no basis for extrapolating real-data training cost.
"""
import argparse
import importlib.util
import json
import math
import os
import platform
import random
import re
import resource
import shutil
import stat
import subprocess
import sys
import time
import traceback

if __name__ == "__main__":
    sys.dont_write_bytecode = True   # the checkouts must stay clean, including ignored files

HERE = os.path.dirname(os.path.realpath(__file__))


def _load_cpu_probe():
    spec = importlib.util.spec_from_file_location(
        "octreenca_1b_cpu_probe", os.path.join(HERE, "octreenca_1b_cpu_probe.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CPU = _load_cpu_probe()   # accepted helpers: stubs, config, phantom, hierarchy, guards

EXPECTED_TORCH = "2.14.1+cu126"
LOCK_NAME = "requirements-octreenca-1b-cu126.lock"
SEED = CPU.SEED
MAX_CPU_MEMORY_BYTES = 8 * 1024 ** 3
EXPECTED_TORCH_CUDA = "12.6"
TOUCH_BYTES = 128 * 1024 ** 2                  # bounded CPU allocation the cgroup must account
TOUCH_MIN_FRACTION = 0.5                       # of TOUCH_BYTES, seen as a usage increase
DEADLINE_SECONDS = 50 * 60                     # cooperative; the host enforces 60 min
HOST_LIMIT_SECONDS = 60 * 60                   # host-enforced session bound
G3_RES_AND_STEPS = [[[320, 320, 24], 10], [[160, 160, 12], 10], [[80, 80, 6], 10],
                    [[40, 40, 6], 10], [[20, 20, 6], 20]]        # upstream train_prostate2.py
G3_PATCH_SIZES = [[80, 80, 6], [80, 80, 6], None, None, None]    # upstream train_prostate2.py
G3_BATCH = 3                                                     # upstream train_prostate2.py
G3_STEPS = 50
G3_WARMUP_STEPS = 5          # excluded from steady-state timing (predeclared)
INFERENCE_BATCH = 1
INFERENCE_WARMUP = 1
INFERENCE_TIMED = 3
MATMUL_N = 1024
MATMUL_MAX_REL_ERR = 1e-4    # FP32 with TF32 disabled, against a float64 CPU reference
ALLOC_BYTES = 256 * 1024 ** 2


class StageStop(Exception):
    """A predeclared stop condition; never retried."""


class StopAfterG2(Exception):
    """G2 ended PARTIAL or FAIL without an error: the session stops before G3."""


# --- pure helpers (tested without torch) -------------------------------------------

def parse_proc_cgroup(text):
    """Return ('v1', path) when a v1 hierarchy holds the memory controller (also on hybrid
    hosts, where the unified line has no memory controller), else ('v2', path)."""
    v1 = v2 = None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hid, controllers, path = parts
        if hid == "0" and controllers == "":
            v2 = ("v2", path)
        elif "memory" in controllers.split(","):
            v1 = ("v1", path)
    if v1 or v2:
        return v1 or v2
    raise ValueError("no memory cgroup found for this process")


def _unescape_mount(field):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


def parse_mountinfo(text, version):
    """(root, mount point) of the one hierarchy holding this process's memory controller.

    Fails closed (ValueError) when there is no such mount or several different ones.
    """
    found = set()
    for line in text.splitlines():
        left, sep, right = line.partition(" - ")
        f, r = left.split(), right.split()
        if not sep or len(f) < 5 or len(r) < 3:
            continue
        root, point, fstype, opts = _unescape_mount(f[3]), _unescape_mount(f[4]), r[0], r[2].split(",")
        if (version == "v2" and fstype == "cgroup2") or (
                version == "v1" and fstype == "cgroup" and "memory" in opts):
            found.add((root, point))
    if len(found) != 1:
        raise ValueError(f"expected one {version} memory cgroup mount, found {len(found)}")
    return found.pop()


def cgroup_relative(cg_path, mount_root):
    """The process cgroup relative to the mounted part of the hierarchy (fail closed)."""
    cg, root = "/" + cg_path.strip("/"), "/" + mount_root.strip("/")
    if ".." in cg.split("/") or ".." in root.split("/"):
        raise ValueError("unexpected '..' in a cgroup path")
    if root == "/":
        return cg
    if cg == root or cg.startswith(root + "/"):
        return cg[len(root):] or "/"
    raise ValueError("process cgroup is outside the mounted hierarchy")


def _ancestors(path):
    path = "/" + path.strip("/")
    out = []
    while True:
        out.append(path)
        if path == "/":
            return out
        path = os.path.dirname(path)


def _int_or_none(v):
    return int(v) if v is not None and re.fullmatch(r"[0-9]+", v) else None


def effective_memory_limit(version, rel_path, read, mount_point):
    """Minimum memory limit over the cgroup and its visible ancestors, and swap control.

    `read(file)` returns the file's stripped text or None if it does not exist.
    Returns dict(version, limit_bytes, swap_limited, dir, usage_file); `dir` is
    the process's own cgroup directory and never goes into the evidence.
    """
    limits, memsw = [], []
    swap_zero = False
    for p in _ancestors(rel_path):
        base = os.path.join(mount_point, p.lstrip("/"))
        if version == "v2":
            v = read(os.path.join(base, "memory.max"))
            if v and v != "max":
                limits.append(int(v))
            if read(os.path.join(base, "memory.swap.max")) == "0":
                swap_zero = True
        else:
            v = _int_or_none(read(os.path.join(base, "memory.limit_in_bytes")))
            if v is not None and v < (1 << 62):
                limits.append(v)
            ms = _int_or_none(read(os.path.join(base, "memory.memsw.limit_in_bytes")))
            if ms is not None and ms < (1 << 62):
                memsw.append(ms)
    limit = min(limits) if limits else None
    if version == "v2":
        swap_limited = swap_zero
    else:   # memory+swap together bounded at or below the memory limit
        swap_limited = bool(memsw) and limit is not None and min(memsw) <= limit
    own = os.path.join(mount_point, rel_path.lstrip("/"))
    return {"version": version, "limit_bytes": limit, "swap_limited": swap_limited, "dir": own,
            "usage_file": os.path.join(own, "memory.current" if version == "v2" else "memory.usage_in_bytes")}


def pid_in_procs(text, pid):
    return str(pid) in (text or "").split()


def memory_limit_ok(info, swap_total_kb, max_bytes=MAX_CPU_MEMORY_BYTES):
    """G1 rule: an effective limit <= max_bytes, this process is a member of the
    limiting cgroup and its accounting saw this process's own bounded touched
    allocation, and swap is absent or limited."""
    reasons = []
    limit = info.get("limit_bytes")
    if not _is_int(limit, 1, max_bytes):
        reasons.append("no effective cgroup memory limit at or below 8 GiB")
    if info.get("member") is not True:
        reasons.append("process is not a member of the accounted cgroup")
    touch, delta = info.get("touch_bytes"), info.get("touch_delta_bytes")
    if touch != TOUCH_BYTES or not _is_int(delta, int(TOUCH_BYTES * TOUCH_MIN_FRACTION)):
        reasons.append("cgroup accounting does not observe this process")
    if not _is_int(swap_total_kb, 0):
        reasons.append("swap state unknown")
    elif swap_total_kb != 0 and info.get("swap_limited") is not True:
        reasons.append("swap is present and not limited")
    return reasons


def recheck_ok(rec, limit):
    """During-training recheck: still a member, same effective limit."""
    return isinstance(rec, dict) and rec.get("member") is True and _is_int(limit, 1) \
        and rec.get("limit_bytes") == limit


def median(values):
    s = sorted(values)
    if not s:
        return None
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def timing_summary(step_seconds, warmup=G3_WARMUP_STEPS):
    """Instrumented per-step times (including the per-step guards): all steps, and the
    steady-state steps after the predeclared warm-up, with their median."""
    steady = list(step_seconds[warmup:])
    return {"all_steps": len(step_seconds), "all_total_seconds": sum(step_seconds),
            "warmup_steps": min(warmup, len(step_seconds)), "steady_steps": len(steady),
            "steady_total_seconds": sum(steady), "median_seconds": median(steady)}


# --- outcome: every claimed stage result must be substantiated by its own fields ----

def _is_num(v, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return False
    return (lo is None or v >= lo) and (hi is None or v <= hi)


def _is_int(v, lo=None, hi=None):
    return isinstance(v, int) and not isinstance(v, bool) and _is_num(v, lo, hi)


def _nums(v, n, lo=0.0):
    return isinstance(v, list) and len(v) == n and all(_is_num(x, lo) for x in v)


def _close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return _is_num(a) and _is_num(b) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


G2_CHECKS = ("config_keys_complete", "instantiated", "finite_training_output",
             "finite_forward_and_loss", "finite_nonzero_gradients_every_level",
             "optimizer_update", "finite_parameters_every_step", "final_budget")
G3_CHECKS = G2_CHECKS + ("memory_limit_rechecked", "inference_shape", "inference_finite")


def g1_problems(g1):
    if not isinstance(g1, dict):
        return ["g1 missing"]
    p = []
    if g1.get("outcome") != "PASS":
        p.append("g1 not PASS")
    if g1.get("torch") != EXPECTED_TORCH or g1.get("torch_cuda") != EXPECTED_TORCH_CUDA:
        p.append("g1 torch build")
    if not _is_int(g1.get("device_count"), 1) or not _is_int(g1.get("device_total_bytes"), 1):
        p.append("g1 device facts")
    if not _is_num(g1.get("matmul_rel_err"), 0.0, MATMUL_MAX_REL_ERR):
        p.append("g1 matmul check")
    if g1.get("allocation_check") is not True or g1.get("tf32_disabled") is not True:
        p.append("g1 allocation or TF32 check")
    mem = g1.get("cpu_memory")
    if not isinstance(mem, dict):
        p.append("g1 memory evidence missing")
    else:
        p += ["g1 " + r for r in memory_limit_ok(mem, mem.get("swap_total_kb"))]
    return p


def g2_problems(g2, stub_touches, limit):
    """G2 must carry a complete finite record and its outcome must be the accepted CPU rule's."""
    if not isinstance(g2, dict):
        return ["g2 missing"]
    p = []
    losses = g2.get("losses")
    if not _nums(losses, CPU.STEPS) or g2.get("steps_completed") != CPU.STEPS:
        p.append("g2 incomplete steps or losses")
    elif not _close(g2.get("loss_ratio"), _loss_ratio(losses)):
        p.append("g2 loss ratio does not follow from the losses")
    if not _nums(g2.get("step_seconds"), CPU.STEPS):
        p.append("g2 step times")
    elif not _close(g2.get("seconds_per_step_median"), median(g2["step_seconds"])):
        p.append("g2 median does not follow from the step times")
    if not _is_num(g2.get("dice_start"), 0.0, 1.0) or not _is_num(g2.get("dice_end"), 0.0, 1.0):
        p.append("g2 dice")
    checks = g2.get("checks")
    if not isinstance(checks, dict) or any(checks.get(c) is not True for c in G2_CHECKS):
        p.append("g2 checks")
    if not recheck_ok(g2.get("cpu_memory_recheck"), limit):
        p.append("g2 memory recheck")
    if g2.get("outcome") not in ("PASS", "PARTIAL") or \
            g2.get("outcome") != CPU.decide_outcome(dict(g2, stub_touches=stub_touches)):
        p.append("g2 outcome does not follow the accepted rule")
    return p


def _loss_ratio(losses):
    first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
    return last / first if first > 0 else None


def g3_problems(g3, limit):
    if not isinstance(g3, dict):
        return ["g3 missing"]
    p = []
    if g3.get("outcome") != "COMPLETE":
        p.append("g3 not COMPLETE")
    if (g3.get("batch"), g3.get("steps_planned"), g3.get("warmup_steps_excluded"), g3.get("seed")) != \
            (G3_BATCH, G3_STEPS, G3_WARMUP_STEPS, SEED) or g3.get("res_and_steps") != G3_RES_AND_STEPS \
            or g3.get("patch_sizes") != G3_PATCH_SIZES:
        p.append("g3 configuration differs from the predeclared one")
    if g3.get("input_shape") != [G3_BATCH] + G3_RES_AND_STEPS[0][0] + [1]:
        p.append("g3 input shape")
    if g3.get("steps_completed") != G3_STEPS or not _nums(g3.get("losses"), G3_STEPS):
        p.append("g3 incomplete steps or losses")
    secs = g3.get("step_seconds")
    if not _nums(secs, G3_STEPS):
        p.append("g3 step times")
    else:
        want, got = timing_summary(secs), g3.get("train_timing")
        if not isinstance(got, dict) or set(got) != set(want) or not all(_close(got[k], want[k]) for k in want):
            p.append("g3 timing does not follow from the step times")
    checks = g3.get("checks")
    if not isinstance(checks, dict) or any(checks.get(c) is not True for c in G3_CHECKS):
        p.append("g3 checks")
    if not _is_int(g3.get("parameters"), 1):
        p.append("g3 parameters")
    total = g3.get("device_total_bytes")
    alloc, res = g3.get("train_peak_allocated_bytes"), g3.get("train_peak_reserved_bytes")
    if not _is_int(total, 1) or not _is_int(g3.get("device_free_bytes_at_start"), 0, total) \
            or not _is_int(alloc, 1) or not _is_int(res, alloc, total):
        p.append("g3 device memory")
    for key in ("cpu_memory_recheck_start", "cpu_memory_recheck_after_training"):
        if not recheck_ok(g3.get(key), limit):
            p.append(f"g3 {key}")
    inf = g3.get("inference")
    full = [INFERENCE_BATCH] + G3_RES_AND_STEPS[0][0] + [1]
    if not isinstance(inf, dict):
        p.append("g3 inference missing")
    else:
        if inf.get("shape") != full or inf.get("output_shape") != full:
            p.append("g3 inference shape")
        if inf.get("passes_completed") != INFERENCE_WARMUP + INFERENCE_TIMED \
                or not _nums(inf.get("timed_seconds"), INFERENCE_TIMED) \
                or not _close(inf.get("median_seconds"), median(inf["timed_seconds"])):
            p.append("g3 inference passes or timing")
        ia, ir = inf.get("peak_allocated_bytes"), inf.get("peak_reserved_bytes")
        if not _is_int(ia, 1) or not _is_int(ir, ia, total if _is_int(total, 1) else None):
            p.append("g3 inference memory")
    return p


def assess(record):
    """(outcome, reasons): COMPLETE only with substantiated G1, a G2 PASS under the accepted
    rule and a substantiated G3; STOPPED-PARTIAL only with substantiated G1, a complete G2
    PARTIAL and no G3. Anything else, including malformed structure, is FAIL."""
    try:
        if not isinstance(record, dict):
            return "FAIL", ["record is not an object"]
        if record.get("error_category") is not None or record.get("error_stage") is not None:
            return "FAIL", ["error recorded"]
        touches = record.get("stub_touches")
        p = [] if touches == [] else ["stub touches missing or nonempty"]
        if record.get("upstream_commit") != CPU.UPSTREAM_COMMIT:
            p.append("upstream commit")
        if not re.fullmatch(r"[0-9a-f]{40}", str(record.get("bowelnca_commit"))):
            p.append("bowelnca commit")
        for k in ("harness_sha256", "cpu_helpers_sha256", "lock_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", str(record.get(k))):
                p.append(k)
        if record.get("checkout_verified") is not True:
            p.append("checkout identity not verified")
        if not _is_int(record.get("cpu_peak_rss_bytes"), 1, MAX_CPU_MEMORY_BYTES):
            p.append("cpu peak memory missing or above the limit")
        if not _is_num(record.get("wall_seconds"), 0.0, HOST_LIMIT_SECONDS):
            p.append("wall time missing or above the limit")
        g1 = record.get("g1")
        p += g1_problems(g1)
        limit = g1.get("cpu_memory", {}).get("limit_bytes") if isinstance(g1, dict) and \
            isinstance(g1.get("cpu_memory"), dict) else None
        g2 = record.get("g2")
        p += g2_problems(g2, touches, limit)
        if p:
            return "FAIL", p
        if g2["outcome"] == "PARTIAL":
            return ("STOPPED-PARTIAL", []) if "g3" not in record else ("FAIL", ["g3 ran after a G2 PARTIAL"])
        p = g3_problems(record.get("g3"), limit)
        return ("FAIL", p) if p else ("COMPLETE", [])
    except (TypeError, ValueError, AttributeError, KeyError, IndexError, RecursionError) as e:
        return "FAIL", [f"malformed record: {type(e).__name__}"]


def overall_outcome(record):
    return assess(record)[0]


def exit_status_for(record):
    if not isinstance(record, dict):
        return 2
    if record.get("error_stage") == "preflight":
        return 3
    return {"COMPLETE": 0, "STOPPED-PARTIAL": 1}.get(record.get("outcome"), 2)


def finalize_record(record):
    record = dict(record)
    record["outcome"], record["assessment"] = assess(record)
    try:
        CPU.finite_or_reject(record)
    except ValueError as e:
        record = {k: record.get(k) for k in ("probe", "schema", "upstream_commit", "bowelnca_commit")}
        record.update({"outcome": "FAIL", "error_stage": "evidence",
                       "error_category": "nonfinite-evidence", "error_detail": str(e)})
    return record


def write_evidence(out, record):
    final = finalize_record(record)
    text = json.dumps(final, indent=1, sort_keys=True, allow_nan=False) + "\n"
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return final


def _strict_float(text):
    v = float(text)
    if not math.isfinite(v):     # e.g. 1e999 overflows to inf
        raise ValueError("nonfinite number")
    return v


def read_evidence(evidence_path):
    """Bounded regular file, no symlink, strict finite JSON object."""
    st = os.lstat(evidence_path)
    if not stat.S_ISREG(st.st_mode) or st.st_size > CPU.MAX_EVIDENCE_BYTES:
        raise ValueError("evidence is not a bounded regular file")
    fd = os.open(evidence_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as f:
        raw = f.read(CPU.MAX_EVIDENCE_BYTES + 1)
    if len(raw) > CPU.MAX_EVIDENCE_BYTES:
        raise ValueError("evidence is too large")
    record = json.loads(raw.decode("utf-8"), parse_constant=CPU._reject_constant,
                        parse_float=_strict_float)
    if not isinstance(record, dict):
        raise ValueError("evidence is not a JSON object")
    return record


EXPECTED_KEYS = ("bowelnca_commit", "harness_sha256", "cpu_helpers_sha256", "lock_sha256")


def verify_result(evidence_path, exit_status, termination, wall_seconds, expected):
    """Supervisor check on untrusted evidence.

    `expected` holds the reviewed identities (EXPECTED_KEYS) that the supervisor
    computed itself; `termination` and `wall_seconds` are the host's own report.
    Any reason makes the final outcome FAIL.
    """
    reasons, record = [], None
    if termination != "exited":
        reasons.append(f"process did not exit normally: {str(termination)[:40]}")
    if not _is_num(wall_seconds, 0.0, HOST_LIMIT_SECONDS):
        reasons.append("host wall time outside the limit")
    try:
        record = read_evidence(evidence_path)
    except (OSError, ValueError, UnicodeDecodeError, RecursionError) as e:
        reasons.append(f"evidence unusable: {type(e).__name__}")
    claimed = record.get("outcome") if record is not None else None
    if record is not None:
        outcome, why = assess(record)
        if claimed not in ("COMPLETE", "STOPPED-PARTIAL", "FAIL"):
            reasons.append("unknown outcome")
        elif claimed != outcome:
            reasons.append("outcome is not substantiated by the recorded stages")
            reasons += why[:20]
        if exit_status != exit_status_for(record):
            reasons.append("exit status does not match the outcome")
        for k in EXPECTED_KEYS:
            if not isinstance(expected, dict) or record.get(k) != expected.get(k):
                reasons.append(f"{k} differs from the reviewed expectation")
    final = claimed if not reasons and claimed in ("COMPLETE", "STOPPED-PARTIAL", "FAIL") else "FAIL"
    return {"final_outcome": final, "claimed_outcome": claimed if isinstance(claimed, str) else None,
            "exit_status": exit_status, "termination": str(termination)[:40], "reasons": reasons}


def phantom_seeded(np, shape, seed):
    """The accepted CPU phantom geometry with a given noise seed (batch members differ)."""
    rng = np.random.default_rng(seed)
    h, w, d = shape
    ih, iw, idd = np.meshgrid(np.arange(h), np.arange(w), np.arange(d), indexing="ij")
    ell = (((ih - 0.45 * h) / (0.22 * h)) ** 2 + ((iw - 0.5 * w) / (0.18 * w)) ** 2
           + ((idd - 0.5 * d) / (0.3 * d)) ** 2) <= 1.0
    tube = (((ih - 0.75 * h) / (0.06 * h)) ** 2 + ((iw - 0.3 * w) / (0.06 * w)) ** 2) <= 1.0
    label = (ell | tube).astype(np.float32)
    image = np.where(label > 0, 0.8, 0.2).astype(np.float32)
    image = np.clip(image + rng.normal(0.0, 0.05, size=shape).astype(np.float32), 0.0, 1.0)
    return image, label


def g3_config(device):
    cfg = CPU.model_config()
    cfg.update({"experiment.device": device,
                "model.octree.res_and_steps": G3_RES_AND_STEPS,
                "model.train.patch_sizes": G3_PATCH_SIZES})
    return cfg


# --- torch-dependent stages ---------------------------------------------------------

def _read(path):
    try:
        with open(path, encoding="ascii") as f:
            return f.read().strip()
    except OSError:
        return None


def _driver_version():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, check=True,
                             stdin=subprocess.DEVNULL).stdout.strip().splitlines()
        return out[0].strip() if out and re.fullmatch(r"[0-9.]+", out[0].strip()) else None
    except (OSError, subprocess.SubprocessError):
        return None


def checkout_problems(root, commit, tracked=()):
    """Actual identity of a checkout: HEAD, clean including ignored files, no hidden
    index flags, and each named tracked file byte-identical to its HEAD blob."""
    if CPU.git(root, "rev-parse", "HEAD") != commit:
        return ["HEAD is not the expected commit"]
    p = []
    if CPU.git(root, "status", "--porcelain", "--untracked-files=all", "--ignored"):
        p.append("modified, untracked or ignored files present")
    flags = CPU.git(root, "ls-files", "-v")
    if any(line[:1].islower() or line[:1] == "S" for line in flags.splitlines()):
        p.append("assume-unchanged or skip-worktree entries present")
    for rel in tracked:
        blob = CPU.git(root, "rev-parse", f"HEAD:{rel}")
        if CPU.git(root, "hash-object", "--no-filters", "--", rel) != blob:
            p.append(f"{rel} differs from HEAD")
    return p


def cpu_memory_evidence(touch):
    """This process's memory cgroup: effective limit, swap control, membership and,
    with `touch`, the usage increase caused by a bounded touched CPU allocation."""
    version, cg = parse_proc_cgroup(_read("/proc/self/cgroup") or "")
    root, point = parse_mountinfo(_read("/proc/self/mountinfo") or "", version)
    info = effective_memory_limit(version, cgroup_relative(cg, root), _read, point)
    own, usage_file = info.pop("dir"), info.pop("usage_file")
    info["member"] = pid_in_procs(_read(os.path.join(own, "cgroup.procs")), os.getpid())
    if touch:
        before = _int_or_none(_read(usage_file))
        buf = bytearray(TOUCH_BYTES)
        buf[::4096] = b"\x01" * len(range(0, TOUCH_BYTES, 4096))   # touch every page
        after = _int_or_none(_read(usage_file))
        del buf
        info.update({"touch_bytes": TOUCH_BYTES, "usage_before_bytes": before,
                     "usage_after_bytes": after,
                     "touch_delta_bytes": after - before if None not in (before, after) else None})
    return info


def train_steps(torch, model, loss_f, x, y, steps, rec, prefix, budget, sync):
    """Every step: finite outputs, loss and parameters; step 1: gradients per level and update.

    Progress (losses, instrumented step times, steps completed) is written into
    `rec` as it happens, so a handled stop still records what was completed.
    """
    checks = rec["checks"]
    rec["losses"], rec["step_seconds"], rec["steps_completed"] = [], [], 0
    opt = torch.optim.Adam(model.parameters(), lr=CPU.LR, betas=CPU.BETAS)
    model.train()
    before = None
    for step in range(1, steps + 1):
        sync()
        ts = time.monotonic()
        opt.zero_grad()
        out_t = model(x.clone(), y.clone(), 1)
        logits, target = out_t["logits"], out_t["target"]
        if tuple(logits.shape) != tuple(target.shape):
            raise StageStop(f"{prefix}: logits/target shape mismatch at step {step}")
        if not (bool(torch.isfinite(logits).all()) and bool(torch.isfinite(target).all())):
            raise StageStop(f"{prefix}: nonfinite training output at step {step}")
        loss, _ = loss_f(**out_t)
        if not torch.is_tensor(loss) or not bool(torch.isfinite(loss)):
            raise StageStop(f"{prefix}: nonfinite or missing loss at step {step}")
        loss.backward()
        if step == 1:
            for lvl, nca in enumerate(model.backbone_ncas):
                g = [p.grad for p in nca.parameters() if p.requires_grad]
                if not g or any(t is None or not bool(torch.isfinite(t).all()) for t in g):
                    raise StageStop(f"{prefix}: missing or nonfinite gradient at level {lvl}")
                if float(torch.sqrt(sum((t.double() ** 2).sum() for t in g))) == 0.0:
                    raise StageStop(f"{prefix}: zero gradient at level {lvl}")
            checks["finite_nonzero_gradients_every_level"] = True
            before = [p.detach().clone() for p in model.parameters()]
        opt.step()
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise StageStop(f"{prefix}: nonfinite parameters after step {step}")
        if step == 1:
            if all(torch.equal(a, b.detach()) for a, b in zip(before, model.parameters())):
                raise StageStop(f"{prefix}: optimizer step did not change the parameters")
            checks["optimizer_update"] = True
            checks["finite_training_output"] = True
            checks["finite_forward_and_loss"] = True
            before = None
        sync()
        rec["step_seconds"].append(time.monotonic() - ts)
        rec["losses"].append(float(loss.detach()))
        rec["steps_completed"] = step
        budget(f"{prefix} step {step}")
    checks["finite_parameters_every_step"] = True
    del opt


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--diag", required=True)
    ap.add_argument("--bowelnca-commit", required=True,
                    help="the reviewed commit; the checkout's actual HEAD must equal it")
    args = ap.parse_args()
    t0 = time.monotonic()
    repo_root = os.path.realpath(os.path.join(HERE, "..", ".."))
    lock_path = os.path.join(repo_root, "env", "reference", LOCK_NAME)
    upstream, out = os.path.realpath(args.upstream), os.path.realpath(args.out)
    for root in (upstream, repo_root):
        if CPU.inside(out, root) or CPU.inside(args.diag, root):
            print("REFUSED: --out and --diag must be outside both checkouts", file=sys.stderr)
            return 3
    if os.path.exists(out) or not re.fullmatch(r"[0-9a-f]{40}", args.bowelnca_commit):
        print("REFUSED: --out exists or --bowelnca-commit is not a full SHA", file=sys.stderr)
        return 3

    record = {"probe": "octreenca-1b-gpu", "schema": 2, "synthetic": True,
              "upstream_commit": CPU.UPSTREAM_COMMIT, "bowelnca_commit": None,
              "checkout_verified": False, "seed": SEED, "precision": "fp32 (TF32 disabled)",
              "deviations": ["synthetic phantoms only; no dataset, augmentation or data loader",
                             "no learning-rate scheduler, EMA, checkpointing, logging or evaluation loop",
                             "optional CUDA inference extension not used",
                             "CPython 3.11 instead of upstream's 3.10.14",
                             "Python, NumPy and torch RNGs reset to seed 42 before G2 and again before G3",
                             "step times are instrumented: they include the per-step guards"],
              "g1": {}, "outcome": "FAIL"}
    stage = "preflight"

    def budget(where):
        if time.monotonic() - t0 > DEADLINE_SECONDS:
            raise StageStop(f"deadline reached at {where}")

    def recheck(where):
        rec = cpu_memory_evidence(touch=False)
        rec = {"where": where, "limit_bytes": rec["limit_bytes"], "member": rec["member"]}
        if not recheck_ok(rec, record["g1"]["cpu_memory"]["limit_bytes"]):
            raise StageStop(f"CPU memory limit no longer applies at {where}")
        return rec

    try:
        CPU.disable_interactive_input()
        if sys.version_info[:2] != CPU.EXPECTED_PYTHON or platform.machine() != "x86_64":
            raise CPU.ProbeRefused("CPython 3.11 on x86_64 required")
        harness_rel = os.path.relpath(os.path.realpath(__file__), repo_root)
        cpu_rel = os.path.join("tests", "reference", "octreenca_1b_cpu_probe.py")
        lock_rel = os.path.join("env", "reference", LOCK_NAME)
        if harness_rel != os.path.join("tests", "reference", "octreenca_1b_gpu_validation.py"):
            raise CPU.ProbeRefused("harness is not run from its place in the checkout")
        problems = checkout_problems(repo_root, args.bowelnca_commit, (harness_rel, cpu_rel, lock_rel))
        if problems:
            record["checkout_problems"] = problems
            raise CPU.ProbeRefused("BowelNCA checkout is not the reviewed, clean commit")
        problems = checkout_problems(upstream, CPU.UPSTREAM_COMMIT)
        if problems:
            record["upstream_problems"] = problems
            raise CPU.ProbeRefused("upstream checkout is not the pinned, clean commit")
        record["bowelnca_commit"] = CPU.git(repo_root, "rev-parse", "HEAD")
        record["harness_sha256"] = CPU.sha256_file(os.path.join(repo_root, harness_rel))
        record["cpu_helpers_sha256"] = CPU.sha256_file(os.path.join(repo_root, cpu_rel))
        record["lock_sha256"] = CPU.sha256_file(lock_path)
        record["checkout_verified"] = True
        pins = CPU.lock_pins(lock_path)
        from importlib import metadata
        installed = {}
        for name in sorted(pins):
            try:
                installed[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                installed[name] = None
        if installed != pins:
            raise CPU.ProbeRefused("installed versions differ from the reviewed lock")
        if importlib.util.find_spec("nca_cuda3d") is not None:
            raise CPU.ProbeRefused("optional CUDA extension is present")
        required = CPU.required_config_keys(upstream)
        missing = CPU.missing_config_keys(CPU.model_config(), required) + \
            CPU.missing_config_keys(g3_config("cuda:0"), required)
        if missing:
            record["config_keys_missing"] = sorted(set(missing))
            raise CPU.ProbeRefused("model_config lacks keys the upstream path reads")
        CPU.validate_hierarchy()
        CPU.validate_hierarchy(G3_RES_AND_STEPS, G3_PATCH_SIZES)

        # ---- G1: environment; CPU memory proof before any CUDA work ----
        stage = "g1"
        g1 = record["g1"]
        swap_kb = int(re.search(r"SwapTotal:\s+(\d+)", _read("/proc/meminfo") or "SwapTotal: 1").group(1))
        g1["cpu_memory"] = dict(cpu_memory_evidence(touch=True), swap_total_kb=swap_kb)
        problems = memory_limit_ok(g1["cpu_memory"], swap_kb)
        if problems:
            g1["cpu_memory_problems"] = problems
            raise StageStop("effective CPU memory limit not demonstrated")
        import numpy as np
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        g1["tf32_disabled"] = not (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32)
        if torch.__version__ != EXPECTED_TORCH:
            raise StageStop("unexpected torch build")
        if not torch.cuda.is_available():
            raise StageStop("CUDA is not available")
        dev = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(dev)
        g1.update({"python": platform.python_version(), "torch": torch.__version__,
                   "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                   "driver": _driver_version(), "device_name": props.name,
                   "device_capability": f"{props.major}.{props.minor}",
                   "device_total_bytes": int(props.total_memory),
                   "device_count": torch.cuda.device_count(), "cpu_count": os.cpu_count()})
        torch.manual_seed(SEED)
        a = torch.randn(MATMUL_N, MATMUL_N, dtype=torch.float32)
        b = torch.randn(MATMUL_N, MATMUL_N, dtype=torch.float32)
        ref = a.double() @ b.double()
        got = (a.to(dev) @ b.to(dev)).double().cpu()
        rel = float((got - ref).norm() / ref.norm())
        g1["matmul_rel_err"] = rel
        if not rel <= MATMUL_MAX_REL_ERR:
            raise StageStop("FP32 matmul check failed")
        buf = torch.ones(ALLOC_BYTES // 4, dtype=torch.float32, device=dev)
        if float(buf.sum()) != float(ALLOC_BYTES // 4):
            raise StageStop("allocation check failed")
        g1["allocation_check"] = True
        a = b = ref = got = buf = None
        torch.cuda.empty_cache()
        if not g1["tf32_disabled"]:
            raise StageStop("TF32 could not be disabled")
        g1["outcome"] = "PASS"
        budget("g1")

        CPU.install_stubs()
        sys.path.append(upstream)
        src_pkg = importlib.import_module("src")
        if not CPU.inside(os.path.dirname(src_pkg.__file__), upstream):
            raise CPU.ProbeRefused("'src' did not resolve to the upstream checkout")
        from src.models.Model_OctreeNCA_3d_patching2 import OctreeNCA3DPatch2
        from src.losses.WeightedLosses import WeightedLosses

        def sync():
            torch.cuda.synchronize(dev)

        def reseed():
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)

        # ---- G2: accepted reduced recipe on CUDA ----
        stage = "g2"
        g2 = record["g2"] = {"checks": {}}
        g2["cpu_memory_recheck"] = recheck("g2 start")
        reseed()
        cfg = CPU.model_config()
        cfg["experiment.device"] = "cuda:0"
        g2["checks"]["config_keys_complete"] = True        # checked in preflight
        model = OctreeNCA3DPatch2(cfg).to(dev)
        loss_f = WeightedLosses(cfg)
        g2["parameters"] = int(sum(p.numel() for p in model.parameters()))
        g2["checks"]["instantiated"] = True
        img, lab = CPU.phantom(np, CPU.RES_AND_STEPS[0][0])
        x = torch.from_numpy(img)[None, ..., None].to(dev)
        y = torch.from_numpy(lab)[None, ..., None].to(dev)

        def evaluate():
            model.eval()
            with torch.no_grad():
                logits = model(x.clone())["logits"]
            model.train()
            if tuple(logits.shape) != tuple(y.shape) or not bool(torch.isfinite(logits).all()):
                raise StageStop("g2: evaluation output has the wrong shape or is nonfinite")
            return CPU.dice(np, (torch.sigmoid(logits) > 0.5).cpu().numpy(), lab[None, ..., None] > 0.5)

        g2["dice_start"] = evaluate()
        train_steps(torch, model, loss_f, x, y, CPU.STEPS, g2, "g2", budget, sync)
        g2["seconds_per_step_median"] = median(g2["step_seconds"])
        g2["dice_end"] = evaluate()
        g2["loss_ratio"] = _loss_ratio(g2["losses"])
        budget("g2 final evaluation")
        g2["checks"]["final_budget"] = True
        g2["outcome"] = CPU.decide_outcome(dict(g2, stub_touches=CPU.STUB_TOUCHES))
        model = loss_f = x = y = None      # release G2 allocations before G3
        torch.cuda.empty_cache()
        if g2["outcome"] != "PASS":
            record["stop_reason"] = f"G2 {g2['outcome']}: session stops before G3"
            raise StopAfterG2()

        # ---- G3: full-size fit-and-cost, fresh model ----
        stage = "g3"
        g3 = record["g3"] = {"checks": {}, "batch": G3_BATCH, "steps_planned": G3_STEPS,
                             "res_and_steps": G3_RES_AND_STEPS, "patch_sizes": G3_PATCH_SIZES,
                             "warmup_steps_excluded": G3_WARMUP_STEPS, "seed": SEED}
        g3["cpu_memory_recheck_start"] = recheck("g3 start")
        reseed()
        torch.cuda.reset_peak_memory_stats(dev)
        free_b, total_b = torch.cuda.mem_get_info(dev)
        g3["device_free_bytes_at_start"], g3["device_total_bytes"] = int(free_b), int(total_b)
        cfg3 = g3_config("cuda:0")
        g3["checks"]["config_keys_complete"] = True        # checked in preflight
        model = OctreeNCA3DPatch2(cfg3).to(dev)
        loss_f = WeightedLosses(cfg3)
        g3["parameters"] = int(sum(p.numel() for p in model.parameters()))
        g3["checks"]["instantiated"] = True
        shape = G3_RES_AND_STEPS[0][0]
        pairs = [phantom_seeded(np, shape, SEED + i) for i in range(G3_BATCH)]
        x = torch.from_numpy(np.stack([p[0] for p in pairs]))[..., None].to(dev)
        y = torch.from_numpy(np.stack([p[1] for p in pairs]))[..., None].to(dev)
        g3["input_shape"] = list(x.shape)
        train_steps(torch, model, loss_f, x, y, G3_STEPS, g3, "g3", budget, sync)
        g3["train_timing"] = timing_summary(g3["step_seconds"])
        g3["train_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(dev))
        g3["train_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(dev))
        g3["cpu_memory_recheck_after_training"] = recheck("g3 after training")
        g3["checks"]["memory_limit_rechecked"] = True
        x = y = pairs = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        img, _ = phantom_seeded(np, shape, SEED)
        xi = torch.from_numpy(img)[None, ..., None].to(dev)
        full = [INFERENCE_BATCH] + list(shape) + [1]
        inf = g3["inference"] = {"batch": INFERENCE_BATCH, "shape": list(xi.shape), "mode": "eval, no_grad",
                                 "warmup_passes": INFERENCE_WARMUP, "timed_passes": INFERENCE_TIMED,
                                 "passes_completed": 0, "timed_seconds": []}
        model.eval()
        with torch.no_grad():
            for i in range(INFERENCE_WARMUP + INFERENCE_TIMED):
                sync()
                ts = time.monotonic()
                logits = model(xi.clone())["logits"]
                sync()
                elapsed = time.monotonic() - ts
                inf["output_shape"] = list(logits.shape)
                if inf["output_shape"] != full:
                    raise StageStop("g3: inference output is not the full-volume shape")
                if not bool(torch.isfinite(logits).all()):
                    raise StageStop("g3: nonfinite inference output")
                inf["passes_completed"] = i + 1
                if i >= INFERENCE_WARMUP:
                    inf["timed_seconds"].append(elapsed)
                budget(f"g3 inference pass {i + 1}")
        g3["checks"]["inference_shape"] = g3["checks"]["inference_finite"] = True
        inf["median_seconds"] = median(inf["timed_seconds"])
        inf["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(dev))
        inf["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(dev))
        budget("g3 finalization")
        g3["checks"]["final_budget"] = True
        g3["outcome"] = "COMPLETE"
    except StopAfterG2:
        pass
    except BaseException as e:   # noqa: B902 - every failure is a stop, nothing retried
        if isinstance(e, KeyboardInterrupt):
            raise
        record["error_stage"] = stage
        record["error_type"] = type(e).__name__
        cat = CPU.classify_error(e)
        if type(e).__name__ == "OutOfMemoryError":
            cat = "cuda-oom"
        elif isinstance(e, StageStop):
            cat = "stop"
        record["error_category"] = cat
        if isinstance(e, (StageStop, CPU.ProbeRefused)):
            record["error_detail"] = str(e)
        record.setdefault("stop_reason", f"{stage}: {type(e).__name__}")
        torch_mod = sys.modules.get("torch")
        if stage in ("g2", "g3") and stage in record and torch_mod is not None:
            try:    # last safe CUDA memory evidence at the stop
                record[stage]["cuda_peak_allocated_bytes_at_stop"] = int(torch_mod.cuda.max_memory_allocated(0))
                record[stage]["cuda_peak_reserved_bytes_at_stop"] = int(torch_mod.cuda.max_memory_reserved(0))
            except Exception:   # noqa: BLE001 - evidence is best effort after a failure
                pass
        for key in ("g1", "g2", "g3"):
            if key in record and "outcome" not in record[key]:
                record[key]["outcome"] = "FAIL"
        try:
            fd = os.open(args.diag, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                traceback.print_exc(file=f)
        except OSError:
            pass
    record["stub_touches"] = sorted(set(CPU.STUB_TOUCHES))
    record["cpu_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    record["wall_seconds"] = time.monotonic() - t0
    final = write_evidence(out, record)
    print(json.dumps({"outcome": final.get("outcome"), "stop_reason": final.get("stop_reason"),
                      "error_category": final.get("error_category")}, allow_nan=False))
    return exit_status_for(final)


def verify_main(argv):
    ap = argparse.ArgumentParser(prog="octreenca_1b_gpu_validation.py verify")
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--exit-status", required=True, type=int)
    ap.add_argument("--termination", required=True,
                    help="the host's report: 'exited' for a normal exit, else e.g. 'timeout', 'oom-kill'")
    ap.add_argument("--wall-seconds", required=True, type=float,
                    help="the host's measured job or container wall time")
    for k in EXPECTED_KEYS:
        ap.add_argument("--expect-" + k.replace("_", "-"), required=True,
                        help="computed by the supervisor from the reviewed commit")
    a = ap.parse_args(argv)
    expected = {k: getattr(a, "expect_" + k) for k in EXPECTED_KEYS}
    result = verify_result(a.evidence, a.exit_status, a.termination, a.wall_seconds, expected)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return {"COMPLETE": 0, "STOPPED-PARTIAL": 1}.get(result["final_outcome"], 2)


if __name__ == "__main__":
    if sys.argv[1:2] == ["verify"]:
        sys.exit(verify_main(sys.argv[2:]))
    sys.exit(main())
