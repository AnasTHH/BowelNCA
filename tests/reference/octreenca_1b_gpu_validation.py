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
  G1  environment: pinned versions, CUDA device, an independent FP32 matmul
      and allocation check, effective CPU memory limit <= 8 GiB enforced by
      the process's own cgroup and observed by its accounting, no swap.
  G2  the accepted CPU recipe (reduced phantom, seed 42, FP32, 100 steps) on
      CUDA under the unchanged PASS rule. PARTIAL or FAIL stops the session.
  G3  fresh model, upstream full-size hierarchy and patches, batch 3, 50
      updates: completion, finiteness and cost only (no learning criterion).
Exit status: 0 all stages complete (G2 PASS, G3 COMPLETE); 1 stopped after a
G2 PARTIAL; 2 FAIL; 3 preflight refusal.

A result is synthetic fit-and-cost evidence only: not a reproduction, not
bowel feasibility, and no basis for extrapolating real-data training cost.
"""
import argparse
import importlib.util
import json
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
MIN_OBSERVED_CGROUP_BYTES = 64 * 1024 ** 2     # accounting must see the process
DEADLINE_SECONDS = 50 * 60                     # cooperative; the host enforces 60 min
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
    """Return ('v2', path) or ('v1', path) for the memory controller."""
    v1 = None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hid, controllers, path = parts
        if hid == "0" and controllers == "":
            return ("v2", path)
        if "memory" in controllers.split(","):
            v1 = ("v1", path)
    if v1:
        return v1
    raise ValueError("no memory cgroup found for this process")


def _ancestors(path):
    path = "/" + path.strip("/")
    out = []
    while True:
        out.append(path)
        if path == "/":
            return out
        path = os.path.dirname(path)


def effective_memory_limit(version, path, read, mount="/sys/fs/cgroup"):
    """Minimum memory limit over the cgroup and its ancestors, current usage, swap state.

    `read(file)` returns the file's stripped text or None if it does not exist.
    Returns dict(limit_bytes, usage_bytes, swap_limited, source).
    """
    limits, swap_ok = [], False
    usage = None
    if version == "v2":
        for p in _ancestors(path):
            base = os.path.join(mount, p.lstrip("/"))
            v = read(os.path.join(base, "memory.max"))
            if v and v != "max":
                limits.append(int(v))
            sw = read(os.path.join(base, "memory.swap.max"))
            if sw == "0":
                swap_ok = True
        usage = read(os.path.join(mount, path.lstrip("/"), "memory.current"))
    else:
        root = os.path.join(mount, "memory")
        for p in _ancestors(path):
            base = os.path.join(root, p.lstrip("/"))
            v = read(os.path.join(base, "memory.limit_in_bytes"))
            if v and int(v) < (1 << 62):
                limits.append(int(v))
            ms = read(os.path.join(base, "memory.memsw.limit_in_bytes"))
            if ms and v and int(ms) <= int(v):
                swap_ok = True
        usage = read(os.path.join(root, path.lstrip("/"), "memory.usage_in_bytes"))
    return {"limit_bytes": min(limits) if limits else None,
            "usage_bytes": int(usage) if usage is not None else None,
            "swap_limited": swap_ok, "source": f"cgroup-{version}"}


def memory_limit_ok(info, swap_total_kb, max_bytes=MAX_CPU_MEMORY_BYTES,
                    min_observed=MIN_OBSERVED_CGROUP_BYTES):
    """G1 rule: a limit <= max_bytes exists, accounting observes this process, no unbounded swap."""
    reasons = []
    if info.get("limit_bytes") is None or info["limit_bytes"] > max_bytes:
        reasons.append("no effective cgroup memory limit at or below 8 GiB")
    if info.get("usage_bytes") is None or info["usage_bytes"] < min_observed:
        reasons.append("cgroup accounting does not observe this process")
    if swap_total_kb != 0 and not info.get("swap_limited"):
        reasons.append("swap is present and not limited")
    return reasons


def timing_summary(step_seconds, warmup=G3_WARMUP_STEPS):
    """Median and total of steady-state steps (after the predeclared warm-up)."""
    steady = sorted(step_seconds[warmup:])
    if not steady:
        return {"steady_steps": 0, "median_seconds": None, "total_seconds": sum(step_seconds)}
    mid = len(steady) // 2
    median = steady[mid] if len(steady) % 2 else (steady[mid - 1] + steady[mid]) / 2
    return {"steady_steps": len(steady), "median_seconds": median,
            "warmup_steps": min(warmup, len(step_seconds)), "total_seconds": sum(step_seconds)}


def overall_outcome(record):
    """COMPLETE only with G1 PASS, G2 PASS and G3 COMPLETE; STOPPED-PARTIAL after a G2 PARTIAL."""
    g1, g2, g3 = (record.get(k, {}).get("outcome") for k in ("g1", "g2", "g3"))
    if record.get("stub_touches") or record.get("error_category"):
        return "FAIL"
    if g1 == "PASS" and g2 == "PASS" and g3 == "COMPLETE":
        return "COMPLETE"
    if g1 == "PASS" and g2 == "PARTIAL" and g3 is None:
        return "STOPPED-PARTIAL"
    return "FAIL"


def exit_status_for(record):
    if record.get("error_stage") == "preflight":
        return 3
    return {"COMPLETE": 0, "STOPPED-PARTIAL": 1}.get(record.get("outcome"), 2)


def finalize_record(record):
    record = dict(record)
    record["outcome"] = overall_outcome(record)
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


def verify_result(evidence_path, exit_status):
    """Supervisor check on untrusted evidence: bounded regular strict-JSON file, consistent outcome."""
    reasons, record = [], None
    try:
        st = os.lstat(evidence_path)
        if not stat.S_ISREG(st.st_mode) or st.st_size > CPU.MAX_EVIDENCE_BYTES:
            raise ValueError("evidence is not a bounded regular file")
        fd = os.open(evidence_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as f:
            raw = f.read(CPU.MAX_EVIDENCE_BYTES + 1)
        record = json.loads(raw.decode("utf-8"), parse_constant=CPU._reject_constant)
        if not isinstance(record, dict):
            raise ValueError("evidence is not a JSON object")
    except (OSError, ValueError, UnicodeDecodeError) as e:
        reasons.append(f"evidence unusable: {type(e).__name__}")
        record = None
    claimed = record.get("outcome") if record else None
    if record is not None:
        if claimed != overall_outcome(record):
            reasons.append("outcome does not follow from the recorded stages")
        if exit_status != exit_status_for(record):
            reasons.append("exit status does not match the outcome")
    final = claimed if not reasons and claimed in ("COMPLETE", "STOPPED-PARTIAL", "FAIL") else "FAIL"
    return {"final_outcome": final, "claimed_outcome": claimed, "exit_status": exit_status,
            "reasons": reasons}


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


def train_steps(torch, model, loss_f, x, y, steps, checks, prefix, budget, sync):
    """Every step: finite outputs, loss and parameters; step 1: gradients per level and update."""
    opt = torch.optim.Adam(model.parameters(), lr=CPU.LR, betas=CPU.BETAS)
    losses, seconds = [], []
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
        seconds.append(time.monotonic() - ts)
        losses.append(float(loss.detach()))
        budget(f"{prefix} step {step}")
    checks["finite_parameters_every_step"] = True
    del opt
    return losses, seconds


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--diag", required=True)
    ap.add_argument("--bowelnca-commit", required=True)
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

    record = {"probe": "octreenca-1b-gpu", "schema": 1, "synthetic": True,
              "upstream_commit": CPU.UPSTREAM_COMMIT, "bowelnca_commit": args.bowelnca_commit,
              "seed": SEED, "precision": "fp32 (TF32 disabled)",
              "deviations": ["synthetic phantoms only; no dataset, augmentation or data loader",
                             "no learning-rate scheduler, EMA, checkpointing, logging or evaluation loop",
                             "optional CUDA inference extension not used",
                             "CPython 3.11 instead of upstream's 3.10.14"],
              "g1": {}, "outcome": "FAIL"}
    stage = "preflight"

    def budget(where):
        if time.monotonic() - t0 > DEADLINE_SECONDS:
            raise StageStop(f"deadline reached at {where}")

    try:
        CPU.disable_interactive_input()
        if sys.version_info[:2] != CPU.EXPECTED_PYTHON or platform.machine() != "x86_64":
            raise CPU.ProbeRefused("CPython 3.11 on x86_64 required")
        if CPU.git(upstream, "rev-parse", "HEAD") != CPU.UPSTREAM_COMMIT:
            raise CPU.ProbeRefused("upstream checkout is not at the pinned commit")
        if CPU.git(upstream, "status", "--porcelain", "--untracked-files=all"):
            raise CPU.ProbeRefused("upstream checkout is modified or has untracked files")
        record["harness_sha256"] = CPU.sha256_file(os.path.realpath(__file__))
        record["cpu_helpers_sha256"] = CPU.sha256_file(os.path.join(HERE, "octreenca_1b_cpu_probe.py"))
        record["lock_sha256"] = CPU.sha256_file(lock_path)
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
        missing = CPU.missing_config_keys(CPU.model_config(), CPU.required_config_keys(upstream))
        if missing:
            record["config_keys_missing"] = missing
            raise CPU.ProbeRefused("model_config lacks keys the upstream path reads")
        CPU.validate_hierarchy()
        CPU.validate_hierarchy(G3_RES_AND_STEPS, G3_PATCH_SIZES)

        # ---- G1: environment ----
        stage = "g1"
        g1 = record["g1"]
        import numpy as np
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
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
        del buf, a, b, ref, got
        torch.cuda.empty_cache()
        version, path = parse_proc_cgroup(_read("/proc/self/cgroup") or "")
        mem = effective_memory_limit(version, path, _read)
        swap_kb = int(re.search(r"SwapTotal:\s+(\d+)", _read("/proc/meminfo") or "SwapTotal: 1").group(1))
        g1["cpu_memory"] = dict(mem, swap_total_kb=swap_kb)
        problems = memory_limit_ok(mem, swap_kb)
        if problems:
            g1["cpu_memory_problems"] = problems
            raise StageStop("effective CPU memory limit not demonstrated")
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

        # ---- G2: accepted reduced recipe on CUDA ----
        stage = "g2"
        g2 = record["g2"] = {"checks": {}}
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        cfg = CPU.model_config()
        cfg["experiment.device"] = "cuda:0"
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
        losses, secs = train_steps(torch, model, loss_f, x, y, CPU.STEPS, g2["checks"], "g2", budget, sync)
        g2["steps_completed"] = len(losses)
        g2["losses"] = losses
        g2["seconds_per_step_median"] = sorted(secs)[len(secs) // 2]
        g2["dice_end"] = evaluate()
        first, last = sum(losses[:10]) / 10, sum(losses[-10:]) / 10
        g2["loss_ratio"] = last / first if first > 0 else None
        g2["checks"]["config_keys_complete"] = True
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
                             "warmup_steps_excluded": G3_WARMUP_STEPS}
        torch.manual_seed(SEED)
        torch.cuda.reset_peak_memory_stats(dev)
        free_b, total_b = torch.cuda.mem_get_info(dev)
        g3["device_free_bytes_at_start"], g3["device_total_bytes"] = int(free_b), int(total_b)
        cfg3 = g3_config("cuda:0")
        model = OctreeNCA3DPatch2(cfg3).to(dev)
        loss_f = WeightedLosses(cfg3)
        g3["parameters"] = int(sum(p.numel() for p in model.parameters()))
        shape = G3_RES_AND_STEPS[0][0]
        pairs = [phantom_seeded(np, shape, SEED + i) for i in range(G3_BATCH)]
        x = torch.from_numpy(np.stack([p[0] for p in pairs]))[..., None].to(dev)
        y = torch.from_numpy(np.stack([p[1] for p in pairs]))[..., None].to(dev)
        g3["input_shape"] = list(x.shape)
        losses, secs = train_steps(torch, model, loss_f, x, y, G3_STEPS, g3["checks"], "g3", budget, sync)
        g3["steps_completed"] = len(losses)
        g3["loss_first"], g3["loss_last"] = losses[0], losses[-1]
        g3["train_timing"] = timing_summary(secs)
        g3["train_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(dev))
        g3["train_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(dev))
        x = y = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        img, _ = phantom_seeded(np, shape, SEED)
        xi = torch.from_numpy(img)[None, ..., None].to(dev)
        g3["inference"] = {"batch": INFERENCE_BATCH, "shape": list(xi.shape), "mode": "eval, no_grad",
                           "warmup_passes": INFERENCE_WARMUP, "timed_passes": INFERENCE_TIMED}
        model.eval()
        times = []
        with torch.no_grad():
            for i in range(INFERENCE_WARMUP + INFERENCE_TIMED):
                sync()
                ts = time.monotonic()
                logits = model(xi.clone())["logits"]
                sync()
                if not bool(torch.isfinite(logits).all()):
                    raise StageStop("g3: nonfinite inference output")
                if i >= INFERENCE_WARMUP:
                    times.append(time.monotonic() - ts)
        g3["inference"]["median_seconds"] = sorted(times)[len(times) // 2]
        g3["inference"]["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(dev))
        g3["inference"]["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(dev))
        g3["outcome"] = "COMPLETE"
        budget("g3")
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
    a = ap.parse_args(argv)
    result = verify_result(a.evidence, a.exit_status)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return {"COMPLETE": 0, "STOPPED-PARTIAL": 1}.get(result["final_outcome"], 2)


if __name__ == "__main__":
    if sys.argv[1:2] == ["verify"]:
        sys.exit(verify_main(sys.argv[2:]))
    sys.exit(main())
