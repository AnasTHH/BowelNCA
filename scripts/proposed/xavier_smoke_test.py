"""PROPOSED - NOT APPROVED. Bounded CUDA smoke test for the Xavier research venv.

Run only by scripts/proposed/install_xavier_env.sh, through the venv's
``activate`` (the same scoped environment later research runs use). It is not
a benchmark and changes no power or clock settings.

Checks:
  * the scoped environment: VIRTUAL_ENV is this interpreter's prefix, CUDA_HOME
    is the expected toolkit, nvcc on PATH comes from it, its lib64 is on
    LD_LIBRARY_PATH, and torch/matplotlib caches live inside the venv;
  * OPENBLAS_CORETYPE is CORTEXA57, set by the venv hook before any BLAS
    initialization (Xavier host defect, issue #7: the system OpenBLAS 0.3.8
    auto-selects a generic armv8 GEMM kernel that leaks the output buffer's
    previous contents into results when beta = 0);
  * torch: CUDA build 11.4, CUDA available, cuDNN present;
  * an independent float64 reference for the 1024x1024 float32 input, computed
    with NumPy and anchored by BLAS-free math.fsum dot products;
  * CPU GEMM correctness: torch float32 and float64 CPU matmuls written into
    NaN-filled output buffers, three repetitions each, are finite and match the
    reference (float32: rtol 1e-3, atol 1e-2; float64: rtol 1e-10, atol 1e-10);
  * the GPU float32 matmul of the same input is finite and matches the same
    float64 reference (rtol 1e-3, atol 1e-2);
  * a 256 MiB GPU allocation is written, read back and released;
  * sci stage only: every pinned distribution in the sci lock is installed at
    its pinned version and the scientific modules import.

Writes a strict JSON result to --out (no usernames or hostnames; non-finite
diagnostics are encoded as strings, never bare NaN/Infinity) and exits non-zero
on any failed check. Nothing is repaired, masked or compared with equal_nan.
"""
import argparse
import importlib
import json
import math
import os
import re
import shutil
import sys
import time

SCI_MODULES = [
    "numpy", "scipy", "skimage", "nibabel", "SimpleITK", "torchio", "einops",
    "batchgenerators", "matplotlib", "sklearn", "pandas", "PIL", "tqdm",
]

# Xavier host defect mitigation (issue #7, D22): value the venv hook must export.
EXPECTED_OPENBLAS_CORETYPE = "CORTEXA57"
MATMUL_N = 1024
F32_RTOL, F32_ATOL = 1e-3, 1e-2      # original smoke-test thresholds (not weakened)
F64_RTOL, F64_ATOL = 1e-10, 1e-10    # float64 GEMM of the same inputs
ANCHOR_RTOL, ANCHOR_ATOL = 1e-12, 1e-9
CPU_REPETITIONS = 3
# Representative (row, column) entries checked against math.fsum: corners,
# diagonal, off-diagonal and the largest-magnitude entry.
ANCHOR_PAIRS = ((0, 0), (0, MATMUL_N - 1), (1, 2), (511, 512), (777, 3), (MATMUL_N - 1, MATMUL_N - 1))


def json_safe(obj):
    """Return obj with non-finite floats replaced by strings (strict JSON)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else repr(obj)
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def numpy_input_f32(np):
    """NumPy analogue of the smoke-test input, for the hosted helper tests only.
    The device run builds the input exactly as before, in torch."""
    return (np.arange(MATMUL_N * MATMUL_N, dtype=np.float32).reshape(MATMUL_N, MATMUL_N)
            / np.float32(1e6))


def nonfinite_count(np, x):
    return int(x.size - int(np.isfinite(x).sum()))


def reference_f64(np, a32):
    """Float64 reference of a32 @ a32.T on the exact float32 input values."""
    a64 = a32.astype(np.float64)
    return a64 @ a64.T


def fsum_anchors(np, a32, ref, pairs=ANCHOR_PAIRS):
    """Check reference entries against BLAS-free math.fsum dot products.

    Products of two float32 values are exact in float64, and fsum rounds the
    exact sum once, so each anchor is independent of any BLAS library.
    """
    out = []
    for i, j in pairs:
        exact = math.fsum(float(x) * float(y) for x, y in zip(a32[i].tolist(), a32[j].tolist()))
        got = float(ref[i, j])
        err = abs(got - exact)
        out.append({"row": i, "col": j, "fsum": exact, "reference": got, "abs_error": err,
                    "ok": math.isfinite(got) and err <= ANCHOR_ATOL + ANCHOR_RTOL * abs(exact)})
    return out


def compare(np, got, ref, rtol, atol):
    """Separate finiteness and closeness verdicts for got against ref (float64)."""
    got64 = np.asarray(got, dtype=np.float64)
    bad = nonfinite_count(np, got64)
    if bad:
        return {"nonfinite": bad, "max_abs_error": None, "allclose": False}
    diff = np.abs(got64 - ref)
    return {"nonfinite": 0, "max_abs_error": float(diff.max()),
            "allclose": bool(np.all(diff <= atol + rtol * np.abs(ref)))}


def gemm_probe(np, label, matmul_into_nan_buffer, ref, rtol, atol, repetitions=CPU_REPETITIONS):
    """Run matmul_into_nan_buffer() `repetitions` times; each call must write
    its whole result into a NaN-prefilled buffer and return it as a NumPy array.
    Returns one comparison per repetition (fresh process state is the caller's).
    """
    runs = []
    for rep in range(1, repetitions + 1):
        r = compare(np, matmul_into_nan_buffer(), ref, rtol, atol)
        r["label"], r["repetition"] = label, rep
        runs.append(r)
    return runs


def check(results, name, ok, detail=None):
    results["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    if not ok:
        raise AssertionError("%s failed: %s" % (name, detail))


def under(path, prefix):
    path, prefix = os.path.realpath(path), os.path.realpath(prefix)
    return path == prefix or path.startswith(prefix + os.sep)


def check_environment(results, cuda_home):
    venv = os.environ.get("VIRTUAL_ENV", "")
    check(results, "venv_active", venv and os.path.realpath(sys.prefix) == os.path.realpath(venv),
          {"sys_prefix_is_venv": bool(venv)})
    check(results, "cuda_home", os.environ.get("CUDA_HOME") == cuda_home, os.environ.get("CUDA_HOME"))
    nvcc = shutil.which("nvcc")
    check(results, "nvcc_from_cuda_home", nvcc is not None and under(nvcc, cuda_home), nvcc)
    ld = os.environ.get("LD_LIBRARY_PATH", "").split(":")
    check(results, "cuda_lib64_on_ld_path", os.path.join(cuda_home, "lib64") in ld, None)
    for var in ("TORCH_HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        val = os.environ.get(var, "")
        check(results, "cache_in_venv:" + var, bool(val) and under(val, venv), None)
    # Must already be set when the process starts (by the venv hook), before
    # NumPy or torch initialize OpenBLAS; neither is imported before this check.
    results["openblas_coretype"] = os.environ.get("OPENBLAS_CORETYPE")
    check(results, "openblas_coretype", results["openblas_coretype"] == EXPECTED_OPENBLAS_CORETYPE,
          results["openblas_coretype"])
    check(results, "blas_not_initialized_before_check",
          "numpy" not in sys.modules and "torch" not in sys.modules, None)


def torch_build_checks(results):
    import torch  # noqa: WPS433 (imported after environment checks)

    results["torch_version"] = torch.__version__
    results["torch_cuda_build"] = torch.version.cuda
    results["cudnn_version"] = torch.backends.cudnn.version()
    check(results, "torch_cuda_build_11.4", torch.version.cuda == "11.4", torch.version.cuda)
    check(results, "cuda_available", torch.cuda.is_available(), None)
    check(results, "cudnn_available", results["cudnn_version"] is not None, results["cudnn_version"])
    results["device_name"] = torch.cuda.get_device_name(0)
    results["device_capability"] = list(torch.cuda.get_device_capability(0))


def reference_checks(results):
    """Float64 reference on the exact float32 input, anchored by math.fsum."""
    import numpy as np
    import torch

    # Original input construction, unchanged: float32 arange / 1e6, in torch.
    a32 = (torch.arange(MATMUL_N * MATMUL_N, dtype=torch.float32).reshape(MATMUL_N, MATMUL_N) / 1e6).numpy()
    check(results, "input_finite", nonfinite_count(np, a32) == 0, nonfinite_count(np, a32))
    ref = reference_f64(np, a32)
    check(results, "reference_f64_finite", nonfinite_count(np, ref) == 0, nonfinite_count(np, ref))
    anchors = fsum_anchors(np, a32, ref)
    results["reference_anchors"] = anchors
    check(results, "reference_f64_matches_fsum_anchors", all(x["ok"] for x in anchors),
          [x for x in anchors if not x["ok"]])
    return a32, ref


def cpu_blas_checks(results, a32, ref):
    """torch CPU GEMM (system OpenBLAS) into NaN-filled buffers, float32 and float64."""
    import numpy as np
    import torch

    a = torch.from_numpy(a32.copy())
    check(results, "torch_input_equals_reference_input", bool(np.array_equal(a.numpy(), a32)), None)
    a64 = a.double()

    def f32():
        out = torch.full((MATMUL_N, MATMUL_N), float("nan"), dtype=torch.float32)
        torch.matmul(a, a.T, out=out)
        return out.numpy()

    def f64():
        out = torch.full((MATMUL_N, MATMUL_N), float("nan"), dtype=torch.float64)
        torch.matmul(a64, a64.T, out=out)
        return out.numpy()

    runs = (gemm_probe(np, "cpu_f32", f32, ref, F32_RTOL, F32_ATOL)
            + gemm_probe(np, "cpu_f64", f64, ref, F64_RTOL, F64_ATOL))
    results["cpu_gemm"] = runs
    for r in runs:
        name = "%s_rep%d" % (r["label"], r["repetition"])
        check(results, name + "_finite", r["nonfinite"] == 0, r["nonfinite"])
        check(results, name + "_allclose", r["allclose"], r["max_abs_error"])


def gpu_checks(results, a32, ref):
    import numpy as np
    import torch

    # 1. Tensor functionality: GPU float32 result must match the float64 reference.
    a = torch.from_numpy(a32.copy())
    t0 = time.monotonic()
    a_gpu = a.cuda()
    got_gpu = a_gpu @ a_gpu.T
    torch.cuda.synchronize()
    results["matmul_seconds"] = round(time.monotonic() - t0, 4)
    check(results, "gpu_input_finite", bool(torch.isfinite(a_gpu).all().item()), None)
    got = got_gpu.cpu().numpy()
    r = compare(np, got, ref, F32_RTOL, F32_ATOL)
    results["matmul_max_abs_error"] = r["max_abs_error"]
    results["matmul_gpu_nonfinite"] = r["nonfinite"]
    check(results, "gpu_matmul_finite", r["nonfinite"] == 0, r["nonfinite"])
    check(results, "gpu_matmul_allclose_f64_reference", r["allclose"], r["max_abs_error"])

    # 2. Memory allocation: 256 MiB, write, read back, release.
    torch.cuda.reset_peak_memory_stats()
    free0, total = torch.cuda.mem_get_info()
    x = torch.ones(64 * 1024 * 1024, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    readback = float(x.sum().item())
    peak = torch.cuda.max_memory_allocated()
    del x
    torch.cuda.empty_cache()
    free1, _ = torch.cuda.mem_get_info()
    mib = 2 ** 20
    results["memory"] = {
        "total_mib": round(total / mib, 1),
        "free_before_mib": round(free0 / mib, 1),
        "free_after_mib": round(free1 / mib, 1),
        "peak_allocated_mib": round(peak / mib, 1),
        "requested_mib": 256,
    }
    check(results, "alloc_256mib_readback", readback == float(64 * 1024 * 1024), readback)
    check(results, "alloc_peak_at_least_256mib", peak >= 256 * mib, results["memory"]["peak_allocated_mib"])


def sci_checks(results, lock_path):
    try:
        from importlib import metadata
    except ImportError:  # pragma: no cover
        import importlib_metadata as metadata  # type: ignore

    pins = {}
    with open(lock_path) as fh:
        for line in fh:
            m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s\\;]+)", line)
            if m:
                pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    mismatched = {}
    for dist, want in sorted(pins.items()):
        try:
            have = metadata.version(dist)
        except metadata.PackageNotFoundError:
            have = None
        if have != want:
            mismatched[dist] = {"want": want, "have": have}
    results["sci_pins_checked"] = len(pins)
    check(results, "sci_pinned_versions", not mismatched and pins, mismatched)

    os.environ.setdefault("MPLBACKEND", "Agg")
    versions = {}
    for mod in SCI_MODULES:
        m = importlib.import_module(mod)
        versions[mod] = str(getattr(m, "__version__", "n/a"))
    results["sci_imports"] = versions
    check(results, "sci_imports", len(versions) == len(SCI_MODULES), None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["core", "sci"], required=True)
    p.add_argument("--cuda-home", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sci-lock")
    args = p.parse_args()
    results = {"stage": args.stage, "python": sys.version.split()[0], "checks": [], "result": "fail"}
    rc = 1
    try:
        check_environment(results, args.cuda_home)
        torch_build_checks(results)
        a32, ref = reference_checks(results)
        cpu_blas_checks(results, a32, ref)
        gpu_checks(results, a32, ref)
        if args.stage == "sci":
            if not args.sci_lock:
                raise AssertionError("--sci-lock is required for the sci stage")
            sci_checks(results, args.sci_lock)
        results["result"] = "pass"
        rc = 0
    except Exception as exc:  # report every failure in the record, then fail
        results["error"] = "%s: %s" % (type(exc).__name__, exc)
    safe = json_safe(results)
    with open(args.out, "w") as fh:
        json.dump(safe, fh, sort_keys=True, allow_nan=False)
    print(json.dumps({k: safe.get(k) for k in (
        "result", "torch_version", "torch_cuda_build", "cudnn_version", "device_capability",
        "openblas_coretype", "matmul_max_abs_error", "memory", "error")},
        sort_keys=True, allow_nan=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
