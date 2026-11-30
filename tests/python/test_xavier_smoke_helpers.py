"""CPU regression checks for the numerical helpers in scripts/proposed/xavier_smoke_test.py.

These run in the hosted p1-synthetic jobs (NumPy only, no torch, no CUDA). They show
that the helpers detect the issue #7 OpenBLAS defect pattern and wrong results; the
device run on the Xavier remains the real validation.
"""

import importlib.util
import json
import os

import numpy as np
import pytest

SMOKE = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "proposed", "xavier_smoke_test.py")


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("xavier_smoke_test", SMOKE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def data(m):
    a = m.numpy_input_f32(np)
    return a, m.reference_f64(np, a)


def _good(a):
    out = np.full(a.shape, np.nan, dtype=np.float32)
    np.matmul(a, a.T, out=out)
    return out


def test_fsum_anchors_match_reference(m, data):
    a, ref = data
    assert all(x["ok"] for x in m.fsum_anchors(np, a, ref))


def test_correct_gemm_passes(m, data):
    a, ref = data
    res = m.gemm_probe(np, "t", lambda: _good(a), ref, m.F32_RTOL, m.F32_ATOL)
    assert len(res) == m.CPU_REPETITIONS
    assert all(r["nonfinite"] == 0 and r["allclose"] for r in res), res


def test_nan_row_defect_detected(m, data):
    a, ref = data

    def leaky():  # the observed defect: whole rows keep the buffer's previous (NaN) contents
        out = _good(a)
        out[:56] = np.nan
        return out

    res = m.gemm_probe(np, "t", leaky, ref, m.F32_RTOL, m.F32_ATOL)
    assert all(r["nonfinite"] == 56 * 1024 and not r["allclose"] and r["max_abs_error"] is None for r in res), res


def test_finite_wrong_result_rejected(m, data):
    a, ref = data
    res = m.gemm_probe(np, "t", lambda: _good(a) * np.float32(1.01), ref, m.F32_RTOL, m.F32_ATOL)
    assert not any(r["allclose"] for r in res)


def test_f64_compare_exact(m, data):
    _, ref = data
    r = m.compare(np, ref.copy(), ref, m.F64_RTOL, m.F64_ATOL)
    assert r["allclose"] and r["max_abs_error"] == 0.0


def test_strict_json(m):
    s = json.dumps(m.json_safe({"x": float("nan"), "y": [float("inf"), 1.5], "z": {"w": -float("inf")}}), allow_nan=False)
    assert json.loads(s) == {"x": "nan", "y": ["inf", 1.5], "z": {"w": "-inf"}}
