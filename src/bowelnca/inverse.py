"""Original-grid inverse mapping of predictions (D19 package P4, D28).

Synthetic development package: no I/O, no real-data loader, NumPy only.
The contract is docs/EVALUATION_MAPPING_AND_METRICS.md. In short:

* A grid is a shape ``(ni, nj, nk)`` plus a 4x4 affine that maps a voxel
  index ``(i, j, k, 1)`` to the world position (mm) of the voxel **centre**,
  the same convention as P1 (``bowelnca.synthetic``). Oblique and sheared
  affines are accepted.
* Predictions follow D28: class probability maps are interpolated
  **linearly** (trilinear, on the prediction-grid voxel centres) to every
  voxel centre of the original grid, in physical coordinates, and only then
  discretized on the original grid: a binary threshold for Arms A and B, an
  argmax over the four channels for Arm D. Nothing is resized as an array
  and nothing is interpolated after thresholding.
* Ties go to the lower class index: a binary probability equal to the
  threshold is background (comparison ``>``), and an Arm D argmax tie picks
  the lowest class. The scored mask is class 1 (source label 3) only.
* Support is the hull of the prediction-grid voxel centres. No
  extrapolation and no edge clamping. Original voxels outside it raise by
  default; an explicit fill value is required to fill them.
* Reference source labels are never interpolated linearly. They are
  validated with P2 and resampled, if needed, by nearest neighbour.
"""

import dataclasses
import math
import types

import numpy as np

from bowelnca import labels as _labels

INVERSE_MAPPING_VERSION = "bowelnca.inverse/1.0.0"

#: Coordinates within this many voxels of an integer are snapped to it, and
#: coordinates within it of the support hull are clamped onto the hull.
INDEX_TOLERANCE = 1e-6

#: Arm D probabilities must sum to 1 within this per voxel.
ARM_D_SUM_TOLERANCE = 1e-4

#: Number of Arm D channels, in ``labels.ARM_D_CLASS_NAMES`` order.
ARM_D_CHANNELS = 4

#: Two grids are the same if their shapes match and every affine entry
#: agrees within this (mm).
SAME_GRID_ATOL_MM = 1e-6

#: Affine acceptance limits.
SPACING_RANGE_MM = (1e-3, 1e3)
MAX_ABS_TRANSLATION_MM = 1e6
MAX_CONDITION_NUMBER = 1e8
MAX_VOXELS = 50_000_000

OUTSIDE_POLICIES = ("error", "fill")


class InverseMappingError(ValueError):
    """Base class: the inputs cannot be mapped to the original grid."""


class GeometryError(InverseMappingError):
    """Invalid shape, affine or inconsistent grid geometry."""


class ProbabilityError(InverseMappingError):
    """Invalid probability array (dtype, shape, range, channel semantics)."""


class OutsideSupportError(InverseMappingError):
    """An original-grid voxel lies outside the prediction-grid support."""

    def __init__(self, message, n_outside):
        super().__init__(message)
        #: Number of original-grid voxels outside support.
        self.n_outside = int(n_outside)


# --------------------------------------------------------------------------
# Grids
# --------------------------------------------------------------------------

def _validate_shape(shape):
    if not isinstance(shape, (tuple, list)) or len(shape) != 3:
        raise GeometryError("grid shape must be a sequence of three integers, got %r" % (shape,))
    out = []
    for n in shape:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise GeometryError("grid shape entries must be integers, got %r" % (shape,))
        if int(n) < 1:
            raise GeometryError("grid shape entries must be at least 1, got %r" % (shape,))
        out.append(int(n))
    if out[0] * out[1] * out[2] > MAX_VOXELS:
        raise GeometryError("grid has more than %d voxels" % MAX_VOXELS)
    return tuple(out)


def validate_affine(affine):
    """Return a read-only float64 copy of a valid 4x4 voxel-centre affine.

    Requirements: a plain ``numpy.ndarray`` (any real float or integer dtype)
    of shape (4, 4); every entry finite; last row exactly (0, 0, 0, 1);
    column norms (voxel spacings) within ``SPACING_RANGE_MM``; translation
    within ``MAX_ABS_TRANSLATION_MM``; 3x3 block condition number below
    ``MAX_CONDITION_NUMBER``.
    """
    if type(affine) is not np.ndarray:
        raise GeometryError("affine must be a plain numpy.ndarray, got %s" % type(affine).__name__)
    if affine.shape != (4, 4):
        raise GeometryError("affine must have shape (4, 4), got %s" % (affine.shape,))
    if affine.dtype.kind not in ("f", "i", "u") or affine.dtype.fields is not None:
        raise GeometryError("affine must have a real numeric dtype, got %s" % affine.dtype)
    a = np.array(affine, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(a)):
        raise GeometryError("affine contains non-finite values")
    if not (a[3, 0] == 0.0 and a[3, 1] == 0.0 and a[3, 2] == 0.0 and a[3, 3] == 1.0):
        raise GeometryError("affine last row must be exactly (0, 0, 0, 1)")
    for c in range(3):
        s = math.sqrt(float(a[0, c]) ** 2 + float(a[1, c]) ** 2 + float(a[2, c]) ** 2)
        if not SPACING_RANGE_MM[0] <= s <= SPACING_RANGE_MM[1]:
            raise GeometryError("affine column %d has spacing %r mm, outside %r" % (c, s, SPACING_RANGE_MM))
    if np.any(np.abs(a[0:3, 3]) > MAX_ABS_TRANSLATION_MM):
        raise GeometryError("affine translation exceeds %r mm" % MAX_ABS_TRANSLATION_MM)
    cond = float(np.linalg.cond(a[0:3, 0:3]))
    if not math.isfinite(cond) or cond >= MAX_CONDITION_NUMBER:
        raise GeometryError("affine 3x3 block is singular or ill-conditioned (condition number %r)" % cond)
    a.setflags(write=False)
    return a


@dataclasses.dataclass(frozen=True)
class Grid:
    """A validated voxel grid: shape plus voxel-centre affine (mm)."""

    shape: tuple
    affine: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "shape", _validate_shape(self.shape))
        object.__setattr__(self, "affine", validate_affine(self.affine))

    def __eq__(self, other):  # arrays are not hashable or comparable by ==
        return isinstance(other, Grid) and self.shape == other.shape and bool(
            np.array_equal(self.affine, other.affine))

    __hash__ = None

    def spacing_mm(self):
        """Voxel spacing per array axis (column norms of the affine)."""
        return tuple(math.sqrt(sum(float(self.affine[w, c]) ** 2 for w in range(3))) for c in range(3))


def same_grid(a, b, atol_mm=SAME_GRID_ATOL_MM):
    """True if two grids have equal shapes and affines within ``atol_mm``."""
    if not isinstance(a, Grid) or not isinstance(b, Grid):
        raise GeometryError("same_grid expects two Grid objects")
    return a.shape == b.shape and bool(np.all(np.abs(a.affine - b.affine) <= atol_mm))


def require_same_grid(a, b, what="grids", atol_mm=SAME_GRID_ATOL_MM):
    """Raise ``GeometryError`` unless ``same_grid(a, b)``."""
    if not same_grid(a, b, atol_mm):
        raise GeometryError("%s are not on the same grid (shape %s vs %s, max affine difference %r mm)"
                            % (what, a.shape, b.shape, float(np.max(np.abs(a.affine - b.affine)))))


def _require_grid(g, what):
    if not isinstance(g, Grid):
        raise GeometryError("%s must be a Grid, got %s" % (what, type(g).__name__))


# --------------------------------------------------------------------------
# Coordinate mapping
# --------------------------------------------------------------------------

def source_index_coordinates(source, target):
    """Continuous source-grid indices of every target-grid voxel centre.

    Returns a tuple of three float64 arrays of ``target.shape``: for target
    voxel ``o``, ``p = A_source^-1 A_target o``. The composed matrix is found
    with ``numpy.linalg.solve`` (no explicit inverse). Each coordinate within
    ``INDEX_TOLERANCE`` of an integer is snapped to that integer. Evaluated
    elementwise as ``((m[r,0]*i + m[r,1]*j) + m[r,2]*k) + m[r,3]``.
    """
    _require_grid(source, "source")
    _require_grid(target, "target")
    m = np.linalg.solve(source.affine, target.affine)
    i, j, k = np.meshgrid(
        np.arange(target.shape[0], dtype=np.float64),
        np.arange(target.shape[1], dtype=np.float64),
        np.arange(target.shape[2], dtype=np.float64),
        indexing="ij",
    )
    out = []
    for r in range(3):
        p = ((m[r, 0] * i + m[r, 1] * j) + m[r, 2] * k) + m[r, 3]
        if not np.all(np.isfinite(p)):
            raise GeometryError("mapped source coordinates are not finite")
        nearest = np.rint(p)
        snap = np.abs(p - nearest) <= INDEX_TOLERANCE
        p = np.where(snap, nearest, p)
        out.append(p)
    return tuple(out)


def _support(coords, shape):
    """Support mask and hull-clamped coordinates."""
    inside = np.ones(coords[0].shape, dtype=bool)
    clamped = []
    for axis in range(3):
        hi = float(shape[axis] - 1)
        c = coords[axis]
        ok = (c >= -INDEX_TOLERANCE) & (c <= hi + INDEX_TOLERANCE)
        inside &= ok
        clamped.append(np.clip(c, 0.0, hi))
    return inside, clamped


def _trilinear(values, coords):
    """Trilinear interpolation of a 3D float64 array at in-hull coordinates.

    Corners are summed in the fixed order (di, dj, dk) = (0,0,0), (0,0,1),
    ..., (1,1,1); weight = wi * wj * wk with w = 1 - f for the lower corner
    and f for the upper corner.
    """
    base = []
    frac = []
    for axis in range(3):
        n = values.shape[axis]
        c = coords[axis]
        lo = np.floor(c)
        lo = np.minimum(lo, max(n - 2, 0))
        f = c - lo
        if n == 1:
            f = np.zeros_like(c)
        base.append(lo.astype(np.intp))
        frac.append(f)
    out = np.zeros(coords[0].shape, dtype=np.float64)
    for di in (0, 1):
        ii = np.minimum(base[0] + di, values.shape[0] - 1)
        wi = frac[0] if di else 1.0 - frac[0]
        for dj in (0, 1):
            jj = np.minimum(base[1] + dj, values.shape[1] - 1)
            wj = frac[1] if dj else 1.0 - frac[1]
            for dk in (0, 1):
                kk = np.minimum(base[2] + dk, values.shape[2] - 1)
                wk = frac[2] if dk else 1.0 - frac[2]
                out = out + (wi * wj * wk) * values[ii, jj, kk]
    return out


# --------------------------------------------------------------------------
# Probability validation
# --------------------------------------------------------------------------

def _float_array(arr, what):
    if type(arr) is not np.ndarray:
        raise ProbabilityError("%s must be a plain numpy.ndarray, got %s" % (what, type(arr).__name__))
    if arr.dtype.kind != "f" or arr.dtype.itemsize not in (4, 8) or arr.dtype.fields is not None:
        raise ProbabilityError("%s must be float32 or float64, got %s" % (what, arr.dtype))
    a = np.array(arr, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(a)):
        raise ProbabilityError("%s contains non-finite values" % what)
    if a.size and (float(a.min()) < 0.0 or float(a.max()) > 1.0):
        raise ProbabilityError("%s values must lie in [0, 1]" % what)
    return a


def _binary_probability(prob, source):
    if type(prob) is np.ndarray and prob.ndim != 3:
        raise ProbabilityError(
            "binary (Arm A/B) probabilities must be a 3D class-1 map (i, j, k), got %d dimensions; "
            "multi-channel input is not interpreted for the binary path" % prob.ndim)
    a = _float_array(prob, "binary probability")
    if a.shape != source.shape:
        raise ProbabilityError("probability shape %s does not match source grid %s" % (a.shape, source.shape))
    return a


def _arm_d_probabilities(probs, source):
    if type(probs) is np.ndarray and (probs.ndim != 4 or probs.shape[0] != ARM_D_CHANNELS):
        raise ProbabilityError(
            "Arm D probabilities must be channel-first (%d, i, j, k) in labels.ARM_D_CLASS_NAMES "
            "order, got shape %s" % (ARM_D_CHANNELS, probs.shape))
    a = _float_array(probs, "Arm D probabilities")
    if a.shape[1:] != source.shape:
        raise ProbabilityError("probability shape %s does not match source grid %s" % (a.shape[1:], source.shape))
    total = ((a[0] + a[1]) + a[2]) + a[3]
    if float(np.max(np.abs(total - 1.0))) > ARM_D_SUM_TOLERANCE:
        raise ProbabilityError(
            "Arm D probabilities must sum to 1 per voxel within %r (logits or unnormalised "
            "scores are rejected)" % ARM_D_SUM_TOLERANCE)
    return a


def _check_outside(outside, fill, n_outside, n_fill_values):
    if outside not in OUTSIDE_POLICIES:
        raise InverseMappingError("outside must be one of %r, got %r" % (OUTSIDE_POLICIES, outside))
    if outside == "error":
        if fill is not None:
            raise InverseMappingError("a fill value is only allowed with outside='fill'")
        if n_outside:
            raise OutsideSupportError(
                "%d original-grid voxel(s) lie outside the prediction-grid support; pass "
                "outside='fill' with an explicit fill value to accept this" % n_outside, n_outside)
        return None
    if fill is None:
        raise InverseMappingError("outside='fill' requires an explicit fill value")
    values = np.atleast_1d(np.asarray(fill, dtype=np.float64))
    if values.shape != (n_fill_values,) or not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        raise InverseMappingError("fill must be %d finite probabilit%s in [0, 1]"
                                  % (n_fill_values, "y" if n_fill_values == 1 else "ies"))
    if n_fill_values > 1 and abs(float(values.sum()) - 1.0) > ARM_D_SUM_TOLERANCE:
        raise InverseMappingError("Arm D fill probabilities must sum to 1")
    return values


# --------------------------------------------------------------------------
# Threshold policy and results
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ThresholdPolicy:
    """Explicit, versioned Arms A/B discretization rule.

    ``comparison`` is ``">"`` (default: a probability equal to the threshold
    is background, the lower class) or ``">="``.
    """

    threshold: float = 0.5
    comparison: str = ">"
    version: str = "bowelnca.threshold-policy/1"

    def __post_init__(self):
        t = self.threshold
        if isinstance(t, bool) or not isinstance(t, (int, float, np.floating, np.integer)):
            raise InverseMappingError("threshold must be a real number")
        t = float(t)
        if not (math.isfinite(t) and 0.0 < t < 1.0):
            raise InverseMappingError("threshold must lie strictly between 0 and 1, got %r" % t)
        object.__setattr__(self, "threshold", t)
        if self.comparison not in (">", ">="):
            raise InverseMappingError("comparison must be '>' or '>=', got %r" % (self.comparison,))

    def as_dict(self):
        return {"threshold": self.threshold, "comparison": self.comparison, "version": self.version}


@dataclasses.dataclass(frozen=True)
class OriginalGridPrediction:
    """A prediction discretized on the original grid.

    ``target_mask`` is the scored class-1 (jejunum-ileum) mask. ``classes``
    is the discretized class map (binary 0/1 or Arm D 0..3), ``probabilities``
    the interpolated probabilities (class 1 for A/B; all four channels for
    D), ``support_mask`` marks original voxels inside the prediction-grid
    support, and ``metadata`` records versions, policy and geometry.
    """

    target_mask: np.ndarray
    classes: np.ndarray
    probabilities: np.ndarray
    support_mask: np.ndarray
    n_outside: int
    metadata: types.MappingProxyType


def _readonly(a):
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


def _metadata(kind, source, target, outside, fill, n_outside, extra):
    meta = {
        "inverse_mapping_version": INVERSE_MAPPING_VERSION,
        "kind": kind,
        "interpolation": "trilinear on prediction-grid voxel centres, physical coordinates",
        "order": "interpolate probabilities, then discretize on the original grid (D28)",
        "tie_rule": "lower class index",
        "scored_class": _labels.TARGET_CLASS,
        "scored_source_label": _labels.TARGET_SOURCE_LABEL,
        "source_shape": source.shape,
        "source_affine": tuple(tuple(float(v) for v in row) for row in source.affine),
        "original_shape": target.shape,
        "original_affine": tuple(tuple(float(v) for v in row) for row in target.affine),
        "index_tolerance": INDEX_TOLERANCE,
        "outside": outside,
        "fill": None if fill is None else tuple(float(v) for v in fill),
        "n_outside": int(n_outside),
    }
    meta.update(extra)
    return types.MappingProxyType(meta)


def _resample_channels(channels, source, target, outside, fill):
    coords = source_index_coordinates(source, target)
    inside, clamped = _support(coords, source.shape)
    n_outside = int(inside.size - np.count_nonzero(inside))
    fill_values = _check_outside(outside, fill, n_outside, len(channels))
    out = []
    for c, values in enumerate(channels):
        v = _trilinear(values, clamped)
        if fill_values is not None:
            v = np.where(inside, v, fill_values[c])
        out.append(v)
    return out, inside, n_outside, fill_values


def map_binary_prediction(probability, source, target, policy=None, outside="error", fill=None):
    """Arms A/B: interpolate the class-1 probability map, then threshold.

    ``probability``: float32/float64 array of ``source.shape`` in [0, 1].
    ``source``: prediction grid. ``target``: original acquisition grid.
    ``policy``: a ``ThresholdPolicy`` (default ``ThresholdPolicy()``).
    The input is not modified.
    """
    _require_grid(source, "source")
    _require_grid(target, "target")
    if policy is None:
        policy = ThresholdPolicy()
    if not isinstance(policy, ThresholdPolicy):
        raise InverseMappingError("policy must be a ThresholdPolicy")
    p = _binary_probability(probability, source)
    (prob,), inside, n_outside, fill_values = _resample_channels([p], source, target, outside, fill)
    if policy.comparison == ">":
        mask = prob > policy.threshold
    else:
        mask = prob >= policy.threshold
    meta = _metadata("binary", source, target, outside, fill_values, n_outside,
                     {"threshold_policy": types.MappingProxyType(policy.as_dict())})
    return OriginalGridPrediction(
        target_mask=_readonly(mask),
        classes=_readonly(mask.astype(np.uint8)),
        probabilities=_readonly(prob),
        support_mask=_readonly(inside),
        n_outside=n_outside,
        metadata=meta,
    )


def map_arm_d_prediction(probabilities, source, target, outside="error", fill=None):
    """Arm D: interpolate each of the four class maps, then argmax.

    ``probabilities``: float32/float64 array ``(4, *source.shape)`` in
    ``labels.ARM_D_CLASS_NAMES`` order, each voxel summing to 1. Argmax ties
    go to the lowest class index. The scored mask is class 1 only.
    """
    _require_grid(source, "source")
    _require_grid(target, "target")
    p = _arm_d_probabilities(probabilities, source)
    chans, inside, n_outside, fill_values = _resample_channels(
        [p[c] for c in range(ARM_D_CHANNELS)], source, target, outside, fill)
    stacked = np.stack(chans, axis=0)
    classes = np.argmax(stacked, axis=0).astype(np.uint8)  # first maximum = lowest index
    mask = classes == _labels.TARGET_CLASS
    meta = _metadata("arm_d", source, target, outside, fill_values, n_outside,
                     {"class_names": _labels.ARM_D_CLASS_NAMES})
    return OriginalGridPrediction(
        target_mask=_readonly(mask),
        classes=_readonly(classes),
        probabilities=_readonly(stacked),
        support_mask=_readonly(inside),
        n_outside=n_outside,
        metadata=meta,
    )


# --------------------------------------------------------------------------
# Reference labels
# --------------------------------------------------------------------------

def resample_labels_nearest(labels, source, target):
    """Nearest-neighbour resampling of validated source labels.

    ``labels``: integer source-label array of ``source.shape`` (validated by
    ``labels.validate_source_labels``). Rounding is half-up,
    ``floor(x + 0.5)``, after index snapping. Any target voxel outside the
    source support raises ``OutsideSupportError``; labels are never filled
    or interpolated linearly. Returns a new read-only ``uint8`` array.
    """
    _require_grid(source, "source")
    _require_grid(target, "target")
    _labels.validate_source_labels(labels)
    if labels.shape != source.shape:
        raise GeometryError("label shape %s does not match source grid %s" % (labels.shape, source.shape))
    coords = source_index_coordinates(source, target)
    inside, clamped = _support(coords, source.shape)
    n_outside = int(inside.size - np.count_nonzero(inside))
    if n_outside:
        raise OutsideSupportError(
            "%d target voxel(s) lie outside the label grid; labels are never filled" % n_outside, n_outside)
    idx = [np.minimum(np.floor(c + 0.5), source.shape[a] - 1).astype(np.intp) for a, c in enumerate(clamped)]
    src = labels.astype(np.uint8, order="C", copy=True)
    return _readonly(src[idx[0], idx[1], idx[2]])


def reference_target_mask(labels, labels_grid, original_grid):
    """Scored reference mask (source label 3) on the original grid.

    If the label grid is the original grid (``same_grid``), this is P2's
    ``target_mask`` directly; otherwise the labels are first resampled by
    nearest neighbour. Labels are validated with P2 in both cases.
    """
    _require_grid(labels_grid, "labels_grid")
    _require_grid(original_grid, "original_grid")
    if same_grid(labels_grid, original_grid):
        _labels.validate_source_labels(labels)
        if labels.shape != original_grid.shape:
            raise GeometryError("label shape %s does not match grid %s" % (labels.shape, original_grid.shape))
        return _readonly(_labels.target_mask(labels))
    resampled = resample_labels_nearest(labels, labels_grid, original_grid)
    return _readonly(_labels.target_mask(resampled))


__all__ = [
    "ARM_D_CHANNELS", "ARM_D_SUM_TOLERANCE", "GeometryError", "Grid", "INDEX_TOLERANCE",
    "INVERSE_MAPPING_VERSION", "InverseMappingError", "OUTSIDE_POLICIES", "OriginalGridPrediction",
    "OutsideSupportError", "ProbabilityError", "SAME_GRID_ATOL_MM", "ThresholdPolicy",
    "map_arm_d_prediction", "map_binary_prediction", "reference_target_mask",
    "require_same_grid", "resample_labels_nearest", "same_grid", "source_index_coordinates",
    "validate_affine",
]
