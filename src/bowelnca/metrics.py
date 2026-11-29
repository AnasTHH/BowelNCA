"""Original-grid 3D evaluation metrics (D19 package P4, D26, D27).

Synthetic development package: no I/O, NumPy only. Contract:
docs/EVALUATION_MAPPING_AND_METRICS.md.

* Inputs are boolean masks of the scored target (class 1, source label 3)
  on the **same original grid**, plus that grid (shape and voxel-centre
  affine in mm). Segmentation (``bowelnca.inverse``) and metric semantics are
  kept separate: this module never thresholds, resamples or maps labels.
* Dice (D26): ``2|P & R| / (|P| + |R|)``; both empty -> 1.0; exactly one
  empty -> 0.0.
* HD95 (D27, approved definition): the maximum of the two directed
  95th-percentile distances, in millimetres on the original grid. HD95 is
  not computed when either mask is empty, and no penalty value is used.
* **PROVISIONAL implementation detail, pending Dr. Iyad's agreement before
  any scientific use (D27):** surfaces are boundary voxels (foreground with
  at least one face-adjacent background neighbour; outside the array counts
  as background); distances are Euclidean between boundary-voxel centres in
  world mm via the affine; the percentile is NumPy's linear rule
  (Hyndman-Fan type 7). See ``HD95_CONVENTION``.
"""

import dataclasses
import math
import types

import numpy as np

from bowelnca import inverse as _inverse

METRICS_VERSION = "bowelnca.metrics/1.0.0"

#: The HD95 implementation convention. Status is provisional (D27).
HD95_CONVENTION = types.MappingProxyType({
    "status": "provisional: D27 boundary/surface convention pending scientific agreement",
    "definition": "max(d95(prediction->reference), d95(reference->prediction)) in mm (D27, approved)",
    "surface": "boundary voxels: foreground voxels with >= 1 face-adjacent (6-connected) background "
               "neighbour; voxels outside the array count as background",
    "points": "boundary-voxel centres in world mm via the grid affine",
    "distance": "Euclidean, to the nearest boundary-voxel centre of the other mask (exact, brute force)",
    "percentile": "numpy.percentile(q=95, method='linear'), Hyndman-Fan type 7",
    "empty": "not computed when either mask is empty; no penalty value (D26)",
    "version": "bowelnca.hd95-convention/1-provisional",
})

#: Default cap on boundary-point pairs for the exact brute-force search.
DEFAULT_MAX_PAIRS = 250_000_000

#: Maximum elements in one distance tile. Tiles are two-dimensional
#: (source rows x destination columns), so every tile array has at most this
#: many float64 elements whatever the point counts. ``directed_distances``
#: holds at most two tile-sized arrays at once (the running squared distance
#: and one temporary), so its peak working memory is about
#: ``2 * 8 * _BLOCK_ELEMENTS`` bytes (64 MB) plus the ``(n,)`` running minima.
_BLOCK_ELEMENTS = 4_000_000

HD95_COMPUTED = "computed"
HD95_EMPTY_PREDICTION = "not_computed_empty_prediction"
HD95_EMPTY_REFERENCE = "not_computed_empty_reference"
HD95_BOTH_EMPTY = "not_computed_both_empty"


class MetricError(ValueError):
    """Base class: a metric cannot be computed for these inputs."""


class MetricInputError(MetricError):
    """Invalid mask, grid or case identifier."""


class MetricComputationError(MetricError):
    """The computation would exceed a declared limit or became non-finite."""


def _mask(mask, grid, what):
    if type(mask) is not np.ndarray:
        raise MetricInputError("%s must be a plain numpy.ndarray, got %s" % (what, type(mask).__name__))
    if mask.dtype != np.bool_:
        raise MetricInputError("%s must have dtype bool, got %s; threshold or map labels before "
                               "computing metrics" % (what, mask.dtype))
    if mask.shape != grid.shape:
        raise MetricInputError("%s shape %s does not match the grid %s" % (what, mask.shape, grid.shape))
    return mask


def _grid(grid):
    if not isinstance(grid, _inverse.Grid):
        raise MetricInputError("grid must be a bowelnca.inverse.Grid, got %s" % type(grid).__name__)
    return grid


def dice(prediction, reference, grid):
    """Per-case 3D Dice of two boolean masks on the same grid (D26 rules)."""
    grid = _grid(grid)
    p = _mask(prediction, grid, "prediction")
    r = _mask(reference, grid, "reference")
    n_p = int(np.count_nonzero(p))
    n_r = int(np.count_nonzero(r))
    if n_p == 0 and n_r == 0:
        return 1.0
    if n_p == 0 or n_r == 0:
        return 0.0
    n_i = int(np.count_nonzero(p & r))
    return (2.0 * n_i) / float(n_p + n_r)


def boundary_mask(mask):
    """Boundary voxels: foreground with a face-adjacent background neighbour.

    Voxels outside the array count as background, so foreground on the array
    edge is boundary. Returns a new boolean array.
    """
    if type(mask) is not np.ndarray or mask.dtype != np.bool_ or mask.ndim != 3:
        raise MetricInputError("boundary_mask expects a 3D boolean numpy.ndarray")
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = np.ones(mask.shape, dtype=bool)
    ni, nj, nk = mask.shape
    for axis in range(3):
        for step in (-1, 1):
            sl = [slice(1, ni + 1), slice(1, nj + 1), slice(1, nk + 1)]
            sl[axis] = slice(1 + step, (ni, nj, nk)[axis] + 1 + step)
            interior &= padded[tuple(sl)]
    return mask & ~interior


def _world_points(mask, grid):
    idx = np.argwhere(mask).astype(np.float64)  # C order
    a = grid.affine
    pts = np.empty((idx.shape[0], 3), dtype=np.float64)
    for w in range(3):
        pts[:, w] = ((a[w, 0] * idx[:, 0] + a[w, 1] * idx[:, 1]) + a[w, 2] * idx[:, 2]) + a[w, 3]
    return pts


def _tiles(n, m, block_elements):
    """Yield (row_start, row_stop, col_start, col_stop) tiles covering n x m.

    Every tile has at most ``block_elements`` elements: columns are capped
    at ``block_elements`` and rows at ``block_elements // columns``.
    """
    if isinstance(block_elements, bool) or not isinstance(block_elements, int) or block_elements < 1:
        raise MetricComputationError("block size must be a positive integer")
    cols = min(m, block_elements)
    rows = max(1, block_elements // cols)
    for r0 in range(0, n, rows):
        for c0 in range(0, m, cols):
            yield r0, min(r0 + rows, n), c0, min(c0 + cols, m)


def directed_distances(src, dst, max_pairs=DEFAULT_MAX_PAIRS):
    """Distance (mm) from each point of ``src`` to its nearest point in ``dst``.

    ``src`` and ``dst`` are ``(n, 3)`` float64 world-mm arrays, both
    non-empty. Exact brute force over two-dimensional tiles of at most
    ``_BLOCK_ELEMENTS`` pairs, keeping a running minimum of the squared
    distance per source point, so peak memory is bounded whatever the
    point counts. Squared distances are summed as ``(dx^2 + dy^2) + dz^2``.
    Raises ``MetricComputationError`` if ``len(src) * len(dst)`` exceeds
    ``max_pairs`` rather than running for an unbounded time.
    """
    n, m = src.shape[0], dst.shape[0]
    if n == 0 or m == 0:
        raise MetricInputError("directed_distances needs two non-empty point sets")
    if n * m > max_pairs:
        raise MetricComputationError(
            "exact HD95 would compare %d x %d boundary points (> max_pairs=%d); a faster "
            "validated method needs a separately approved dependency" % (n, m, max_pairs))
    best = np.full(n, np.inf, dtype=np.float64)
    for r0, r1, c0, c1 in _tiles(n, m, _BLOCK_ELEMENTS):
        s = src[r0:r1]
        d = dst[c0:c1]
        d2 = np.subtract(s[:, None, 0], d[None, :, 0])
        np.square(d2, out=d2)
        tmp = np.subtract(s[:, None, 1], d[None, :, 1])
        np.square(tmp, out=tmp)
        np.add(d2, tmp, out=d2)
        np.subtract(s[:, None, 2], d[None, :, 2], out=tmp)
        np.square(tmp, out=tmp)
        np.add(d2, tmp, out=d2)
        del tmp
        np.minimum(best[r0:r1], np.min(d2, axis=1), out=best[r0:r1])
        del d2
    out = np.sqrt(best)
    if not np.all(np.isfinite(out)):
        raise MetricComputationError("non-finite distance")
    return out


def _d95(distances):
    return float(np.percentile(distances, 95, method="linear"))


@dataclasses.dataclass(frozen=True)
class HD95Result:
    """HD95 outcome: ``value`` in mm, or ``None`` with a not-computed status."""

    value: object
    status: str
    d95_prediction_to_reference: object
    d95_reference_to_prediction: object
    n_boundary_prediction: int
    n_boundary_reference: int


def hd95(prediction, reference, grid, max_pairs=DEFAULT_MAX_PAIRS):
    """Provisional HD95 (mm) under ``HD95_CONVENTION``; see module docstring."""
    grid = _grid(grid)
    p = _mask(prediction, grid, "prediction")
    r = _mask(reference, grid, "reference")
    p_empty = not np.any(p)
    r_empty = not np.any(r)
    if p_empty or r_empty:
        status = (HD95_BOTH_EMPTY if p_empty and r_empty
                  else HD95_EMPTY_PREDICTION if p_empty else HD95_EMPTY_REFERENCE)
        return HD95Result(None, status, None, None, 0, 0)
    bp = _world_points(boundary_mask(p), grid)
    br = _world_points(boundary_mask(r), grid)
    d_pr = _d95(directed_distances(bp, br, max_pairs))
    d_rp = _d95(directed_distances(br, bp, max_pairs))
    value = max(d_pr, d_rp)
    if not math.isfinite(value):
        raise MetricComputationError("non-finite HD95")
    return HD95Result(value, HD95_COMPUTED, d_pr, d_rp, int(bp.shape[0]), int(br.shape[0]))


@dataclasses.dataclass(frozen=True)
class CaseResult:
    """Per-case metrics on the original grid."""

    case_id: str
    dice: float
    hd95: object  # float mm, or None when not computed
    hd95_status: str
    d95_prediction_to_reference: object
    d95_reference_to_prediction: object
    n_prediction: int
    n_reference: int
    n_intersection: int
    prediction_empty: bool
    reference_empty: bool


def evaluate_case(case_id, prediction, reference, grid, reference_grid=None,
                  max_pairs=DEFAULT_MAX_PAIRS):
    """Dice and provisional HD95 for one case. Inputs are not modified.

    ``grid`` is the original grid of the prediction. If the reference mask
    carries its own geometry, pass it as ``reference_grid``: it must be the
    same grid (``inverse.same_grid``) or the call raises.
    """
    if not isinstance(case_id, str) or not case_id:
        raise MetricInputError("case_id must be a non-empty string")
    grid = _grid(grid)
    if reference_grid is not None:
        if not _inverse.same_grid(grid, _grid(reference_grid)):
            raise MetricInputError("prediction and reference are not on the same original grid")
    p = _mask(prediction, grid, "prediction")
    r = _mask(reference, grid, "reference")
    h = hd95(p, r, grid, max_pairs)
    n_p = int(np.count_nonzero(p))
    n_r = int(np.count_nonzero(r))
    return CaseResult(
        case_id=case_id,
        dice=dice(p, r, grid),
        hd95=h.value,
        hd95_status=h.status,
        d95_prediction_to_reference=h.d95_prediction_to_reference,
        d95_reference_to_prediction=h.d95_reference_to_prediction,
        n_prediction=n_p,
        n_reference=n_r,
        n_intersection=int(np.count_nonzero(p & r)),
        prediction_empty=n_p == 0,
        reference_empty=n_r == 0,
    )


@dataclasses.dataclass(frozen=True)
class EvaluationSummary:
    """Counts and denominators across cases (D26). No summary statistics."""

    n_cases: int
    n_empty_prediction: int
    n_empty_reference: int
    n_both_empty: int
    dice_denominator: int
    hd95_denominator: int
    hd95_not_computed: int
    cases: tuple
    metrics_version: str
    hd95_convention: types.MappingProxyType


def summarize(results):
    """Aggregate per-case results; every case counts, nothing is dropped.

    Dice is defined for every case, so its denominator is the number of
    cases. HD95's denominator is the number of cases where it was computed;
    the rest are counted in ``hd95_not_computed``. Raises on an empty list,
    a non-``CaseResult`` entry or duplicate case identifiers.
    """
    results = tuple(results)
    if not results:
        raise MetricInputError("no cases to summarize")
    seen = set()
    for res in results:
        if not isinstance(res, CaseResult):
            raise MetricInputError("summarize expects CaseResult entries")
        if res.case_id in seen:
            raise MetricInputError("duplicate case_id %r" % res.case_id)
        seen.add(res.case_id)
        if not math.isfinite(res.dice):
            raise MetricComputationError("non-finite Dice for case %r" % res.case_id)
    computed = sum(1 for r in results if r.hd95_status == HD95_COMPUTED)
    return EvaluationSummary(
        n_cases=len(results),
        n_empty_prediction=sum(1 for r in results if r.prediction_empty),
        n_empty_reference=sum(1 for r in results if r.reference_empty),
        n_both_empty=sum(1 for r in results if r.prediction_empty and r.reference_empty),
        dice_denominator=len(results),
        hd95_denominator=computed,
        hd95_not_computed=len(results) - computed,
        cases=results,
        metrics_version=METRICS_VERSION,
        hd95_convention=HD95_CONVENTION,
    )


__all__ = [
    "CaseResult", "DEFAULT_MAX_PAIRS", "EvaluationSummary", "HD95Result", "HD95_BOTH_EMPTY",
    "HD95_COMPUTED", "HD95_CONVENTION", "HD95_EMPTY_PREDICTION", "HD95_EMPTY_REFERENCE",
    "METRICS_VERSION", "MetricComputationError", "MetricError", "MetricInputError",
    "boundary_mask", "dice", "directed_distances", "evaluate_case", "hd95", "summarize",
]
