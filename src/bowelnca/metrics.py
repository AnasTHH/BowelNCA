"""Original-grid 3D evaluation metrics (D19 package P4, D26, D27, D33).

Synthetic development package: no I/O, NumPy only. Contract:
docs/EVALUATION_MAPPING_AND_METRICS.md.

* Inputs are boolean masks of the scored target (class 1, source label 3)
  on the **same original grid**, plus that grid (shape and voxel-centre
  affine in mm). Segmentation (``bowelnca.inverse``) and metric semantics are
  kept separate: this module never thresholds, resamples or maps labels.
* Dice (D26): ``2|P & R| / (|P| + |R|)``; both empty -> 1.0; exactly one
  empty -> 0.0.
* HD95 (D27, approved definition): the maximum of the two directed
  95th-percentile distances, in millimetres on the original grid.
* Surface, distance and percentile convention (accepted under D33):
  surfaces are boundary voxels (foreground with at least one face-adjacent
  background neighbour; outside the array counts as background); distances
  are Euclidean between boundary-voxel centres in world mm via the affine;
  the percentile is NumPy's linear rule (Hyndman-Fan type 7) over the
  unweighted boundary voxels of the source mask.
* Empty cases (D33, amending D26 for HD95): an empty prediction with a
  non-empty reference is retained and assigned the case's fixed worst-case
  value, the voxel-extent diagonal of its original grid in mm
  (``worst_case_diagonal``). An empty reference, and both masks empty,
  stay "not computed" and are counted as unresolved: their scientific rule
  is pending.
* **Provisional:** the diagonal convention and the empty-reference and
  both-empty rules await scientific confirmation (D33), so every summary
  reports ``hd95_reporting_status == "provisional"``. See
  ``HD95_CONVENTION``.
"""

import dataclasses
import hashlib
import json
import math
import types

import numpy as np

from bowelnca import inverse as _inverse

METRICS_VERSION = "bowelnca.metrics/2.0.0"

#: Approval state of each element of the HD95 convention (D33). Values start
#: with "approved" or "pending"; any "pending" item keeps the convention
#: provisional.
_HD95_APPROVAL = {
    "definition_max_of_directed_d95": "approved: D27",
    "surface_distance_percentile": "approved: D33 (scientific lead, as reported by the owner)",
    "empty_prediction_worst_case_penalty": "approved: D33 (scientific lead, as reported by the owner)",
    "median_iqr_reporting": "approved: D33 (scientific lead, as reported by the owner)",
    "worst_case_diagonal_convention": "pending: scientific confirmation of the voxel-extent diagonal (D33)",
    "empty_reference_rule": "pending: scientific decision (D33)",
    "both_empty_rule": "pending: scientific decision (D33)",
}

_HD95_CONVENTION = {
    "version": "bowelnca.hd95-convention/2",
    "definition": "max(d95(prediction->reference), d95(reference->prediction)) in mm on the original grid (D27)",
    "surface": "boundary voxels: foreground voxels with >= 1 face-adjacent (6-connected) background "
               "neighbour; voxels outside the array count as background",
    "points": "boundary-voxel centres in world mm via the grid affine",
    "distance": "Euclidean, to the nearest boundary-voxel centre of the other mask (exact, brute force)",
    "percentile": "numpy.percentile(q=95, method='linear'), Hyndman-Fan type 7, per direction; the "
                  "sample is every boundary-voxel centre of the source mask, each counted once "
                  "(no surface-area weighting)",
    "empty_prediction": "prediction empty, reference non-empty: HD95 = worst-case diagonal of the case's "
                        "original grid; directed d95 values are not defined (None); retained and counted",
    "empty_reference": "reference empty, prediction non-empty: not computed, counted, excluded from the "
                       "HD95 denominator; unresolved",
    "both_empty": "both empty: HD95 not computed, counted, excluded from the HD95 denominator; "
                  "unresolved (Dice = 1 under D26)",
    "worst_case_diagonal": "voxel-extent diagonal: the largest distance between two points of the "
                           "parallelepiped bounded by the outer voxel faces (indices -0.5 to n-0.5), "
                           "max over signs of |M (+-ni, +-nj, nk)| with M the affine's 3x3 linear part; "
                           "translation-free, exact for oblique and sheared grids, fixed per case",
    "aggregation": "median, Q1 and Q3 by numpy.percentile(method='linear') over the HD95 denominator "
                   "(computed + worst-case-assigned cases); computed-only statistics are supplementary; "
                   "no statistic when the denominator is zero",
    "approval": _HD95_APPROVAL,
}


def _canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


#: SHA-256 of the canonical JSON of the HD95 convention. Two evaluations
#: agree on the convention exactly when their digests are equal.
HD95_CONVENTION_DIGEST = hashlib.sha256(_canonical_json(_HD95_CONVENTION).encode("ascii")).hexdigest()

#: "provisional" while any element of the convention is pending, else "final".
#: This is a property of the convention, independent of any cohort.
HD95_CONVENTION_STATUS = ("provisional" if any(v.startswith("pending") for v in _HD95_APPROVAL.values())
                          else "final")

#: The HD95 implementation convention (read-only view; D27, D33).
HD95_CONVENTION = types.MappingProxyType(dict(
    _HD95_CONVENTION,
    approval=types.MappingProxyType(dict(_HD95_APPROVAL)),
    status=HD95_CONVENTION_STATUS,
    digest=HD95_CONVENTION_DIGEST,
))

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
HD95_ASSIGNED_EMPTY_PREDICTION = "assigned_worst_case_empty_prediction"
HD95_EMPTY_REFERENCE = "not_computed_empty_reference"
HD95_BOTH_EMPTY = "not_computed_both_empty"

#: Every HD95 status, mutually exclusive. Statuses in the HD95 denominator
#: carry a value; the others are unresolved and carry none.
HD95_STATUSES = (HD95_COMPUTED, HD95_ASSIGNED_EMPTY_PREDICTION, HD95_EMPTY_REFERENCE, HD95_BOTH_EMPTY)
HD95_DENOMINATOR_STATUSES = (HD95_COMPUTED, HD95_ASSIGNED_EMPTY_PREDICTION)
HD95_UNRESOLVED_STATUSES = (HD95_EMPTY_REFERENCE, HD95_BOTH_EMPTY)

#: Relative slack when checking that a computed HD95 does not exceed the
#: worst-case diagonal (floating-point rounding only: a boundary-centre
#: distance is at most the centre span, which is strictly shorter).
_DIAGONAL_SLACK = 1e-9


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
    return _dice_from_counts(int(np.count_nonzero(p)), int(np.count_nonzero(r)), int(np.count_nonzero(p & r)))


def _dice_from_counts(n_p, n_r, n_i):
    """D26 Dice from voxel counts: both empty -> 1.0, exactly one empty -> 0.0."""
    if n_p == 0 and n_r == 0:
        return 1.0
    if n_p == 0 or n_r == 0:
        return 0.0
    return (2.0 * n_i) / float(n_p + n_r)


def reference_digest(reference):
    """SHA-256 binding a boolean reference mask (shape and packed C-order bits).

    In-memory identity for pairing cases across arms. For real data it
    identifies restricted ground truth: never publish it, log it or commit
    it (D31).
    """
    if type(reference) is not np.ndarray or reference.dtype != np.bool_ or reference.ndim != 3:
        raise MetricInputError("reference_digest expects a 3D boolean numpy.ndarray")
    h = hashlib.sha256(_canonical_json([int(n) for n in reference.shape]).encode("ascii"))
    h.update(np.packbits(np.ascontiguousarray(reference), axis=None).tobytes())
    return h.hexdigest()


def grid_digest(grid):
    """SHA-256 binding a grid: shape and the exact little-endian float64 affine bytes."""
    grid = _grid(grid)
    h = hashlib.sha256(_canonical_json([int(n) for n in grid.shape]).encode("ascii"))
    h.update(np.ascontiguousarray(grid.affine, dtype="<f8").tobytes())
    return h.hexdigest()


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


def worst_case_diagonal(grid):
    """Worst-case HD95 for this grid (D33): the voxel-extent diagonal in mm.

    The field of view is the parallelepiped bounded by the outer voxel faces
    (continuous indices -0.5 to n-0.5 on each axis). Its longest chord is one
    of its four body diagonals, ``M @ (+-ni, +-nj, nk)`` with ``M`` the 3x3
    linear part of the affine, so the result is the largest of their norms.
    Translation cancels. On grids whose columns are orthogonal (axis-aligned,
    flipped, permuted or rigidly rotated) the four norms are equal to
    ``sqrt(sum((n_a * s_a)**2))``; on sheared grids the longest is used.
    """
    grid = _grid(grid)
    m = grid.affine[0:3, 0:3]
    ni, nj, nk = (float(n) for n in grid.shape)
    best = 0.0
    for si in (1.0, -1.0):
        for sj in (1.0, -1.0):
            v = (si * ni, sj * nj, nk)
            comp = [((m[w, 0] * v[0] + m[w, 1] * v[1]) + m[w, 2] * v[2]) for w in range(3)]
            best = max(best, math.sqrt((comp[0] * comp[0] + comp[1] * comp[1]) + comp[2] * comp[2]))
    if not (math.isfinite(best) and best > 0.0):
        raise MetricComputationError("worst-case diagonal is not finite and positive")
    return best


@dataclasses.dataclass(frozen=True)
class HD95Result:
    """HD95 outcome for one case.

    ``value`` is in mm: computed, or the worst-case diagonal for an empty
    prediction, or ``None`` for the unresolved statuses. Directed d95 values
    exist only when both masks are non-empty.
    """

    value: object
    status: str
    d95_prediction_to_reference: object
    d95_reference_to_prediction: object
    n_boundary_prediction: int
    n_boundary_reference: int
    worst_case_diagonal: float


def hd95(prediction, reference, grid, max_pairs=DEFAULT_MAX_PAIRS):
    """HD95 (mm) under ``HD95_CONVENTION`` (D27, D33); see module docstring."""
    grid = _grid(grid)
    p = _mask(prediction, grid, "prediction")
    r = _mask(reference, grid, "reference")
    diagonal = worst_case_diagonal(grid)
    p_empty = not np.any(p)
    r_empty = not np.any(r)
    if p_empty and r_empty:
        return HD95Result(None, HD95_BOTH_EMPTY, None, None, 0, 0, diagonal)
    if r_empty:
        return HD95Result(None, HD95_EMPTY_REFERENCE, None, None, int(np.count_nonzero(boundary_mask(p))), 0,
                          diagonal)
    if p_empty:
        return HD95Result(diagonal, HD95_ASSIGNED_EMPTY_PREDICTION, None, None, 0,
                          int(np.count_nonzero(boundary_mask(r))), diagonal)
    bp = _world_points(boundary_mask(p), grid)
    br = _world_points(boundary_mask(r), grid)
    d_pr = _d95(directed_distances(bp, br, max_pairs))
    d_rp = _d95(directed_distances(br, bp, max_pairs))
    value = max(d_pr, d_rp)
    if not math.isfinite(value):
        raise MetricComputationError("non-finite HD95")
    if value > diagonal * (1.0 + _DIAGONAL_SLACK):
        raise MetricComputationError("computed HD95 exceeds the worst-case diagonal")
    return HD95Result(value, HD95_COMPUTED, d_pr, d_rp, int(bp.shape[0]), int(br.shape[0]), diagonal)


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _is_real(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _validate_case(c):
    """Raise ``MetricInputError`` unless ``c`` is an internally consistent v2 CaseResult."""
    def bad(msg):
        raise MetricInputError("inconsistent CaseResult %r: %s" % (getattr(c, "case_id", None), msg))

    if not isinstance(c.case_id, str) or not c.case_id:
        bad("case_id must be a non-empty string")
    if c.metrics_version != METRICS_VERSION:
        bad("metrics_version %r is not %r" % (c.metrics_version, METRICS_VERSION))
    if c.hd95_convention_digest != HD95_CONVENTION_DIGEST:
        bad("HD95 convention digest does not match this evaluator")
    for name in ("n_prediction", "n_reference", "n_intersection"):
        v = getattr(c, name)
        if not _is_int(v) or v < 0:
            bad("%s must be a non-negative int" % name)
    if c.n_intersection > min(c.n_prediction, c.n_reference):
        bad("n_intersection exceeds a mask size")
    if c.prediction_empty is not (c.n_prediction == 0) or c.reference_empty is not (c.n_reference == 0):
        bad("empty flags disagree with the voxel counts")
    if not _is_real(c.dice) or not 0.0 <= c.dice <= 1.0:
        bad("Dice must be finite and in [0, 1]")
    if c.dice != _dice_from_counts(c.n_prediction, c.n_reference, c.n_intersection):
        bad("Dice does not match the voxel counts (D26)")
    for name in ("reference_digest", "grid_digest"):
        v = getattr(c, name)
        if not isinstance(v, str) or len(v) != 64 or any(ch not in "0123456789abcdef" for ch in v):
            bad("%s must be a lowercase SHA-256 hex digest" % name)
    if not _is_real(c.hd95_worst_case_diagonal) or c.hd95_worst_case_diagonal <= 0.0:
        bad("worst-case diagonal must be finite and positive")
    if c.hd95_status not in HD95_STATUSES:
        bad("unknown HD95 status %r" % (c.hd95_status,))
    expected = (HD95_BOTH_EMPTY if c.prediction_empty and c.reference_empty
                else HD95_EMPTY_REFERENCE if c.reference_empty
                else HD95_ASSIGNED_EMPTY_PREDICTION if c.prediction_empty
                else HD95_COMPUTED)
    if c.hd95_status != expected:
        bad("HD95 status %r does not match the empty flags (expected %r)" % (c.hd95_status, expected))
    directed = (c.d95_prediction_to_reference, c.d95_reference_to_prediction)
    if c.hd95_status == HD95_COMPUTED:
        if not all(_is_real(d) and d >= 0.0 for d in directed):
            bad("directed d95 values must be finite and non-negative")
        if not _is_real(c.hd95) or c.hd95 != max(directed):
            bad("HD95 must equal the larger directed d95")
        if c.hd95 > c.hd95_worst_case_diagonal * (1.0 + _DIAGONAL_SLACK):
            bad("computed HD95 exceeds the worst-case diagonal")
    else:
        if directed != (None, None):
            bad("directed d95 values are defined only when both masks are non-empty")
        if c.hd95_status == HD95_ASSIGNED_EMPTY_PREDICTION:
            if not _is_real(c.hd95) or c.hd95 != c.hd95_worst_case_diagonal:
                bad("an empty prediction must carry exactly the worst-case diagonal")
        elif c.hd95 is not None:
            bad("unresolved statuses carry no HD95 value")


@dataclasses.dataclass(frozen=True)
class CaseResult:
    """Per-case metrics on the original grid, tagged with the evaluator that made them.

    Construction validates internal consistency (status, value, empty flags,
    counts, Dice recomputed from the counts, digest formats, evaluator
    version and convention digest) and raises ``MetricInputError``
    otherwise; ``summarize`` and ``assert_same_cohort`` check again.
    """

    case_id: str
    dice: float
    hd95: object  # float mm, or None when unresolved
    hd95_status: str
    d95_prediction_to_reference: object
    d95_reference_to_prediction: object
    hd95_worst_case_diagonal: float
    n_prediction: int
    n_reference: int
    n_intersection: int
    prediction_empty: bool
    reference_empty: bool
    reference_digest: str  # binds the reference mask; never publish for real data (D31)
    grid_digest: str
    metrics_version: str = METRICS_VERSION
    hd95_convention_digest: str = HD95_CONVENTION_DIGEST

    def __post_init__(self):
        _validate_case(self)


def evaluate_case(case_id, prediction, reference, grid, reference_grid=None,
                  max_pairs=DEFAULT_MAX_PAIRS):
    """Dice and HD95 for one case. Inputs are not modified.

    ``grid`` is the original grid of the prediction. If the reference mask
    carries its own geometry, pass it as ``reference_grid``: it must be the
    same grid (``inverse.same_grid``) or the call raises. This is the single
    evaluator for every arm and for nnU-Net (D33).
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
        hd95_worst_case_diagonal=h.worst_case_diagonal,
        n_prediction=n_p,
        n_reference=n_r,
        n_intersection=int(np.count_nonzero(p & r)),
        prediction_empty=n_p == 0,
        reference_empty=n_r == 0,
        reference_digest=reference_digest(r),
        grid_digest=grid_digest(grid),
    )


@dataclasses.dataclass(frozen=True)
class HD95Statistics:
    """Median and interquartile range of HD95 values (type 7 quantiles).

    ``available`` is False, and the statistics are ``None``, when ``n`` is 0.
    """

    n: int
    available: bool
    median: object
    q1: object
    q3: object


def hd95_statistics(values):
    """Median, Q1 and Q3 (``numpy.percentile``, method ``linear``) of finite HD95 values."""
    values = [float(v) for v in values]
    if not all(math.isfinite(v) and v >= 0.0 for v in values):
        raise MetricComputationError("HD95 statistics need finite, non-negative values")
    if not values:
        return HD95Statistics(0, False, None, None, None)
    q1, median, q3 = (float(x) for x in np.percentile(np.asarray(values, dtype=np.float64), [25, 50, 75],
                                                       method="linear"))
    return HD95Statistics(len(values), True, median, q1, q3)


@dataclasses.dataclass(frozen=True)
class EvaluationSummary:
    """Counts, denominators and HD95 median (IQR) across cases (D26, D33).

    HD95 status counts are mutually exclusive and sum to ``n_cases``. The
    ``n_empty_*`` counts are overlapping flags: ``n_empty_prediction`` and
    ``n_empty_reference`` both include the both-empty cases.
    """

    n_cases: int
    # Mutually exclusive HD95 outcomes.
    n_hd95_computed: int
    n_hd95_assigned_worst_case: int
    n_hd95_empty_reference: int
    n_hd95_both_empty: int
    # Overlapping empty-mask flags.
    n_empty_prediction: int
    n_empty_reference: int
    n_both_empty: int
    # Denominators.
    dice_denominator: int
    hd95_denominator: int
    hd95_unresolved_cases: int
    # HD95 statistics: primary over the denominator, computed-only supplementary.
    hd95_statistics: HD95Statistics
    hd95_statistics_computed_only: HD95Statistics
    # Evaluator identity and status.
    metrics_version: str
    hd95_convention: types.MappingProxyType
    hd95_convention_digest: str
    hd95_convention_status: str
    hd95_cohort_status: str
    hd95_reporting_status: str
    cases: tuple


def summarize(results):
    """Aggregate per-case results; every case counts, nothing is dropped.

    Dice is defined for every case, so its denominator is the number of
    cases. The HD95 denominator is the computed plus worst-case-assigned
    cases; empty-reference and both-empty cases are counted as unresolved.
    Raises on an empty list, a non-``CaseResult`` entry, an inconsistent
    entry, duplicate case identifiers, or entries from another evaluator
    version or convention.
    """
    results = tuple(results)
    if not results:
        raise MetricInputError("no cases to summarize")
    seen = set()
    for res in results:
        if not isinstance(res, CaseResult):
            raise MetricInputError("summarize expects CaseResult entries")
        _validate_case(res)
        if res.case_id in seen:
            raise MetricInputError("duplicate case_id %r" % res.case_id)
        seen.add(res.case_id)
    by_status = {s: [r for r in results if r.hd95_status == s] for s in HD95_STATUSES}
    n_den = len(by_status[HD95_COMPUTED]) + len(by_status[HD95_ASSIGNED_EMPTY_PREDICTION])
    n_unresolved = len(by_status[HD95_EMPTY_REFERENCE]) + len(by_status[HD95_BOTH_EMPTY])
    if n_den + n_unresolved != len(results):
        raise MetricComputationError("HD95 denominator does not reconcile with the case count")
    cohort = "contains_unresolved_cases" if n_unresolved else "no_unresolved_cases"
    reporting = "final" if HD95_CONVENTION_STATUS == "final" and not n_unresolved else "provisional"
    return EvaluationSummary(
        n_cases=len(results),
        n_hd95_computed=len(by_status[HD95_COMPUTED]),
        n_hd95_assigned_worst_case=len(by_status[HD95_ASSIGNED_EMPTY_PREDICTION]),
        n_hd95_empty_reference=len(by_status[HD95_EMPTY_REFERENCE]),
        n_hd95_both_empty=len(by_status[HD95_BOTH_EMPTY]),
        n_empty_prediction=sum(1 for r in results if r.prediction_empty),
        n_empty_reference=sum(1 for r in results if r.reference_empty),
        n_both_empty=sum(1 for r in results if r.prediction_empty and r.reference_empty),
        dice_denominator=len(results),
        hd95_denominator=n_den,
        hd95_unresolved_cases=n_unresolved,
        hd95_statistics=hd95_statistics(r.hd95 for r in results if r.hd95_status in HD95_DENOMINATOR_STATUSES),
        hd95_statistics_computed_only=hd95_statistics(r.hd95 for r in by_status[HD95_COMPUTED]),
        metrics_version=METRICS_VERSION,
        hd95_convention=HD95_CONVENTION,
        hd95_convention_digest=HD95_CONVENTION_DIGEST,
        hd95_convention_status=HD95_CONVENTION_STATUS,
        hd95_cohort_status=cohort,
        hd95_reporting_status=reporting,
        cases=results,
    )


def assert_same_cohort(*summaries):
    """Raise unless all summaries score the same cases against the same references.

    Arms (and nnU-Net) are compared only when every summary was produced by
    the same evaluator version and HD95 convention, covers the same case
    identifiers, and, for each identifier, holds the same reference mask
    (``reference_digest``), the same original grid (``grid_digest``) and the
    same reference counts. Every entry is re-validated first. The digests
    are in-memory bindings; for real data they must never be published (D31).
    """
    if len(summaries) < 2 or not all(isinstance(s, EvaluationSummary) for s in summaries):
        raise MetricInputError("assert_same_cohort needs two or more EvaluationSummary objects")

    def binding(s):
        if (s.metrics_version, s.hd95_convention_digest) != (METRICS_VERSION, HD95_CONVENTION_DIGEST):
            raise MetricInputError("summary comes from a different evaluator or HD95 convention")
        out = {}
        for c in s.cases:
            if not isinstance(c, CaseResult):
                raise MetricInputError("summary holds a non-CaseResult entry")
            _validate_case(c)
            if c.case_id in out:
                raise MetricInputError("duplicate case_id %r" % c.case_id)
            out[c.case_id] = (c.reference_digest, c.grid_digest, c.n_reference, c.reference_empty)
        return out

    first = binding(summaries[0])
    for s in summaries[1:]:
        other = binding(s)
        if sorted(other) != sorted(first):
            raise MetricInputError("summaries do not cover the same cases")
        for case_id, ref in first.items():
            if other[case_id] != ref:
                raise MetricInputError("case %r has a different reference or grid between summaries" % case_id)


__all__ = [
    "CaseResult", "DEFAULT_MAX_PAIRS", "EvaluationSummary", "HD95Result", "HD95Statistics",
    "HD95_ASSIGNED_EMPTY_PREDICTION", "HD95_BOTH_EMPTY", "HD95_COMPUTED", "HD95_CONVENTION",
    "HD95_CONVENTION_DIGEST", "HD95_CONVENTION_STATUS", "HD95_DENOMINATOR_STATUSES", "HD95_EMPTY_REFERENCE",
    "HD95_STATUSES", "HD95_UNRESOLVED_STATUSES", "METRICS_VERSION", "MetricComputationError", "MetricError",
    "MetricInputError", "assert_same_cohort", "boundary_mask", "dice", "directed_distances", "evaluate_case",
    "grid_digest", "hd95", "hd95_statistics", "reference_digest", "summarize", "worst_case_diagonal",
]
