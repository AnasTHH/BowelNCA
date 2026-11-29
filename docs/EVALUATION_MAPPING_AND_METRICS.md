# Original-grid inverse mapping and metrics (D19 package P4)

`bowelnca.inverse` maps predictions back to each patient's original acquisition grid and discretizes them there. `bowelnca.metrics` computes per-case Dice and HD95 on that grid. Both modules are synthetic-only development code under D19 (issue #13). They have no I/O, no real-data loader, no upstream code, and use NumPy only. Nothing they produce on synthetic fixtures is a research result.

Decisions implemented: D26 (empty cases and denominators), D27 (HD95 definition), D28 (order of interpolation and discretization). See plan v1.2 section 4 step 8 and section 7.1.

> **Provisional.** The HD95 *surface* convention (section 4.2) is a proposed implementation detail that D27 did not approve. It must be agreed by Dr. Iyad before any scientific use. Until then, HD95 values from this module are for development only.

## 1. Grid convention

A `Grid` is a shape `(ni, nj, nk)` plus a 4x4 affine. This is the same convention as P1 ([`SYNTHETIC_FIXTURES.md`](SYNTHETIC_FIXTURES.md)):

| Topic | Convention |
|---|---|
| Axis order | `(i, j, k)`, C order |
| Affine meaning | `affine @ (i, j, k, 1)` is the world position, in mm, of the voxel **centre** |
| Accepted affines | Plain `numpy.ndarray` of shape (4, 4), real dtype, all finite. Last row exactly `(0, 0, 0, 1)`. Column norms (spacings) between 1e-3 and 1e3 mm. Translation within ±1e6 mm. 3x3 condition number below 1e8. **Oblique and sheared affines are accepted** |
| Grid size | At most 50,000,000 voxels |
| Same grid | Equal shapes, and every affine entry equal within 1e-6 mm (`same_grid`) |

P1 generates only axis-aligned affines. P4's oblique and sheared coverage comes from hand-built affines in `tests/python/test_inverse.py` and `test_metrics.py`, not from P1 fixtures.

## 2. Coordinate mapping and interpolation

- For each original-grid voxel centre `o`, the continuous prediction-grid index is `p = A_pred⁻¹ A_orig o`. The composed matrix comes from `numpy.linalg.solve(A_pred, A_orig)` (no explicit inverse). It is applied elementwise as `((m[r,0]*i + m[r,1]*j) + m[r,2]*k) + m[r,3]`.
- **Snapping:** a coordinate within `1e-6` voxel of an integer is snapped to it. Identity and integer-shift mappings are therefore exact.
- **Support:** the hull of the prediction-grid voxel centres, `[0, n−1]` on each axis, with a `1e-6` voxel tolerance (values within it are clamped onto the hull). There is **no extrapolation and no edge clamping**: points in the outer half-voxel shell are outside. A size-1 axis supports only coordinate 0.
- **Trilinear interpolation** on the voxel-centre lattice, in float64. The lower corner is `min(floor(p), n−2)`; weights are `1−f` (lower) and `f` (upper) per axis. The 8 corners are summed in a fixed order. This reproduces any field that is linear in world coordinates exactly, which the tests check on anisotropic, permuted or flipped, oblique and sheared pairs.

### Outside-support policy

| `outside` | Behaviour |
|---|---|
| `"error"` (default) | Raise `OutsideSupportError`, which carries `n_outside`, if any original voxel is outside support |
| `"fill"` | Requires an explicit `fill`. Binary: one probability in [0, 1]. Arm D: four probabilities summing to 1 |

No fill value has a default, and the module assigns no clinical meaning to padding. Which fill (if any) applies to real data is decided with P3 preprocessing and the frozen evaluation policy. Every result carries a boolean `support_mask` and `n_outside`.

## 3. Discretization (D28)

Order: **interpolate probabilities, then discretize on the original grid.** Nothing is resized as an array, and nothing is interpolated after thresholding. `test_falsification_*` shows the two orders give different masks.

| Arm | Input | Discretization |
|---|---|---|
| A and B | `(i, j, k)` float32 or float64 class-1 probability, finite, in [0, 1]. 4-D input is rejected, so the binary path never guesses channel meaning | `ThresholdPolicy(threshold=0.5, comparison=">")`, explicit and recorded in `metadata`. Foreground is `p > t` |
| D | `(4, i, j, k)` float32 or float64, channel-first, in `labels.ARM_D_CLASS_NAMES` order (0 background, 1 jejunum-ileum, 2 lower-GI context, 3 upper-GI context). Each voxel must sum to 1 within 1e-4, so logits are rejected | Each channel is interpolated separately, then argmax is taken on the original grid |

- **Tie rule (both arms): ties go to the lower class index.** A binary `p == t` is background (`">="` is available as an explicit policy). An Arm D tie picks the lowest class. This is an evaluation-policy detail to freeze before final testing (D28).
- **Scored mask:** class 1 only, which comes from source label 3. Duodenum (source label 2) is never scored: it is class 0 in the binary map and class 3 in Arm D.
- **Outputs:** `OriginalGridPrediction(target_mask, classes, probabilities, support_mask, n_outside, metadata)`. All arrays are new and read-only. `metadata` records the module version, threshold policy, tie rule, both geometries, snapping tolerance and outside policy.
- **Inputs:** never modified. Read-only, non-contiguous and big-endian inputs are accepted.

## 4. Reference labels and metrics

### 4.1 Reference labels

- Reference labels are validated with P2 (`labels.validate_source_labels`); unexpected labels or float label arrays fail closed.
- If the label grid is the original grid, the scored reference is `labels.target_mask` (source label 3).
- Otherwise the labels are resampled by **nearest neighbour only**: half-up rounding, `floor(x + 0.5)`, after snapping. Any target voxel outside support raises, because labels are never filled.
- A label map is never linearly interpolated.

### 4.2 Metrics (`bowelnca.metrics`)

Inputs are boolean masks of the scored target on one original `Grid`. A reference with its own geometry must pass `same_grid`, or the call raises. This module never thresholds, resamples or maps labels.

**Dice (D26):** `2|P ∩ R| / (|P| + |R|)`. Both empty gives 1.0, and exactly one empty gives 0.0.

**HD95, approved definition (D27):** `max(d95(P→R), d95(R→P))` in mm on the original grid. It is not computed when either mask is empty, and no penalty value is substituted (D26).

**HD95 implementation convention, PROVISIONAL (D27 detail pending agreement):**

| Element | Choice |
|---|---|
| Surface | Boundary voxels: foreground voxels with at least one 6-connected (face) background neighbour. Voxels outside the array count as background |
| Points | Boundary-voxel centres in world mm via the grid affine, so anisotropy and obliqueness are exact |
| Distance | Euclidean distance to the nearest boundary-voxel centre of the other mask. Coincident boundary voxels give 0 |
| Percentile | `numpy.percentile(q=95, method="linear")` (Hyndman–Fan type 7) per direction |
| Combination | Maximum of the two directed values |

This differs from two common alternatives, and the tests pin the difference:
- **Pooled percentile:** medpy's `hd95` pools both directions before taking one percentile. D27's maximum of directed values does not.
- **Nearest-rank percentile:** this gives a different value from the linear rule.

`HD95_CONVENTION` exposes the full convention, including its status, and every summary carries it.

**Exact search and its limits.** The nearest-distance search is exact brute force, valid for any affine. It runs over two-dimensional tiles (source rows × destination columns) of at most 4,000,000 pairs each and keeps a running minimum per source point, so peak working memory is bounded (about 64 MB for two tile-sized float64 arrays, plus one value per source point) however asymmetric the point counts are. It costs O(N·M) time in the boundary-voxel counts. If `N·M > max_pairs` (default 2.5e8) it raises `MetricComputationError` rather than running for an unbounded time. A faster method, for example with SciPy, would need a separately approved dependency and must be validated against this implementation.

### 4.3 Per-case results and aggregation

`evaluate_case` returns a `CaseResult` with:
- Dice;
- HD95 (a float, or `None`) and its status: `computed`, `not_computed_empty_prediction`, `not_computed_empty_reference` or `not_computed_both_empty`;
- both directed d95 values;
- voxel counts;
- empty flags.

`summarize` returns:
- `n_cases`;
- the counts of empty predictions, empty references and both empty;
- `dice_denominator`, which is all cases;
- `hd95_denominator`, the cases where HD95 was computed;
- `hd95_not_computed`;
- every per-case result;
- the metrics version and the HD95 convention.

Nothing is dropped silently. An invalid case raises, so there is no partial aggregate. Duplicate case identifiers and empty input are also rejected. Summary statistics, confidence intervals and the bootstrap are outside P4.

## 5. Verification

- **Independent reference** (`tests/python/p4_reference.py`): standard library only, with no NumPy and no `bowelnca` imports. It has its own Gauss–Jordan 4x4 solve, voxel-by-voxel mapping, trilinear interpolation, nearest neighbour, argmax, boundary, linear percentile, HD95 and Dice.
  - Probability parity with it: 1e-12.
  - HD95 parity: 1e-9 mm.
  - Dice parity: 1e-15.
- **Analytic cases:**
  - identity, integer-shift and half-voxel-shift values;
  - exact reproduction of linear fields;
  - single voxels 3 slices apart at 4.8 mm, which gives 14.4 mm;
  - parallel rods 9.6 mm apart;
  - the directed asymmetry `{x}` vs `{x, y}`, which gives 0.95·|x−y|;
  - the hand-worked max-of-directed vs pooled vs nearest-rank example;
  - HD95 invariance under rigid motion of the grid.
- **Geometry and integration:**
  - all 48 P1 orientations of one lattice;
  - P2 mappings round-tripped through both arms;
  - reoriented P1 label maps resampled to the original grid.
- **Behaviour:**
  - invalid affines, shapes, probabilities and channel layouts are rejected;
  - inputs are not modified, outputs are read-only, and results are deterministic.

CI runs these tests on `ubuntu-24.04` and `ubuntu-24.04-arm` with Python 3.8 and 3.10 and the pinned NumPy 1.24.4. The P1 golden digests and P2 mappings are unchanged.

## 6. Open decisions

1. **D27 surface convention and quantile rule** (section 4.2): the scientific lead's agreement is needed before scientific use.
2. **Threshold tie and outside-support fill for real data:** evaluation-policy details to freeze before final testing (D28).
3. **Speed for real volumes:** any new dependency, such as SciPy, needs separate approval.
