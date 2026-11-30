# Original-grid inverse mapping and metrics (D19 package P4)

`bowelnca.inverse` maps predictions back to each patient's original acquisition grid and discretizes them there. `bowelnca.metrics` computes per-case Dice and HD95 on that grid. Both modules are synthetic-only development code under D19 (issue #13). They have no I/O, no real-data loader, no upstream code, and use NumPy only. Nothing they produce on synthetic fixtures is a research result.

Decisions implemented: D26 (empty cases and denominators), D27 (HD95 definition), D28 (order of interpolation and discretization) and D33 (HD95 convention, empty predictions, median (IQR), MONAI verification, one shared evaluator). See plan v1.2 section 4 step 8 and section 7.1.

> **Provisional.** D33 accepts the HD95 surface, distance and percentile convention (section 4.2) and the worst-case penalty for empty predictions. The worst-case diagonal convention and the empty-reference and both-empty rules are still pending scientific confirmation, so every summary reports `hd95_reporting_status == "provisional"` and HD95 values are not final. HD95 values from metrics 1.x are superseded.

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

**HD95, approved definition (D27):** `max(d95(P→R), d95(R→P))` in mm on the original grid.

**HD95 implementation convention (D33):**

| Element | Choice | Status |
|---|---|---|
| Surface | Boundary voxels: foreground voxels with at least one 6-connected (face) background neighbour. Voxels outside the array count as background | Approved (D33) |
| Points | Boundary-voxel centres in world mm via the grid affine, so anisotropy and obliqueness are exact | Approved (D33) |
| Distance | Euclidean distance to the nearest boundary-voxel centre of the other mask. Coincident boundary voxels give 0 | Approved (D33) |
| Percentile | `numpy.percentile(q=95, method="linear")` (Hyndman–Fan type 7) per direction. The sample is every boundary-voxel centre of the source mask, each counted once (no surface-area weighting) | Approved (D33) |
| Combination | Maximum of the two directed values | Approved (D27) |

This differs from two common alternatives, and the tests pin the difference:
- **Pooled percentile:** medpy's `hd95` pools both directions before taking one percentile. D27's maximum of directed values does not.
- **Nearest-rank percentile:** this gives a different value from the linear rule.

Published HD95 values computed under other conventions are not directly comparable and must be qualified when cited.

**Empty cases (D33, amending D26 for HD95).** Every case keeps exactly one of four mutually exclusive statuses:

| Prediction | Reference | Status | HD95 | In HD95 denominator | Status of the rule |
|---|---|---|---|---|---|
| non-empty | non-empty | `computed` | computed value | yes | Approved |
| empty | non-empty | `assigned_worst_case_empty_prediction` | the case's worst-case diagonal | yes | Penalty approved; diagonal convention pending |
| non-empty | empty | `not_computed_empty_reference` | `None` | no (unresolved) | **Pending** scientific decision |
| empty | empty | `not_computed_both_empty` | `None` | no (unresolved) | **Pending** scientific decision (Dice = 1 under D26) |

Directed d95 values exist only for `computed`. An empty reference is treated as an audit exception: no real reference is assumed non-empty until the dataset audit shows it, and no such case is dropped silently.

**Worst-case diagonal (`worst_case_diagonal`, pending scientific confirmation).** This is the voxel-extent diagonal of the case's original grid. The field of view is the parallelepiped bounded by the outer voxel faces (continuous indices −0.5 to n−0.5). Its longest chord is one of the four body diagonals, so

`D = max over (s_i, s_j) in {±1}² of ‖M · (s_i·n_i, s_j·n_j, n_k)‖`

where `M` is the affine's 3×3 linear part. Properties:
- Translation cancels.
- On grids with orthogonal columns (axis-aligned, flipped, permuted or rigidly rotated), the four norms are equal to `sqrt(Σ (n_a·s_a)²)`. On sheared grids the longest is used, which can be a mixed-sign diagonal.
- A size-1 axis still contributes its voxel extent.
- `D` is strictly larger than any computed HD95 on the same grid. The largest reachable value is the centre span `‖M·(n−1)‖`, attained by opposite-corner voxels.
- It is fixed per case, from that case's own grid, not a cohort constant.

`HD95_CONVENTION` (a read-only mapping) records every element above, with an `approval` entry per item (`approved…` or `pending…`), its `status` (`provisional` while any item is pending) and its SHA-256 `digest` over canonical JSON. `METRICS_VERSION` is `bowelnca.metrics/2.0.0`.

**Exact search and its limits.** The nearest-distance search is exact brute force, valid for any affine. It runs over two-dimensional tiles (source rows × destination columns) of at most 4,000,000 pairs each and keeps a running minimum per source point, so peak working memory is bounded (about 64 MB for two tile-sized float64 arrays, plus one value per source point) however asymmetric the point counts are. It costs O(N·M) time in the boundary-voxel counts. If `N·M > max_pairs` (default 2.5e8) it raises `MetricComputationError` rather than running for an unbounded time. A faster method, for example with SciPy, would need a separately approved dependency and must be validated against this implementation.

### 4.3 Per-case results and aggregation

`evaluate_case` returns a `CaseResult` with:
- Dice;
- HD95 (a float, or `None`) and its status (section 4.2);
- both directed d95 values;
- the case's worst-case diagonal;
- voxel counts and empty flags;
- `reference_digest` (SHA-256 of the reference mask's shape and packed bits) and `grid_digest` (SHA-256 of the shape and the exact float64 affine). These bind the case to its ground truth and geometry in memory. For real data they identify restricted ground truth, so they are never published, logged or committed (D31);
- the evaluator's `metrics_version` and `hd95_convention_digest`.

A `CaseResult` validates itself on construction, and `summarize` checks every entry again. It rejects any of the following:
- an unknown status;
- a status that disagrees with the empty flags, or empty flags that disagree with the voxel counts;
- a value where none belongs, or a missing value;
- an assigned value other than the diagonal;
- a non-finite or negative HD95, or one above the diagonal;
- a Dice value that differs from the one recomputed from the voxel counts with the D26 formula;
- a digest that is not a lowercase SHA-256 hex string;
- another evaluator version or convention digest.

A legacy result is never relabelled as v2.

`summarize` returns:

| Field | Meaning |
|---|---|
| `n_cases` | All cases |
| `n_hd95_computed`, `n_hd95_assigned_worst_case`, `n_hd95_empty_reference`, `n_hd95_both_empty` | Mutually exclusive HD95 statuses; they sum to `n_cases` |
| `n_empty_prediction`, `n_empty_reference`, `n_both_empty` | Overlapping empty-mask flags: the first two include the both-empty cases |
| `dice_denominator` | All cases |
| `hd95_denominator` | Computed plus worst-case-assigned cases |
| `hd95_unresolved_cases` | Empty-reference plus both-empty cases. `hd95_denominator + hd95_unresolved_cases == n_cases` is checked |
| `hd95_statistics` | **Primary:** `n`, `median`, `q1`, `q3` (type 7) over the HD95 denominator. `available` is false, and the statistics are `None` (never NaN, infinity or 0), when the denominator is 0 |
| `hd95_statistics_computed_only` | Supplementary: the same over computed cases only |
| `metrics_version`, `hd95_convention`, `hd95_convention_digest` | Evaluator identity |
| `hd95_convention_status` | `provisional` while any convention item is pending (fixed, not cohort-dependent) |
| `hd95_cohort_status` | `contains_unresolved_cases` or `no_unresolved_cases` |
| `hd95_reporting_status` | `final` only when the convention is final and the cohort has no unresolved cases; otherwise `provisional` |
| `cases` | Every per-case result |

Nothing is dropped silently. An invalid case raises, so there is no partial aggregate. Duplicate case identifiers and empty input are also rejected. Dice summary statistics, confidence intervals and the bootstrap are outside P4.

**One evaluator (D33).** `evaluate_case` and `summarize` are the only source of reported Dice and HD95 for every arm and for nnU-Net, after `bowelnca.inverse` (D28; nnU-Net export behaviour is verified separately, not assumed). Numbers from a framework's own evaluator are never reported. `assert_same_cohort(*summaries)` re-validates every entry and raises unless all summaries come from this evaluator version and convention, cover identical case identifiers without duplicates, and hold, for each identifier, the same reference mask, the same grid and the same reference counts. Arms are therefore compared on one cohort with identical ground truth; only the predictions may differ.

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
- **D33** (`tests/python/test_hd95_amendment.py`):
  - the diagonal against hand values and an independent corner enumeration on orthogonal, translated, flipped, permuted, rotated, singleton-axis and sheared grids, including a shear whose longest diagonal has mixed signs;
  - computed values stay below the diagonal, whose reachable bound is the centre span, and an empty prediction scores worse than every computed value;
  - every status, inconsistent per-case results, counts and denominator reconciliation, hand-worked median and IQR, unavailable statistics at zero denominator, the provisional guard, the pinned convention digest and the shared-cohort check.
- **MONAI cross-check** (`tests/python/test_hd95_monai_parity.py`): frozen MONAI values on 26 compatible synthetic recipes and one sheared limitation record ([`HD95_MONAI_REFERENCE.md`](HD95_MONAI_REFERENCE.md)). CI checks the frozen fixture; it does not run MONAI.
- **Behaviour:**
  - invalid affines, shapes, probabilities and channel layouts are rejected;
  - inputs are not modified, outputs are read-only, and results are deterministic.

CI runs these tests on `ubuntu-24.04` and `ubuntu-24.04-arm` with Python 3.8 and 3.10 and the pinned NumPy 1.24.4. The P1 golden digests and P2 mappings are unchanged.

## 6. Open decisions

1. **D33 items pending scientific confirmation:** the voxel-extent worst-case diagonal, the empty-reference rule and the both-empty rule (section 4.2). Until they are confirmed, HD95 reporting stays provisional.
2. **Threshold tie and outside-support fill for real data:** evaluation-policy details to freeze before final testing (D28).
3. **Speed for real volumes:** any new runtime dependency, such as SciPy, needs separate approval.
