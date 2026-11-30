# HD95 MONAI reference cross-check (D33)

D33 requires the HD95 implementation in `bowelnca.metrics` to be checked against MONAI's `HausdorffDistanceMetric(percentile=95)` with spacing set, on synthetic cases (issue #15). This page records how the reference values are produced, how CI uses them and what the comparison does and does not show. It is synthetic development evidence only: no real data and no research result.

## 1. Design

| Part | File | Role |
|---|---|---|
| Recipes | `tests/python/hd95_reference_recipes.py` | Frozen parameters (grid shape, spacing, orientation, origin, and the boxes, ellipsoids and voxels whose union is each mask). NumPy only, no `bowelnca` import. `RECIPE_DIGEST` freezes the parameters and each case's `mask_digest` freezes the rasterized masks |
| Generator | `tests/reference/monai_hd95_reference.py` | Run by hand in the isolated environment. Computes every value with MONAI. Imports neither `bowelnca` nor any production HD95 code. Outside pytest's `testpaths`. Fails closed (section 3) |
| Frozen values | `tests/python/hd95_monai_reference_values.py` | Generated. MONAI scalars, the recipe digest, the tolerance, the exact MONAI call, the sanitized environment (exact Python version, platform and every installed distribution), and a `VALUES_DIGEST` over all of it |
| Parity test | `tests/python/test_hd95_monai_parity.py` | Runs in the normal CPU suite on all four CI platforms. Regenerates the masks, checks their digests, binds the frozen environment to the committed lock, and compares `bowelnca.metrics.hd95` with the frozen MONAI values |
| Generator regressions | `tests/python/test_hd95_reference_generator.py` | Dependency-free tests of the generator's fail-closed checks: truncated, extra, reordered or tampered cases, metadata and spacing mismatches, wrong interpreter, platform or package closure |
| Environment | `env/reference/requirements-hd95-reference.in` and `.lock` | Isolated, hash-pinned reference environment. Not a runtime, dev or CI dependency |

**CI verifies parity with the frozen fixture. It does not run MONAI.** Live MONAI execution happens only when someone regenerates or re-checks the values by hand (section 3).

## 2. The MONAI call

| Setting | Value |
|---|---|
| Class | `monai.metrics.HausdorffDistanceMetric` |
| `include_background` | `True`: the single channel is the scored target |
| `distance_metric` | `"euclidean"` |
| `percentile` | `95` |
| `directed` | `False`: the maximum of the two directed values, as in D27 |
| `reduction` | `"none"`, one value per case |
| Tensors | `y_pred`, `y`: float32 in {0, 1}, shape `(1, 1, ni, nj, nk)` (batch, channel, i, j, k) |
| Spacing | The affine's column norms in array axis order (i, j, k) |

MONAI's HD95 path (read in the source of the pinned release) has six steps:
1. scipy `binary_erosion` with the default 6-connected cross, where outside the array counts as background;
2. XOR gives the edges;
3. a spacing-scaled Euclidean distance transform to the other mask's edge voxels;
4. a cast of the distances to float32;
5. `torch.quantile` (linear, type 7) per direction;
6. the maximum of the two directions.

On grids with orthogonal columns this is the same convention as D33.

**Compatibility.** MONAI takes spacing only. Index-space distances scaled by the column norms equal world distances exactly when the affine's columns are orthogonal: axis-aligned, flipped, permuted or rigidly rotated (oblique) grids. `monai_compatible` checks orthogonality with a relative tolerance of 1e-9. A sheared grid is outside MONAI's contract. Its single recipe is a documented limitation, not a failed parity case.

**Empty masks** are not compared. MONAI returns NaN or infinity with a warning, whereas the D33 penalty and unresolved statuses are this project's own policy. No recipe has an empty mask; the generator treats MONAI's empty-mask warning as an error, and the test checks it too.

## 3. Reproducing the values

The supported combination is CPython 3.11 on Linux x86_64 only, with no GPU. Create the environment with the standard `venv` module, which installs only `pip` besides the lock. Tools that add other packages (for example `wheel`) produce an environment the generator refuses.

```bash
python3.11 -m venv /tmp/hd95-ref            # outside the checkout
/tmp/hd95-ref/bin/python -m pip install --require-hashes --no-deps \
    -r env/reference/requirements-hd95-reference.lock
/tmp/hd95-ref/bin/python -m pip check
# regenerate and compare with the committed values (prints a run record):
/tmp/hd95-ref/bin/python -I tests/reference/monai_hd95_reference.py \
    --check tests/python/hd95_monai_reference_values.py
# only after a reviewed change to the recipes or the pin:
/tmp/hd95-ref/bin/python -I tests/reference/monai_hd95_reference.py \
    --write tests/python/hd95_monai_reference_values.py
```

**Fail-closed rules.** Before anything is generated, written or checked, the generator compares the running environment with the approved one. It must be CPython 3.11 on Linux x86_64, and the installed distributions (PEP 503 normalized names, `pip` excepted) must be exactly the 13 packages and versions of the committed lock. Anything else stops the run, so a value is never written from an unapproved environment.

`--check` then requires **exact** equality with the committed file:
- the values digest;
- every metadata field, compared against the declared constants (recipe version and digest, tolerance, MONAI call);
- the environment record, including the Python patch version;
- the case count, order and unique names against the recipes;
- each case's fields, mask digest and compatibility flag;
- each spacing, within a 1e-12 relative allowance for the one-ulp libm differences between platforms;
- every MONAI scalar, bit for bit, as a finite non-negative float.

A truncated or extended record is rejected even if its digest was recomputed to match. The historical cross-pin comparison described under "Pin provenance and review" was exploratory and is not part of this path.

The generator uses only tensors generated in memory. It loads no files, downloads no models or bundles, deserializes no checkpoints or pickles, uses no network and touches no restricted data.

**Pin provenance and review.**

| Package | Version | Source |
|---|---|---|
| monai | 1.6.1 | PyPI |
| torch | 2.14.1+cpu | Official PyTorch CPU wheel index, by exact URL and SHA-256 |
| scipy | 1.15.3 | PyPI |
| numpy | 1.24.4 | PyPI; the same as the production pin |
| Transitive packages | as locked | PyPI only, every wheel hash-pinned, resolved with `--exclude-newer 2026-11-01` |

Python 3.11, not 3.10, is required because the advisory-free `filelock` releases need it.

**Advisory check (30 Nov 2026).** All 13 locked packages were queried in one request to the OSV batch API (`https://api.osv.dev/v1/querybatch`, ecosystem `PyPI`, exact versions). OSV's PyPI data uses public versions, so the local version label was dropped for torch: `2.14.1+cpu` was queried as `2.14.1`. No advisories were returned for any package. To repeat the check:

```python
import json, re, urllib.request
pins = {}
for line in open("env/reference/requirements-hd95-reference.lock"):
    m = re.match(r"^([A-Za-z0-9._-]+)==(\S+)", line)
    if m:
        pins[m.group(1)] = m.group(2)
pins["torch"] = "2.14.1"  # public version of 2.14.1+cpu
query = {"queries": [{"package": {"name": k, "ecosystem": "PyPI"}, "version": v} for k, v in pins.items()]}
req = urllib.request.Request("https://api.osv.dev/v1/querybatch", data=json.dumps(query).encode(),
                             headers={"Content-Type": "application/json"})
for (k, v), r in zip(pins.items(), json.load(urllib.request.urlopen(req))["results"]):
    print(k, v, [x["id"] for x in r.get("vulns", [])])
```

Limits of this check:
- OSV aggregates GitHub, PyPA and other advisory databases; it is not a guarantee that no vulnerability exists.
- It covers advisories published by the date of the query only, so it should be repeated before any regeneration.
- It does not cover the CPython interpreter or system libraries.
- The PyTorch CPU wheel is matched to the public `torch` release by version number only.

The originally proposed pin (MONAI 1.3.2, torch 2.4.1+cpu) carried 43 known advisories, so it was replaced through issue #15. Its values on these recipes differ from 1.6.1 by at most 1.9e-6 mm, which is float32 rounding.

## 4. Tolerance (predeclared)

`|bowelnca − MONAI| ≤ ATOL_MM + RTOL · |MONAI|`, with `ATOL_MM = 1e-6` mm and `RTOL = 1e-5`. Both were fixed in `hd95_reference_recipes.py` before any comparison was run.

MONAI's distances are rounded to float32, whose unit roundoff is 2⁻²⁴ ≈ 6e-8, so a handful of roundings stay about two orders of magnitude below `RTOL`. `ATOL_MM` covers values at or near 0 mm. The tolerance was not tuned to the observed differences.

## 5. Run record (30 Nov 2026)

Generated in the pinned environment: CPython 3.11.18, Linux x86_64, MONAI 1.6.1, torch 2.14.1+cpu, SciPy 1.15.3, NumPy 1.24.4. The frozen record lists the full installed closure of 13 packages.
- `--check` passed: all 27 cases regenerated bit for bit, and the metadata, environment and masks matched.
- The gate refused an environment with two extra packages (`wheel`, `packaging`) and a Python 3.10 environment before generating anything.
- A clean install from the lock passed `pip check`.
- The same values were obtained under CPython 3.10.20 with the same package versions.

`bowelnca` values come from `bowelnca.metrics/2.0.0` with NumPy 1.24.4.

| Recipe | Grid | MONAI (mm) | bowelnca (mm) | abs diff (mm) | rel diff |
|---|---|---|---|---|---|
| `identity_zero` | axis | 0.000000 | 0.000000 | 0.00e+00 | 0.00e+00 |
| `anisotropic_offset_boxes` | axis | 4.079216 | 4.079216 | 8.43e-08 | 2.07e-08 |
| `unequal_surfaces_directed_max` | axis | 9.486833 | 9.486833 | 3.62e-07 | 3.81e-08 |
| `boundary_touching` | axis | 4.800000 | 4.800000 | 1.91e-07 | 3.97e-08 |
| `single_voxels_far_apart` | axis | 21.799999 | 21.800000 | 7.63e-07 | 3.50e-08 |
| `flipped_axes` | flip | 3.000000 | 3.000000 | 0.00e+00 | 0.00e+00 |
| `permuted_axes` | permutation | 2.200000 | 2.200000 | 4.77e-08 | 2.17e-08 |
| `oblique_rotation` | rotation | 2.500000 | 2.500000 | 1.78e-15 | 7.11e-16 |
| `rod_versus_slab` | axis | 10.800000 | 10.800000 | 1.91e-07 | 1.77e-08 |
| `multi_component` | axis | 10.257746 | 10.257746 | 9.91e-08 | 9.67e-09 |
| `seeded_00_axis` | axis | 7.995374 | 7.995374 | 2.16e-07 | 2.70e-08 |
| `seeded_01_flip` | flip | 12.912184 | 12.912184 | 4.07e-07 | 3.15e-08 |
| `seeded_02_permutation` | permutation | 5.416807 | 5.416807 | 2.98e-09 | 5.51e-10 |
| `seeded_03_rotation` | rotation | 9.011794 | 9.011795 | 7.12e-07 | 7.90e-08 |
| `seeded_04_axis` | axis | 18.417742 | 18.417742 | 4.62e-07 | 2.51e-08 |
| `seeded_05_flip` | flip | 4.849022 | 4.849022 | 4.70e-07 | 9.69e-08 |
| `seeded_06_permutation` | permutation | 12.600000 | 12.600000 | 3.81e-07 | 3.03e-08 |
| `seeded_07_rotation` | rotation | 9.822052 | 9.822052 | 2.86e-07 | 2.91e-08 |
| `seeded_08_axis` | axis | 8.474957 | 8.474957 | 8.77e-08 | 1.03e-08 |
| `seeded_09_flip` | flip | 13.645883 | 13.645882 | 4.44e-07 | 3.25e-08 |
| `seeded_10_permutation` | permutation | 11.980913 | 11.980913 | 5.00e-07 | 4.17e-08 |
| `seeded_11_rotation` | rotation | 12.849380 | 12.849381 | 1.15e-06 | 8.95e-08 |
| `seeded_12_axis` | axis | 20.626848 | 20.626849 | 7.87e-07 | 3.82e-08 |
| `seeded_13_flip` | flip | 13.370000 | 13.370000 | 1.14e-07 | 8.56e-09 |
| `seeded_14_permutation` | permutation | 10.217996 | 10.217996 | 6.53e-07 | 6.39e-08 |
| `seeded_15_rotation` | rotation | 8.700919 | 8.700919 | 3.40e-07 | 3.91e-08 |
| `sheared_limitation` | shear (not comparable) | 7.431157 | 7.032072 | 3.99e-01 | 5.37e-02 |

**Result.**
- **Compatible grids (26 recipes):** largest absolute difference 1.15e-6 mm, largest relative difference 9.7e-8. All are within the tolerance and consistent with float32 rounding on MONAI's side.
- **Shear (1 recipe, not comparable):** spacing-only MONAI differs by 0.40 mm (5.4 %). This is the size of the error a spacing-only implementation makes on a sheared grid, and why `bowelnca.metrics` uses the full affine.

## 6. Limitations

- **Not a complete validation:** 26 small synthetic recipes are covered, run on one platform for the generator. CI checks the frozen scalars on four platforms; it does not run MONAI.
- **Shear:** sheared and other non-orthogonal grids cannot be compared with MONAI, so their correctness rests on the independent pure-Python reference (`tests/python/p4_reference.py`) and the analytic tests.
- **Empty cases:** the empty-case penalties and statuses have no MONAI counterpart.
- **Regeneration:** any change to the recipes, the MONAI call or the pin needs a reviewed regeneration with `--write` and a new run record.
