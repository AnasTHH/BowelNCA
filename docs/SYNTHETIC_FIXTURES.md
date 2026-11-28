# Synthetic fixtures (D19 package P1)

`bowelnca.synthetic` builds deterministic, MRI-like 3D phantoms for testing the label mapping (P2), inverse mapping and metrics (P4), split tooling (P7) and run manifests (P8). **Everything it produces is synthetic.** It has no real-data loader, writes no files, and contains no upstream OctreeNCA code. Scope and approval: decision D19 in [`DECISIONS.md`](DECISIONS.md) (synthetic data only, CPU only).

Outputs of this package are test fixtures, not measurements: no number derived from them is a research result.

## Quick use

```python
from bowelnca import synthetic as syn

vol = syn.preset("tube_blob_ras", seed=0)    # SyntheticVolume
vol.image      # float32, shape (i, j, k), read-only
vol.labels     # uint8 source labels, same shape
vol.affine     # float64 4x4, voxel index -> world mm (RAS+)
syn.canonical_digest(vol)                    # bowelnca-digest-v1, SHA-256 hex
```

Custom phantoms: build a `PhantomSpec` from `Tube`, `Blob` and `BodyEllipsoid` structures and call `make_phantom(spec, seed)`. Metadata-only cohorts for P7: `synthetic_cohort(n, seed, ...)`.

## Conventions

| Topic | Convention |
|---|---|
| Array axis order | `(i, j, k)`, C order (row-major); `k` varies fastest |
| World frame | Millimetres, RAS+: x toward Right, y toward Anterior, z toward Superior (NIfTI and nibabel convention) |
| Affine | 4x4 float64; `affine @ (i, j, k, 1)` is the world position of the voxel **centre**. Translation column = world centre of voxel `(0, 0, 0)` (`origin_mm`) |
| Orientation code | Three letters naming the world direction each array axis points toward, for example `RAS`, `LPS`, or `LSA` (coronal: i toward Left, j toward Superior, k toward Anterior). Only axis-aligned affines are generated; all 48 codes (6 axis orders x 8 sign choices) are valid |
| Affine columns | Column `c` = `spacing_mm[c]` x the unit world vector of letter `c` (for example `L` = (-1, 0, 0)) |
| Spacing | `spacing_mm` per array axis, read back exactly from the affine column norms (`spacing_from_affine`). Default 1.25 x 1.25 x 4.8 mm |
| World coordinates | `((a[w,0]*i + a[w,1]*j) + a[w,2]*k) + a[w,3]`, evaluated elementwise in this order (no matrix product), see `world_coordinates` |
| Structures | Defined in world mm. `Tube`: polyline centreline and radius (capsule chain). `Blob` and `BodyEllipsoid`: world-axis-aligned ellipsoid (centre, semi-axes); `BodyEllipsoid` defaults to label 0 |
| Membership | Decided at voxel centres: tube `distance < radius`; ellipsoid `q < 1` with `q = sqrt(sum(((p - c) / a)^2))` |
| Label priority | Structures are painted in list order; a **later structure overwrites an earlier one**, both label and intensity. The label map is single-valued by construction |
| Labels | `uint8`, values 0 to 255 accepted by the generator; the plan's source labels are 0 to 10. The `unexpected_label` preset deliberately contains 11 so P2 can test rejection |
| Boundary clearance | `make_phantom` raises `BoundaryClearanceError` if any voxel centre lies within `1e-6` mm of a structure boundary. Tubes use the exact distance `abs(d - r)`. Ellipsoids use the conservative bound `min(semi_axes) * abs(q - 1)`, which never underestimates the risk, so some valid ellipsoids can be rejected but no ambiguous one is accepted |
| Intensity | Background `background_intensity` (default 0). Inside a structure, `quadratic` profile `I * (1 - 0.5 * s * s)` with normalised distance `s` (tube `d / r`, ellipsoid `q`), or `flat` profile `I`. Polynomial only: no `exp` or other transcendental functions |
| Noise | `noise_sigma` x approximate standard normal per voxel: Irwin-Hall sum of 12 uniforms minus 6, accumulated left to right. Uniform `m` of voxel `n` (C-order linear index) is value `12 n + m` of a counter-based SplitMix64 stream started at `seed`: `mix64(seed + (counter + 1) * 0x9E3779B97F4A7C15 mod 2^64)`, top 53 bits times `2^-53`. Noise is tied to the **array index**, so two layouts of the same physical lattice have identical labels but different noise |
| Float32 | The image is computed in float64 and rounded once to float32 (round to nearest even). NaN voxels (`nan_voxels`) are set after rounding |
| Seed | Integer in `0 .. 2^64 - 1`; it changes only the noise |

## Presets

All presets use seed 0 for the golden digests in `tests/python/golden/p1_digests.json`.

| Name | Orientation, shape | Property |
|---|---|---|
| `tube_blob_ras` | RAS, 64 x 64 x 24 | Body, target tube (label 3), sphere (label 5), ellipsoid (label 1), noise |
| `coronal_anisotropic` | LSA, 64 x 80 x 16 | The same world-space structures in a coronal, non-RAS axis order with a flipped axis and 4.8 mm slices along the third array axis |
| `all_source_labels` | RAS, 64 x 64 x 24 | Labels 0 to 10 all present; label 2 (duodenum distractor) shares a face with label 3 |
| `empty_target` | RAS, 64 x 64 x 24 | No label 3 voxel |
| `uniform_image` | RAS, 64 x 64 x 24 | Image variance exactly 0 (flat profiles, no noise) while labels, including 3, are present |
| `nan_voxel` | RAS, 64 x 64 x 24 | Exactly one NaN image voxel |
| `unexpected_label` | RAS, 64 x 64 x 24 | Contains label 11, outside the source label set |

## Canonical digest (`bowelnca-digest-v1`)

`canonical_digest(vol)` is the SHA-256 (lowercase hex) of this byte sequence:

1. The ASCII magic `bowelnca-digest-v1` followed by one newline (`\n`).
2. A header in canonical JSON: keys sorted, separators `,` and `:` without spaces, ASCII only, UTF-8 encoded, no trailing newline. Keys:
   - `affine`: 4 x 4 nested list of float strings,
   - `arrays`: one object per array in payload order, with `dtype` (`<f4` image, `<u1` labels), `name`, `order` (`"C"`) and `shape`,
   - `digest_version`: `"bowelnca-digest-v1"`,
   - `generator_version`: for example `"bowelnca.synthetic/1.0.0"`,
   - `seed`: integer,
   - `spec`: the canonical JSON of the `PhantomSpec` (shape, spacing, orientation, origin, structures with their kind, geometry, label, intensity and profile, noise sigma, background intensity, NaN voxels).

   **Every float in the header is written as the 16-digit lowercase hex of its IEEE-754 binary64 bit pattern** (big-endian bit order, for example `1.0` -> `3ff0000000000000`), never as a decimal string. Integers are plain JSON integers.
3. For each array in order (image, then labels): an 8-byte little-endian unsigned length in bytes, then the array bytes, converted first to explicit little-endian `<f4` or `<u1` and C order. Byte order and memory layout of the input arrays therefore do not change the digest.

Before hashing, every NaN in the image is replaced by the single quiet-NaN bit pattern `0x7fc00000`, so different NaN payloads give one digest. **Signed zero is preserved as stored** (`+0.0` and `-0.0` give different digests).

`labels_digest(vol)` uses the same layout with only the labels array (and only it listed in `arrays`). It is exact by construction, while the image digest depends on floating-point behaviour. Because the header carries the spec, the seed and the affine, a change to geometry, affine or spec changes both digests even when the arrays do not.

## Golden digests and cross-platform checks

The golden file holds the full and labels digest of every preset at seed 0, with `"synthetic": true` and the generator and digest versions. It is checked three ways:

- `tests/python/test_synthetic.py` regenerates every preset in the current environment and requires exact equality; it also requires that the golden file is byte-identical to a fresh regeneration and that no entry exists that no preset regenerates.
- `python tests/python/p1_digests.py check-independent` regenerates every preset **and** its digest with the pure-Python scalar reference in `tests/python/scalar_reference.py` (standard library only, no NumPy, no code from `bowelnca` beyond reading the spec), which re-implements the affine, rasterisation, noise and digest layout from this document.
- The test suite compares the NumPy image against the scalar reference at a fixed, seed-independent set of 512 voxel positions plus every boundary-adjacent voxel (label differs from a 6-neighbour), with labels exactly equal and an absolute image tolerance of `1e-6`.

Image digests are expected to match exactly across environments because only correctly rounded IEEE operations are used in a fixed order. This is checked, not assumed: CI runs the suite on GitHub-hosted `ubuntu-24.04` (x86_64) and `ubuntu-24.04-arm` (ARM64) runners with Python 3.8 and 3.10 and the pinned NumPy from `env/dev/requirements-dev.lock`. If an environment ever produces a different image digest, label digests must still match exactly, the image must stay within `1e-6` of the scalar reference, and the divergence is reported in the pull request rather than hidden by regenerating goldens in that environment.

## Development environment

```bash
python -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r env/dev/requirements-dev.lock
python -m pytest                                      # tests/python, configured in pyproject.toml
python tests/python/p1_digests.py check               # NumPy regeneration vs golden
python tests/python/p1_digests.py check-independent   # pure-Python regeneration vs golden
```

The lock pins NumPy 1.24.4 (the version planned for the Xavier stack), pytest and hypothesis with hashes, for Python 3.8 to 3.10. Nothing is installed on the Xavier for P1. Tests write nothing inside the repository (Hypothesis keeps no example database; the pytest cache is disabled).
