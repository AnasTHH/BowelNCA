# Source-label mapping (D19 package P2)

`bowelnca.labels` maps source annotation labels to the training classes of the binary arms (A and B) and of Arm D. It follows plan v1.2 section 3.1 and issue #10. It is a pure NumPy module: it reads and writes no files, has no data loader and adds no dependency. It is tested on synthetic data only (D19). Nothing here is a research result.

## Mapping table

| Source label | Binary (Arms A and B) | Arm D |
|---:|---:|---:|
| 0 | 0 | 0 (background) |
| 1 to 2 (stomach, duodenum) | 0 | 3 (upper-GI context) |
| 3 | **1** | **1** (jejunum-ileum, excluding duodenum) |
| 4 to 10 (lower-GI, including appendix and rectum) | 0 | 2 (lower-GI context) |
| Anything else | rejected | rejected |

- **Class 1 is the only scored target in every arm**, and it comes from source label 3 alone. Duodenum (source label 2) is never part of it.
- **Arm D's classes 2 and 3 are auxiliary context.** They are not new clinical targets.
- **Primary contrast unchanged.** The confirmatory comparison remains Arm B minus Arm A at n = 40 (D02).
- **Single-valued by construction.** The mapping is a function of the source label, so every voxel gets exactly one class and no assignments overlap.

## API

| Name | Purpose |
|---|---|
| `map_binary(labels)` | Binary classes for Arms A and B |
| `map_arm_d(labels)` | Arm D classes 0 to 3 |
| `target_mask(labels)` | Boolean mask of source label 3 (the scored target), after the same validation |
| `validate_source_labels(labels)` | Validates a complete array; returns `None` or raises |
| `BINARY_TABLE`, `ARM_D_TABLE` | Read-only mappings from source label to class |
| `SOURCE_LABELS`, `TARGET_SOURCE_LABEL`, `TARGET_CLASS` | `0..10`, `3`, `1` |
| `LABEL_MAPPING_VERSION` | `"bowelnca.labels/1.0.0"`, for run manifests (P8) |

## Input contract (fail closed)

The **whole** input is validated before anything is mapped. If validation fails, nothing is returned and the input is untouched.

| Input | Behaviour |
|---|---|
| Plain `numpy.ndarray`, integer dtype (`int8` to `int64`, `uint8` to `uint64`, either byte order), any shape with at least one dimension and at least one element, every value in 0 to 10 | Accepted |
| Any value below 0 or above 10, including 11 (the P1 `unexpected_label` preset), negative values and very large unsigned values | `UnexpectedLabelError` (a `ValueError`). Its `unexpected` attribute holds up to 16 of the sorted offending values. Values are never clipped, wrapped or set to background |
| Floating-point dtypes, even with whole-number values (`3.0`), and fractional, NaN or infinite values | `InvalidLabelArrayError` (a `ValueError` and a `TypeError`). Floating-point label volumes, common in NIfTI files, must be converted and checked explicitly by the caller (a later I/O package) before mapping |
| `bool`, complex, object, string, bytes, datetime, timedelta and structured dtypes | `InvalidLabelArrayError` |
| Python lists, tuples, scalars, NumPy scalars and `None` | `InvalidLabelArrayError`. There is no implicit conversion |
| `ndarray` subclasses, including masked arrays | `InvalidLabelArrayError`. A mask could hide invalid values |
| Zero-dimensional or empty arrays (any dimension of size 0) | `InvalidLabelArrayError`. A real label volume is never empty, so an empty one indicates an upstream error |

Both error classes derive from `LabelMappingError`.

## Output contract

- **Mappings:** `map_binary` and `map_arm_d` return a **new** `uint8` array.
  - It has the input's shape, is C-ordered and writeable, and owns its memory (it shares none with the input).
  - Read-only, non-contiguous, Fortran-ordered and big-endian inputs are accepted.
  - The input is never modified.
- **Target mask:** `target_mask` returns a new C-ordered `bool` array of the same shape.
- **Determinism:** outputs are deterministic. The mapping is a table lookup with no floating-point arithmetic.

## Tests

`tests/python/test_labels.py` runs in the existing CPU job (`p1-synthetic` matrix: x86-64 and ARM64, Python 3.8 and 3.10). It covers:

- every one of the eleven valid source labels in both mappings, and the duodenum exclusion;
- the Arm D partition, and that class 1 comes only from source label 3;
- all eight integer dtypes in both byte orders;
- output dtype, shape, layout and memory independence, non-mutation (including read-only P1 volumes) and determinism;
- every valid P1 preset, checking that the binary and Arm D target masks equal `source == 3`;
- the target-absent and all-background cases;
- the P1 `unexpected_label` preset and other out-of-range values;
- rejection of every invalid type listed above;
- Hypothesis property tests against a hand-written pure-Python reference.

## Limitations

- **No floating-point label volumes.** Accepting them would need an explicit integrality check, which belongs with the I/O and preprocessing packages (P3, outside this tranche).
- **Labels only.** The module does not resample, interpolate or inverse-map labels (P3/P4; D28 is unchanged and belongs to P4), and it computes no metrics.
- **Synthetic validation only.** It is checked on synthetic fixtures. The label set of the real dataset is verified only in the Stage 2 audit, where an unexpected label stops the pipeline rather than being remapped.
