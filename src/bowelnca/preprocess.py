"""MRI preprocessing for the OctreeNCA arms (plan v1.2 section 4).

Deterministic and label-free for every image-derived step. The input is a
volume already reoriented to canonical RAS (``nibabel.as_closest_canonical``
in the runner); this module needs only NumPy and SciPy, and SimpleITK for the
N4 step (imported lazily, so tests without it skip that step only).

Grid convention (shared with ``bowelnca.inverse``): a grid is a shape plus a
4x4 affine mapping a voxel index to the world position (mm) of the voxel
centre. Every step records the affine of its output grid, so predictions can
be mapped back to the original acquisition grid with ``bowelnca.inverse``
(D28) without any stored resize factors.

Steps (``preprocess_case``):

1. Thick axis = the canonical axis with the largest spacing; the other two are
   in-plane. Refuse when the spacings do not identify one thick axis.
2. In-plane resampling to ``TARGET_INPLANE_MM`` (1.25 mm), through-plane
   spacing kept. The new grid starts at the original first voxel centre and
   stays inside the original support. Image: linear; label: nearest.
3. N4 bias-field correction (SimpleITK, fixed settings ``N4_SETTINGS``) inside
   an Otsu foreground mask.
4. Body mask: Otsu threshold of the corrected image, largest 3D connected
   component, holes filled slice by slice in the in-plane axes.
5. Intensities clipped to the 1st and 99th percentiles of body voxels and
   scaled to [0, 1]. A uniform body is refused.
6. Crop to the body bounding box, then centre-pad (or refuse) to the fixed
   model shape. Padding has image 0, label 0 and validity 0. Cropping that
   would cut body voxels is refused, never silently done.
7. The label becomes binary jejunum-ileum (source label 3, D01) only.

Nothing here reads files or knows about splits.
"""

import dataclasses
import math

import numpy as np

PREPROCESS_VERSION = "bowelnca.preprocess/1.0.0"
TARGET_INPLANE_MM = 1.25
TARGET_SOURCE_LABEL = 3
#: The thick axis must exceed both in-plane spacings by this factor.
MIN_THICK_RATIO = 1.5
PERCENTILES = (1.0, 99.0)
N4_SETTINGS = {"shrink_factor": 4, "iterations": [50, 50, 50, 50],
               "convergence_threshold": 1e-6, "otsu_bins": 200}


class PreprocessError(ValueError):
    """The case cannot be preprocessed under the fixed rules."""


@dataclasses.dataclass(frozen=True)
class Preprocessed:
    """One preprocessed case. Arrays are in (in-plane 1, in-plane 2, thick) order."""

    image: np.ndarray          # float32 in [0, 1]
    label: np.ndarray          # uint8 {0, 1}: jejunum-ileum
    body: np.ndarray           # uint8 body mask
    valid: np.ndarray          # uint8, 0 on padding
    affine: np.ndarray         # grid of the arrays above (axis order as stored)
    axis_order: tuple          # canonical axis index of each array axis
    history: dict              # JSON-safe record of every step


def spacing_of(affine):
    a = np.asarray(affine, dtype=np.float64)
    return tuple(float(np.linalg.norm(a[:3, k])) for k in range(3))


def thick_axis(affine):
    sp = spacing_of(affine)
    k = int(np.argmax(sp))
    others = [sp[i] for i in range(3) if i != k]
    if sp[k] < MIN_THICK_RATIO * max(others):
        raise PreprocessError("no single thick axis (spacings %s)" % ", ".join("%.3f" % s for s in sp))
    return k


def inplane_grid(shape, affine, thick, target_mm=TARGET_INPLANE_MM):
    """New shape, affine and source index coordinates for in-plane resampling."""
    a = np.asarray(affine, dtype=np.float64)
    sp = spacing_of(a)
    new_shape, steps = [], []
    for k in range(3):
        if k == thick:
            new_shape.append(int(shape[k]))
            steps.append(1.0)
        else:
            step = target_mm / sp[k]              # in source voxels
            n = int(math.floor((shape[k] - 1) / step + 1e-9)) + 1
            new_shape.append(n)
            steps.append(step)
    new_aff = a.copy()
    for k in range(3):
        new_aff[:3, k] = a[:3, k] * steps[k]
    return tuple(new_shape), new_aff, tuple(steps)


def resample_inplane(image, label, affine, thick, target_mm=TARGET_INPLANE_MM):
    from scipy import ndimage
    shape, new_aff, steps = inplane_grid(image.shape, affine, thick, target_mm)
    axes = [np.arange(n, dtype=np.float64) * s for n, s in zip(shape, steps)]
    coords = np.meshgrid(*axes, indexing="ij")
    img = ndimage.map_coordinates(image.astype(np.float32), coords, order=1, mode="nearest",
                                  prefilter=False).astype(np.float32)
    lab = ndimage.map_coordinates(label, coords, order=0, mode="nearest", prefilter=False)
    return img, lab.astype(label.dtype), new_aff


def n4_correct(image, spacing, settings=None):
    """N4 bias-field correction with an Otsu mask (SimpleITK)."""
    import SimpleITK as sitk
    s = dict(N4_SETTINGS if settings is None else settings)
    img = sitk.GetImageFromArray(np.ascontiguousarray(np.transpose(image, (2, 1, 0))).astype(np.float32))
    img.SetSpacing(tuple(float(v) for v in spacing))
    mask = sitk.OtsuThreshold(img, 0, 1, s["otsu_bins"])
    small = sitk.Shrink(img, [s["shrink_factor"]] * 3)
    small_mask = sitk.Shrink(mask, [s["shrink_factor"]] * 3)
    f = sitk.N4BiasFieldCorrectionImageFilter()
    f.SetMaximumNumberOfIterations(list(s["iterations"]))
    f.SetConvergenceThreshold(float(s["convergence_threshold"]))
    f.Execute(small, small_mask)
    log_field = f.GetLogBiasFieldAsImage(img)
    out = img / sitk.Exp(log_field)
    return np.transpose(sitk.GetArrayFromImage(out), (2, 1, 0)).astype(np.float32)


def otsu_threshold(values, bins=256):
    v = np.asarray(values, dtype=np.float64).ravel()
    hist, edges = np.histogram(v, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centres)
    mu0 = np.divide(m0, w0, out=np.zeros_like(m0), where=w0 > 0)
    mu1 = np.divide(m0[-1] - m0, w1, out=np.zeros_like(m0), where=w1 > 0)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(centres[int(np.argmax(between))])


def body_mask(image, thick):
    from scipy import ndimage
    if not np.all(np.isfinite(image)):
        raise PreprocessError("non-finite image values")
    if float(image.max()) <= float(image.min()):
        raise PreprocessError("uniform image")
    fg = image > otsu_threshold(image)
    lab, n = ndimage.label(fg)
    if n == 0:
        raise PreprocessError("empty body mask")
    sizes = ndimage.sum(fg, lab, index=np.arange(1, n + 1))
    body = lab == (int(np.argmax(sizes)) + 1)
    for z in range(body.shape[thick]):
        sl = [slice(None)] * 3
        sl[thick] = z
        body[tuple(sl)] = ndimage.binary_fill_holes(body[tuple(sl)])
    return body


def normalize(image, body):
    vals = image[body]
    lo, hi = np.percentile(vals, PERCENTILES)
    if not hi > lo:
        raise PreprocessError("uniform intensities inside the body")
    return ((np.clip(image, lo, hi) - lo) / (hi - lo)).astype(np.float32), (float(lo), float(hi))


def crop_pad(arrays, body, affine, target_shape):
    """Crop to the body bounding box, then centre-pad to ``target_shape``.

    Returns the arrays, the validity mask and the new affine. Refuses when
    the body bounding box is larger than the target on any axis."""
    idx = np.argwhere(body)
    lo, hi = idx.min(axis=0), idx.max(axis=0) + 1
    ext = hi - lo
    if any(int(e) > int(t) for e, t in zip(ext, target_shape)):
        raise PreprocessError("body extent %s exceeds the model shape %s"
                              % (tuple(int(e) for e in ext), tuple(target_shape)))
    # Centre the body box in the target; take real voxels where available.
    start = []
    for k in range(3):
        extra = int(target_shape[k]) - int(ext[k])
        s = int(lo[k]) - extra // 2
        start.append(s)
    shape = body.shape
    out = []
    for arr in arrays:
        o = np.zeros(target_shape, dtype=arr.dtype)
        src = tuple(slice(max(s, 0), min(s + t, n)) for s, t, n in zip(start, target_shape, shape))
        dst = tuple(slice(sl.start - s, sl.stop - s) for sl, s in zip(src, start))
        o[dst] = arr[src]
        out.append(o)
    valid = np.zeros(target_shape, dtype=np.uint8)
    src = tuple(slice(max(s, 0), min(s + t, n)) for s, t, n in zip(start, target_shape, shape))
    dst = tuple(slice(sl.start - s, sl.stop - s) for sl, s in zip(src, start))
    valid[dst] = 1
    new_aff = np.asarray(affine, dtype=np.float64).copy()
    new_aff[:3, 3] = new_aff[:3, :3] @ np.asarray(start, dtype=np.float64) + new_aff[:3, 3]
    return out, valid, new_aff, tuple(start)


def preprocess_case(image, label, affine, model_shape, n4=n4_correct):
    """Run steps 1 to 7 on a canonical-RAS case.

    ``model_shape`` is in stored order (in-plane 1, in-plane 2, thick).
    ``n4`` may be ``None`` only in tests (the record then says so)."""
    image = np.asarray(image, dtype=np.float32)
    label = np.asarray(label)
    if image.shape != label.shape or image.ndim != 3:
        raise PreprocessError("image and label shapes differ or are not 3D")
    if not np.all(np.isfinite(image)):
        raise PreprocessError("non-finite image values")
    thick = thick_axis(affine)
    order = tuple(k for k in range(3) if k != thick) + (thick,)
    hist = {"version": PREPROCESS_VERSION, "original_shape": list(image.shape),
            "original_spacing_mm": [round(s, 6) for s in spacing_of(affine)],
            "thick_axis": "RAS"[thick], "axis_order": ["RAS"[k] for k in order]}
    img, lab, aff = resample_inplane(image, label, affine, thick)
    hist["resampled_shape"] = list(img.shape)
    if n4 is not None:
        img = n4(img, spacing_of(aff))
        hist["n4"] = dict(N4_SETTINGS)
    else:
        hist["n4"] = None
    body = body_mask(img, thick)
    img, (lo, hi) = normalize(img, body)
    hist["clip_values"] = [lo, hi]
    # Store in (in-plane, in-plane, thick) order: permute arrays and affine columns.
    perm = list(order)
    img, lab, body = (np.transpose(a, perm) for a in (img, lab, body))
    aff = aff[:, perm + [3]]
    target = (np.asarray(lab) == TARGET_SOURCE_LABEL).astype(np.uint8)
    (img, target, bodyc), valid, aff, start = crop_pad(
        [img, target, body.astype(np.uint8)], body, aff, tuple(model_shape))
    if int(target.sum()) == 0 and int((np.asarray(label) == TARGET_SOURCE_LABEL).sum()) > 0:
        raise PreprocessError("cropping removed the whole target")
    hist.update({"model_shape": list(model_shape), "crop_start": list(start),
                 "target_voxels": int(target.sum()), "body_fraction": float(bodyc.mean())})
    return Preprocessed(image=img, label=target, body=bodyc, valid=valid, affine=aff,
                        axis_order=tuple(order), history=hist)


def context_label(label, affine, model_shape, crop_start):
    """Arm D classes (plan 3.1) on the grid ``preprocess_case`` produced, from its recorded ``crop_start``.

    Same nearest-neighbour resampling, axis order and crop, so class 1 equals the stored binary label exactly;
    the caller checks that. Needs no image, so N4 is not repeated."""
    from . import labels as _labels
    label = np.asarray(label)
    thick = thick_axis(affine)
    _, lab, aff = resample_inplane(np.zeros(label.shape, dtype=np.float32), label, affine, thick)
    lab = np.transpose(lab, [k for k in range(3) if k != thick] + [thick])
    out = np.zeros(tuple(model_shape), dtype=np.uint8)
    ends = [(max(s, 0), min(s + t, n)) for s, t, n in zip(crop_start, model_shape, lab.shape)]
    src = tuple(slice(a, b) for a, b in ends)
    dst = tuple(slice(a - s, b - s) for (a, b), s in zip(ends, crop_start))
    out[dst] = _labels.map_arm_d(lab)[src]
    return out


def body_extent(image, affine, n4=None):
    """Body bounding-box extent after resampling, in stored order (for choosing the model shape)."""
    thick = thick_axis(affine)
    order = [k for k in range(3) if k != thick] + [thick]
    img, _, aff = resample_inplane(np.asarray(image, np.float32), np.zeros(np.shape(image), np.uint8),
                                   affine, thick)
    if n4 is not None:
        img = n4(img, spacing_of(aff))
    body = body_mask(img, thick)
    idx = np.argwhere(body)
    ext = idx.max(axis=0) - idx.min(axis=0) + 1
    return tuple(int(ext[k]) for k in order)
