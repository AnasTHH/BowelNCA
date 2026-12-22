"""Exploratory failure analysis of Arm A on development cases (plan v1.2 section 7.3).

Describes *why* a prediction loses Dice. Nothing here changes the scored metrics (``bowelnca.metrics``) or the
frozen evaluation policy: the alternative thresholds and the largest-component variant are diagnostics on
development data, never a tuned result. Per-case output is private (D31).
"""

import numpy as np

FAILURE_ANALYSIS_VERSION = "bowelnca.failure-analysis/1.0.0"
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
FAR_MM = (10.0, 20.0)
UPPER_GI, TARGET, LOWER_GI = (1, 2), 3, tuple(range(4, 11))


def _dice(p, r):
    n = int(p.sum()) + int(r.sum())
    return 2.0 * int((p & r).sum()) / n if n else 1.0


def _ratio(a, b):
    return float(a) / float(b) if b else None


def largest_component(mask):
    """The largest 26-connected component of ``mask`` and the number of components."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return mask.copy(), 0
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == int(sizes.argmax()), int(n)


def case_stats(prob, source_labels, spacing, thick_axis, threshold=0.5):
    """Error decomposition for one case; ``prob`` and ``source_labels`` share one grid.

    ``spacing`` is the voxel size in mm per array axis. Slice thirds split the slices that hold the target along
    ``thick_axis``. Returns plain Python numbers.
    """
    from scipy import ndimage as ndi
    prob, lab = np.asarray(prob), np.asarray(source_labels)
    if prob.shape != lab.shape or prob.ndim != 3 or len(spacing) != 3 or thick_axis not in (0, 1, 2):
        raise ValueError("prob and source_labels must share one 3D grid with three spacings")
    ref = lab == TARGET
    if not ref.any():
        raise ValueError("the reference has no target voxels")
    pred = prob > threshold
    tp, fp = pred & ref, pred & ~ref
    n_fp, n_pred = int(fp.sum()), int(pred.sum())
    out = {"dice": _dice(pred, ref), "precision": _ratio(tp.sum(), n_pred), "recall": _ratio(tp.sum(), ref.sum()),
           "volume_ratio": _ratio(n_pred, ref.sum()),
           "target_ml": float(ref.sum() * np.prod(spacing) / 1000.0)}
    out["dice_by_threshold"] = {"%.1f" % t: _dice(prob > t, ref) for t in THRESHOLDS}
    big, n_comp = largest_component(pred)
    out["n_components"] = n_comp
    out["dice_largest_component"] = _dice(big, ref)
    dist = ndi.distance_transform_edt(~ref, sampling=spacing)
    out["fp_far_fraction"] = {"%g" % d: _ratio((fp & (dist > d)).sum(), n_fp) for d in FAR_MM}
    out["fp_by_source"] = {
        "background": _ratio((fp & (lab == 0)).sum(), n_fp),
        "stomach_duodenum": _ratio((fp & np.isin(lab, UPPER_GI)).sum(), n_fp),
        "lower_gi": _ratio((fp & np.isin(lab, LOWER_GI)).sum(), n_fp)}
    slices = np.flatnonzero(ref.any(axis=tuple(a for a in range(3) if a != thick_axis)))
    lo, hi = int(slices[0]), int(slices[-1]) + 1
    cuts = np.linspace(lo, hi, 4).round().astype(int)
    thirds = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        sl = [slice(None)] * 3
        sl[thick_axis] = slice(int(a), int(b))
        sl = tuple(sl)
        thirds.append(_dice(pred[sl], ref[sl]) if b > a else None)
    out["dice_by_slice_third"] = thirds
    return out


def _mean(values):
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else None


def aggregate(stats):
    """Cohort means of ``case_stats`` outputs. Holds no case identifiers."""
    if not stats:
        raise ValueError("no cases")
    scalar = ("dice", "precision", "recall", "volume_ratio", "target_ml", "n_components", "dice_largest_component")
    out = {"n": len(stats)}
    for k in scalar:
        out[k] = _mean(s[k] for s in stats)
    for k in ("dice_by_threshold", "fp_far_fraction", "fp_by_source"):
        out[k] = {j: _mean(s[k][j] for s in stats) for j in stats[0][k]}
    out["dice_by_slice_third"] = [_mean(s["dice_by_slice_third"][i] for s in stats) for i in range(3)]
    return out


def edges(mask):
    """In-plane edge pixels of a 2D mask (foreground with a 4-connected background neighbour)."""
    p = np.pad(mask, 1, mode="constant")
    inner = p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask & ~inner


def overlay_montage(image, ref, pred, n_slices=8, columns=4, scale=2):
    """RGB montage: reference outline green, prediction red, both yellow. Arrays are (x, y, thick), image in [0, 1].

    Rows run from high y (anterior) to low y; the first axis is mirrored (radiological display).
    """
    zs = np.flatnonzero(ref.any(axis=(0, 1)))
    if zs.size == 0:
        zs = np.arange(ref.shape[2])
    pick = np.unique(np.linspace(zs[0], zs[-1], n_slices).round().astype(int))
    tiles = []
    for z in pick:
        def view(a):
            a = np.asarray(a[:, :, z])[::-1, ::-1].T
            return a.repeat(scale, axis=0).repeat(scale, axis=1)
        g = np.clip(view(image) * 255.0, 0, 255).astype(np.uint8)
        rgb = np.stack([g, g, g], axis=-1)
        e_ref, e_pred = edges(view(ref).astype(bool)), edges(view(pred).astype(bool))
        rgb[e_ref] = (0, 255, 0)
        rgb[e_pred] = (255, 0, 0)
        rgb[e_ref & e_pred] = (255, 255, 0)
        tiles.append(rgb)
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + columns], axis=1) for i in range(0, len(tiles), columns)]
    return np.concatenate(rows, axis=0)
