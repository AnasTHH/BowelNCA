"""Exploratory failure analysis of Arm A on development cases (plan v1.2 section 7.3).

Describes *why* a prediction loses Dice. Nothing here changes the scored metrics (``bowelnca.metrics``) or the
frozen evaluation policy: the alternative thresholds and the largest-component variant are diagnostics on
development data, never a tuned result. Per-case output is private (D31).
"""

import numpy as np

FAILURE_ANALYSIS_VERSION = "bowelnca.failure-analysis/1.5.1"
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


def case_stats(prob, source_labels, spacing, thick_axis, threshold=0.5, classes=None):
    """Error decomposition for one case; ``prob`` and ``source_labels`` share one grid.

    ``spacing`` is the voxel size in mm per array axis. Slice thirds split the slices that hold the target along
    ``thick_axis``. For Arm D, ``classes`` is the argmax class map: it replaces the threshold as the scored mask
    and adds where missed target went (plan section 6). Returns plain Python numbers.
    """
    from scipy import ndimage as ndi
    prob, lab = np.asarray(prob), np.asarray(source_labels)
    if prob.shape != lab.shape or prob.ndim != 3 or len(spacing) != 3 or thick_axis not in (0, 1, 2):
        raise ValueError("prob and source_labels must share one 3D grid with three spacings")
    ref = lab == TARGET
    if not ref.any():
        raise ValueError("the reference has no target voxels")
    if classes is not None and np.shape(classes) != lab.shape:
        raise ValueError("classes must share the grid")
    pred = prob > threshold if classes is None else np.asarray(classes) == 1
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
    if classes is not None:
        missed = np.asarray(classes)[ref & ~pred]
        out["fn_by_predicted_class"] = {n: _ratio((missed == c).sum(), missed.size)
                                        for n, c in (("background", 0), ("lower_gi", 2), ("upper_gi", 3))}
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
    for k in ("dice_by_threshold", "fp_far_fraction", "fp_by_source", "fn_by_predicted_class"):
        if k not in stats[0]:
            continue
        out[k] = {j: _mean(s[k][j] for s in stats) for j in stats[0][k]}
    out["dice_by_slice_third"] = [_mean(s["dice_by_slice_third"][i] for s in stats) for i in range(3)]
    return out


#: Source labels used to find the body axes (Zhong et al. 2025, ten segments numbered 1 to 10).
STOMACH, ASCENDING, TRANSVERSE, DESCENDING, RECTUM = 1, 6, 7, 8, 10


def label_centroids(source_labels, spacing):
    """Centroid in mm along each array axis for the landmark labels that are present."""
    lab = np.asarray(source_labels)
    out = {}
    for v in (STOMACH, ASCENDING, TRANSVERSE, DESCENDING, RECTUM):
        idx = np.argwhere(lab == v)
        if len(idx):
            out[v] = [float(a) for a in idx.mean(axis=0) * np.asarray(spacing, dtype=float)]
    return out


def infer_axes(centroids, min_agreement=0.8):
    """Body axes of the arrays from organ positions, independent of the NIfTI header.

    Superior runs from rectum to stomach, left from ascending to descending colon, anterior from rectum to
    transverse colon. Returns ``{direction: {"axis", "sign", "agreement", "mean_mm"}}``; ``sign`` is +1 when the
    array index grows toward that direction, and ``agreement`` is the fraction of cases with that sign.
    Raises when a direction is not consistent across cases.
    """
    pairs = {"superior": (RECTUM, STOMACH), "left": (ASCENDING, DESCENDING), "anterior": (RECTUM, TRANSVERSE)}
    out, free = {}, [0, 1, 2]
    for name in ("superior", "left", "anterior"):
        a, b = pairs[name]
        d = np.array([np.subtract(c[b], c[a]) for c in centroids if a in c and b in c], dtype=float)
        if not len(d):
            raise ValueError("no case holds the landmarks for %s" % name)
        mean = d.mean(axis=0)
        axis = max(free, key=lambda k: abs(mean[k]))
        sign = 1 if mean[axis] >= 0 else -1
        agreement = float((d[:, axis] * sign > 0).mean())
        if agreement < min_agreement:
            raise ValueError("the %s direction is not consistent across cases (%.2f)" % (name, agreement))
        out[name] = {"axis": int(axis), "sign": sign, "agreement": agreement, "mean_mm": float(abs(mean[axis])),
                     "n": int(len(d))}
        free.remove(axis)
    return out


REGIONS = {"superior": ("inferior", "middle", "superior"), "left": ("right", "middle", "left"),
           "anterior": ("posterior", "middle", "anterior")}


def region_stats(pred, ref, axes):
    """Dice, precision and recall in thirds of the reference extent along each body axis."""
    pred, ref = np.asarray(pred, dtype=bool), np.asarray(ref, dtype=bool)
    if pred.shape != ref.shape or not ref.any():
        raise ValueError("masks must share one shape and the reference must not be empty")
    out = {}
    for name, info in axes.items():
        p, r = np.moveaxis(pred, info["axis"], 0), np.moveaxis(ref, info["axis"], 0)
        if info["sign"] < 0:
            p, r = p[::-1], r[::-1]
        idx = np.flatnonzero(r.any(axis=(1, 2)))
        cuts = np.linspace(int(idx[0]), int(idx[-1]) + 1, 4).round().astype(int)
        for k, region in enumerate(REGIONS[name]):
            a, b = p[cuts[k]:cuts[k + 1]], r[cuts[k]:cuts[k + 1]]
            tp = int((a & b).sum())
            out["%s:%s" % (name, region)] = {"dice": _dice(a, b) if a.any() or b.any() else None,
                                             "precision": _ratio(tp, a.sum()), "recall": _ratio(tp, b.sum())}
    return out


def aggregate_regions(stats):
    """Cohort means of ``region_stats`` outputs."""
    if not stats:
        raise ValueError("no cases")
    return {k: {m: _mean(s[k][m] for s in stats) for m in ("dice", "precision", "recall")} for k in stats[0]}


def paired_difference(new, base, seed=42, draws=2000):
    """Mean per-case difference ``new - base`` with a 95 % percentile bootstrap interval over the cases.

    The interval covers the choice of cases, not the randomness of training."""
    d = np.asarray(new, dtype=float) - np.asarray(base, dtype=float)
    if d.ndim != 1 or len(d) < 2 or not np.isfinite(d).all():
        raise ValueError("need two equally long lists of finite values")
    means = d[np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))].mean(axis=1)
    return {"n": len(d), "mean": float(d.mean()), "ci95": [float(v) for v in np.percentile(means, [2.5, 97.5])],
            "median": float(np.median(d)), "min": float(d.min()), "max": float(d.max()),
            "n_better": int((d > 0).sum())}


def brightness_stats(image, ref, pred, body, threshold, ring_voxels=8):
    """Recall on dark and bright target voxels of one case, and how the target stands out.

    ``image`` is the normalized volume (in-plane, in-plane, slice) and ``threshold`` one fixed value for all cases:
    voxels below it are dark. ``contrast`` is the mean of the target minus the mean of the other body voxels within
    ``ring_voxels`` in-plane steps (8 are 10 mm on the 1.25 mm grid); negative means darker than its surroundings.
    ``separation`` is its size without the sign, so a low value means a target that hardly stands out."""
    from scipy import ndimage as ndi
    ref, pred, body = (np.asarray(m, dtype=bool) for m in (ref, pred, body))
    if not ref.any():
        raise ValueError("the case holds no target")
    cross = np.zeros((3, 3, 1), dtype=bool)
    cross[1, :, 0] = cross[:, 1, 0] = True
    ring = ndi.binary_dilation(ref, structure=cross, iterations=ring_voxels) & body & ~ref
    dark, both = ref & (image < threshold), int(pred.sum()) + int(ref.sum())
    bright = ref & ~dark
    contrast = float(image[ref].mean() - image[ring].mean()) if ring.any() else None
    return {"dark_share": float(dark.sum() / ref.sum()),
            "recall_dark": _ratio(int((pred & dark).sum()), int(dark.sum())),
            "recall_bright": _ratio(int((pred & bright).sum()), int(bright.sum())),
            "recall": _ratio(int((pred & ref).sum()), int(ref.sum())), "dice": 2.0 * int((pred & ref).sum()) / both,
            "intensity": float(image[ref].mean()),
            "contrast": contrast, "separation": None if contrast is None else abs(contrast)}


def brightness_summary(stats):
    """Cohort means of ``brightness_stats``, and Dice and recall of the darker and lower-contrast half of the cases."""
    out = {k: _mean(s[k] for s in stats) for k in ("dark_share", "recall_dark", "recall_bright", "recall", "dice")}
    for key in ("intensity", "contrast", "separation"):
        rows = sorted((s for s in stats if s[key] is not None), key=lambda s: s[key])
        half, v = len(rows) // 2, [s[key] for s in rows]
        if half < 1:
            continue
        out[key] = {"min_median_max": [v[0], float(np.median(v)), v[-1]]}
        for name, part in (("low_half", rows[:half]), ("high_half", rows[-half:])):
            out[key][name] = {m: _mean(s[m] for s in part) for m in ("dice", "recall")}
        if len(rows) > 2 and np.std(v) > 0 and np.std([s["dice"] for s in rows]) > 0:
            out[key]["corr_with_dice"] = float(np.corrcoef(v, [s["dice"] for s in rows])[0, 1])
    return out


def coronal_view(volume, axes):
    """Array (slice, row, column): anterior slice first, superior up, patient right at image left."""
    v = np.transpose(np.asarray(volume), [axes[n]["axis"] for n in ("anterior", "superior", "left")])
    if axes["anterior"]["sign"] > 0:
        v = v[::-1]
    if axes["superior"]["sign"] > 0:
        v = v[:, ::-1]
    if axes["left"]["sign"] < 0:
        v = v[:, :, ::-1]
    return v


def slice_pair(image, ref, pred, scale=2):
    """Two RGB panels for one slice: the plain image, and the same image with both outlines."""
    def up(a):
        return np.asarray(a).repeat(scale, axis=0).repeat(scale, axis=1)
    g = np.clip(up(image) * 255.0, 0, 255).astype(np.uint8)
    plain = np.stack([g, g, g], axis=-1)
    over = plain.copy()
    e_ref, e_pred = edges(up(ref).astype(bool)), edges(up(pred).astype(bool))
    over[e_ref] = (0, 255, 0)
    over[e_pred] = (255, 0, 0)
    over[e_ref & e_pred] = (255, 255, 0)
    return plain, over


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


def slice_counts(pred, ref):
    """Per slice (first axis): intersection, predicted and reference voxels, as an ``(n, 3)`` integer array."""
    pred, ref = np.asarray(pred, dtype=bool), np.asarray(ref, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError("masks must share one shape")
    return np.stack([(m).sum(axis=(1, 2)) for m in (pred & ref, pred, ref)], axis=1).astype(np.int64)


def slice_profile(counts, keys):
    """Cohort profile over slices that hold the target.

    ``counts``: one ``slice_counts`` array per case. ``keys``: one integer array per case that names the bin of each
    slice (absolute slice number, decile, distance from the end). Returns ``{bin: {n, dice, recall, precision}}``
    with the mean over cases of the per-case value pooled inside the bin."""
    rows = {}
    for c, k in zip(counts, keys):
        c, k = np.asarray(c), np.asarray(k)
        for b in np.unique(k[c[:, 2] > 0]):
            tp, p, r = c[(k == b) & (c[:, 2] > 0)].sum(axis=0)
            rows.setdefault(int(b), []).append((2.0 * tp / (p + r), tp / r, _ratio(tp, p)))
    return {b: {"n": len(v), "dice": _mean(x[0] for x in v), "recall": _mean(x[1] for x in v),
                "precision": _mean(x[2] for x in v)} for b, v in sorted(rows.items())}


def isolated_components(mask, spacing, link_mm=10.0):
    """Components of ``mask`` that no chain of gaps up to ``link_mm`` joins to the largest one.

    Returns ``(labelled array, [{label, voxels, ml, distance_mm}])``, farthest first; the distance is the shortest
    gap to the linked main bowel. Reports only; masks are never edited."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(np.asarray(mask, dtype=bool), structure=np.ones((3, 3, 3)))
    if n <= 1:
        return lab, []
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    main, ids = {int(sizes.argmax())}, np.arange(1, n + 1)
    while True:
        dist = ndi.distance_transform_edt(~np.isin(lab, sorted(main)), sampling=spacing)
        gap = ndi.minimum(dist, lab, ids)
        near = {int(i) for i, g in zip(ids, gap) if g <= link_mm}
        if near <= main:
            break
        main |= near
    out = [{"label": int(i), "voxels": int(sizes[i]), "ml": float(sizes[i] * np.prod(spacing) / 1000.0),
            "distance_mm": float(g)} for i, g in zip(ids, gap) if int(i) not in main]
    return lab, sorted(out, key=lambda c: -c["distance_mm"])


def rectangles(mask, min_side=4, min_fill=0.9):
    """Nearly filled axis-aligned boxes, slice by slice (first axis): ``[(slice, row0, row1, col0, col1)]``.

    Anatomy rarely produces them (a disc fills 79 % of its box), so they point at an annotation-tool slip."""
    from scipy import ndimage as ndi
    out = []
    for k, plane in enumerate(np.asarray(mask, dtype=bool)):
        lab, _ = ndi.label(plane)
        for i, (a, b) in enumerate(ndi.find_objects(lab), start=1):
            if min(a.stop - a.start, b.stop - b.start) >= min_side and (lab[a, b] == i).mean() >= min_fill:
                out.append((k, a.start, a.stop, b.start, b.stop))
    return out
