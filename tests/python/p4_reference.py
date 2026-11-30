"""Independent pure-Python reference for P4 (inverse mapping and metrics).

Standard library only: no NumPy and nothing imported from ``bowelnca``. It
re-implements, from docs/EVALUATION_MAPPING_AND_METRICS.md, the 4x4 solve,
voxel-centre coordinate mapping, trilinear interpolation, thresholding,
argmax, nearest-neighbour labels, boundary voxels, directed distances, the
linear 95th percentile, HD95 and Dice, one voxel at a time. For D33 it adds
the worst-case diagonal by brute-force enumeration of all 8 field-of-view
corners (not the body-diagonal formula used by ``bowelnca.metrics``) and
the median and quartiles of a list. Inputs are
nested lists or flat dicts keyed by (i, j, k); keep them small.
"""

import math

INDEX_TOLERANCE = 1e-6


def solve4(a, b):
    """Solve a x = b for 4x4 lists by Gauss-Jordan with partial pivoting."""
    m = [list(map(float, a[r])) + list(map(float, b[r])) for r in range(4)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        m[col] = [v / pv for v in m[col]]
        for r in range(4):
            if r != col:
                f = m[r][col]
                m[r] = [m[r][c] - f * m[col][c] for c in range(8)]
    return [row[4:] for row in m]


def mapped_index(m, o):
    """Continuous source index of target voxel o, with integer snapping."""
    out = []
    for r in range(3):
        v = m[r][0] * o[0] + m[r][1] * o[1] + m[r][2] * o[2] + m[r][3]
        n = round(v)
        if abs(v - n) <= INDEX_TOLERANCE:
            v = float(n)
        out.append(v)
    return out


def in_support(p, shape):
    return all(-INDEX_TOLERANCE <= p[a] <= shape[a] - 1 + INDEX_TOLERANCE for a in range(3))


def trilinear(values, shape, p):
    """values: dict (i, j, k) -> float. p must be in support."""
    lo, fr = [], []
    for a in range(3):
        c = min(max(p[a], 0.0), shape[a] - 1.0)
        if shape[a] == 1:
            lo.append(0)
            fr.append(0.0)
            continue
        i0 = int(math.floor(c))
        if i0 >= shape[a] - 1:
            i0 = shape[a] - 2
        lo.append(i0)
        fr.append(c - i0)
    total = 0.0
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                w = ((fr[0] if di else 1 - fr[0]) * (fr[1] if dj else 1 - fr[1])
                     * (fr[2] if dk else 1 - fr[2]))
                if w == 0.0:
                    continue
                key = (lo[0] + di, lo[1] + dj, lo[2] + dk)
                total += w * values[key]
    return total


def voxels(shape):
    for i in range(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                yield (i, j, k)


def resample(values, src_shape, src_affine, tgt_shape, tgt_affine):
    """dict target voxel -> interpolated value, or None outside support."""
    m = solve4(src_affine, tgt_affine)
    out = {}
    for o in voxels(tgt_shape):
        p = mapped_index(m, o)
        out[o] = trilinear(values, src_shape, p) if in_support(p, src_shape) else None
    return out


def nearest_labels(labels, src_shape, src_affine, tgt_shape, tgt_affine):
    m = solve4(src_affine, tgt_affine)
    out = {}
    for o in voxels(tgt_shape):
        p = mapped_index(m, o)
        if not in_support(p, src_shape):
            out[o] = None
            continue
        idx = tuple(min(int(math.floor(min(max(p[a], 0.0), src_shape[a] - 1.0) + 0.5)), src_shape[a] - 1)
                    for a in range(3))
        out[o] = labels[idx]
    return out


def argmax_lowest(vals):
    best = 0
    for c in range(1, len(vals)):
        if vals[c] > vals[best]:
            best = c
    return best


def boundary(mask, shape):
    """Set of foreground voxels with a face neighbour that is background or outside."""
    out = set()
    for v in voxels(shape):
        if not mask[v]:
            continue
        for a in range(3):
            for s in (-1, 1):
                n = list(v)
                n[a] += s
                n = tuple(n)
                if not (0 <= n[a] < shape[a]) or not mask[n]:
                    out.add(v)
    return out


def world(affine, v):
    return [affine[w][0] * v[0] + affine[w][1] * v[1] + affine[w][2] * v[2] + affine[w][3] for w in range(3)]


def percentile_linear(values, q):
    s = sorted(values)
    h = (len(s) - 1) * q / 100.0
    lo = int(math.floor(h))
    if lo + 1 >= len(s):
        return s[-1]
    return s[lo] + (h - lo) * (s[lo + 1] - s[lo])


def directed_d95(src_pts, dst_pts):
    ds = [min(math.sqrt(sum((a[c] - b[c]) ** 2 for c in range(3))) for b in dst_pts) for a in src_pts]
    return percentile_linear(ds, 95)


def worst_case_diagonal(shape, affine):
    """Largest distance between any two of the 8 outer corners of the voxel-extent box."""
    corners = []
    for ci in (-0.5, shape[0] - 0.5):
        for cj in (-0.5, shape[1] - 0.5):
            for ck in (-0.5, shape[2] - 0.5):
                corners.append(world(affine, (ci, cj, ck)))
    return max(math.sqrt(sum((a[c] - b[c]) ** 2 for c in range(3))) for a in corners for b in corners)


def hd95(pred, ref, shape, affine):
    """(value, status) under D33: empty prediction -> worst-case diagonal; empty reference -> None."""
    p_any = any(pred[v] for v in voxels(shape))
    r_any = any(ref[v] for v in voxels(shape))
    if not r_any:
        return None, "not_computed_both_empty" if not p_any else "not_computed_empty_reference"
    if not p_any:
        return worst_case_diagonal(shape, affine), "assigned_worst_case_empty_prediction"
    bp = [world(affine, v) for v in sorted(boundary(pred, shape))]
    br = [world(affine, v) for v in sorted(boundary(ref, shape))]
    return max(directed_d95(bp, br), directed_d95(br, bp)), "computed"


def quartiles(values):
    """(q1, median, q3) by the linear rule, or None for an empty list."""
    if not values:
        return None
    return tuple(percentile_linear(values, q) for q in (25, 50, 75))


def dice(pred, ref, shape):
    n_p = sum(1 for v in voxels(shape) if pred[v])
    n_r = sum(1 for v in voxels(shape) if ref[v])
    if n_p == 0 and n_r == 0:
        return 1.0
    if n_p == 0 or n_r == 0:
        return 0.0
    n_i = sum(1 for v in voxels(shape) if pred[v] and ref[v])
    return 2.0 * n_i / (n_p + n_r)
