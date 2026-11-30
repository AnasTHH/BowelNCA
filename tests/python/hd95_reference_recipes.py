"""Frozen synthetic recipes for the MONAI HD95 cross-check (D33, issue #15).

NumPy and the standard library only; nothing is imported from ``bowelnca``,
so the MONAI generator (``tests/reference/monai_hd95_reference.py``) stays
independent of the production HD95 code. A recipe is a small set of
parameters: a grid (shape, spacing, orientation, origin) and the analytic
primitives (boxes, ellipsoids, single voxels) whose union is each mask, in
voxel-index space. No volumes or encoded masks are stored; the masks are
regenerated from the parameters, and ``RECIPE_DIGEST`` freezes the
parameters while each case's ``mask_digest`` freezes the rasterized result.

Orientation kinds and MONAI compatibility (MONAI takes spacing only):

* ``axis``, ``flip``, ``permutation`` and ``rotation`` have orthogonal
  affine columns, so distances in index space scaled by the column norms
  equal world distances: compatible.
* ``shear`` has non-orthogonal columns: outside MONAI's spacing-only
  contract. It is kept only to document the size of that limitation.
"""

import hashlib
import json
import math
import random

import numpy as np

RECIPE_VERSION = "bowelnca.hd95-monai-recipes/1"

#: Predeclared parity tolerance, fixed before any comparison was run:
#: ``|bowelnca - monai| <= ATOL_MM + RTOL * |monai|``. MONAI casts surface
#: distances to float32 before its quantile; float32 has a unit roundoff of
#: 2**-24 (about 6e-8), so a few roundings stay far below RTOL (about 170
#: unit roundoffs). ATOL_MM covers values at or near 0 mm.
ATOL_MM = 1e-6
RTOL = 1e-5

#: Column-orthogonality tolerance for the compatibility check (relative).
ORTHOGONALITY_TOLERANCE = 1e-9


def _box(lo, hi):
    return {"box": [list(lo), list(hi)]}


def _ellipsoid(centre, radii):
    return {"ellipsoid": [list(centre), list(radii)]}


def _voxel(idx):
    return {"voxel": list(idx)}


def _hand_recipes():
    return [
        dict(name="identity_zero", shape=[12, 11, 7], spacing=[0.9, 0.9, 3.0], orientation={"axis": None},
             origin=[0.0, 0.0, 0.0], prediction=[_ellipsoid([5.5, 5, 3], [3.5, 3, 2])],
             reference=[_ellipsoid([5.5, 5, 3], [3.5, 3, 2])], note="identical masks: HD95 = 0"),
        dict(name="anisotropic_offset_boxes", shape=[14, 12, 9], spacing=[0.8, 0.8, 4.0],
             orientation={"axis": None}, origin=[-10.0, 20.0, 5.0],
             prediction=[_box([3, 3, 2], [9, 8, 6])], reference=[_box([4, 3, 3], [10, 9, 7])],
             note="boxes offset in-plane and through-plane on an anisotropic grid"),
        dict(name="unequal_surfaces_directed_max", shape=[16, 16, 6], spacing=[1.0, 1.0, 2.5],
             orientation={"axis": None}, origin=[0.0, 0.0, 0.0],
             prediction=[_box([6, 6, 2], [8, 8, 4])], reference=[_box([1, 1, 0], [15, 15, 6])],
             note="small mask inside a large one: directed-max differs from a pooled quantile"),
        dict(name="boundary_touching", shape=[10, 9, 6], spacing=[1.2, 0.7, 3.3], orientation={"axis": None},
             origin=[0.0, 0.0, 0.0], prediction=[_box([0, 0, 0], [6, 9, 6])],
             reference=[_box([2, 0, 0], [10, 7, 6])], note="masks touch the array faces (outside = background)"),
        dict(name="single_voxels_far_apart", shape=[9, 9, 5], spacing=[1.1, 0.9, 4.8], orientation={"axis": None},
             origin=[0.0, 0.0, 0.0], prediction=[_voxel([0, 1, 0])], reference=[_voxel([8, 7, 4])],
             note="one voxel each, far apart"),
        dict(name="flipped_axes", shape=[13, 10, 8], spacing=[0.9, 1.1, 3.0], orientation={"flip": [-1, 1, -1]},
             origin=[100.0, -50.0, 30.0], prediction=[_ellipsoid([6, 5, 4], [4, 3, 2.5])],
             reference=[_ellipsoid([7, 4.5, 3.5], [4.5, 3.5, 2])], note="negative axis directions"),
        dict(name="permuted_axes", shape=[11, 13, 7], spacing=[0.6, 1.4, 2.2],
             orientation={"permutation": [2, 0, 1]}, origin=[0.0, 0.0, 0.0],
             prediction=[_box([2, 3, 1], [8, 10, 5])], reference=[_ellipsoid([5, 6, 3], [3.5, 4.5, 2.5])],
             note="array axes mapped to permuted world axes"),
        dict(name="oblique_rotation", shape=[12, 12, 8], spacing=[1.2, 0.7, 2.5],
             orientation={"rotation": [30.0, -15.0, 10.0]}, origin=[5.0, -5.0, 2.0],
             prediction=[_ellipsoid([6, 6, 4], [4, 3, 2])], reference=[_box([3, 4, 2], [9, 9, 7])],
             note="rigidly rotated (oblique) grid with orthogonal columns"),
        dict(name="rod_versus_slab", shape=[15, 10, 8], spacing=[0.75, 0.75, 3.6], orientation={"axis": None},
             origin=[0.0, 0.0, 0.0], prediction=[_box([7, 4, 0], [8, 5, 8])],
             reference=[_box([2, 1, 3], [13, 9, 5])], note="thin through-plane rod against an in-plane slab"),
        dict(name="multi_component", shape=[16, 12, 7], spacing=[1.0, 1.3, 2.0], orientation={"axis": None},
             origin=[0.0, 0.0, 0.0], prediction=[_box([1, 1, 1], [4, 4, 3]), _ellipsoid([11, 8, 4], [3, 2.5, 2])],
             reference=[_ellipsoid([11, 7.5, 4], [3.5, 3, 2]), _voxel([2, 10, 6])],
             note="two components per mask"),
    ]


def _seeded_recipes(seed=20261130, count=16):
    """Seeded random recipes; parameters are rounded decimals from ``random.Random.random``."""
    rnd = random.Random(seed)

    def u(a, b, digits=2):
        return round(a + (b - a) * rnd.random(), digits)

    def iu(a, b):  # integer in [a, b]
        return a + int((b - a + 1) * rnd.random()) % (b - a + 1)

    kinds = ["axis", "flip", "permutation", "rotation"]
    out = []
    for k in range(count):
        shape = [iu(8, 20), iu(8, 20), iu(4, 10)]
        spacing = [u(0.4, 2.0), u(0.4, 2.0), u(1.0, 5.0)]
        kind = kinds[k % 4]
        orientation = {
            "axis": {"axis": None},
            "flip": {"flip": [rnd.choice([-1, 1]) for _ in range(3)]},
            "permutation": {"permutation": rnd.sample([0, 1, 2], 3)},
            "rotation": {"rotation": [u(-180, 180, 1), u(-90, 90, 1), u(-180, 180, 1)]},
        }[kind]

        def prim():
            c = [u(1, n - 2, 1) for n in shape]
            if rnd.random() < 0.5:
                return _ellipsoid(c, [u(1.0, max(1.5, n / 3.0), 1) for n in shape])
            half = [iu(1, max(1, n // 3)) for n in shape]
            lo = [max(0, int(ci) - h) for ci, h in zip(c, half)]
            hi = [min(n, int(ci) + h + 1) for ci, h, n in zip(c, half, shape)]
            return _box(lo, hi)

        out.append(dict(name="seeded_%02d_%s" % (k, kind), shape=shape, spacing=spacing, orientation=orientation,
                        origin=[u(-200, 200, 1) for _ in range(3)],
                        prediction=[prim() for _ in range(iu(1, 2))], reference=[prim() for _ in range(iu(1, 2))],
                        note="seeded random recipe %d" % k))
    return out


def _shear_recipes():
    return [
        dict(name="sheared_limitation", shape=[12, 10, 6], spacing=[1.0, 1.0, 3.0],
             orientation={"shear": [[1.0, 0.6, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}, origin=[0.0, 0.0, 0.0],
             prediction=[_box([2, 2, 1], [6, 8, 4])], reference=[_box([5, 1, 2], [11, 6, 6])],
             note="non-orthogonal columns: outside MONAI's spacing-only contract (limitation record only)"),
    ]


#: Every recipe, in a fixed order.
RECIPES = tuple(_hand_recipes() + _seeded_recipes() + _shear_recipes())


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


#: SHA-256 of the canonical JSON of the version and all recipe parameters.
RECIPE_DIGEST = hashlib.sha256(_canonical({"version": RECIPE_VERSION, "recipes": list(RECIPES)})
                               .encode("ascii")).hexdigest()


def _rotation(angles_deg):
    az, ay, ax = (math.radians(t) for t in angles_deg)
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    return rx @ ry @ rz


def affine(recipe):
    """4x4 voxel-centre affine (mm) of a recipe."""
    (kind, arg), = recipe["orientation"].items()
    d = np.diag(np.asarray(recipe["spacing"], dtype=np.float64))
    if kind == "axis":
        m = d
    elif kind == "flip":
        m = np.diag(np.asarray(arg, dtype=np.float64)) @ d
    elif kind == "permutation":
        m = np.eye(3)[list(arg)] @ d
    elif kind == "rotation":
        m = _rotation(arg) @ d
    elif kind == "shear":
        m = d @ np.asarray(arg, dtype=np.float64)
    else:
        raise ValueError("unknown orientation kind %r" % kind)
    a = np.eye(4)
    a[0:3, 0:3] = m
    a[0:3, 3] = recipe["origin"]
    return a


def monai_spacing(recipe):
    """Spacing passed to MONAI: the affine column norms, in array axis order (i, j, k)."""
    m = affine(recipe)[0:3, 0:3]
    return [float(np.linalg.norm(m[:, a])) for a in range(3)]


def monai_compatible(recipe):
    """True when the affine columns are orthogonal, so spacing alone gives world distances."""
    m = affine(recipe)[0:3, 0:3]
    norms = np.linalg.norm(m, axis=0)
    gram = m.T @ m
    for a in range(3):
        for b in range(a + 1, 3):
            if abs(gram[a, b]) > ORTHOGONALITY_TOLERANCE * norms[a] * norms[b]:
                return False
    return True


def _rasterize(shape, prims):
    out = np.zeros(shape, dtype=bool)
    ii, jj, kk = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij")
    for p in prims:
        (kind, arg), = p.items()
        if kind == "box":
            lo, hi = arg
            out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
        elif kind == "ellipsoid":
            c, r = arg
            out |= ((ii - c[0]) / r[0]) ** 2 + ((jj - c[1]) / r[1]) ** 2 + ((kk - c[2]) / r[2]) ** 2 <= 1.0
        elif kind == "voxel":
            out[tuple(arg)] = True
        else:
            raise ValueError("unknown primitive %r" % kind)
    return out


def masks(recipe):
    """(prediction, reference) boolean masks of a recipe, C order."""
    shape = tuple(recipe["shape"])
    return _rasterize(shape, recipe["prediction"]), _rasterize(shape, recipe["reference"])


def mask_digest(recipe):
    """SHA-256 over the shape and the packed bits of both masks."""
    p, r = masks(recipe)
    h = hashlib.sha256(_canonical(recipe["shape"]).encode("ascii"))
    h.update(np.packbits(p, axis=None).tobytes())
    h.update(np.packbits(r, axis=None).tobytes())
    return h.hexdigest()
