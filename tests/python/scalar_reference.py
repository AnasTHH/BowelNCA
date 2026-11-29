"""Independent scalar reference for bowelnca.synthetic (tests only).

Pure Python: standard library only (math, struct, hashlib, json), float64
scalars, no NumPy, and nothing imported from bowelnca except that callers
pass in a PhantomSpec as input data. It re-implements, from the written
specification in docs/SYNTHETIC_FIXTURES.md:

* the orientation-code affine and voxel-centre world coordinates,
* structure membership, overlap priority, boundary clearance and the
  intensity profiles,
* the counter-based SplitMix64 Irwin-Hall noise,
* the bowelnca-digest-v1 byte layout (full_digest regenerates a whole
  volume and its digest without NumPy).

It is slow by design and is evaluated at sample voxels in the test suite,
and on whole volumes by tests/python/independent_digests.py.
"""

import hashlib
import json
import math
import struct

CLEARANCE_MM = 1e-6
MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
M1 = 0xBF58476D1CE4E5B9
M2 = 0x94D049BB133111EB
DIGEST_VERSION = "bowelnca-digest-v1"
CANONICAL_NAN = struct.pack("<I", 0x7FC00000)

LETTERS = {"R": (0, 1.0), "L": (0, -1.0), "A": (1, 1.0), "P": (1, -1.0), "S": (2, 1.0), "I": (2, -1.0)}


class ClearanceViolation(Exception):
    pass


def plain_spec(spec):
    """Copy a PhantomSpec into plain Python data (lists, floats, ints, str)."""
    structures = []
    for s in spec.structures:
        d = {"kind": s.kind, "label": int(s.source_label), "intensity": float(s.intensity), "profile": s.profile}
        if s.kind == "tube":
            d["points"] = [[float(c) for c in p] for p in s.points_mm]
            d["radius"] = float(s.radius_mm)
        else:
            d["centre"] = [float(c) for c in s.centre_mm]
            d["axes"] = [float(c) for c in s.semi_axes_mm]
        structures.append(d)
    return {
        "shape": [int(n) for n in spec.shape],
        "spacing": [float(v) for v in spec.spacing_mm],
        "orientation": str(spec.orientation),
        "origin": [float(v) for v in spec.origin_mm],
        "structures": structures,
        "sigma": float(spec.noise_sigma),
        "background": float(spec.background_intensity),
        "nan_voxels": [list(v) for v in spec.nan_voxels],
    }


def affine(p):
    a = [[0.0] * 4 for _ in range(3)] + [[0.0, 0.0, 0.0, 1.0]]
    for c, letter in enumerate(p["orientation"]):
        w, sign = LETTERS[letter]
        a[w][c] = sign * p["spacing"][c]
    for w in range(3):
        a[w][3] = p["origin"][w]
    return a


def world(a, i, j, k):
    return [((a[w][0] * i + a[w][1] * j) + a[w][2] * k) + a[w][3] for w in range(3)]


def _field(s, x, y, z):
    """(inside, normalised distance, clearance distance in mm)."""
    if s["kind"] == "tube":
        best = None
        pts = s["points"]
        for a, b in zip(pts[:-1], pts[1:]):
            abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            l2 = (abx * abx + aby * aby) + abz * abz
            t = (((x - a[0]) * abx + (y - a[1]) * aby) + (z - a[2]) * abz) / l2
            t = min(max(t, 0.0), 1.0)
            dx = x - (a[0] + t * abx)
            dy = y - (a[1] + t * aby)
            dz = z - (a[2] + t * abz)
            d = math.sqrt((dx * dx + dy * dy) + dz * dz)
            best = d if best is None else min(best, d)
        r = s["radius"]
        return best < r, best / r, abs(best - r)
    c, ax = s["centre"], s["axes"]
    ux = (x - c[0]) / ax[0]
    uy = (y - c[1]) / ax[1]
    uz = (z - c[2]) / ax[2]
    q = math.sqrt((ux * ux + uy * uy) + uz * uz)
    return q < 1.0, q, min(ax) * abs(q - 1.0)


def _uniform(seed, counter):
    z = (seed + ((counter + 1) * GAMMA)) & MASK64
    z = ((z ^ (z >> 30)) * M1) & MASK64
    z = ((z ^ (z >> 27)) * M2) & MASK64
    z = z ^ (z >> 31)
    return float(z >> 11) * (2.0 ** -53)


def noise(seed, linear_index):
    acc = None
    for m in range(12):
        u = _uniform(seed, 12 * linear_index + m)
        acc = u if acc is None else acc + u
    return acc - 6.0


def to_float32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def voxel(p, seed, i, j, k, a=None):
    """(label, float32 image value as a Python float) at voxel (i, j, k)."""
    a = a or affine(p)
    x, y, z = world(a, float(i), float(j), float(k))
    label, value = 0, p["background"]
    for s in p["structures"]:
        inside, sn, clearance = _field(s, x, y, z)
        if clearance <= CLEARANCE_MM:
            raise ClearanceViolation((i, j, k))
        if inside:
            label = s["label"]
            value = s["intensity"] if s["profile"] == "flat" else s["intensity"] * (1.0 - 0.5 * (sn * sn))
    if p["sigma"] > 0.0:
        n1, n2 = p["shape"][1], p["shape"][2]
        value = value + p["sigma"] * noise(seed, (i * n1 + j) * n2 + k)
    if [i, j, k] in p["nan_voxels"]:
        return label, float("nan")
    return label, to_float32(value)


# --- Independent digest (bowelnca-digest-v1) --------------------------------

def _hex(x):
    return struct.pack(">d", float(x)).hex()


def _spec_json(p):
    structures = []
    for s in p["structures"]:
        d = {"intensity": _hex(s["intensity"]), "kind": s["kind"], "profile": s["profile"],
             "source_label": s["label"]}
        if s["kind"] == "tube":
            d["points_mm"] = [[_hex(c) for c in pt] for pt in s["points"]]
            d["radius_mm"] = _hex(s["radius"])
        else:
            d["centre_mm"] = [_hex(c) for c in s["centre"]]
            d["semi_axes_mm"] = [_hex(c) for c in s["axes"]]
        structures.append(d)
    return {
        "background_intensity": _hex(p["background"]),
        "nan_voxels": p["nan_voxels"],
        "noise_sigma": _hex(p["sigma"]),
        "orientation": p["orientation"],
        "origin_mm": [_hex(v) for v in p["origin"]],
        "shape": p["shape"],
        "spacing_mm": [_hex(v) for v in p["spacing"]],
        "structures": structures,
    }


def full_digests(p, seed, generator_version):
    """(canonical digest, labels digest) of the whole volume, pure Python."""
    a = affine(p)
    n0, n1, n2 = p["shape"]
    image = bytearray()
    labels = bytearray()
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                lab, val = voxel(p, seed, i, j, k, a)
                labels.append(lab)
                image += CANONICAL_NAN if math.isnan(val) else struct.pack("<f", val)

    def digest(names):
        arrays = {"image": ("<f4", bytes(image)), "labels": ("<u1", bytes(labels))}
        header = {
            "affine": [[_hex(v) for v in row] for row in a],
            "arrays": [{"dtype": arrays[n][0], "name": n, "order": "C", "shape": p["shape"]} for n in names],
            "digest_version": DIGEST_VERSION,
            "generator_version": generator_version,
            "seed": seed,
            "spec": _spec_json(p),
        }
        h = hashlib.sha256()
        h.update(DIGEST_VERSION.encode("ascii") + b"\n")
        h.update(json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8"))
        for n in names:
            h.update(struct.pack("<Q", len(arrays[n][1])))
            h.update(arrays[n][1])
        return h.hexdigest()

    return digest(("image", "labels")), digest(("labels",))
