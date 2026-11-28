"""Deterministic synthetic 3D MRI-like fixtures (D19 package P1).

Synthetic data only. Nothing here reads or writes files; every function is
pure. See docs/SYNTHETIC_FIXTURES.md for the conventions, which are part of
the frozen P1 specification:

* Arrays are indexed (i, j, k) and stored in C order.
* World coordinates are millimetres in the RAS+ frame (x toward Right,
  y toward Anterior, z toward Superior), as in NIfTI and nibabel.
* The affine maps a voxel index (i, j, k, 1) to the world position of that
  voxel's CENTRE. Only axis-aligned affines are generated; they are fully
  described by an orientation code such as "RAS", "LPS" or "LSA" (the
  direction each array axis points toward), the voxel spacing and the world
  position of voxel (0, 0, 0).
* Structures are defined in world space and rasterised at voxel centres.
  Overlaps are resolved by structure order: a later structure overwrites an
  earlier one (label and intensity), so the label map is single-valued.
* A voxel centre closer than BOUNDARY_CLEARANCE_MM to any structure
  boundary makes the phantom invalid (BoundaryClearanceError), so label
  maps cannot flip on floating-point rounding.
* Arithmetic on image values uses only correctly rounded IEEE operations
  (+, -, *, /, sqrt) in a fixed, documented order; no exp, no BLAS, no
  reductions. Noise is a counter-based SplitMix64 stream turned into
  Irwin-Hall approximate Gaussians.
"""

import dataclasses
import hashlib
import itertools
import json
import math
import struct
import types
from typing import Mapping, Optional, Tuple, Union

import numpy as np

GENERATOR_VERSION = "bowelnca.synthetic/1.0.0"
DIGEST_VERSION = "bowelnca-digest-v1"
BOUNDARY_CLEARANCE_MM = 1e-6
MAX_VOXELS = 4000000
MAX_LABEL = 255
PROFILES = ("quadratic", "flat")

# Supported numerical ranges (P1-F01). Inputs outside them are rejected when
# the spec or structure is built, so every intermediate value stays finite
# and the float32 image cannot overflow. make_phantom also checks the
# intermediates and the output explicitly and raises NumericalRangeError,
# whatever the caller's NumPy warning or error settings are.
MAX_ABS_COORD_MM = 1.0e6           # origin, centreline points, centres
SPACING_RANGE_MM = (1.0e-3, 1.0e3)  # voxel spacing per axis
SIZE_RANGE_MM = (1.0e-3, 1.0e5)    # tube radius, ellipsoid semi-axes
MIN_SEGMENT_MM = 1.0e-3            # minimum tube segment length
MAX_ABS_INTENSITY = 1.0e6          # structure and background intensity
MAX_NOISE_SIGMA = 1.0e6

# Orientation letters: (world axis, sign). World axes: 0 = x (R+),
# 1 = y (A+), 2 = z (S+).
_LETTER = {
    "R": (0, 1.0), "L": (0, -1.0),
    "A": (1, 1.0), "P": (1, -1.0),
    "S": (2, 1.0), "I": (2, -1.0),
}
_OPPOSITE = {"R": "L", "L": "R", "A": "P", "P": "A", "S": "I", "I": "S"}

_U64 = np.uint64
_MASK64 = (1 << 64) - 1
_SM_GAMMA = 0x9E3779B97F4A7C15
_SM_M1 = 0xBF58476D1CE4E5B9
_SM_M2 = 0x94D049BB133111EB
_IRWIN_HALL_N = 12
_TWO_M53 = 2.0 ** -53

Vec3 = Tuple[float, float, float]


class BoundaryClearanceError(ValueError):
    """A voxel centre lies within BOUNDARY_CLEARANCE_MM of a structure boundary."""


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def _finite_float(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError("%s must be a real number" % what)
    out = float(value)
    if not math.isfinite(out):
        raise ValueError("%s must be finite" % what)
    return out


def _ranged(value, what, lo, hi):
    """Finite float with lo <= value <= hi."""
    out = _finite_float(value, what)
    if not lo <= out <= hi:
        raise ValueError("%s must be in [%g, %g]" % (what, lo, hi))
    return out


def _vec3(value, what, lo=-MAX_ABS_COORD_MM, hi=MAX_ABS_COORD_MM):
    try:
        items = tuple(value)
    except TypeError:
        raise TypeError("%s must be a sequence of 3 numbers" % what)
    if len(items) != 3:
        raise ValueError("%s must have exactly 3 elements" % what)
    return tuple(_ranged(v, what, lo, hi) for v in items)


def _index3(value, shape):
    """Three genuine integer voxel indices within shape (P1-F02).

    Python int or NumPy integer only; bool, float, str and anything else is
    rejected before any conversion, so no value can select another voxel.
    """
    try:
        items = tuple(value)
    except TypeError:
        raise TypeError("nan_voxels entries must be sequences of 3 integers")
    if len(items) != 3:
        raise ValueError("nan_voxels entries must have exactly 3 indices")
    for v in items:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise TypeError("nan_voxels indices must be integers (not bool, float or str)")
    idx = tuple(int(v) for v in items)
    if any(not 0 <= idx[c] < shape[c] for c in range(3)):
        raise ValueError("nan_voxels entry out of bounds")
    return idx


class NumericalRangeError(ValueError):
    """An intermediate or output value of make_phantom is not finite."""


def _label(value, what="source_label"):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("%s must be an integer" % what)
    out = int(value)
    if not 0 <= out <= MAX_LABEL:
        raise ValueError("%s must be in 0..%d" % (what, MAX_LABEL))
    return out


def _profile(value):
    if value not in PROFILES:
        raise ValueError("profile must be one of %s" % (PROFILES,))
    return value


def _hex64(x):
    """16-digit lowercase hex of the IEEE-754 binary64 bit pattern of x."""
    return struct.pack(">d", float(x)).hex()


def _set(obj, name, value):
    object.__setattr__(obj, name, value)


# --------------------------------------------------------------------------
# Structures (world millimetres)
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Tube:
    """Polyline centreline with constant radius (a capsule chain)."""

    points_mm: Tuple[Vec3, ...]
    radius_mm: float
    source_label: int
    intensity: float
    profile: str = "quadratic"

    def __post_init__(self):
        pts = tuple(_vec3(p, "Tube.points_mm") for p in self.points_mm)
        if len(pts) < 2:
            raise ValueError("Tube needs at least 2 centreline points")
        for a, b in zip(pts[:-1], pts[1:]):
            length = math.sqrt(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) + (b[2] - a[2]) ** 2)
            if not length >= MIN_SEGMENT_MM:
                raise ValueError("Tube segment shorter than MIN_SEGMENT_MM (%g mm)" % MIN_SEGMENT_MM)
        _set(self, "points_mm", pts)
        _set(self, "radius_mm", _ranged(self.radius_mm, "Tube.radius_mm", *SIZE_RANGE_MM))
        _set(self, "source_label", _label(self.source_label))
        _set(self, "intensity", _ranged(self.intensity, "Tube.intensity", -MAX_ABS_INTENSITY, MAX_ABS_INTENSITY))
        _set(self, "profile", _profile(self.profile))

    kind = "tube"

    def canonical(self):
        return {
            "intensity": _hex64(self.intensity),
            "kind": self.kind,
            "points_mm": [[_hex64(c) for c in p] for p in self.points_mm],
            "profile": self.profile,
            "radius_mm": _hex64(self.radius_mm),
            "source_label": self.source_label,
        }


@dataclasses.dataclass(frozen=True)
class Blob:
    """Axis-aligned (world) ellipsoid; a sphere when all semi-axes are equal."""

    centre_mm: Vec3
    semi_axes_mm: Vec3
    source_label: int
    intensity: float
    profile: str = "quadratic"

    kind = "blob"

    def __post_init__(self):
        _set(self, "centre_mm", _vec3(self.centre_mm, "centre_mm"))
        _set(self, "semi_axes_mm", _vec3(self.semi_axes_mm, "semi_axes_mm", *SIZE_RANGE_MM))
        _set(self, "source_label", _label(self.source_label))
        _set(self, "intensity", _ranged(self.intensity, "intensity", -MAX_ABS_INTENSITY, MAX_ABS_INTENSITY))
        _set(self, "profile", _profile(self.profile))

    def canonical(self):
        return {
            "centre_mm": [_hex64(c) for c in self.centre_mm],
            "intensity": _hex64(self.intensity),
            "kind": self.kind,
            "profile": self.profile,
            "semi_axes_mm": [_hex64(c) for c in self.semi_axes_mm],
            "source_label": self.source_label,
        }


@dataclasses.dataclass(frozen=True)
class BodyEllipsoid(Blob):
    """Body outline: an ellipsoid that is normally background label 0."""

    source_label: int = 0
    intensity: float = 0.0
    profile: str = "quadratic"

    kind = "body_ellipsoid"


Structure = Union[Tube, Blob, BodyEllipsoid]


# --------------------------------------------------------------------------
# Phantom specification and geometry
# --------------------------------------------------------------------------

def _orientation(value):
    if not isinstance(value, str) or len(value) != 3 or any(c not in _LETTER for c in value):
        raise ValueError("orientation must be 3 letters from R/L, A/P, S/I, e.g. 'RAS'")
    axes = sorted(_LETTER[c][0] for c in value)
    if axes != [0, 1, 2]:
        raise ValueError("orientation must name each world axis exactly once")
    return value


def all_orientations():
    """The 48 axis-aligned orientation codes (6 axis orders x 8 sign choices)."""
    out = []
    pairs = (("R", "L"), ("A", "P"), ("S", "I"))
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((0, 1), repeat=3):
            out.append("".join(pairs[perm[c]][signs[c]] for c in range(3)))
    return tuple(out)


def orientation_affine(orientation, spacing_mm, origin_mm):
    """4x4 float64 affine for an axis-aligned orientation code.

    Column c is spacing_mm[c] times the unit world vector named by letter c;
    the translation column is origin_mm, the world centre of voxel (0, 0, 0).
    """
    orientation = _orientation(orientation)
    spacing = _vec3(spacing_mm, "spacing_mm", *SPACING_RANGE_MM)
    origin = _vec3(origin_mm, "origin_mm")
    affine = np.zeros((4, 4), dtype=np.float64)
    for c, letter in enumerate(orientation):
        axis, sign = _LETTER[letter]
        affine[axis, c] = sign * spacing[c]
    affine[0:3, 3] = origin
    affine[3, 3] = 1.0
    return affine


def centred_origin(shape, spacing_mm, orientation, centre_mm=(0.0, 0.0, 0.0)):
    """origin_mm that places the volume's geometric centre at centre_mm."""
    affine = orientation_affine(orientation, spacing_mm, (0.0, 0.0, 0.0))
    origin = []
    for w in range(3):
        offset = 0.0
        for c in range(3):
            offset = offset + affine[w, c] * ((shape[c] - 1) / 2.0)
        origin.append(float(centre_mm[w]) - offset)
    return tuple(origin)


def spacing_from_affine(affine):
    """Voxel spacing in mm read back from the affine's columns."""
    a = np.asarray(affine, dtype=np.float64)
    out = []
    for c in range(3):
        s = 0.0
        for w in range(3):
            v = float(a[w, c])
            s = s + v * v
        out.append(math.sqrt(s))
    if not all(math.isfinite(v) for v in out):
        raise NumericalRangeError("spacing read back from the affine is not finite")
    return tuple(out)


def world_coordinates(affine, shape):
    """World (x, y, z) in mm of every voxel centre, each a float64 array.

    Evaluated as ((a[w,0]*i + a[w,1]*j) + a[w,2]*k) + a[w,3], elementwise,
    in this order, with no matrix product, so results are reproducible.
    """
    a = np.asarray(affine, dtype=np.float64)
    i, j, k = np.meshgrid(
        np.arange(shape[0], dtype=np.float64),
        np.arange(shape[1], dtype=np.float64),
        np.arange(shape[2], dtype=np.float64),
        indexing="ij",
    )
    out = []
    for w in range(3):
        out.append(((a[w, 0] * i + a[w, 1] * j) + a[w, 2] * k) + a[w, 3])
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class PhantomSpec:
    """Validated description of one synthetic volume in world space."""

    shape: Tuple[int, int, int]
    spacing_mm: Vec3
    orientation: str
    origin_mm: Vec3
    structures: Tuple[Structure, ...]
    noise_sigma: float = 0.0
    background_intensity: float = 0.0
    nan_voxels: Tuple[Tuple[int, int, int], ...] = ()

    def __post_init__(self):
        try:
            shape = tuple(self.shape)
        except TypeError:
            raise TypeError("shape must be a sequence of 3 integers")
        if len(shape) != 3:
            raise ValueError("shape must have exactly 3 elements")
        if any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) for n in shape):
            raise TypeError("shape must be 3 integers")
        shape = tuple(int(n) for n in shape)
        if any(n < 1 for n in shape):
            raise ValueError("shape entries must be >= 1")
        if shape[0] * shape[1] * shape[2] > MAX_VOXELS:
            raise ValueError("phantom larger than MAX_VOXELS (%d)" % MAX_VOXELS)
        _set(self, "shape", shape)
        _set(self, "spacing_mm", _vec3(self.spacing_mm, "spacing_mm", *SPACING_RANGE_MM))
        _set(self, "orientation", _orientation(self.orientation))
        _set(self, "origin_mm", _vec3(self.origin_mm, "origin_mm"))
        structures = tuple(self.structures)
        for s in structures:
            if not isinstance(s, (Tube, Blob)):
                raise TypeError("structures must be Tube, Blob or BodyEllipsoid")
        _set(self, "structures", structures)
        _set(self, "noise_sigma", _ranged(self.noise_sigma, "noise_sigma", 0.0, MAX_NOISE_SIGMA))
        _set(self, "background_intensity", _ranged(
            self.background_intensity, "background_intensity", -MAX_ABS_INTENSITY, MAX_ABS_INTENSITY))
        nans = [_index3(v, shape) for v in self.nan_voxels]
        if len(set(nans)) != len(nans):
            raise ValueError("nan_voxels has duplicates")
        _set(self, "nan_voxels", tuple(nans))

    @property
    def affine(self):
        return orientation_affine(self.orientation, self.spacing_mm, self.origin_mm)

    @property
    def declared_labels(self):
        return tuple(sorted({0} | {s.source_label for s in self.structures}))

    def canonical(self):
        return {
            "background_intensity": _hex64(self.background_intensity),
            "nan_voxels": [list(v) for v in self.nan_voxels],
            "noise_sigma": _hex64(self.noise_sigma),
            "orientation": self.orientation,
            "origin_mm": [_hex64(c) for c in self.origin_mm],
            "shape": list(self.shape),
            "spacing_mm": [_hex64(c) for c in self.spacing_mm],
            "structures": [s.canonical() for s in self.structures],
        }


def reorient_spec(spec, orientation):
    """Same physical lattice and structures, stored in another axis order.

    Returns (new_spec, perm, flips): new array axis c is old axis perm[c],
    reversed when flips[c]. Spacing and shape are permuted with the axes and
    the origin moves to the world centre of the new first voxel.
    """
    orientation = _orientation(orientation)
    old_axis_of = {}
    for c, letter in enumerate(spec.orientation):
        old_axis_of[_LETTER[letter][0]] = (c, letter)
    perm, flips = [], []
    for letter in orientation:
        old_c, old_letter = old_axis_of[_LETTER[letter][0]]
        perm.append(old_c)
        flips.append(letter != old_letter)
    affine = spec.affine
    corner = [0.0, 0.0, 0.0]
    for new_c in range(3):
        if flips[new_c]:
            corner[perm[new_c]] = float(spec.shape[perm[new_c]] - 1)
    origin = []
    for w in range(3):
        origin.append(((affine[w, 0] * corner[0] + affine[w, 1] * corner[1]) + affine[w, 2] * corner[2]) + affine[w, 3])
    nan_voxels = []
    for v in spec.nan_voxels:
        nan_voxels.append(tuple(
            (spec.shape[perm[c]] - 1 - v[perm[c]]) if flips[c] else v[perm[c]] for c in range(3)))
    new = dataclasses.replace(
        spec,
        shape=tuple(spec.shape[p] for p in perm),
        spacing_mm=tuple(spec.spacing_mm[p] for p in perm),
        orientation=orientation,
        origin_mm=tuple(float(o) for o in origin),
        nan_voxels=tuple(nan_voxels),
    )
    return new, tuple(perm), tuple(flips)


def reorient_array(array, perm, flips):
    """Apply the axis permutation and flips returned by reorient_spec."""
    out = np.transpose(array, perm)
    for c in range(3):
        if flips[c]:
            out = np.flip(out, axis=c)
    return np.ascontiguousarray(out)


# --------------------------------------------------------------------------
# Rasterisation
# --------------------------------------------------------------------------

def _tube_field(tube, x, y, z):
    """(distance_mm, normalised distance s = d / r) for a polyline tube."""
    best = None
    for a, b in zip(tube.points_mm[:-1], tube.points_mm[1:]):
        abx = b[0] - a[0]
        aby = b[1] - a[1]
        abz = b[2] - a[2]
        l2 = (abx * abx + aby * aby) + abz * abz
        apx = x - a[0]
        apy = y - a[1]
        apz = z - a[2]
        t = ((apx * abx + apy * aby) + apz * abz) / l2
        t = np.minimum(np.maximum(t, 0.0), 1.0)
        dx = x - (a[0] + t * abx)
        dy = y - (a[1] + t * aby)
        dz = z - (a[2] + t * abz)
        d = np.sqrt((dx * dx + dy * dy) + dz * dz)
        best = d if best is None else np.minimum(best, d)
    r = tube.radius_mm
    return best, best / r, np.abs(best - r)


def _ellipsoid_field(blob, x, y, z):
    """(q, q, conservative boundary distance in mm) for an ellipsoid.

    q = sqrt(sum(((p - c) / a)^2)); the world distance to the surface is at
    least min(a) * |q - 1|, which is used for the clearance check.
    """
    c = blob.centre_mm
    a = blob.semi_axes_mm
    ux = (x - c[0]) / a[0]
    uy = (y - c[1]) / a[1]
    uz = (z - c[2]) / a[2]
    q = np.sqrt((ux * ux + uy * uy) + uz * uz)
    return q, q, min(a) * np.abs(q - 1.0)


def _structure_field(structure, x, y, z):
    if isinstance(structure, Tube):
        d, s, clearance = _tube_field(structure, x, y, z)
        inside = d < structure.radius_mm
    else:
        q, s, clearance = _ellipsoid_field(structure, x, y, z)
        inside = q < 1.0
    return inside, s, clearance


def _profile_values(structure, s):
    if structure.profile == "flat":
        return np.full(s.shape, structure.intensity, dtype=np.float64)
    return structure.intensity * (1.0 - 0.5 * (s * s))


def _splitmix_uniform(seed, counters):
    """Uniform [0, 1) doubles from a counter-based SplitMix64 stream.

    Value n of the stream is mix64(seed + (n + 1) * GAMMA mod 2^64), i.e.
    the n-th output of SplitMix64 started at state `seed`; the top 53 bits
    become (z >> 11) * 2^-53, which is exact.
    """
    z = _U64(seed) + (counters + _U64(1)) * _U64(_SM_GAMMA)
    z = (z ^ (z >> _U64(30))) * _U64(_SM_M1)
    z = (z ^ (z >> _U64(27))) * _U64(_SM_M2)
    z = z ^ (z >> _U64(31))
    return (z >> _U64(11)).astype(np.float64) * _TWO_M53


def _irwin_hall_noise(seed, n_voxels):
    """Approximate standard normals: sum of 12 uniforms minus 6, per voxel.

    Uniform m of voxel n (C-order linear index) is stream value 12 * n + m;
    the sum is accumulated left to right (u0 + u1 + ... + u11) - 6.
    """
    base = np.arange(n_voxels, dtype=np.uint64) * _U64(_IRWIN_HALL_N)
    acc = None
    with np.errstate(over="ignore"):
        for m in range(_IRWIN_HALL_N):
            u = _splitmix_uniform(seed, base + _U64(m))
            acc = u if acc is None else acc + u
    return acc - 6.0


@dataclasses.dataclass(frozen=True)
class SyntheticVolume:
    """One rasterised phantom. Arrays are read-only."""

    image: np.ndarray
    labels: np.ndarray
    affine: np.ndarray
    spacing_mm: Vec3
    truth: Mapping
    generator_version: str
    spec: PhantomSpec
    seed: int


def _require_finite(arr, what):
    if not bool(np.all(np.isfinite(arr))):
        raise NumericalRangeError("%s has non-finite values" % what)


def _check_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    seed = int(seed)
    if not 0 <= seed <= _MASK64:
        raise ValueError("seed must be in 0..2**64-1")
    return seed


def make_phantom(spec, seed):
    """Rasterise spec deterministically. Pure: no I/O, no global state."""
    if not isinstance(spec, PhantomSpec):
        raise TypeError("spec must be a PhantomSpec")
    seed = _check_seed(seed)
    # Floating-point exceptions are neither warned nor raised here; every
    # intermediate is checked explicitly instead, so behaviour does not
    # depend on the caller's np.seterr or warning filters (P1-F01).
    with np.errstate(all="ignore"):
        affine = spec.affine
        _require_finite(affine, "affine")
        x, y, z = world_coordinates(affine, spec.shape)
        for name, arr in (("x", x), ("y", y), ("z", z)):
            _require_finite(arr, "world coordinate " + name)

        labels = np.zeros(spec.shape, dtype=np.uint8)
        image = np.full(spec.shape, spec.background_intensity, dtype=np.float64)
        for index, structure in enumerate(spec.structures):
            inside, s, clearance = _structure_field(structure, x, y, z)
            what = "structure %d (%s)" % (index, structure.kind)
            _require_finite(s, what + " normalised distance")
            _require_finite(clearance, what + " boundary distance")
            # Fail closed: NaN compares false, so test for "not clear".
            if not bool(np.all(clearance > BOUNDARY_CLEARANCE_MM)):
                raise BoundaryClearanceError(
                    "%s: a voxel centre lies within %g mm of its boundary" % (what, BOUNDARY_CLEARANCE_MM))
            values = _profile_values(structure, s)
            _require_finite(values, what + " intensity")
            labels[inside] = structure.source_label
            image[inside] = values[inside]

        if spec.noise_sigma > 0.0:
            noise = _irwin_hall_noise(seed, labels.size).reshape(spec.shape)
            _require_finite(noise, "noise")
            image = image + spec.noise_sigma * noise
        _require_finite(image, "image (float64)")
        image32 = image.astype(np.float32)
        _require_finite(image32, "image (float32)")
    # Intentional NaNs, only at the declared voxels, after all checks.
    for v in spec.nan_voxels:
        image32[v] = np.float32("nan")

    counts = np.bincount(labels.ravel(), minlength=MAX_LABEL + 1)
    label_counts = {int(lab): int(counts[lab]) for lab in spec.declared_labels}
    structures_truth = []
    for s in spec.structures:
        if isinstance(s, Tube):
            structures_truth.append(types.MappingProxyType({
                "kind": s.kind, "source_label": s.source_label,
                "points_mm": s.points_mm, "radius_mm": s.radius_mm}))
        else:
            structures_truth.append(types.MappingProxyType({
                "kind": s.kind, "source_label": s.source_label,
                "centre_mm": s.centre_mm, "semi_axes_mm": s.semi_axes_mm}))
    truth = types.MappingProxyType({
        "label_voxel_counts": types.MappingProxyType(label_counts),
        "structures": tuple(structures_truth),
    })

    for arr in (image32, labels, affine):
        arr.flags.writeable = False
    return SyntheticVolume(
        image=image32, labels=labels, affine=affine,
        spacing_mm=spacing_from_affine(affine), truth=truth,
        generator_version=GENERATOR_VERSION, spec=spec, seed=seed)


# --------------------------------------------------------------------------
# Canonical digest (bowelnca-digest-v1)
# --------------------------------------------------------------------------

_CANONICAL_NAN_BITS = np.uint32(0x7FC00000)


def _canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _canonical_image_bytes(image):
    arr = np.asarray(image)
    if arr.dtype.kind != "f" or arr.dtype.itemsize != 4:
        raise TypeError("image must be float32")
    arr = np.ascontiguousarray(arr.astype("<f4", copy=False))
    bits = arr.view("<u4").copy()
    bits[np.isnan(arr)] = _CANONICAL_NAN_BITS
    return bits.tobytes(order="C")


def _canonical_label_bytes(labels):
    arr = np.asarray(labels)
    if arr.dtype != np.uint8:
        raise TypeError("labels must be uint8")
    return np.ascontiguousarray(arr).tobytes(order="C")


def _digest(vol, names):
    affine = np.asarray(vol.affine)
    if affine.shape != (4, 4) or affine.dtype.kind != "f":
        raise TypeError("affine must be a 4x4 float array")
    payload = {
        "image": (_canonical_image_bytes, "<f4", vol.image),
        "labels": (_canonical_label_bytes, "<u1", vol.labels),
    }
    header = {
        "affine": [[_hex64(affine[r, c]) for c in range(4)] for r in range(4)],
        "arrays": [
            {"dtype": payload[n][1], "name": n, "order": "C", "shape": [int(d) for d in np.shape(payload[n][2])]}
            for n in names
        ],
        "digest_version": DIGEST_VERSION,
        "generator_version": vol.generator_version,
        "seed": int(vol.seed),
        "spec": vol.spec.canonical(),
    }
    h = hashlib.sha256()
    h.update(DIGEST_VERSION.encode("ascii") + b"\n")
    h.update(_canonical_json(header).encode("utf-8"))
    for n in names:
        data = payload[n][0](payload[n][2])
        h.update(struct.pack("<Q", len(data)))
        h.update(data)
    return h.hexdigest()


def canonical_digest(vol):
    """SHA-256 (hex) of header, image and labels; see docs/SYNTHETIC_FIXTURES.md."""
    return _digest(vol, ("image", "labels"))


def labels_digest(vol):
    """SHA-256 (hex) of header and labels only (exact by construction)."""
    return _digest(vol, ("labels",))


# --------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------

DEFAULT_SPACING_MM = (1.25, 1.25, 4.8)
_PRESET_SHAPE = (64, 64, 24)


def _tube_blob_structures(target_label=3):
    return (
        BodyEllipsoid(centre_mm=(0.3, -0.2, 0.1), semi_axes_mm=(37.0, 33.0, 50.0), intensity=200.0),
        Tube(points_mm=((-22.1, -10.3, -30.2), (-5.2, 4.1, -2.3), (12.3, -6.2, 18.1), (21.7, 8.9, 34.4)),
             radius_mm=4.1, source_label=target_label, intensity=650.0),
        Blob(centre_mm=(14.1, 12.2, -20.3), semi_axes_mm=(10.1, 10.1, 10.1), source_label=5, intensity=450.0),
        Blob(centre_mm=(-16.2, 14.3, 21.1), semi_axes_mm=(6.1, 8.3, 11.2), source_label=1, intensity=380.0),
    )


def _base_spec(orientation="RAS", **kw):
    shape = kw.pop("shape", _PRESET_SHAPE)
    spacing = kw.pop("spacing_mm", DEFAULT_SPACING_MM)
    return PhantomSpec(
        shape=shape, spacing_mm=spacing, orientation=orientation,
        origin_mm=centred_origin(shape, spacing, orientation, (0.05, -0.07, 0.03)), **kw)


def _preset_tube_blob_ras():
    return _base_spec("RAS", structures=_tube_blob_structures(), noise_sigma=12.0)


def _preset_coronal_anisotropic():
    # Coronal acquisition: i toward Left, j toward Superior, k (4.8 mm
    # slices) toward Anterior. Non-RAS axis order with a flipped x axis.
    return _base_spec("LSA", shape=(64, 80, 16), spacing_mm=(1.25, 1.25, 4.8),
                      structures=_tube_blob_structures(), noise_sigma=12.0)


def _preset_all_source_labels():
    structures = (
        BodyEllipsoid(centre_mm=(0.3, -0.2, 0.1), semi_axes_mm=(38.0, 36.0, 52.0), intensity=200.0),
        Blob(centre_mm=(-18.1, 16.2, 30.3), semi_axes_mm=(9.1, 7.2, 10.3), source_label=1, intensity=300.0),
        # Duodenum distractor (label 2) overlapped by the target tube, so the
        # two labels touch after priority resolution.
        Blob(centre_mm=(-6.1, 4.2, 12.3), semi_axes_mm=(7.1, 6.2, 9.3), source_label=2, intensity=420.0),
        Tube(points_mm=((-6.1, 4.2, 12.3), (8.2, -3.1, -6.2), (20.3, 6.1, -24.4)),
             radius_mm=4.1, source_label=3, intensity=650.0),
        Blob(centre_mm=(22.2, -14.1, 28.3), semi_axes_mm=(5.1, 5.1, 9.7), source_label=4, intensity=360.0),
        Blob(centre_mm=(24.1, 18.2, 8.3), semi_axes_mm=(5.1, 5.1, 9.7), source_label=5, intensity=370.0),
        Blob(centre_mm=(-24.3, -16.1, 8.2), semi_axes_mm=(5.1, 5.1, 9.7), source_label=6, intensity=380.0),
        Blob(centre_mm=(-22.2, 18.1, -14.3), semi_axes_mm=(5.1, 5.1, 9.7), source_label=7, intensity=390.0),
        Blob(centre_mm=(2.1, -22.2, -30.3), semi_axes_mm=(5.1, 5.1, 9.7), source_label=8, intensity=400.0),
        Blob(centre_mm=(-4.2, 20.1, -32.2), semi_axes_mm=(5.1, 5.1, 9.7), source_label=9, intensity=410.0),
        Blob(centre_mm=(26.1, -2.2, -36.3), semi_axes_mm=(4.1, 4.1, 9.7), source_label=10, intensity=430.0),
    )
    return _base_spec("RAS", structures=structures, noise_sigma=12.0)


def _preset_empty_target():
    return _base_spec("RAS", structures=_tube_blob_structures(target_label=6), noise_sigma=12.0)


def _preset_uniform_image():
    flat = []
    for s in _tube_blob_structures():
        flat.append(dataclasses.replace(s, intensity=100.0, profile="flat"))
    return _base_spec("RAS", structures=tuple(flat), noise_sigma=0.0, background_intensity=100.0)


def _preset_nan_voxel():
    return dataclasses.replace(_preset_tube_blob_ras(), nan_voxels=((32, 31, 12),))


def _preset_unexpected_label():
    structures = _tube_blob_structures() + (
        Blob(centre_mm=(-20.2, -18.1, -12.3), semi_axes_mm=(4.1, 4.1, 9.7), source_label=11, intensity=500.0),)
    return _base_spec("RAS", structures=structures, noise_sigma=12.0)


_PRESETS = {
    "tube_blob_ras": _preset_tube_blob_ras,
    "coronal_anisotropic": _preset_coronal_anisotropic,
    "all_source_labels": _preset_all_source_labels,
    "empty_target": _preset_empty_target,
    "uniform_image": _preset_uniform_image,
    "nan_voxel": _preset_nan_voxel,
    "unexpected_label": _preset_unexpected_label,
}

PRESET_NAMES = tuple(_PRESETS)


def preset_spec(name):
    """PhantomSpec of a named preset."""
    try:
        return _PRESETS[name]()
    except KeyError:
        raise KeyError("unknown preset %r; known: %s" % (name, ", ".join(PRESET_NAMES)))


def preset(name, seed=0):
    """Rasterised named preset."""
    return make_phantom(preset_spec(name), seed)


# --------------------------------------------------------------------------
# Metadata-only synthetic cohorts (input for P7 split tooling)
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class SyntheticCase:
    """One synthetic case record. No image; identifiers are synthetic."""

    case_id: str
    patient_id: Optional[str]
    spacing_group: str
    duplicate_group: Optional[str]


DEFAULT_SPACING_GROUPS = (("1.25x1.25x4.80", 6), ("1.40x1.40x5.00", 3), ("0.90x0.90x6.00", 1))
_STREAM_SPACING = 1
_STREAM_SHUFFLE = 2


def _splitmix_int(seed, stream, counter):
    """One SplitMix64 output for (seed, stream, counter), pure Python ints."""
    state = (seed + stream * 0x632BE59BD9B4E019) & _MASK64
    z = (state + (counter + 1) * _SM_GAMMA) & _MASK64
    z = ((z ^ (z >> 30)) * _SM_M1) & _MASK64
    z = ((z ^ (z >> 27)) * _SM_M2) & _MASK64
    return z ^ (z >> 31)


def _count(value, what, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("%s must be an integer" % what)
    value = int(value)
    if value < minimum:
        raise ValueError("%s must be >= %d" % (what, minimum))
    return value


def synthetic_cohort(n, seed, spacing_groups=DEFAULT_SPACING_GROUPS, n_multi_scan_patients=0,
                     scans_per_multi_scan_patient=2, n_duplicate_groups=0, n_unknown_patient=0):
    """Deterministic metadata-only cohort of n synthetic cases.

    * The first n_multi_scan_patients patients have scans_per_multi_scan_patient
      scans each; every other patient has one scan.
    * n_duplicate_groups pairs of single-scan cases from DIFFERENT patients
      share a duplicate-group ID (the same image reported twice).
    * n_unknown_patient further single-scan cases have patient_id None
      (ambiguous identity).
    * spacing_group is drawn per case from integer weights.
    Case IDs are assigned through a seeded shuffle; the result is sorted by
    case_id. Identifiers start with "SYN-" and are synthetic.
    """
    n = _count(n, "n", 1)
    seed = _check_seed(seed)
    n_multi = _count(n_multi_scan_patients, "n_multi_scan_patients")
    per = _count(scans_per_multi_scan_patient, "scans_per_multi_scan_patient", 2)
    n_dup = _count(n_duplicate_groups, "n_duplicate_groups")
    n_unknown = _count(n_unknown_patient, "n_unknown_patient")
    groups = tuple((str(g), _count(w, "spacing group weight", 1)) for g, w in spacing_groups)
    if not groups or len({g for g, _ in groups}) != len(groups):
        raise ValueError("spacing_groups must be non-empty with unique names")
    n_single = n - n_multi * per
    if n_single < 0 or 2 * n_dup + n_unknown > n_single:
        raise ValueError("cohort constraints are infeasible for n=%d" % n)

    patients = []
    for p in range(n_multi):
        patients.extend([p] * per)
    patients.extend(range(n_multi, n_multi + n_single))

    duplicate = [None] * n
    for d in range(n_dup):
        for slot in (n - 1 - 2 * d, n - 2 - 2 * d):
            duplicate[slot] = "SYN-D%03d" % (d + 1)
    unknown_slots = set(range(n - 2 * n_dup - n_unknown, n - 2 * n_dup))

    total = sum(w for _, w in groups)
    spacing = []
    for slot in range(n):
        r = _splitmix_int(seed, _STREAM_SPACING, slot) % total
        for name, w in groups:
            if r < w:
                spacing.append(name)
                break
            r -= w

    order = list(range(n))
    for i in range(n - 1, 0, -1):   # Fisher-Yates, deterministic
        j = _splitmix_int(seed, _STREAM_SHUFFLE, i) % (i + 1)
        order[i], order[j] = order[j], order[i]

    cases = []
    for slot in range(n):
        cases.append(SyntheticCase(
            case_id="SYN-C%04d" % (order[slot] + 1),
            patient_id=None if slot in unknown_slots else "SYN-P%04d" % (patients[slot] + 1),
            spacing_group=spacing[slot],
            duplicate_group=duplicate[slot],
        ))
    return tuple(sorted(cases, key=lambda c: c.case_id))


__all__ = [
    "BOUNDARY_CLEARANCE_MM", "DEFAULT_SPACING_GROUPS", "DEFAULT_SPACING_MM", "DIGEST_VERSION",
    "GENERATOR_VERSION", "MAX_ABS_COORD_MM", "MAX_ABS_INTENSITY", "MAX_NOISE_SIGMA", "MIN_SEGMENT_MM",
    "NumericalRangeError", "SIZE_RANGE_MM", "SPACING_RANGE_MM",
    "PRESET_NAMES", "BodyEllipsoid", "Blob", "BoundaryClearanceError",
    "PhantomSpec", "SyntheticCase", "SyntheticVolume", "Tube", "all_orientations",
    "canonical_digest", "centred_origin", "labels_digest", "make_phantom", "orientation_affine",
    "preset", "preset_spec", "reorient_array", "reorient_spec", "spacing_from_affine",
    "synthetic_cohort", "world_coordinates",
]
