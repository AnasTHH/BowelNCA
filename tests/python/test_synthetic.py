"""Acceptance tests for bowelnca.synthetic (D19 package P1).

Synthetic data only. Arrays live in memory; nothing is written to disk.
Numbered sections follow the frozen P1 test list in the D19 plan.
"""

import dataclasses
import json
import math
import os
import platform
import struct
import sys

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

import scalar_reference as ref
from bowelnca import synthetic as syn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GOLDEN_DIR = os.path.join(HERE, "golden")
GOLDEN_FILE = os.path.join(GOLDEN_DIR, "p1_digests.json")

ENVIRONMENT = "python %s, numpy %s, %s %s" % (
    platform.python_version(), np.__version__, platform.system(), platform.machine())


def small_spec(orientation="RAS", noise_sigma=0.0):
    """A small two-structure phantom used for the 48-orientation checks."""
    shape = (20, 16, 10)
    spacing = (1.25, 1.25, 4.8)
    return syn.PhantomSpec(
        shape=shape, spacing_mm=spacing, orientation=orientation,
        origin_mm=syn.centred_origin(shape, spacing, orientation, (0.11, -0.07, 0.13)),
        structures=(
            syn.BodyEllipsoid(centre_mm=(0.2, 0.1, -0.3), semi_axes_mm=(11.3, 9.7, 21.1), intensity=200.0),
            syn.Tube(points_mm=((-9.1, -6.2, -18.3), (2.2, 1.3, 2.1), (8.3, 6.1, 17.9)),
                     radius_mm=2.7, source_label=3, intensity=650.0),
            syn.Blob(centre_mm=(4.1, -4.2, -9.7), semi_axes_mm=(3.3, 2.9, 6.1), source_label=2, intensity=420.0),
        ),
        noise_sigma=noise_sigma,
    )


def centroid_world(vol, label):
    idx = np.argwhere(vol.labels == label).astype(np.float64)
    assert idx.size, "label %d absent" % label
    c = idx.mean(axis=0)
    return vol.affine[:3, :3] @ c + vol.affine[:3, 3]


def undo_reorient(array, perm, flips):
    out = array
    for c in range(3):
        if flips[c]:
            out = np.flip(out, axis=c)
    return np.transpose(out, np.argsort(perm))


def fixed_positions(shape, count=512):
    """Seed-independent sample of voxel indices (fixed integer hash)."""
    n = shape[0] * shape[1] * shape[2]
    picks = sorted({(m * 2654435761 + 12345) % n for m in range(count)})
    return [np.unravel_index(p, shape) for p in picks]


def boundary_adjacent(labels):
    """Voxels whose label differs from at least one 6-neighbour."""
    mask = np.zeros(labels.shape, dtype=bool)
    for axis in range(3):
        diff = np.diff(labels.astype(np.int16), axis=axis) != 0
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis] = slice(0, -1)
        hi[axis] = slice(1, None)
        mask[tuple(lo)] |= diff
        mask[tuple(hi)] |= diff
    return [tuple(int(v) for v in p) for p in np.argwhere(mask)]


def load_golden():
    with open(GOLDEN_FILE) as handle:
        return json.load(handle)


# --------------------------------------------------------------------------
# 1. Determinism and golden digests (deterministic serialisation)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", syn.PRESET_NAMES)
def test_same_seed_same_digest(name):
    a, b = syn.preset(name, 0), syn.preset(name, 0)
    assert syn.canonical_digest(a) == syn.canonical_digest(b)
    assert syn.labels_digest(a) == syn.labels_digest(b)


def test_different_seed_changes_image_digest_not_labels():
    a, b = syn.preset("tube_blob_ras", 0), syn.preset("tube_blob_ras", 1)
    assert syn.canonical_digest(a) != syn.canonical_digest(b)
    assert np.array_equal(a.labels, b.labels)
    assert not np.array_equal(a.image, b.image)
    # The seed is in the header, so even the labels digest names its seed.
    assert syn.labels_digest(a) != syn.labels_digest(b)


def test_noise_free_image_does_not_depend_on_seed():
    spec = small_spec()
    assert np.array_equal(syn.make_phantom(spec, 0).image, syn.make_phantom(spec, 99).image)


@pytest.mark.parametrize("name", syn.PRESET_NAMES)
def test_preset_matches_golden_digest(name):
    golden = load_golden()["digests"]
    vol = syn.preset(name, 0)
    assert syn.labels_digest(vol) == golden[name + ".labels"], (
        "labels digest of %s diverged in %s" % (name, ENVIRONMENT))
    assert syn.canonical_digest(vol) == golden[name], (
        "image digest of %s diverged in %s; compare against the scalar reference "
        "(test_scalar_reference_agreement) and report the divergence" % (name, ENVIRONMENT))


def test_every_golden_digest_is_regenerable():
    golden = load_golden()
    expected = set()
    for name in syn.PRESET_NAMES:
        expected |= {name, name + ".labels"}
    assert set(golden["digests"]) == expected, "golden file has entries no preset regenerates"
    assert syn.GENERATOR_VERSION in golden["generator"]
    assert syn.DIGEST_VERSION in golden["generator"]


def test_golden_files_are_marked_synthetic():
    names = sorted(os.listdir(GOLDEN_DIR))
    assert names == ["p1_digests.json"], "unexpected file under tests/python/golden/"
    for name in names:
        with open(os.path.join(GOLDEN_DIR, name)) as handle:
            assert json.load(handle).get("synthetic") is True, name


def test_golden_file_passes_publication_validator():
    """The strict SEC-08 validator used by scripts/check_repo_policy.sh accepts the file."""
    import importlib.util
    path = os.path.join(ROOT, "scripts", "lib", "validate_golden_digests.py")
    spec = importlib.util.spec_from_file_location("validate_golden_digests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with open(GOLDEN_FILE, "rb") as handle:
        module.validate(handle.read())   # raises module.Invalid on failure


def test_golden_file_is_byte_identical_to_regeneration():
    sys.path.insert(0, HERE)
    import p1_digests
    with open(GOLDEN_FILE) as handle:
        assert handle.read() == p1_digests.dumps(p1_digests.golden_payload())


# --------------------------------------------------------------------------
# 2. Affine and spacing
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["tube_blob_ras", "coronal_anisotropic", "all_source_labels"])
def test_spacing_read_back_from_affine(name):
    vol = syn.preset(name)
    assert syn.spacing_from_affine(vol.affine) == vol.spec.spacing_mm
    assert vol.spacing_mm == vol.spec.spacing_mm
    assert vol.affine.dtype == np.float64 and vol.affine.shape == (4, 4)
    assert np.array_equal(vol.affine[3], [0.0, 0.0, 0.0, 1.0])


@pytest.mark.parametrize("name", ["tube_blob_ras", "coronal_anisotropic"])
def test_blob_centre_maps_within_half_voxel(name):
    vol = syn.preset(name)
    # Half a voxel along each world axis: the spacing of the array axis
    # that points along that world axis.
    half = [0.0, 0.0, 0.0]
    for c in range(3):
        w = int(np.argmax(np.abs(vol.affine[:3, c])))
        half[w] = 0.5 * vol.spec.spacing_mm[c]
    blobs = [s for s in vol.spec.structures if s.kind == "blob"]
    assert len(blobs) == 2   # neither blob is overlapped by a later structure
    for blob in blobs:
        got = centroid_world(vol, blob.source_label)
        for w in range(3):
            assert abs(got[w] - blob.centre_mm[w]) <= half[w], (blob.source_label, w)


def test_orientation_affine_columns():
    a = syn.orientation_affine("LSA", (1.25, 1.5, 4.8), (10.0, -20.0, 30.0))
    assert np.array_equal(a[:3, 0], [-1.25, 0.0, 0.0])
    assert np.array_equal(a[:3, 1], [0.0, 0.0, 1.5])
    assert np.array_equal(a[:3, 2], [0.0, 4.8, 0.0])
    assert np.array_equal(a[:3, 3], [10.0, -20.0, 30.0])


def test_all_orientations_are_48_distinct_valid_codes():
    codes = syn.all_orientations()
    assert len(codes) == 48 == len(set(codes))
    for code in codes:
        a = syn.orientation_affine(code, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0))
        assert abs(abs(np.linalg.det(a[:3, :3])) - 6.0) < 1e-12


# --------------------------------------------------------------------------
# 3. Same physical lattice, different array layout (48 orientations)
# --------------------------------------------------------------------------

def _check_twin(spec, orientation, compare_images):
    original = syn.make_phantom(spec, 7)
    twin_spec, perm, flips = syn.reorient_spec(spec, orientation)

    # Affine of the twin: permuted columns, negated flipped columns, origin
    # at the world centre of the new first voxel.
    a, b = spec.affine, twin_spec.affine
    for c in range(3):
        expected = a[:3, perm[c]] * (-1.0 if flips[c] else 1.0)
        assert np.array_equal(b[:3, c], expected)
    assert twin_spec.shape == tuple(spec.shape[p] for p in perm)
    assert twin_spec.spacing_mm == tuple(spec.spacing_mm[p] for p in perm)

    transposed_labels = syn.reorient_array(original.labels, perm, flips)
    independent = syn.make_phantom(twin_spec, 7)          # rasterised from world space

    assert np.array_equal(independent.labels, transposed_labels)
    assert np.array_equal(undo_reorient(independent.labels, perm, flips), original.labels)
    assert dict(independent.truth["label_voxel_counts"]) == dict(original.truth["label_voxel_counts"])

    xyz_a = syn.world_coordinates(a, spec.shape)
    xyz_b = syn.world_coordinates(b, twin_spec.shape)
    for w in range(3):
        mapped = undo_reorient(xyz_b[w], perm, flips)
        assert np.max(np.abs(mapped - xyz_a[w])) <= 1e-9

    if compare_images:
        back = undo_reorient(independent.image, perm, flips)
        # Same world positions up to float64 rounding of the coordinates;
        # allow at most one float32 ulp.
        assert np.all(np.abs(back - original.image) <= np.spacing(np.abs(original.image)))


@pytest.mark.parametrize("orientation", syn.all_orientations())
def test_reorientation_twin_noise_free(orientation):
    _check_twin(small_spec("RAS"), orientation, compare_images=True)


@pytest.mark.parametrize("orientation", syn.all_orientations())
def test_reorientation_twin_from_coronal_preset(orientation):
    # Noise is indexed by array position, so only labels, counts and world
    # coordinates are compared for noisy phantoms (docs/SYNTHETIC_FIXTURES.md).
    _check_twin(syn.preset_spec("coronal_anisotropic"), orientation, compare_images=False)


def test_reorient_round_trip_is_identity():
    spec = small_spec("LIP")
    for code in ("RAS", "PSL", "IAR"):
        twin, _, _ = syn.reorient_spec(spec, code)
        back, perm, flips = syn.reorient_spec(twin, "LIP")
        assert back.shape == spec.shape and back.spacing_mm == spec.spacing_mm
        assert np.max(np.abs(np.array(back.origin_mm) - np.array(spec.origin_mm))) <= 1e-9


# --------------------------------------------------------------------------
# 4. Different lattices compared in world units only
# --------------------------------------------------------------------------

def _volume_tolerance(r, spacing):
    return 4.0 * math.pi * r * r * 0.5 * math.sqrt(sum(s * s for s in spacing))


def test_resampled_lattice_agrees_in_world_units():
    coarse = syn.preset_spec("tube_blob_ras")
    fine_spacing = (1.0, 1.0, 3.0)
    fine_shape = (80, 80, 38)
    fine = dataclasses.replace(
        coarse, shape=fine_shape, spacing_mm=fine_spacing,
        origin_mm=syn.centred_origin(fine_shape, fine_spacing, "RAS", (0.37, 0.21, -0.43)))
    va, vb = syn.make_phantom(coarse, 0), syn.make_phantom(fine, 0)
    blob = next(s for s in coarse.structures if s.source_label == 5)
    r = blob.semi_axes_mm[0]
    diag = max(math.sqrt(sum(s * s for s in sp)) for sp in (coarse.spacing_mm, fine_spacing))
    assert np.linalg.norm(centroid_world(va, 5) - centroid_world(vb, 5)) <= diag
    exact = 4.0 / 3.0 * math.pi * r ** 3
    for vol, sp in ((va, coarse.spacing_mm), (vb, fine_spacing)):
        got = vol.truth["label_voxel_counts"][5] * sp[0] * sp[1] * sp[2]
        assert abs(got - exact) <= _volume_tolerance(r, sp)


# --------------------------------------------------------------------------
# 5. Sphere volume tolerance (r >= 2 x largest spacing only)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("r", [9.7, 10.1, 12.3, 15.9])
@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), (0.31, -0.47, 1.93), (0.61, 0.17, -2.2)])
def test_sphere_volume_within_partial_voxel_bound(r, offset):
    spacing = syn.DEFAULT_SPACING_MM
    assert r >= 2 * max(spacing)
    shape = (40, 40, 12)
    spec = syn.PhantomSpec(
        shape=shape, spacing_mm=spacing, orientation="RAS",
        origin_mm=syn.centred_origin(shape, spacing, "RAS", (0.013, 0.027, 0.041)),
        structures=(syn.Blob(centre_mm=offset, semi_axes_mm=(r, r, r), source_label=3, intensity=1.0),))
    vol = syn.make_phantom(spec, 0)
    got = vol.truth["label_voxel_counts"][3] * spacing[0] * spacing[1] * spacing[2]
    assert abs(got - 4.0 / 3.0 * math.pi * r ** 3) <= _volume_tolerance(r, spacing)


def test_small_structure_checked_on_centroid_and_presence_only():
    vol = syn.preset("unexpected_label")
    small = next(s for s in vol.spec.structures if s.source_label == 11)
    assert min(small.semi_axes_mm) < 2 * max(vol.spec.spacing_mm)
    assert vol.truth["label_voxel_counts"][11] > 0
    diag = math.sqrt(sum(s * s for s in vol.spec.spacing_mm))
    assert np.linalg.norm(centroid_world(vol, 11) - np.array(small.centre_mm)) <= diag


# --------------------------------------------------------------------------
# 6. Label maps and edge-case presets
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", syn.PRESET_NAMES)
def test_labels_are_uint8_and_declared(name):
    vol = syn.preset(name)
    assert vol.labels.dtype == np.uint8 and vol.image.dtype == np.float32
    assert vol.labels.shape == vol.image.shape == vol.spec.shape
    present = set(np.unique(vol.labels).tolist())
    assert present <= set(vol.spec.declared_labels)
    counts = vol.truth["label_voxel_counts"]
    assert sum(counts.values()) == vol.labels.size
    for lab, n in counts.items():
        assert int(np.count_nonzero(vol.labels == lab)) == n


def test_empty_target_has_no_label_3():
    assert int(np.count_nonzero(syn.preset("empty_target").labels == 3)) == 0


def test_uniform_image_has_zero_variance_but_labels():
    vol = syn.preset("uniform_image")
    assert float(np.var(vol.image)) == 0.0
    assert int(np.count_nonzero(vol.labels == 3)) > 0


def test_nan_voxel_has_exactly_one_nan():
    vol = syn.preset("nan_voxel")
    assert int(np.count_nonzero(np.isnan(vol.image))) == 1
    assert np.isnan(vol.image[vol.spec.nan_voxels[0]])


def test_unexpected_label_contains_label_11():
    assert int(np.count_nonzero(syn.preset("unexpected_label").labels == 11)) > 0


def test_all_source_labels_present_and_duodenum_touches_target():
    vol = syn.preset("all_source_labels")
    assert set(np.unique(vol.labels).tolist()) == set(range(11))
    lab = vol.labels
    touching = False
    for axis in range(3):          # 6-neighbour face adjacency
        a = np.moveaxis(lab, axis, 0)
        lo, hi = a[:-1], a[1:]
        touching |= bool(np.any(((lo == 2) & (hi == 3)) | ((lo == 3) & (hi == 2))))
    assert touching, "label 2 must share a face with label 3"


def test_later_structure_wins_overlap():
    spec = syn.PhantomSpec(
        shape=(9, 9, 9), spacing_mm=(1.0, 1.0, 1.0), orientation="RAS", origin_mm=(-4.0, -4.0, -4.0),
        structures=(syn.Blob(centre_mm=(0.0, 0.0, 0.0), semi_axes_mm=(3.5, 3.5, 3.5), source_label=2, intensity=1.0),
                    syn.Blob(centre_mm=(0.0, 0.0, 0.0), semi_axes_mm=(1.5, 1.5, 1.5), source_label=3, intensity=2.0)))
    vol = syn.make_phantom(spec, 0)
    assert vol.labels[4, 4, 4] == 3 and vol.labels[4, 4, 7] == 2
    swapped = syn.make_phantom(dataclasses.replace(spec, structures=spec.structures[::-1]), 0)
    assert int(np.count_nonzero(swapped.labels == 3)) == 0


def test_volume_is_read_only_and_spec_unchanged():
    spec = syn.preset_spec("tube_blob_ras")
    before = spec.canonical()
    vol = syn.make_phantom(spec, 0)
    assert spec.canonical() == before
    for arr in (vol.image, vol.labels, vol.affine):
        with pytest.raises(ValueError):
            arr.flat[0] = 0


# --------------------------------------------------------------------------
# 7. Digest canonicalisation
# --------------------------------------------------------------------------

def test_digest_independent_of_byte_order_and_memory_layout():
    vol = syn.preset("nan_voxel")
    want = syn.canonical_digest(vol)
    variants = [
        dataclasses.replace(vol, image=vol.image.astype(">f4"), labels=vol.labels.copy()),
        dataclasses.replace(vol, image=np.asfortranarray(vol.image), labels=np.asfortranarray(vol.labels)),
        dataclasses.replace(vol, image=np.asfortranarray(vol.image.astype(">f4")), affine=np.asfortranarray(vol.affine)),
        dataclasses.replace(vol, affine=vol.affine.astype(">f8")),
    ]
    for v in variants:
        assert syn.canonical_digest(v) == want
        assert syn.labels_digest(v) == syn.labels_digest(vol)


@pytest.mark.parametrize("bits", [0x7FC00001, 0xFFC00000, 0x7FFFFFFF, 0x7F800001])
def test_nan_payloads_are_canonicalised(bits):
    vol = syn.preset("nan_voxel")
    image = vol.image.copy()
    view = image.view(np.uint32)
    view[vol.spec.nan_voxels[0]] = bits
    assert np.isnan(image[vol.spec.nan_voxels[0]])
    assert syn.canonical_digest(dataclasses.replace(vol, image=image)) == syn.canonical_digest(vol)


def test_one_affine_bit_changes_digest():
    vol = syn.preset("tube_blob_ras")
    affine = vol.affine.copy()
    affine.view(np.uint64)[1, 3] ^= np.uint64(1)
    other = dataclasses.replace(vol, affine=affine)
    assert syn.canonical_digest(other) != syn.canonical_digest(vol)
    assert syn.labels_digest(other) != syn.labels_digest(vol)


def test_spec_change_changes_digest_even_with_same_arrays():
    vol = syn.preset("uniform_image")
    spec = dataclasses.replace(vol.spec, noise_sigma=0.5)
    assert syn.canonical_digest(dataclasses.replace(vol, spec=spec)) != syn.canonical_digest(vol)


def test_signed_zero_is_preserved():
    vol = syn.make_phantom(dataclasses.replace(small_spec(), structures=()), 0)
    assert float(np.max(np.abs(vol.image))) == 0.0
    neg = -vol.image
    assert syn.canonical_digest(dataclasses.replace(vol, image=neg)) != syn.canonical_digest(vol)


def test_digest_rejects_wrong_dtypes():
    vol = syn.preset("tube_blob_ras")
    with pytest.raises(TypeError):
        syn.canonical_digest(dataclasses.replace(vol, image=vol.image.astype(np.float64)))
    with pytest.raises(TypeError):
        syn.canonical_digest(dataclasses.replace(vol, labels=vol.labels.astype(np.int16)))


def test_digest_byte_layout_documented():
    """Rebuild the digest of a tiny volume by hand from the documented layout."""
    import hashlib
    spec = syn.PhantomSpec(shape=(1, 1, 2), spacing_mm=(1.0, 1.0, 1.0), orientation="RAS",
                           origin_mm=(0.0, 0.0, 0.0), structures=())
    vol = syn.make_phantom(spec, 5)
    hexf = lambda x: struct.pack(">d", x).hex()  # noqa: E731
    header = {
        "affine": [[hexf(v) for v in row] for row in vol.affine.tolist()],
        "arrays": [{"dtype": "<f4", "name": "image", "order": "C", "shape": [1, 1, 2]},
                   {"dtype": "<u1", "name": "labels", "order": "C", "shape": [1, 1, 2]}],
        "digest_version": "bowelnca-digest-v1",
        "generator_version": syn.GENERATOR_VERSION,
        "seed": 5,
        "spec": spec.canonical(),
    }
    blob = b"bowelnca-digest-v1\n" + json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    blob += struct.pack("<Q", 8) + struct.pack("<ff", 0.0, 0.0)
    blob += struct.pack("<Q", 2) + bytes([0, 0])
    assert syn.canonical_digest(vol) == hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------
# 8. Cross-platform tolerance against the independent scalar reference
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name,seed", [(n, 0) for n in syn.PRESET_NAMES] + [("tube_blob_ras", 12345)])
def test_scalar_reference_agreement(name, seed):
    vol = syn.preset(name, seed)
    p = ref.plain_spec(vol.spec)
    a = ref.affine(p)
    assert np.array_equal(np.array(a), vol.affine)
    points = set(fixed_positions(vol.spec.shape)) | set(boundary_adjacent(vol.labels))
    assert len(points) >= 512
    worst = 0.0
    for ijk in points:
        ijk = tuple(int(v) for v in ijk)
        label, value = ref.voxel(p, seed, ijk[0], ijk[1], ijk[2], a)
        assert label == vol.labels[ijk], "label mismatch at %s (%s)" % (ijk, ENVIRONMENT)
        got = float(vol.image[ijk])
        if math.isnan(value) or math.isnan(got):
            assert math.isnan(value) and math.isnan(got)
            continue
        worst = max(worst, abs(got - value))
    assert worst <= 1e-6, "max |image - reference| = %g in %s" % (worst, ENVIRONMENT)


# --------------------------------------------------------------------------
# 9. Validation and boundary clearance
# --------------------------------------------------------------------------

def test_voxel_centre_on_sphere_boundary_is_rejected():
    spec = syn.PhantomSpec(shape=(11, 11, 11), spacing_mm=(1.0, 1.0, 1.0), orientation="RAS",
                           origin_mm=(0.0, 0.0, 0.0),
                           structures=(syn.Blob(centre_mm=(5.0, 5.0, 5.0), semi_axes_mm=(2.0, 2.0, 2.0),
                                                source_label=3, intensity=1.0),))
    with pytest.raises(syn.BoundaryClearanceError):
        syn.make_phantom(spec, 0)
    with pytest.raises(ref.ClearanceViolation):
        ref.voxel(ref.plain_spec(spec), 0, 7, 5, 5)


def test_voxel_centre_on_tube_boundary_is_rejected():
    spec = syn.PhantomSpec(shape=(11, 11, 11), spacing_mm=(1.0, 1.0, 1.0), orientation="RAS",
                           origin_mm=(0.0, 0.0, 0.0),
                           structures=(syn.Tube(points_mm=((5.0, 5.0, 1.0), (5.0, 5.0, 9.0)), radius_mm=3.0,
                                                source_label=3, intensity=1.0),))
    with pytest.raises(syn.BoundaryClearanceError):
        syn.make_phantom(spec, 0)


@given(i=st.integers(0, 10), j=st.integers(0, 10), k=st.integers(0, 10),
       r=st.integers(1, 4), axis=st.integers(0, 2), sign=st.sampled_from([-1, 1]))
def test_boundary_clearance_rejection_property(i, j, k, r, axis, sign):
    centre = [float(i), float(j), float(k)]
    centre[axis] += sign * r          # voxel (i, j, k) lies exactly on the surface
    spec = syn.PhantomSpec(shape=(11, 11, 11), spacing_mm=(1.0, 1.0, 1.0), orientation="RAS",
                           origin_mm=(0.0, 0.0, 0.0),
                           structures=(syn.Blob(centre_mm=centre, semi_axes_mm=(r, r, r),
                                                source_label=3, intensity=1.0),))
    with pytest.raises(syn.BoundaryClearanceError):
        syn.make_phantom(spec, 0)


@pytest.mark.parametrize("kwargs,exc", [
    (dict(shape=(0, 4, 4)), ValueError),
    (dict(shape=(4, 4)), ValueError),
    (dict(shape=(4.0, 4, 4)), TypeError),
    (dict(spacing_mm=(1.0, 0.0, 1.0)), ValueError),
    (dict(spacing_mm=(1.0, float("nan"), 1.0)), ValueError),
    (dict(orientation="RAR"), ValueError),
    (dict(orientation="XYZ"), ValueError),
    (dict(origin_mm=(0.0, float("inf"), 0.0)), ValueError),
    (dict(noise_sigma=-1.0), ValueError),
    (dict(nan_voxels=((4, 0, 0),)), ValueError),
    (dict(structures=("tube",)), TypeError),
    (dict(shape=(2000, 2000, 2)), ValueError),
])
def test_spec_validation(kwargs, exc):
    base = dict(shape=(4, 4, 4), spacing_mm=(1.0, 1.0, 1.0), orientation="RAS", origin_mm=(0.0, 0.0, 0.0),
                structures=())
    base.update(kwargs)
    with pytest.raises(exc):
        syn.PhantomSpec(**base)


@pytest.mark.parametrize("factory,exc", [
    (lambda: syn.Tube(points_mm=((0, 0, 0),), radius_mm=1.0, source_label=3, intensity=1.0), ValueError),
    (lambda: syn.Tube(points_mm=((0, 0, 0), (0, 0, 0)), radius_mm=1.0, source_label=3, intensity=1.0), ValueError),
    (lambda: syn.Tube(points_mm=((0, 0, 0), (1, 0, 0)), radius_mm=0.0, source_label=3, intensity=1.0), ValueError),
    (lambda: syn.Blob(centre_mm=(0, 0, 0), semi_axes_mm=(1, 1, 1), source_label=256, intensity=1.0), ValueError),
    (lambda: syn.Blob(centre_mm=(0, 0, 0), semi_axes_mm=(1, 1, 1), source_label=True, intensity=1.0), TypeError),
    (lambda: syn.Blob(centre_mm=(0, 0, 0), semi_axes_mm=(1, -1, 1), source_label=3, intensity=1.0), ValueError),
    (lambda: syn.Blob(centre_mm=(0, 0, 0), semi_axes_mm=(1, 1, 1), source_label=3, intensity=1.0,
                      profile="gaussian"), ValueError),
])
def test_structure_validation(factory, exc):
    with pytest.raises(exc):
        factory()


@pytest.mark.parametrize("seed", [-1, 2 ** 64, 1.0, True])
def test_seed_validation(seed):
    with pytest.raises((TypeError, ValueError)):
        syn.make_phantom(small_spec(), seed)


def test_unknown_preset():
    with pytest.raises(KeyError):
        syn.preset("real_patient")


# --------------------------------------------------------------------------
# 9b. Numerical ranges and fail-closed intermediates (review P1-F01)
# --------------------------------------------------------------------------

def _tiny_spec(**kw):
    base = dict(shape=(4, 4, 4), spacing_mm=(1.0, 1.0, 1.0), orientation="RAS", origin_mm=(0.1, 0.2, 0.3),
                structures=(syn.Blob(centre_mm=(1.6, 1.7, 1.8), semi_axes_mm=(1.3, 1.3, 1.3),
                                     source_label=3, intensity=10.0),))
    base.update(kw)
    return syn.PhantomSpec(**base)


@pytest.mark.parametrize("make", [
    lambda: _tiny_spec(background_intensity=1e40),                      # float32 overflow
    lambda: _tiny_spec(background_intensity=-1e40),
    lambda: _tiny_spec(noise_sigma=1e40),
    lambda: _tiny_spec(spacing_mm=(1.0, 1e300, 1.0)),                   # world-coordinate overflow
    lambda: _tiny_spec(spacing_mm=(1.0, 1e-300, 1.0)),
    lambda: _tiny_spec(origin_mm=(1e300, 0.0, 0.0)),
    lambda: syn.Tube(points_mm=((0.0, 0.0, 0.0), (1e-200, 0.0, 0.0)), radius_mm=1.0,
                     source_label=3, intensity=1.0),                    # squared length underflows to 0
    lambda: syn.Tube(points_mm=((0.0, 0.0, 0.0), (1e-4, 0.0, 0.0)), radius_mm=1.0,
                     source_label=3, intensity=1.0),
    lambda: syn.Tube(points_mm=((0.0, 0.0, 0.0), (1e300, 0.0, 0.0)), radius_mm=1.0,
                     source_label=3, intensity=1.0),
    lambda: syn.Tube(points_mm=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), radius_mm=1e-200,
                     source_label=3, intensity=1.0),
    lambda: syn.Tube(points_mm=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), radius_mm=1.0,
                     source_label=3, intensity=1e40),
    lambda: syn.Blob(centre_mm=(0.0, 0.0, 0.0), semi_axes_mm=(1e-200, 1.0, 1.0), source_label=3, intensity=1.0),
    lambda: syn.Blob(centre_mm=(0.0, 0.0, 0.0), semi_axes_mm=(1e300, 1.0, 1.0), source_label=3, intensity=1.0),
    lambda: syn.Blob(centre_mm=(1e300, 0.0, 0.0), semi_axes_mm=(1.0, 1.0, 1.0), source_label=3, intensity=1.0),
    lambda: syn.orientation_affine("RAS", (1e300, 1.0, 1.0), (0.0, 0.0, 0.0)),
])
@pytest.mark.parametrize("np_errors", ["default", "raise"])
def test_out_of_range_inputs_rejected(make, np_errors):
    old = np.seterr(all="raise") if np_errors == "raise" else np.geterr()
    try:
        with pytest.raises(ValueError):
            make()
    finally:
        np.seterr(**old)


def test_range_limits_themselves_are_accepted():
    lo, hi = syn.SPACING_RANGE_MM
    syn.PhantomSpec(shape=(2, 2, 2), spacing_mm=(lo, hi, 1.0), orientation="RAS",
                    origin_mm=(syn.MAX_ABS_COORD_MM, -syn.MAX_ABS_COORD_MM, 0.0), structures=(),
                    noise_sigma=syn.MAX_NOISE_SIGMA, background_intensity=-syn.MAX_ABS_INTENSITY)
    syn.Tube(points_mm=((0.0, 0.0, 0.0), (syn.MIN_SEGMENT_MM, 0.0, 0.0)), radius_mm=syn.SIZE_RANGE_MM[0],
             source_label=3, intensity=syn.MAX_ABS_INTENSITY)


def test_extreme_supported_values_give_finite_float32_image():
    spec = _tiny_spec(background_intensity=syn.MAX_ABS_INTENSITY, noise_sigma=syn.MAX_NOISE_SIGMA,
                      structures=(syn.Blob(centre_mm=(1.6, 1.7, 1.8), semi_axes_mm=(1.3, 1.3, 1.3),
                                           source_label=3, intensity=-syn.MAX_ABS_INTENSITY),))
    vol = syn.make_phantom(spec, 3)
    assert np.all(np.isfinite(vol.image))


@pytest.mark.parametrize("np_errors", ["default", "raise", "warn"])
def test_valid_preset_independent_of_numpy_error_settings(np_errors):
    golden = load_golden()["digests"]
    old = np.geterr()
    try:
        if np_errors != "default":
            np.seterr(all=np_errors)
        vol = syn.preset("tube_blob_ras")
    finally:
        np.seterr(**old)
    assert syn.canonical_digest(vol) == golden["tube_blob_ras"]


@pytest.mark.parametrize("target,what", [
    ("_profile_values", "intensity"),
    ("_irwin_hall_noise", "noise"),
    ("world_coordinates", "world coordinate"),
])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_intermediates_fail_closed(monkeypatch, target, what, bad):
    original = getattr(syn, target)

    def poisoned(*args, **kwargs):
        out = original(*args, **kwargs)
        if isinstance(out, tuple):
            first = out[0].copy()
            first.flat[0] = bad
            return (first,) + tuple(out[1:])
        out = out.copy()
        out.flat[0] = bad
        return out

    monkeypatch.setattr(syn, target, poisoned)
    with pytest.raises(syn.NumericalRangeError, match=what):
        syn.make_phantom(syn.preset_spec("tube_blob_ras"), 0)


def test_nan_clearance_fails_closed(monkeypatch):
    original = syn._structure_field

    def nan_clearance(structure, x, y, z):
        inside, s, clearance = original(structure, x, y, z)
        clearance = clearance.copy()
        clearance.flat[0] = float("nan")
        return inside, s, clearance

    monkeypatch.setattr(syn, "_structure_field", nan_clearance)
    with pytest.raises(ValueError):            # NumericalRangeError, never a silent pass
        syn.make_phantom(syn.preset_spec("tube_blob_ras"), 0)


def test_only_declared_voxels_are_nan():
    vol = syn.preset("nan_voxel")
    nan_at = [tuple(int(v) for v in p) for p in np.argwhere(np.isnan(vol.image))]
    assert nan_at == list(vol.spec.nan_voxels)


# --------------------------------------------------------------------------
# 9c. Strict NaN voxel indices (review P1-F02)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("entry,exc", [
    ((1.0, 0, 0), TypeError),
    ((-0.5, 0, 0), TypeError),
    ((0.5, 0, 0), TypeError),
    ((True, 0, 0), TypeError),
    ((np.bool_(True), 0, 0), TypeError),
    (("1", 0, 0), TypeError),
    ((np.float64(1.0), 0, 0), TypeError),
    ((None, 0, 0), TypeError),
    ((0, 0), ValueError),
    ((0, 0, 0, 0), ValueError),
    ((-1, 0, 0), ValueError),
    ((4, 0, 0), ValueError),
    (5, TypeError),
    ("000", TypeError),
])
def test_nan_voxel_index_rejected(entry, exc):
    with pytest.raises(exc):
        _tiny_spec(nan_voxels=(entry,))


@pytest.mark.parametrize("entry", [
    (1, 2, 3),
    (np.int64(1), np.int32(2), np.uint8(3)),
    (np.intp(1), np.int16(2), np.uint64(3)),
    [1, 2, 3],
    np.array([1, 2, 3], dtype=np.int64),
])
def test_nan_voxel_integer_types_accepted(entry):
    spec = _tiny_spec(nan_voxels=(entry,))
    assert spec.nan_voxels == ((1, 2, 3),)
    assert all(type(v) is int for v in spec.nan_voxels[0])
    vol = syn.make_phantom(spec, 0)
    assert int(np.count_nonzero(np.isnan(vol.image))) == 1 and np.isnan(vol.image[1, 2, 3])


def test_nan_voxel_duplicates_rejected_after_type_check():
    with pytest.raises(ValueError):
        _tiny_spec(nan_voxels=((1, 2, 3), (np.int64(1), 2, 3)))


# --------------------------------------------------------------------------
# 10. Property tests over bounded random specs
# --------------------------------------------------------------------------

coord = st.floats(-20.0, 20.0, allow_nan=False, allow_infinity=False)
pos = st.floats(0.5, 8.0, allow_nan=False, allow_infinity=False)


@st.composite
def random_spec(draw):
    shape = tuple(draw(st.integers(2, 10)) for _ in range(3))
    spacing = tuple(draw(st.floats(0.5, 5.0, allow_nan=False)) for _ in range(3))
    orientation = draw(st.sampled_from(syn.all_orientations()))
    origin = syn.centred_origin(shape, spacing, orientation, (draw(coord), draw(coord), draw(coord)))
    structures = []
    for _ in range(draw(st.integers(0, 3))):
        label = draw(st.integers(0, 10))
        if draw(st.booleans()):
            pts = tuple((draw(coord), draw(coord), draw(coord)) for _ in range(draw(st.integers(2, 4))))
            assume(all(math.sqrt(sum((q - r) ** 2 for q, r in zip(a, b))) >= 2 * syn.MIN_SEGMENT_MM
                       for a, b in zip(pts[:-1], pts[1:])))
            structures.append(syn.Tube(points_mm=pts, radius_mm=draw(pos), source_label=label,
                                       intensity=draw(st.floats(0.0, 1000.0))))
        else:
            structures.append(syn.Blob(centre_mm=(draw(coord), draw(coord), draw(coord)),
                                       semi_axes_mm=(draw(pos), draw(pos), draw(pos)), source_label=label,
                                       intensity=draw(st.floats(0.0, 1000.0))))
    return syn.PhantomSpec(shape=shape, spacing_mm=spacing, orientation=orientation, origin_mm=origin,
                           structures=tuple(structures), noise_sigma=draw(st.floats(0.0, 50.0)))


@given(spec=random_spec(), seed=st.integers(0, 2 ** 64 - 1))
def test_random_specs_produce_valid_volumes(spec, seed):
    try:
        vol = syn.make_phantom(spec, seed)
    except syn.BoundaryClearanceError:
        return
    assert np.all(np.isfinite(vol.affine))
    assert abs(np.linalg.det(vol.affine[:3, :3])) > 0.0
    assert np.allclose(syn.spacing_from_affine(vol.affine), spec.spacing_mm, rtol=0, atol=0)
    assert np.all(np.isfinite(vol.image))
    assert set(np.unique(vol.labels).tolist()) <= set(spec.declared_labels)
    p = ref.plain_spec(spec)
    for ijk in fixed_positions(spec.shape, 16):
        ijk = tuple(int(v) for v in ijk)
        label, value = ref.voxel(p, seed, ijk[0], ijk[1], ijk[2])
        assert label == vol.labels[ijk]
        assert abs(value - float(vol.image[ijk])) <= 1e-6


# --------------------------------------------------------------------------
# 11. Metadata-only synthetic cohorts (P7 input)
# --------------------------------------------------------------------------

def test_cohort_is_deterministic_and_metadata_only():
    a = syn.synthetic_cohort(102, 42, n_multi_scan_patients=3, n_duplicate_groups=4, n_unknown_patient=1)
    b = syn.synthetic_cohort(102, 42, n_multi_scan_patients=3, n_duplicate_groups=4, n_unknown_patient=1)
    assert a == b
    assert len(a) == 102 and len({c.case_id for c in a}) == 102
    assert [c.case_id for c in a] == sorted(c.case_id for c in a)
    for c in a:
        assert set(dataclasses.asdict(c)) == {"case_id", "patient_id", "spacing_group", "duplicate_group"}
        assert c.case_id.startswith("SYN-C")
        assert c.patient_id is None or c.patient_id.startswith("SYN-P")
    assert a != syn.synthetic_cohort(102, 43, n_multi_scan_patients=3, n_duplicate_groups=4, n_unknown_patient=1)


def test_cohort_structure():
    cases = syn.synthetic_cohort(30, 7, n_multi_scan_patients=2, scans_per_multi_scan_patient=3,
                                 n_duplicate_groups=2, n_unknown_patient=2)
    by_patient = {}
    for c in cases:
        by_patient.setdefault(c.patient_id, []).append(c)
    multi = [p for p, cs in by_patient.items() if p is not None and len(cs) > 1]
    assert len(multi) == 2 and all(len(by_patient[p]) == 3 for p in multi)
    assert len(by_patient[None]) == 2
    dups = {}
    for c in cases:
        if c.duplicate_group:
            dups.setdefault(c.duplicate_group, []).append(c)
    assert len(dups) == 2
    for group in dups.values():
        assert len(group) == 2 and group[0].patient_id != group[1].patient_id
    groups = {g for g, _ in syn.DEFAULT_SPACING_GROUPS}
    assert {c.spacing_group for c in cases} <= groups


def test_cohort_singleton_stratum_possible():
    cases = syn.synthetic_cohort(20, 1, spacing_groups=(("common", 1000), ("rare", 1)))
    assert {c.spacing_group for c in cases} <= {"common", "rare"}


@pytest.mark.parametrize("kwargs", [
    dict(n=0, seed=0),
    dict(n=4, seed=0, n_multi_scan_patients=3),
    dict(n=10, seed=0, n_duplicate_groups=5, n_unknown_patient=1),
    dict(n=10, seed=0, spacing_groups=()),
    dict(n=10, seed=0, spacing_groups=(("a", 1), ("a", 2))),
    dict(n=10, seed=0, scans_per_multi_scan_patient=1),
])
def test_cohort_infeasible_inputs_raise(kwargs):
    with pytest.raises((TypeError, ValueError)):
        syn.synthetic_cohort(**kwargs)
