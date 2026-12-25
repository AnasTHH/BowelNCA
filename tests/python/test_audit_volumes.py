"""S2-1 duplicate and identity audit on synthetic NIfTI volumes (needs the env/reference/requirements-s2-audit.lock).

Every volume is a P1 phantom written to pytest's tmp_path. Nothing here is
real data or a research result.
"""

import gzip
import hashlib
import json
import os
import re
import stat
import struct
import zipfile

import numpy as np
import pytest

try:
    import nibabel as nib
except ImportError:  # pragma: no cover - the dedicated CI job must not skip
    if os.environ.get("BOWELNCA_REQUIRE_AUDIT_ENV") == "1":
        raise
    pytest.skip("audit environment (nibabel) not installed; see env/reference/requirements-s2-audit.in", allow_module_level=True)

from bowelnca import audit as A
from bowelnca import synthetic as S

LAYOUT = A.AuditLayout(
    image_pattern=r"images/(?P<case>[0-9]+)\.nii\.gz",
    label_pattern=r"labels/(?P<case>[0-9]+)\.nii\.gz",
    alternate_label_pattern=r"second_labels/(?P<case>[0-9]+)_(?P<version>v[0-9]+)\.nii\.gz",
    ignore_patterns=(r"README\.txt",),
)

_BASE = S.preset("tube_blob_ras", seed=0)


def _image(i):
    """Distinct deterministic image for case index i (P1 phantom plus a case-specific field)."""
    rng = np.random.default_rng(1000 + i)
    return (_BASE.image + rng.normal(0.0, 5.0, _BASE.image.shape)).astype(np.float32)


def _save(path, arr, affine=None, unit="mm", qform_shift=0.0):
    affine = _BASE.affine if affine is None else affine
    img = nib.Nifti1Image(arr, affine)
    img.set_qform(affine + np.pad(np.full((3, 1), qform_shift), ((0, 1), (3, 0))), code=1)
    img.set_sform(affine, code=1)
    img.header.set_xyzt_units(xyz=unit)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nib.save(img, path)


def _patch_slope(path, slope, inter=0.0):
    """Write scl_slope/scl_inter directly into the header (NiBabel recomputes them on save)."""
    with gzip.open(path, "rb") as f:
        data = bytearray(f.read())
    data[112:120] = struct.pack("<ff", slope, inter)
    with gzip.open(path, "wb") as f:
        f.write(bytes(data))


def _tree(tmp_path, n=6, name="src"):
    root = tmp_path / name
    for i in range(1, n + 1):
        _save(str(root / "images" / ("%d.nii.gz" % i)), _image(i))
        _save(str(root / "labels" / ("%d.nii.gz" % i)), np.array(_BASE.labels))
    (root / "README.txt").write_text("synthetic")
    return root


def _codes(audit, severity=None):
    return sorted({f["code"] for f in audit["findings"] if severity in (None, f["severity"])})


def _copy(root, src, dst):
    for kind in ("images", "labels"):
        with open(str(root / kind / ("%s.nii.gz" % src)), "rb") as f:
            data = f.read()
        with open(str(root / kind / ("%s.nii.gz" % dst)), "wb") as f:
            f.write(data)


# --------------------------------------------------------------------------


def test_clean_cohort_is_ready_for_review_never_resolved(tmp_path):
    audit = A.run_audit(str(_tree(tmp_path)), LAYOUT)
    assert audit["status"] == A.STATUS_REVIEW
    assert _codes(audit, A.SEVERITY_FATAL) == []
    assert audit["counts"]["image_label_pairs"] == 6
    assert audit["counts"]["duplicate_image_groups"] == 0
    assert audit["counts"]["unique_images"] == 6
    assert audit["counts"]["ignored_files"] == 1
    # The reported 114/11/12/102 counts are compared, never assumed.
    assert "counts_differ_from_report" in _codes(audit)
    assert audit["counts_match_report"]["image_label_pairs"] is False
    # Without authoritative evidence no patient ID exists anywhere.
    assert "patient_identity_unknown" in _codes(audit)
    assert audit["identity"]["status"] == "unknown"
    assert all("patient_id" not in c for c in audit["cases"])
    case = audit["cases"][0]
    assert 3 in case["label"]["label_values"]
    assert case["label"]["alignment"] == {"verified": True, "canonical_grid_equal": True,
                                          "stored_grid_equal": True}
    assert "spacing_mm" in case["image"] and case["image"]["geometry_verified_mm"] is True
    cov = audit["coverage"]
    assert cov["pair_accounting_complete"] and cov["exact_group_accounting_complete"]
    assert cov["unique_images_established"] is True
    assert cov["near_duplicate_screen"]["status"] == "method_limited"
    assert cov["duplicate_investigation_exhaustive"] is False and "complete" not in cov
    assert audit["counts"]["decoded_equal_candidates"] == 0 and audit["counts"]["near_duplicate_pairs"] == 0
    assert audit["eligibility_established"] is False
    assert re.fullmatch(r"[0-9a-f]{64}", case["image"]["file_sha256"])


def test_exact_and_reoriented_and_relocated_duplicates(tmp_path):
    root = _tree(tmp_path, 5)
    _copy(root, 2, 12)                       # byte-identical duplicate
    # Same voxels stored with a flipped first axis and a matching affine.
    flip = np.diag([-1.0, 1.0, 1.0, 1.0])
    flip[0, 3] = _BASE.image.shape[0] - 1
    aff = _BASE.affine.dot(flip)
    _save(str(root / "images" / "13.nii.gz"), _image(3)[::-1].copy(), aff)
    _save(str(root / "labels" / "13.nii.gz"), np.array(_BASE.labels)[::-1].copy(), aff)
    # Same voxels, different physical position.
    moved = _BASE.affine.copy()
    moved[0, 3] += 5.0
    _save(str(root / "images" / "14.nii.gz"), _image(4), moved)
    _save(str(root / "labels" / "14.nii.gz"), np.array(_BASE.labels), moved)

    audit = A.run_audit(str(root), LAYOUT)
    groups = {tuple(g["members"]): g for g in audit["duplicate_groups"]}
    assert set(groups) == {("2", "12"), ("3", "13"), ("4", "14")}
    assert groups[("2", "12")]["classification"] == "exact"
    assert groups[("2", "12")]["stored_order_identical"] is True
    assert groups[("3", "13")]["classification"] == "exact"
    assert groups[("3", "13")]["stored_order_identical"] is False
    assert groups[("4", "14")]["classification"] == "voxels_equal_geometry_differs"
    for g in groups.values():
        assert g["candidate_canonical"] == g["members"][0]
        assert g["candidate_approved"] is False
    assert audit["counts"]["excluded_files"] == 3
    assert audit["counts"]["unique_images"] == 5
    codes = _codes(audit, A.SEVERITY_REVIEW)
    assert "duplicate_geometry_differs" in codes
    assert "duplicate_storage_orientation_differs" in codes
    # Label versions are compared only on a verified common grid.
    lv = {tuple(x["cases"]): x for g in groups.values() for x in g["label_versions"]}
    assert lv[("2", "12")]["compared"] is True and lv[("2", "12")]["identical"] is True
    assert lv[("2", "12")]["target_dice"] == (1.0).hex()
    assert lv[("3", "13")]["compared"] is True and lv[("3", "13")]["identical"] is True
    assert lv[("4", "14")]["compared"] is False


def test_label_versions_and_alternates(tmp_path):
    root = _tree(tmp_path, 3)
    _copy(root, 1, 9)
    lab = np.array(_BASE.labels)
    target = np.argwhere(lab == 3)
    half = target[: len(target) // 2]
    lab2 = lab.copy()
    lab2[tuple(half.T)] = 0
    _save(str(root / "labels" / "9.nii.gz"), lab2)
    _save(str(root / "second_labels" / "2_v2.nii.gz"), lab2)
    audit = A.run_audit(str(root), LAYOUT)
    g = audit["duplicate_groups"][0]
    v = g["label_versions"][0]
    assert v["identical"] is False and v["voxels_differing"] == len(half)
    dice = float.fromhex(v["target_dice"])
    expected = 2.0 * (len(target) - len(half)) / (len(target) + len(target) - len(half))
    assert dice == pytest.approx(expected)
    case2 = next(c for c in audit["cases"] if c["case_id"] == "2")
    alt = case2["alternate_labels"][0]
    assert alt["version"] == "v2" and alt["comparison_with_primary"]["kind"] == "alternate_vs_primary"
    assert audit["counts"]["alternate_label_files"] == 1
    summary = A.public_summary(audit)
    assert "annotation-version variability, not reader variability" in summary


def test_near_duplicate_is_flagged_not_merged(tmp_path):
    root = _tree(tmp_path, 3)
    near = _image(1) + np.float32(0.01) * np.ones_like(_BASE.image)
    near[0, 0, 0] += np.float32(1.0)
    _save(str(root / "images" / "7.nii.gz"), near)
    _save(str(root / "labels" / "7.nii.gz"), np.array(_BASE.labels))
    audit = A.run_audit(str(root), LAYOUT)
    assert audit["duplicate_groups"] == []
    assert [n["cases"] for n in audit["near_duplicates"]] == [["1", "7"]]
    assert audit["counts"]["near_duplicate_pairs"] == 1
    assert audit["counts_match_report"]["unique_images"] is None
    assert "suspicious_near_duplicate" in _codes(audit, A.SEVERITY_REVIEW)


def test_near_duplicate_screen_is_bounded(tmp_path):
    audit = A.run_audit(str(_tree(tmp_path, 4)), LAYOUT, limits=A.Limits(max_near_duplicate_pairs=2))
    assert "near_duplicate_screen_incomplete" in _codes(audit)


def test_identity_evidence_conflicts_repeats_and_gaps(tmp_path):
    root = _tree(tmp_path, 4)
    _copy(root, 1, 11)
    ev = A.IdentityEvidence("synthetic grouping", {"1": "P1", "11": "P2", "2": "P3", "3": "P3"})
    audit = A.run_audit(str(root), LAYOUT, identity=ev)
    codes = _codes(audit)
    assert "duplicate_identity_conflict" in codes
    assert "repeated_patient" in codes
    assert "patient_identity_incomplete" in codes   # case 4 is not covered
    assert audit["identity"]["status"] == "partial"
    assert audit["identity"]["group_status"][0]["status"] == "conflict"
    assert next(c for c in audit["cases"] if c["case_id"] == "4").get("patient_id") is None
    bad = A.IdentityEvidence("x", {"99": "P9"})
    assert "identity_for_unknown_case" in _codes(A.run_audit(str(root), LAYOUT, identity=bad),
                                                 A.SEVERITY_FATAL)
    with pytest.raises(A.AuditError):
        A.IdentityEvidence("", {"1": "P1"})
    with pytest.raises(A.AuditError):
        A.IdentityEvidence("x", {"1": "../P1"})


def test_same_patient_group(tmp_path):
    root = _tree(tmp_path, 2)
    _copy(root, 1, 5)
    ev = A.IdentityEvidence("synthetic", {"1": "P1", "5": "P1", "2": "P2"})
    audit = A.run_audit(str(root), LAYOUT, identity=ev)
    assert audit["identity"]["status"] == "complete"
    assert audit["identity"]["group_status"][0]["status"] == "same_patient"
    assert "repeated_patient" not in _codes(audit)


@pytest.mark.parametrize("mutate, code, severity", [
    (lambda r: _save(str(r / "labels" / "1.nii.gz"), np.array(_BASE.labels, dtype=np.float32) + 0.5),
     "label_not_integral", A.SEVERITY_FATAL),
    (lambda r: _save(str(r / "labels" / "1.nii.gz"), np.array(_BASE.labels) + 10),
     "label_outside_source_set", A.SEVERITY_FATAL),
    (lambda r: _patch_slope(str(r / "labels" / "1.nii.gz"), 2.0),
     "label_scaled", A.SEVERITY_FATAL),
    (lambda r: _save(str(r / "labels" / "1.nii.gz"), np.zeros(_BASE.labels.shape, np.uint8)),
     "target_label_empty", A.SEVERITY_REVIEW),
    (lambda r: _patch_slope(str(r / "images" / "1.nii.gz"), 0.5, 1.0),
     "image_scaled", A.SEVERITY_REVIEW),
    (lambda r: _save(str(r / "images" / "1.nii.gz"), _image(1), unit="meter"),
     "geometry_unresolved", A.SEVERITY_FATAL),
    (lambda r: _save(str(r / "images" / "1.nii.gz"), _image(1), qform_shift=1.0),
     "geometry_unresolved", A.SEVERITY_FATAL),
    (lambda r: _save(str(r / "images" / "1.nii.gz"), _image(1)[..., None]),
     "not_3d", A.SEVERITY_FATAL),
    (lambda r: _save(str(r / "labels" / "1.nii.gz"), np.array(_BASE.labels)[:, :, :-1]),
     "image_label_misaligned", A.SEVERITY_FATAL),
])
def test_volume_checks(tmp_path, mutate, code, severity):
    root = _tree(tmp_path, 2)
    mutate(root)
    audit = A.run_audit(str(root), LAYOUT)
    assert code in _codes(audit, severity)
    hit = [f for f in audit["findings"] if f["code"] == code][0]
    assert hit["cases"] == ["1"]
    if severity == A.SEVERITY_FATAL:
        assert audit["status"] == A.STATUS_BLOCKED


def test_invalid_affine_is_fatal(tmp_path):
    root = _tree(tmp_path, 2)
    path = str(root / "images" / "1.nii.gz")
    with gzip.open(path, "rb") as f:
        data = bytearray(f.read())
    for off in (280, 296, 312):          # first column of srow_x, srow_y, srow_z
        data[off:off + 4] = struct.pack("<f", 0.0)
    with gzip.open(path, "wb") as f:
        f.write(bytes(data))
    audit = A.run_audit(str(root), LAYOUT)
    assert "invalid_geometry" in _codes(audit, A.SEVERITY_FATAL)


def test_nan_image_is_review_nan_label_is_fatal(tmp_path):
    root = _tree(tmp_path, 2)
    im = _image(1)
    im[0, 0, 0] = np.nan
    _save(str(root / "images" / "1.nii.gz"), im)
    lab = np.array(_BASE.labels, dtype=np.float32)
    lab[0, 0, 0] = np.nan
    _save(str(root / "labels" / "2.nii.gz"), lab)
    audit = A.run_audit(str(root), LAYOUT)
    by = {(f["code"], tuple(f["cases"])): f["severity"] for f in audit["findings"]}
    assert by[("nonfinite_voxels", ("1",))] == A.SEVERITY_REVIEW
    assert by[("nonfinite_voxels", ("2",))] == A.SEVERITY_FATAL


def test_unreadable_and_non_nifti_files(tmp_path):
    root = _tree(tmp_path, 2)
    (root / "images" / "1.nii.gz").write_bytes(b"\x1f\x8b garbage")
    audit = A.run_audit(str(root), LAYOUT)
    assert "unreadable_volume" in _codes(audit, A.SEVERITY_FATAL)


@pytest.mark.parametrize("setup, code", [
    (lambda r: (r / "notes.csv").write_text("x"), "unexpected_files"),
    (lambda r: os.remove(str(r / "labels" / "2.nii.gz")), "image_without_label"),
    (lambda r: os.remove(str(r / "images" / "2.nii.gz")), "label_without_image"),
    (lambda r: _save(str(r / "second_labels" / "7_v1.nii.gz"), np.array(_BASE.labels)),
     "alternate_without_image"),
])
def test_layout_findings_block(tmp_path, setup, code):
    root = _tree(tmp_path, 2)
    setup(root)
    audit = A.run_audit(str(root), LAYOUT)
    assert code in _codes(audit, A.SEVERITY_FATAL)
    assert audit["status"] == A.STATUS_BLOCKED


def test_ambiguous_layout_and_symlinks(tmp_path):
    root = _tree(tmp_path, 1)
    lay = A.AuditLayout(r"(images|labels)/(?P<case>[0-9]+)\.nii\.gz", r"labels/(?P<case>[0-9]+)\.nii\.gz",
                        ignore_patterns=(r"README\.txt",))
    assert "ambiguous_layout_match" in _codes(A.run_audit(str(root), lay))
    os.symlink("/etc/hostname", str(root / "images" / "9.nii.gz"))
    with pytest.raises(A.AuditError, match="symbolic link"):
        A.run_audit(str(root), LAYOUT)


def test_audit_is_deterministic_and_private(tmp_path):
    root = _tree(tmp_path, 3)
    _copy(root, 1, 4)
    a1, s1 = A.audit_bytes(A.run_audit(str(root), LAYOUT))
    a2, s2 = A.audit_bytes(A.run_audit(str(root), LAYOUT))
    assert a1 == a2 and s1 == s2
    assert s1 == ("%s  dataset_audit.json\n" % hashlib.sha256(a1).hexdigest()).encode()
    assert b"." not in re.sub(rb'"[^"]*"', b"", a1)  # no bare floats: every float is hex text
    out = tmp_path / "private"
    out.mkdir()
    target = A.write_private_audit(str(out), "audit1", json.loads(a1))
    target = os.path.join(str(out), os.readlink(target))
    for f in (A.AUDIT_FILE, A.AUDIT_SIDECAR):
        assert stat.S_IMODE(os.stat(os.path.join(target, f)).st_mode) == 0o600
    with open(os.path.join(target, A.AUDIT_FILE), "rb") as f:
        assert f.read() == a1
    with pytest.raises(A.AuditWriteError, match="never overwritten"):
        A.write_private_audit(str(out), "audit1", json.loads(a1))
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(A.AuditWriteError, match="Git work tree"):
        A.write_private_audit(str(repo), "audit1", json.loads(a1))
    with pytest.raises(A.AuditWriteError, match="identifier"):
        A.write_private_audit(str(out), "../x", json.loads(a1))


def test_public_summary_carries_no_identifiers_digests_or_paths(tmp_path):
    root = tmp_path / "src"
    lay = A.AuditLayout(r"img/(?P<case>[A-Z]+[0-9][A-Z0-9]+)\.nii\.gz", r"lab/(?P<case>[A-Z]+[0-9][A-Z0-9]+)\.nii\.gz")
    ids = ["QZX7K", "WVB9M", "JHT4R"]
    for i, c in enumerate(ids):
        _save(str(root / "img" / ("%s.nii.gz" % c)), _image(i))
        _save(str(root / "lab" / ("%s.nii.gz" % c)), np.array(_BASE.labels))
    _save(str(root / "img" / "PLM5Z.nii.gz"), _image(0))
    _save(str(root / "lab" / "PLM5Z.nii.gz"), np.array(_BASE.labels))
    ev = A.IdentityEvidence("synthetic", {"QZX7K": "PATAA1", "PLM5Z": "PATBB2"})
    audit = A.run_audit(str(root), lay, identity=ev)
    assert audit["duplicate_groups"][0]["candidate_canonical"] is None  # IDs are not numeric
    text = A.public_summary(audit)
    for token in ids + ["PLM5Z", "PATAA1", "PATBB2", "img/", "lab/", ".nii", "synthetic grouping"]:
        assert token not in text
    assert not re.search(r"[0-9a-f]{16}", text)
    assert str(tmp_path) not in text


def test_cli_end_to_end(tmp_path, capsys):
    root = _tree(tmp_path, 3)
    _copy(root, 1, 5)
    arc = tmp_path / "archive.zip"
    with zipfile.ZipFile(str(arc), "w") as zf:
        for dirpath, _, files in os.walk(str(root)):
            for f in files:
                p = os.path.join(dirpath, f)
                zf.write(p, os.path.relpath(p, str(root)))
    with open(str(arc), "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    (tmp_path / "x").mkdir()
    (tmp_path / "out").mkdir()
    lay = tmp_path / "layout.json"
    lay.write_text(json.dumps(LAYOUT.as_dict()))
    rc = A.main(["--archive", str(arc), "--published-md5", md5, "--extract-parent", str(tmp_path / "x"),
                 "--layout", str(lay), "--out-parent", str(tmp_path / "out"), "--name", "run1"])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "duplicate image groups | 1 | 11 |" in printed
    assert "Published archive checksum matched: yes" in printed
    with open(str(tmp_path / "out" / "run1" / A.AUDIT_FILE), "rb") as f:
        saved = json.loads(f.read())
    assert saved["data_class"] == "restricted" and saved["archive"]["md5"] == md5


# --------------------------------------------------------------------------
# Round-2 regressions (review of d55cdda: F1 geometry/encoding/identity,
# F2 resource bounds and coverage, F3 provenance and private output)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("unit", ["meter", "unknown"])
def test_non_mm_label_blocks_alignment_and_dice(tmp_path, unit):
    root = _tree(tmp_path, 2)
    _copy(root, 1, 5)
    _save(str(root / "labels" / "5.nii.gz"), np.array(_BASE.labels), unit=unit)
    _save(str(root / "second_labels" / "1_v2.nii.gz"), np.array(_BASE.labels), unit=unit)
    audit = A.run_audit(str(root), LAYOUT)
    assert audit["status"] == A.STATUS_BLOCKED
    case5 = next(c for c in audit["cases"] if c["case_id"] == "5")
    assert case5["label"]["geometry_verified_mm"] is False
    assert "spacing_mm" not in case5["label"] and "spacing_native_units" in case5["label"]
    assert case5["label"]["alignment"]["verified"] is False
    lv = audit["duplicate_groups"][0]["label_versions"][0]
    assert lv["compared"] is False and "target_dice" not in lv
    alt = next(c for c in audit["cases"] if c["case_id"] == "1")["alternate_labels"][0]
    assert alt["comparison_with_primary"]["compared"] is False
    assert audit["coverage"]["pair_accounting_complete"] is False
    assert audit["counts_match_report"]["image_label_pairs"] is None


def test_conflicting_orientation_metadata_is_unresolved(tmp_path):
    root = _tree(tmp_path, 2)
    _save(str(root / "images" / "1.nii.gz"), _image(1), qform_shift=2.0)
    audit = A.run_audit(str(root), LAYOUT)
    case1 = next(c for c in audit["cases"] if c["case_id"] == "1")
    assert case1["image"]["geometry_verified_mm"] is False
    assert case1["label"]["alignment"]["verified"] is False
    assert {"qform_sform_disagree", "geometry_unresolved"} <= set(_codes(audit))


def test_canonical_equal_but_stored_grid_differs_is_reported(tmp_path):
    root = _tree(tmp_path, 1)
    flip = np.diag([-1.0, 1.0, 1.0, 1.0])
    flip[0, 3] = _BASE.image.shape[0] - 1
    _save(str(root / "labels" / "1.nii.gz"), np.array(_BASE.labels)[::-1].copy(), _BASE.affine.dot(flip))
    audit = A.run_audit(str(root), LAYOUT)
    al = audit["cases"][0]["label"]["alignment"]
    assert al == {"verified": True, "canonical_grid_equal": True, "stored_grid_equal": False}
    assert "image_label_stored_grid_differs" in _codes(audit, A.SEVERITY_REVIEW)
    assert _codes(audit, A.SEVERITY_FATAL) == []


@pytest.mark.parametrize("slope, inter", [(float("inf"), 0.0), (-float("inf"), 0.0), (1.0, float("inf"))])
def test_invalid_scaling_is_recorded_not_raised(tmp_path, slope, inter):
    root = _tree(tmp_path, 1)
    _patch_slope(str(root / "images" / "1.nii.gz"), slope, inter)
    audit = A.run_audit(str(root), LAYOUT)
    codes = _codes(audit, A.SEVERITY_FATAL)
    assert "invalid_scaling" in codes or "header_uninterpretable" in codes or "unreadable_volume" in codes


def test_zero_slope_means_unscaled_per_nifti(tmp_path):
    root = _tree(tmp_path, 1)
    _patch_slope(str(root / "images" / "1.nii.gz"), 0.0, 0.0)
    audit = A.run_audit(str(root), LAYOUT)
    assert _codes(audit, A.SEVERITY_FATAL) == []
    assert audit["cases"][0]["image"]["raw_scl_slope"] == (0.0).hex()


def test_huge_header_dimensions_do_not_overflow(tmp_path):
    root = _tree(tmp_path, 1)
    path = str(root / "images" / "1.nii.gz")
    with gzip.open(path, "rb") as f:
        data = bytearray(f.read())
    data[42:48] = struct.pack("<hhh", 32767, 32767, 32767)   # dim[1..3]
    with gzip.open(path, "wb") as f:
        f.write(bytes(data))
    audit = A.run_audit(str(root), LAYOUT)
    assert {"volume_too_large", "unreadable_volume"} & set(_codes(audit, A.SEVERITY_FATAL))


def test_decoded_equal_under_different_encoding_is_a_candidate_not_merged(tmp_path):
    root = _tree(tmp_path, 2)
    ints = (np.arange(_BASE.image.size, dtype=np.int32).reshape(_BASE.image.shape) % 1000).astype(np.int16)
    _save(str(root / "images" / "1.nii.gz"), ints)
    _save(str(root / "images" / "8.nii.gz"), ints.astype(np.float32))
    _save(str(root / "labels" / "8.nii.gz"), np.array(_BASE.labels))
    audit = A.run_audit(str(root), LAYOUT)
    assert audit["duplicate_groups"] == []
    assert [d["cases"] for d in audit["decoded_equal_candidates"]] == [["1", "8"]]
    assert "decoded_equal_encoding_differs" in _codes(audit, A.SEVERITY_REVIEW)
    assert audit["counts"]["unique_images"] == 3   # never merged
    assert audit["counts"]["decoded_equal_candidates"] == 1
    # An unresolved candidate means the unique-image count is not established.
    assert audit["coverage"]["exact_group_accounting_complete"] is True
    assert audit["counts_match_report"]["unique_images"] is None
    assert audit["counts_match_report"]["duplicate_image_groups"] is False


def test_constant_images_record_undefined_correlation(tmp_path):
    root = _tree(tmp_path, 1)
    for i in (2, 3):
        _save(str(root / "images" / ("%d.nii.gz" % i)), np.full(_BASE.image.shape, float(i), np.float32))
        _save(str(root / "labels" / ("%d.nii.gz" % i)), np.array(_BASE.labels))
    audit = A.run_audit(str(root), LAYOUT)
    assert audit["coverage"]["correlation_undefined"] >= 1
    assert audit["coverage"]["near_duplicate_screen"]["status"] == "incomplete"
    assert audit["coverage"]["unique_images_established"] is False
    assert audit["counts_match_report"]["unique_images"] is None
    assert audit["counts_match_report"]["image_label_pairs"] is False   # pairs are still established


def test_alias_identity_is_not_dropped(tmp_path):
    root = _tree(tmp_path, 3)
    _copy(root, 1, 11)
    # 1 and 11 are one image under conflicting patients; 11's patient also owns image 2.
    ev = A.IdentityEvidence("synthetic", {"1": "PA", "11": "PB", "2": "PB", "3": "PC"})
    audit = A.run_audit(str(root), LAYOUT, identity=ev)
    reps = [f["cases"] for f in audit["findings"] if f["code"] == "repeated_patient"]
    assert reps == [["2", "11"]]
    assert audit["identity"]["group_status"][0]["status"] == "conflict"


def test_working_budget_blocks_cleanly(tmp_path):
    root = _tree(tmp_path, 2)
    audit = A.run_audit(str(root), LAYOUT, limits=A.Limits(max_working_bytes=1000))
    assert audit["status"] == A.STATUS_BLOCKED
    assert "resource_budget_exceeded" in _codes(audit, A.SEVERITY_FATAL)
    assert audit["counts"]["images_opened_ok"] == 0 and audit["counts"]["unique_images"] == 0
    assert audit["coverage"]["exact_group_accounting_complete"] is False
    assert set(audit["counts_match_report"].values()) == {None}


def test_pairwise_budget_refuses_comparison(tmp_path):
    root = _tree(tmp_path, 2)
    _copy(root, 1, 5)
    one = _BASE.image.size * (2 * 4 + 16)
    audit = A.run_audit(str(root), LAYOUT, limits=A.Limits(max_working_bytes=one + 10))
    assert audit["coverage"]["comparisons_refused_budget"] >= 1
    assert audit["coverage"]["exact_group_confirmations_incomplete"] >= 1
    assert audit["counts_match_report"]["duplicate_image_groups"] is None
    assert audit["status"] == A.STATUS_BLOCKED


def test_retained_budget_stops_screen(tmp_path):
    root = _tree(tmp_path, 3)
    audit = A.run_audit(str(root), LAYOUT, limits=A.Limits(max_retained_bytes=1, screen_max_voxels=64))
    assert audit["coverage"]["near_duplicate_screen_complete"] is False
    assert audit["status"] == A.STATUS_BLOCKED


def test_failed_image_is_not_counted(tmp_path):
    root = _tree(tmp_path, 3)
    (root / "images" / "2.nii.gz").write_bytes(b"\x1f\x8b garbage")
    audit = A.run_audit(str(root), LAYOUT)
    c = audit["counts"]
    assert c["inventoried_image_files"] == 3 and c["images_opened_ok"] == 2
    assert c["unique_images"] == 2 and c["image_label_pairs"] == 2
    assert audit["coverage"]["pair_accounting_complete"] is False
    assert set(audit["counts_match_report"].values()) == {None}
    assert "not established" in A.public_summary(audit)


def test_labels_are_not_retained_as_int64(tmp_path):
    root = _tree(tmp_path, 1)
    facts, problems, vol, _ = A._open_volume(str(root / "labels" / "1.nii.gz"), A.ROLE_LABEL, A.Limits(), True)
    assert vol.canonical.dtype == np.uint8


def _zip_tree(root, arc):
    with zipfile.ZipFile(str(arc), "w") as zf:
        for dirpath, _, files in os.walk(str(root)):
            for f in sorted(files):
                p = os.path.join(dirpath, f)
                zf.write(p, os.path.relpath(p, str(root)))


def test_restricted_audit_is_bound_to_a_verified_extraction(tmp_path):
    root = _tree(tmp_path, 2)
    arc = tmp_path / "a.zip"
    _zip_tree(root, arc)
    (tmp_path / "x").mkdir()
    unverified = A.extract_archive(str(arc), str(tmp_path / "x"))
    with pytest.raises(A.AuditError, match="published MD5"):
        A.run_audit(unverified.extracted_root, LAYOUT, archive=unverified, data_class="restricted")
    with pytest.raises(A.AuditError, match="published MD5"):
        A.run_audit(str(root), LAYOUT, data_class="restricted")
    with pytest.raises(A.AuditError, match="extraction root"):
        A.run_audit(str(root), LAYOUT, archive=unverified)
    # Tampering after extraction is detected.
    with open(os.path.join(unverified.extracted_root, "README.txt"), "a") as f:
        f.write("x")
    _save(os.path.join(unverified.extracted_root, "labels", "2.nii.gz"), np.zeros(_BASE.labels.shape, np.uint8))
    audit = A.run_audit(unverified.extracted_root, LAYOUT, archive=unverified)
    hits = [f for f in audit["findings"] if f["code"] == "extracted_tree_modified"]
    assert hits and audit["status"] == A.STATUS_BLOCKED
    assert audit["archive"]["extracted_files"]["images/1.nii.gz"] == unverified.extracted_files["images/1.nii.gz"]


def test_private_pair_roundtrip_and_failures(tmp_path, monkeypatch):
    audit = A.run_audit(str(_tree(tmp_path, 2)), LAYOUT)
    out = tmp_path / "private"
    out.mkdir()
    final = A.write_private_audit(str(out), "run1", audit)
    assert os.path.islink(final)
    assert A.read_private_audit(str(out), "run1") == json.loads(A.audit_bytes(audit)[0])
    # Injected failure on the second file: nothing published, own staging removed.
    real = A._write_private_file
    calls = []

    def flaky(d, f, payload):
        calls.append(f)
        if f == A.AUDIT_SIDECAR:
            raise OSError(5, "injected")
        return real(d, f, payload)

    monkeypatch.setattr(A, "_write_private_file", flaky)
    before = set(os.listdir(str(out)))
    with pytest.raises(A.AuditWriteError, match="nothing was published"):
        A.write_private_audit(str(out), "run2", audit)
    assert set(os.listdir(str(out))) == before
    monkeypatch.setattr(A, "_write_private_file", real)
    # A concurrent writer wins between the check and the commit.
    real_symlink = os.symlink

    def racing(src, dst):
        real_symlink("elsewhere", dst)
        return real_symlink(src, dst)

    monkeypatch.setattr(A.os, "symlink", racing)
    with pytest.raises(A.AuditWriteError, match="never overwritten"):
        A.write_private_audit(str(out), "run3", audit)
    monkeypatch.setattr(A.os, "symlink", real_symlink)
    assert os.readlink(str(out / "run3")) == "elsewhere"
    assert not [n for n in os.listdir(str(out)) if n.startswith(".audit-staging-")
                and n != os.readlink(final)]
    # Readers fail closed on tampering and foreign targets.
    with pytest.raises(A.AuditReadError):
        A.read_private_audit(str(out), "run3")
    target = os.path.join(str(out), os.readlink(final), A.AUDIT_FILE)
    os.chmod(target, 0o600)
    with open(target, "ab") as f:
        f.write(b" ")
    with pytest.raises(A.AuditReadError, match="sidecar"):
        A.read_private_audit(str(out), "run1")


def test_cli_validates_output_and_inputs_before_extraction(tmp_path):
    root = _tree(tmp_path, 1)
    arc = tmp_path / "a.zip"
    _zip_tree(root, arc)
    with open(str(arc), "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    for d in ("x", "out"):
        (tmp_path / d).mkdir()
    (tmp_path / "out" / "run1").mkdir()
    lay = tmp_path / "layout.json"
    lay.write_text(json.dumps(LAYOUT.as_dict()))
    base = ["--archive", str(arc), "--published-md5", md5, "--extract-parent", str(tmp_path / "x"),
            "--layout", str(lay), "--out-parent", str(tmp_path / "out")]
    with pytest.raises(A.AuditWriteError, match="never overwritten"):
        A.main(base + ["--name", "run1"])
    assert os.listdir(str(tmp_path / "x")) == []
    ident = tmp_path / "id.json"
    ident.write_text('{"source": "s", "patient_of": {"1": "P1", "1": "P2"}}')
    with pytest.raises(A.AuditError, match="duplicate"):
        A.main(base + ["--name", "run2", "--identity", str(ident)])
    assert os.listdir(str(tmp_path / "x")) == []


# --------------------------------------------------------------------------
# Round-3 regressions (review of c67c59d: R2-1 binding, R2-2 identity, R2-3 coverage)
# --------------------------------------------------------------------------


def _extracted(tmp_path, n=2):
    root = _tree(tmp_path, n)
    arc = tmp_path / "a.zip"
    _zip_tree(root, arc)
    (tmp_path / "x").mkdir()
    return A.extract_archive(str(arc), str(tmp_path / "x"))


def _count_decoding(monkeypatch):
    calls = []
    real = A._open_volume

    def counting(*a, **k):
        calls.append(a[0])
        return real(*a, **k)

    monkeypatch.setattr(A, "_open_volume", counting)
    return calls


def test_verified_extraction_is_recorded(tmp_path):
    info = _extracted(tmp_path)
    audit = A.run_audit(info.extracted_root, LAYOUT, archive=info)
    b = audit["extraction_binding"]
    assert b["verified"] is True and b["checked_files"] == len(info.extracted_files)
    assert audit["coverage"]["extraction_verified"] is True
    assert "extracted_tree_modified" not in _codes(audit)


def test_ignored_file_only_drift_blocks_before_decoding(tmp_path, monkeypatch):
    info = _extracted(tmp_path)
    with open(os.path.join(info.extracted_root, "README.txt"), "a") as f:
        f.write("x")
    calls = _count_decoding(monkeypatch)
    audit = A.run_audit(info.extracted_root, LAYOUT, archive=info)
    assert calls == []
    assert audit["status"] == A.STATUS_BLOCKED
    assert audit["extraction_binding"]["changed"] == ["README.txt"]
    assert "extracted_tree_modified" in _codes(audit, A.SEVERITY_FATAL)
    assert set(audit["counts_match_report"].values()) == {None}
    assert "nothing decoded" in A.public_summary(audit)


def test_changed_volume_is_never_decoded(tmp_path, monkeypatch):
    info = _extracted(tmp_path)
    _save(os.path.join(info.extracted_root, "labels", "2.nii.gz"), np.zeros(_BASE.labels.shape, np.uint8))
    calls = _count_decoding(monkeypatch)
    audit = A.run_audit(info.extracted_root, LAYOUT, archive=info)
    assert calls == []
    assert audit["extraction_binding"]["changed"] == ["labels/2.nii.gz"]
    assert audit["cases"] == [] and audit["status"] == A.STATUS_BLOCKED


def test_added_and_removed_files_block_before_decoding(tmp_path, monkeypatch):
    info = _extracted(tmp_path)
    os.remove(os.path.join(info.extracted_root, "README.txt"))
    with open(os.path.join(info.extracted_root, "extra.txt"), "w") as f:
        f.write("x")
    calls = _count_decoding(monkeypatch)
    audit = A.run_audit(info.extracted_root, LAYOUT, archive=info)
    assert calls == []
    b = audit["extraction_binding"]
    assert b["missing"] == ["README.txt"] and b["unexpected"] == ["extra.txt"]


def test_unreadable_extracted_file_blocks_before_decoding(tmp_path, monkeypatch):
    info = _extracted(tmp_path)
    real = A._hash_regular_file

    def failing(path):
        if path.endswith("README.txt"):
            raise OSError(5, "injected")
        return real(path)

    monkeypatch.setattr(A, "_hash_regular_file", failing)
    calls = _count_decoding(monkeypatch)
    audit = A.run_audit(info.extracted_root, LAYOUT, archive=info)
    assert calls == [] and audit["extraction_binding"]["unreadable"] == ["README.txt"]
    assert audit["status"] == A.STATUS_BLOCKED


def test_known_conflict_is_reported_despite_a_missing_alias(tmp_path):
    root = _tree(tmp_path, 2)
    _copy(root, 1, 5)
    _copy(root, 1, 9)
    ev = A.IdentityEvidence("synthetic", {"1": "P1", "5": "P2", "2": "P3"})   # alias 9 unknown
    audit = A.run_audit(str(root), LAYOUT, identity=ev)
    gs = audit["identity"]["group_status"][0]
    assert gs == {"group_id": "dup001", "status": "conflict", "known_distinct_patients": 2,
                  "members_without_patient": 1}
    assert "duplicate_identity_conflict" in _codes(audit)
    assert "patient_identity_incomplete" in _codes(audit)
    case9 = next(c for c in audit["cases"] if c["case_id"] == "9")
    assert "patient_id" not in case9   # never inferred
    assert audit["duplicate_groups"][0]["candidate_approved"] is False


def test_one_known_patient_with_missing_alias_stays_unknown(tmp_path):
    root = _tree(tmp_path, 2)
    _copy(root, 1, 5)
    ev = A.IdentityEvidence("synthetic", {"1": "P1", "2": "P2"})
    gs = A.run_audit(str(root), LAYOUT, identity=ev)["identity"]["group_status"][0]
    assert gs["status"] == "unknown" and gs["members_without_patient"] == 1


def test_cli_limits_file_is_validated_and_applied(tmp_path):
    root = _tree(tmp_path, 1)
    arc = tmp_path / "a.zip"
    _zip_tree(root, arc)
    with open(str(arc), "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    for d in ("x", "out"):
        (tmp_path / d).mkdir()
    lay = tmp_path / "layout.json"
    lay.write_text(json.dumps(LAYOUT.as_dict()))
    base = ["--archive", str(arc), "--published-md5", md5, "--extract-parent", str(tmp_path / "x"),
            "--layout", str(lay), "--out-parent", str(tmp_path / "out"), "--name", "run1"]
    lim = tmp_path / "limits.json"
    for bad in ('{"max_members": 0}', '{"max_ram": 5}', '{"max_members": true}', '[1]',
                '{"max_members": 5, "max_members": 6}'):
        lim.write_text(bad)
        with pytest.raises(A.AuditError):
            A.main(base + ["--limits", str(lim)])
        assert os.listdir(str(tmp_path / "x")) == []
    lim.write_text('{"max_members": 1}')   # applied to extraction: 3 files exceed it
    with pytest.raises(A.ArchiveError, match="members"):
        A.main(base + ["--limits", str(lim)])
    assert os.listdir(str(tmp_path / "x")) == []
    lim.write_text('{"max_working_bytes": 1000}')   # applied to the audit
    assert A.main(base + ["--limits", str(lim)]) == 2
    got = A.read_private_audit(str(tmp_path / "out"), "run1")
    assert got["limits"]["max_working_bytes"] == 1000


# --------------------------------------------------------------------------
# S2-2 follow-ups and end-to-end consumption (review of b5b14e8)
# --------------------------------------------------------------------------


def test_pre_decode_block_reports_the_inventory_denominator(tmp_path):
    info = _extracted(tmp_path)
    with open(os.path.join(info.extracted_root, "README.txt"), "a") as f:
        f.write("x")
    cov = A.run_audit(info.extracted_root, LAYOUT, archive=info)["coverage"]
    assert cov["volumes_inventoried"] == 4 and cov["volumes_attempted"] == 0
    assert cov["volumes_opened_ok"] == 0


@pytest.mark.parametrize("mutate", [
    lambda r: (r / "notes.bin").write_bytes(b"x"),                       # unexpected file
    lambda r: os.remove(str(r / "labels" / "2.nii.gz")),                 # image without label
])
def test_fatal_layout_findings_leave_no_established_match(tmp_path, mutate):
    root = _tree(tmp_path, 3)
    mutate(root)
    audit = A.run_audit(str(root), LAYOUT)
    assert audit["status"] == A.STATUS_BLOCKED
    assert audit["coverage"]["layout_complete"] is False
    assert set(audit["counts_match_report"].values()) == {None}
    assert not audit["coverage"]["pair_accounting_complete"]
    assert "Layout complete: **no**" in A.public_summary(audit)


def _small(i, shape=(6, 6, 4)):
    rng = np.random.default_rng(5000 + i)
    return rng.normal(100.0, 20.0, shape).astype(np.float32)


def test_end_to_end_synthetic_audit_to_split_and_transfer(tmp_path):
    from bowelnca import splits as P7
    from bowelnca import stage2 as S2
    aff = np.diag([0.78125, 0.78125, 3.0, 1.0])
    lab = np.zeros((6, 6, 4), np.uint8)
    lab[2:4, 2:4, 1:3] = 3
    root = tmp_path / "src"
    for i in range(1, 103):
        _save(str(root / "images" / ("%d.nii.gz" % i)), _small(i), aff)
        _save(str(root / "labels" / ("%d.nii.gz" % i)), lab, aff)
    _copy(root, 1, 103)                                  # one exact duplicate group
    _save(str(root / "second_labels" / "5_v2.nii.gz"), lab, aff)
    (root / "README.txt").write_text("synthetic")
    arc = tmp_path / "a.zip"
    _zip_tree(root, arc)
    (tmp_path / "x").mkdir()
    with open(str(arc), "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    info = A.extract_archive(str(arc), str(tmp_path / "x"), published_md5=md5)
    patients = {str(i): "P%03d" % i for i in range(1, 103)}
    patients["103"] = "P001"
    audit = A.run_audit(info.extracted_root, LAYOUT, archive=info,
                        identity=A.IdentityEvidence("synthetic", patients))
    assert audit["status"] == A.STATUS_REVIEW
    assert audit["counts_match_report"]["unique_images"] is True     # 102 established within method
    data, _ = A.audit_bytes(audit)
    rec = S2.Reconciliation(
        reference="synthetic-recon", dataset_version="synthetic-v1",
        canonical_rule="lowest_numeric_case_id", canonical_of_group={"dup001": "1"},
        in_plane_axes="RA",
        accepted_count_exceptions=("image_label_pairs", "duplicate_image_groups", "excluded_files"))
    res = S2.build_real_split(data, rec, allow_synthetic_audit=True)
    P7.validate_split_manifest(res.manifest_bytes(), res.sidecar_bytes())
    assert {tuple(r.in_plane_spacing_mm) for r in res.audit.records} == {("0.78125", "0.78125")}
    tbytes, tside = S2.build_transfer_manifest(res, data, rec, allow_synthetic_audit=True)
    files = json.loads(tbytes)["files"]
    assert len(files) == 100 and not any(f["path"].startswith("second_labels/") for f in files)
    # Deliver exactly the development files and verify against the trusted split and audit.
    dest = tmp_path / "delivered"
    for f in files:
        p = dest / f["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(os.path.join(info.extracted_root, *f["path"].split("/")), "rb") as src:
            p.write_bytes(src.read())
    assert S2.verify_transfer_tree(str(dest), tbytes, tside, res, data, rec,
                                    allow_synthetic_audit=True) == 100
    with open(str(dest / files[0]["path"]), "ab") as f:
        f.write(b"x")
    with pytest.raises(S2.TransferMismatchError, match="1 delivered file"):
        S2.verify_transfer_tree(str(dest), tbytes, tside, res, data, rec,
                                    allow_synthetic_audit=True)
    # A blocked audit of the same tree is never consumed.
    blocked = dict(audit, status=A.STATUS_BLOCKED)
    with pytest.raises(S2.ReconciliationError, match="blocked"):
        S2.build_real_split(A.audit_bytes(blocked)[0], rec, allow_synthetic_audit=True)


def test_end_to_end_approved_merge_and_unique_image_rule(tmp_path):
    """The real reconciliation shape: 114 pairs, one exact copy plus eleven
    re-encoded copies (decoded-equal), no identity evidence. Under the approved
    amendment the merged counts reproduce the report (11 groups, 12 excluded,
    102 unique) and each unique image counts as one patient."""
    from bowelnca import splits as P7
    from bowelnca import stage2 as S2
    aff = np.diag([0.78125, 0.78125, 3.0, 1.0])
    lab = np.zeros((6, 6, 4), np.uint8)
    lab[2:4, 2:4, 1:3] = 3
    alt = lab.copy()
    alt[2, 2, 1] = 0                                     # copies carry a different annotation
    root = tmp_path / "src"
    ints = {i: np.round(_small(i)).astype(np.int16) for i in range(1, 12)}
    for i in range(1, 103):
        _save(str(root / "images" / ("%d.nii.gz" % i)), ints[i] if i in ints else _small(i), aff)
        _save(str(root / "labels" / ("%d.nii.gz" % i)), lab, aff)
    _copy(root, 1, 103)                                  # exact copy of case 1
    for k, src in enumerate(range(1, 12)):               # re-encoded copies 104..114 of cases 1..11
        _save(str(root / "images" / ("%d.nii.gz" % (104 + k))), ints[src].astype(np.float32), aff)
        _save(str(root / "labels" / ("%d.nii.gz" % (104 + k))), alt, aff)
    arc = tmp_path / "a.zip"
    _zip_tree(root, arc)
    (tmp_path / "x").mkdir()
    with open(str(arc), "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    info = A.extract_archive(str(arc), str(tmp_path / "x"), published_md5=md5)
    audit = A.run_audit(info.extracted_root, LAYOUT, archive=info)
    assert audit["status"] == A.STATUS_REVIEW and audit["identity"]["status"] == "unknown"
    assert [g["members"] for g in audit["duplicate_groups"]] == [["1", "103"]]
    decoded = [tuple(d["cases"]) for d in audit["decoded_equal_candidates"]]
    assert len(decoded) == 11 and ("1", "103", "104") in decoded
    data, _ = A.audit_bytes(audit)
    units = S2.duplicate_units(audit, decoded)
    assert len(units) == 11 and sum(len(u["members"]) - 1 for u in units) == 12
    exceptions = tuple(k for k in S2.REPORTED_QUANTITIES
                       if k not in ("duplicate_image_groups", "excluded_files", "unique_images")
                       and audit["counts_match_report"][k] is not True)
    rec = S2.Reconciliation(
        reference="synthetic-recon", dataset_version="synthetic-v1",
        canonical_rule="lowest_numeric_case_id",
        canonical_of_group={u["group_id"]: u["candidate_canonical"] for u in units},
        in_plane_axes="RA", accepted_count_exceptions=exceptions,
        merged_candidates=decoded, patient_rule="unique_image", amendment_reference="synthetic-amend")
    res = S2.build_real_split(data, rec, allow_synthetic_audit=True)
    P7.validate_split_manifest(res.manifest_bytes(), res.sidecar_bytes())
    canonical = {r.case_id for r in res.audit.records if r.status == "canonical"}
    assert canonical == {str(i) for i in range(1, 103)}
    tbytes, _ = S2.build_transfer_manifest(res, data, rec, allow_synthetic_audit=True)
    assert {f["case_id"] for f in json.loads(tbytes)["files"]} <= canonical
    # Without the amendment the same audit is refused.
    plain = S2.Reconciliation(
        reference="synthetic-recon", dataset_version="synthetic-v1",
        canonical_rule="lowest_numeric_case_id", canonical_of_group={"dup001": "1"},
        in_plane_axes="RA", accepted_count_exceptions=("duplicate_image_groups", "excluded_files",
                                                       "unique_images"),
        distinct_candidates=decoded)
    with pytest.raises(S2.ReconciliationError, match="identity"):
        S2.build_real_split(data, plain, allow_synthetic_audit=True)
