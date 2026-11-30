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
    assert case["label"]["label_values"] == [0, 3, 4] or 3 in case["label"]["label_values"]
    assert case["label"]["aligned_with_image"] is True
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
     "spatial_unit_not_mm", A.SEVERITY_REVIEW),
    (lambda r: _save(str(r / "images" / "1.nii.gz"), _image(1), qform_shift=1.0),
     "qform_sform_disagree", A.SEVERITY_REVIEW),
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
