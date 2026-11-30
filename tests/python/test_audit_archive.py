"""S2-1 archive verification and safe extraction (synthetic ZIPs only, no NIfTI reader).

Runs in every CI job: it needs only the standard library and NumPy.
"""

import hashlib
import os
import stat
import warnings
import zipfile

import pytest

from bowelnca import audit as A


def _zip(path, members, compression=zipfile.ZIP_DEFLATED):
    """members: list of (name, data) or (ZipInfo, data)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zipfile warns on duplicate names
        with zipfile.ZipFile(path, "w", compression=compression) as zf:
            for name, data in members:
                zf.writestr(name, data)
    return str(path)


def _dest(tmp_path, name="dest"):
    d = tmp_path / name
    d.mkdir()
    return str(d)


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _write(path, data):
    with open(path, "wb") as f:
        f.write(data)


def _md5(path):
    return hashlib.md5(_read(path)).hexdigest()


GOOD = [("pkg/", b""), ("pkg/images/1.nii.gz", b"abc" * 100), ("pkg/labels/1.nii.gz", b"xyz"),
        ("pkg/README.txt", b"readme")]


def test_happy_path_extracts_privately(tmp_path):
    arc = _zip(tmp_path / "a.zip", GOOD)
    dest = _dest(tmp_path)
    info = A.extract_archive(arc, dest, published_md5=_md5(arc))
    assert info.md5_matches_published is True
    assert info.sha256 == hashlib.sha256(_read(arc)).hexdigest()
    assert info.n_files == 3 and info.total_uncompressed_bytes == 300 + 3 + 6
    assert info.extracted_root == os.path.join(dest, "source")
    assert sorted(os.listdir(dest)) == ["source"]
    f = os.path.join(dest, "source", "pkg", "images", "1.nii.gz")
    assert _read(f) == b"abc" * 100
    assert stat.S_IMODE(os.stat(f).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(os.path.join(dest, "source", "pkg")).st_mode) == 0o700


def test_no_published_md5_is_recorded_as_unchecked(tmp_path):
    info = A.extract_archive(_zip(tmp_path / "a.zip", GOOD), _dest(tmp_path))
    assert info.md5_matches_published is None


def test_md5_mismatch_stops_before_extraction(tmp_path):
    arc = _zip(tmp_path / "a.zip", GOOD)
    dest = _dest(tmp_path)
    with pytest.raises(A.ArchiveError, match="MD5 does not match"):
        A.extract_archive(arc, dest, published_md5="0" * 32)
    assert os.listdir(dest) == []


@pytest.mark.parametrize("bad", ["ABC", "0" * 31, 123])
def test_malformed_published_md5(tmp_path, bad):
    with pytest.raises(A.ArchiveError, match="32 lowercase hex"):
        A.extract_archive(_zip(tmp_path / "a.zip", GOOD), _dest(tmp_path), published_md5=bad)


@pytest.mark.parametrize("name", [
    "../evil", "pkg/../../evil", "/abs/evil", "C:/evil", "pkg\\evil", "pkg//evil", "pkg/./evil",
    "pkg/\x01evil", "a/" + "x" * 300,
])
def test_unsafe_member_names_are_refused_before_writing(tmp_path, name):
    arc = _zip(tmp_path / "a.zip", [("ok.txt", b"1"), (name, b"2")])
    dest = _dest(tmp_path)
    with pytest.raises(A.ArchiveError):
        A.extract_archive(arc, dest)
    assert os.listdir(dest) == []
    assert not os.path.exists(tmp_path / "evil")


def _special(name, mode):
    zi = zipfile.ZipInfo(name)
    zi.create_system = 3
    zi.external_attr = mode << 16
    return zi


@pytest.mark.parametrize("mode", [stat.S_IFLNK | 0o777, stat.S_IFIFO | 0o644, stat.S_IFCHR | 0o644])
def test_links_and_special_files_are_refused(tmp_path, mode):
    arc = _zip(tmp_path / "a.zip", [(_special("pkg/link", mode), b"/etc/passwd")])
    with pytest.raises(A.ArchiveError, match="symbolic link or special"):
        A.extract_archive(arc, _dest(tmp_path))


def test_duplicate_and_case_folded_names_are_refused(tmp_path):
    with pytest.raises(A.ArchiveError, match="duplicate"):
        A.extract_archive(_zip(tmp_path / "a.zip", [("x", b"1"), ("x", b"2")]), _dest(tmp_path))
    with pytest.raises(A.ArchiveError, match="only by case"):
        A.extract_archive(_zip(tmp_path / "b.zip", [("X", b"1"), ("x", b"2")]), _dest(tmp_path, "d2"))


def test_case_fold_collision_of_implicit_parent_directories(tmp_path):
    with pytest.raises(A.ArchiveError, match="only by case"):
        A.extract_archive(_zip(tmp_path / "a.zip", [("Dir/x", b"1"), ("dir/y", b"2")]), _dest(tmp_path))


def test_nul_in_original_member_name_is_refused(tmp_path):
    arc = _zip(tmp_path / "a.zip", [("okname", b"1")], compression=zipfile.ZIP_STORED)
    data = bytearray(_read(arc))
    for sig, off in ((b"PK\x03\x04", 30), (b"PK\x01\x02", 46)):
        i = data.find(sig)
        data[i + off + 2] = 0  # "ok\0ame": the reader truncates the name at NUL
    _write(arc, bytes(data))
    with pytest.raises(A.ArchiveError, match="NUL|altered"):
        A.extract_archive(arc, _dest(tmp_path))


def test_extraction_records_per_file_digests(tmp_path):
    info = A.extract_archive(_zip(tmp_path / "a.zip", GOOD), _dest(tmp_path))
    assert dict(info.extracted_files) == {
        n: hashlib.sha256(d).hexdigest() for n, d in GOOD if not n.endswith("/")}


def test_strict_json_rejects_duplicate_keys_and_nan():
    with pytest.raises(A.AuditError, match="duplicate"):
        A.strict_json_loads(b'{"a": 1, "a": 2}')
    with pytest.raises(A.AuditError, match="NaN"):
        A.strict_json_loads(b'{"a": NaN}')
    with pytest.raises(A.AuditError):
        A.strict_json_loads(b"\xff")
    assert A.strict_json_loads(b'{"a": [1]}') == {"a": [1]}


def test_file_directory_conflict_is_refused(tmp_path):
    with pytest.raises(A.ArchiveError, match="same path"):
        A.extract_archive(_zip(tmp_path / "a.zip", [("a", b"1"), ("a/b", b"2")]), _dest(tmp_path))


def test_encrypted_member_is_refused(tmp_path):
    arc = _zip(tmp_path / "a.zip", [("x", b"1")], compression=zipfile.ZIP_STORED)
    data = bytearray(_read(arc))
    # Set the encryption bit in the central directory's general-purpose flag.
    cd = data.rfind(b"PK\x01\x02")
    data[cd + 8] |= 0x01
    _write(arc, bytes(data))
    with pytest.raises(A.ArchiveError, match="encrypted"):
        A.extract_archive(arc, _dest(tmp_path))


def test_compression_bomb_is_refused(tmp_path):
    arc = _zip(tmp_path / "a.zip", [("zeros", b"\0" * (4 * 1024 * 1024))])
    with pytest.raises(A.ArchiveError, match="compression-ratio"):
        A.extract_archive(arc, _dest(tmp_path))


@pytest.mark.parametrize("limits, match", [
    (A.Limits(max_members=3), "members"),
    (A.Limits(max_member_bytes=299), "per-file size"),
    (A.Limits(max_total_bytes=308), "total uncompressed"),
])
def test_size_and_count_limits(tmp_path, limits, match):
    with pytest.raises(A.ArchiveError, match=match):
        A.extract_archive(_zip(tmp_path / "a.zip", GOOD), _dest(tmp_path), limits=limits)


def test_corrupt_member_fails_and_leaves_nothing(tmp_path):
    arc = _zip(tmp_path / "a.zip", [("a.bin", b"A" * 1000), ("b.bin", b"B" * 1000)],
               compression=zipfile.ZIP_STORED)
    data = bytearray(_read(arc))
    i = data.find(b"B" * 1000)
    data[i + 10] = ord("C")  # CRC no longer matches
    _write(arc, bytes(data))
    dest = _dest(tmp_path)
    with pytest.raises(A.ArchiveError, match="CRC|corrupt"):
        A.extract_archive(arc, dest)
    assert os.listdir(dest) == []


def test_not_a_zip(tmp_path):
    p = tmp_path / "a.zip"
    p.write_bytes(b"not a zip")
    with pytest.raises(A.ArchiveError, match="not a readable ZIP"):
        A.extract_archive(str(p), _dest(tmp_path))


def test_destination_rules(tmp_path):
    arc = _zip(tmp_path / "a.zip", GOOD)
    full = _dest(tmp_path, "full")
    _write(os.path.join(full, "x"), b"")
    with pytest.raises(A.ArchiveError, match="empty"):
        A.extract_archive(arc, full)
    os.symlink(_dest(tmp_path, "real"), str(tmp_path / "link"))
    with pytest.raises(A.ArchiveError, match="real directory"):
        A.extract_archive(arc, str(tmp_path / "link"))
    with pytest.raises(A.ArchiveError, match="normalized"):
        A.extract_archive(arc, _dest(tmp_path, "slash") + "/")
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "data").mkdir()
    with pytest.raises(A.ArchiveError, match="Git work tree"):
        A.extract_archive(arc, str(repo / "data"))
    with pytest.raises(A.ArchiveError, match="does not exist"):
        A.extract_archive(arc, str(tmp_path / "missing"))


def test_archive_must_be_a_regular_file(tmp_path):
    arc = _zip(tmp_path / "a.zip", GOOD)
    os.symlink(arc, str(tmp_path / "alias.zip"))
    with pytest.raises(A.ArchiveError, match="symlink"):
        A.extract_archive(str(tmp_path / "alias.zip"), _dest(tmp_path))
    os.mkfifo(str(tmp_path / "fifo.zip"))
    with pytest.raises(A.ArchiveError, match="regular file"):
        A.extract_archive(str(tmp_path / "fifo.zip"), _dest(tmp_path, "d2"))


def test_limits_validation():
    with pytest.raises(A.AuditError):
        A.Limits(max_members=0)
    with pytest.raises(A.AuditError):
        A.Limits(max_voxels=True)


def test_layout_validation():
    with pytest.raises(A.LayoutError, match="case"):
        A.AuditLayout(r"images/(\d+)\.nii", r"labels/(?P<case>\d+)\.nii")
    with pytest.raises(A.LayoutError, match="version"):
        A.AuditLayout(r"i/(?P<case>\d+)", r"l/(?P<case>\d+)", r"a/(?P<case>\d+)")
    with pytest.raises(A.LayoutError, match="valid regular"):
        A.AuditLayout(r"i/(?P<case>", r"l/(?P<case>\d+)")
    with pytest.raises(A.LayoutError):
        A.AuditLayout.from_dict({"image_pattern": "x", "label_pattern": "y", "extra": 1})
    lay = A.AuditLayout(r"i/(?P<case>\d+)", r"l/(?P<case>\d+)", None, ["README"])
    assert A.AuditLayout.from_dict(lay.as_dict()) == lay
