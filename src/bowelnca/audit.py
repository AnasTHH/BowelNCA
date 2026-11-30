"""Stage 2 duplicate and identity audit tooling (S2-1, issue #29).

Synthetic-only development code. It is written for the owner-run Stage 2
audit in restricted storage (D32), but nothing in this repository runs it on
real data, and no agent may. Every test uses synthetic NIfTI volumes
written to pytest's ``tmp_path``.

What it does, in order (contract: docs/DATASET_AUDIT.md):

1. ``extract_archive``: verify a ZIP archive (optional published MD5),
   validate every member *before* writing anything (no traversal, links,
   special files, duplicates, encryption or unbounded expansion), then
   extract into a fresh private directory, streaming with byte limits.
2. ``inventory``: walk the extracted tree (no symlinks or special files)
   and classify every file against an explicit owner-confirmed layout of
   image, label and alternate-label patterns. Unexpected files block.
3. ``run_audit``: open each volume with NiBabel (the only NIfTI reader,
   imported lazily), validate geometry, units, scaling, dtype and label
   values, hash raw files and normalized voxel values, find exact and
   suspicious near-duplicate images, compare label versions on a verified
   common grid, and attach patient-identity evidence *only* if the owner
   supplies it. It never mints patient IDs from scan IDs, never resamples,
   never rounds labels and never chooses a canonical scan: the lowest
   numeric case ID is reported as an unapproved candidate only.
4. ``audit_bytes`` / ``write_private_audit``: canonical JSON with a SHA-256
   sidecar, written only outside a Git work tree with private permissions.
   The audit holds real identifiers when run on real data, so it is private
   by protocol (D31).
5. ``public_summary``: aggregate counts only. It carries no identifier,
   digest, path or per-case exception.

The audit result is never a resolved P7 ``SplitAudit``. Unresolved
duplicates, unknown identities and count mismatches stay representable;
turning an approved reconciliation into P7 input is S2-2 work.
"""

import argparse
import dataclasses
import gzip
import hashlib
import json
import math
import os
import re
import stat
import sys
import tempfile
import types
import warnings
import zipfile

import numpy as np

from bowelnca import inverse as _inverse
from bowelnca import labels as _labels
from bowelnca import metrics as _metrics
from bowelnca import splits as _splits

AUDIT_TOOL_VERSION = "bowelnca.audit/1.0.0"
AUDIT_SCHEMA_VERSION = "bowelnca.dataset-audit/1"
VOXEL_DIGEST_VERSION = "bowelnca.audit.voxels/1"

#: Counts reported by the 25 Nov v1.1 source document (plan v1.2 section 3.2).
#: Preliminary external observations to be re-derived, never assumed.
REPORTED_COUNTS = types.MappingProxyType({
    "image_label_pairs": 114,
    "duplicate_image_groups": 11,
    "excluded_files": 12,
    "unique_images": 102,
})

#: Absolute tolerance (mm) for comparing affines of two volumes. NIfTI stores
#: qform/sform in float32, so exact float64 equality is too strict.
GEOMETRY_ATOL_MM = 1e-4
#: Pearson correlation at or above which two non-identical images on the same
#: canonical shape are flagged as suspicious near-duplicates.
NEAR_DUPLICATE_CORRELATION = 0.999

SEVERITY_FATAL = "fatal"
SEVERITY_REVIEW = "review"
STATUS_BLOCKED = "blocked"
STATUS_REVIEW = "ready_for_human_review"

ROLE_IMAGE = "image"
ROLE_LABEL = "label"
ROLE_ALTERNATE = "alternate_label"

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_HEX32_RE = re.compile(r"[0-9a-f]{32}\Z")
_NUMERIC_RE = re.compile(r"[0-9]{1,9}\Z")
_DRIVE_RE = re.compile(r"[A-Za-z]:")
_MAX_PATH_CHARS = 1024
_MAX_COMPONENT_BYTES = 255
_CHUNK = 1 << 20

_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


# --------------------------------------------------------------------------
# Errors and configuration
# --------------------------------------------------------------------------

class AuditError(ValueError):
    """Base class for audit tooling errors."""


class ArchiveError(AuditError):
    """The archive failed verification or safe extraction. Nothing usable was written."""


class LayoutError(AuditError):
    """The layout specification is invalid."""


class AuditWriteError(AuditError):
    """The private audit could not be written safely."""


@dataclasses.dataclass(frozen=True)
class Limits:
    """Resource bounds. Defaults suit a ~0.5 GB archive of 3D MRI volumes."""

    max_members: int = 2000
    max_member_bytes: int = 2 * 1024 ** 3
    max_total_bytes: int = 20 * 1024 ** 3
    max_compression_ratio: int = 200
    max_voxels: int = 200_000_000
    max_near_duplicate_pairs: int = 20000

    def __post_init__(self):
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if type(v) is not int or v < 1:
                raise AuditError("Limits.%s must be a positive int" % f.name)


@dataclasses.dataclass(frozen=True)
class AuditLayout:
    """Owner-confirmed archive layout, established after authorized acquisition.

    Each pattern is a regular expression matched in full against the POSIX
    path relative to the extracted root. ``image_pattern`` and
    ``label_pattern`` need a named group ``case``; the optional
    ``alternate_label_pattern`` needs ``case`` and ``version``. Files that
    match an ``ignore_patterns`` entry (for example a README or licence
    text) are counted but not opened. Every other file blocks the audit.
    """

    image_pattern: str
    label_pattern: str
    alternate_label_pattern: object = None
    ignore_patterns: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "ignore_patterns", tuple(self.ignore_patterns))
        self.compiled()

    def compiled(self):
        def comp(p, what, groups):
            if type(p) is not str or not p:
                raise LayoutError("%s must be a non-empty str" % what)
            try:
                rx = re.compile(p)
            except re.error as exc:
                raise LayoutError("%s is not a valid regular expression: %s" % (what, exc))
            missing = [g for g in groups if g not in rx.groupindex]
            if missing:
                raise LayoutError("%s needs named group(s) %s" % (what, ", ".join(missing)))
            return rx

        image = comp(self.image_pattern, "image_pattern", ("case",))
        label = comp(self.label_pattern, "label_pattern", ("case",))
        alt = None
        if self.alternate_label_pattern is not None:
            alt = comp(self.alternate_label_pattern, "alternate_label_pattern", ("case", "version"))
        ignore = tuple(comp(p, "ignore_patterns entry", ()) for p in self.ignore_patterns)
        return image, label, alt, ignore

    def as_dict(self):
        return {"image_pattern": self.image_pattern, "label_pattern": self.label_pattern,
                "alternate_label_pattern": self.alternate_label_pattern,
                "ignore_patterns": list(self.ignore_patterns)}

    @classmethod
    def from_dict(cls, d):
        if type(d) is not dict or set(d) - {"image_pattern", "label_pattern",
                                             "alternate_label_pattern", "ignore_patterns"}:
            raise LayoutError("layout must be an object with image_pattern, label_pattern and "
                              "optional alternate_label_pattern and ignore_patterns")
        ign = d.get("ignore_patterns", [])
        if type(ign) is not list:
            raise LayoutError("ignore_patterns must be a list")
        return cls(d.get("image_pattern"), d.get("label_pattern"),
                   d.get("alternate_label_pattern"), tuple(ign))


@dataclasses.dataclass(frozen=True)
class IdentityEvidence:
    """Patient grouping supplied by the owner from an authoritative source.

    ``source`` is a short description kept in the private audit (for
    example "author confirmation, see private record"). ``patient_of`` maps
    case IDs to patient IDs for the cases the source covers. Cases it does
    not cover stay ``unknown``. The audit never invents a patient ID.
    """

    source: str
    patient_of: types.MappingProxyType

    def __post_init__(self):
        if type(self.source) is not str or not self.source.strip() or len(self.source) > 200:
            raise AuditError("identity source must be a non-empty str of at most 200 characters")
        if not isinstance(self.patient_of, (dict, types.MappingProxyType)):
            raise AuditError("patient_of must be a mapping")
        for k, v in self.patient_of.items():
            if type(k) is not str or not _ID_RE.match(k) or type(v) is not str or not _ID_RE.match(v):
                raise AuditError("patient_of keys and values must be identifiers")
        object.__setattr__(self, "patient_of", types.MappingProxyType(dict(self.patient_of)))


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _hashes_file(path):
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            sha.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return sha.hexdigest(), md5.hexdigest(), size


def canonical_json_bytes(obj):
    """Canonical JSON bytes, as used by P7: sorted keys, compact, ASCII, no NaN."""
    return _splits.canonical_json_bytes(obj)


def _numeric_or_none(case_id):
    return int(case_id) if _NUMERIC_RE.match(case_id) else None


def _case_sort_key(case_id):
    n = _numeric_or_none(case_id)
    return (0, n, case_id) if n is not None else (1, 0, case_id)


def _check_fresh_dir(path, what):
    if not _splits._normalized_parent(path):
        raise AuditError("%s must be a normalized str path (no trailing slash, '.' or '..')" % what)
    try:
        st = os.lstat(path)
    except OSError:
        raise AuditError("%s does not exist" % what)
    if not stat.S_ISDIR(st.st_mode):
        raise AuditError("%s must be a real directory, not a symlink or file" % what)
    if _splits._inside_git_tree(path):
        raise AuditError("%s is inside a Git work tree; restricted data never goes there" % what)


# --------------------------------------------------------------------------
# 1. Archive verification and safe extraction
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ArchiveInfo:
    sha256: str
    md5: str
    size_bytes: int
    md5_matches_published: object  # True, or None when no published value was given
    n_files: int
    n_directories: int
    total_uncompressed_bytes: int
    extracted_root: str


def _check_member_name(name):
    if type(name) is not str or not name or len(name) > _MAX_PATH_CHARS:
        raise ArchiveError("archive member has an empty or overlong name")
    if "\x00" in name or "\\" in name:
        raise ArchiveError("archive member name contains NUL or a backslash")
    if name.startswith("/") or _DRIVE_RE.match(name):
        raise ArchiveError("archive member name is absolute")
    is_dir = name.endswith("/")
    parts = (name[:-1] if is_dir else name).split("/")
    for p in parts:
        if p in ("", ".", ".."):
            raise ArchiveError("archive member name has an empty, '.' or '..' component")
        if len(p.encode("utf-8")) > _MAX_COMPONENT_BYTES:
            raise ArchiveError("archive member name has an overlong component")
        if any(ord(c) < 32 for c in p):
            raise ArchiveError("archive member name contains a control character")
    return tuple(parts), is_dir


def _validate_members(zf, limits):
    infos = zf.infolist()
    if len(infos) > limits.max_members:
        raise ArchiveError("archive has %d members, above the limit %d" % (len(infos), limits.max_members))
    seen = {}
    folded = set()
    files = []
    dirs = set()
    total = 0
    for info in infos:
        parts, is_dir = _check_member_name(info.filename)
        key = "/".join(parts)
        if key in seen:
            raise ArchiveError("archive has a duplicate member name")
        seen[key] = is_dir
        if key.casefold() in folded:
            raise ArchiveError("archive has member names that differ only by case")
        folded.add(key.casefold())
        if info.flag_bits & 0x1:
            raise ArchiveError("archive has an encrypted member")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ArchiveError("archive member uses an unsupported compression method")
        mode = (info.external_attr >> 16) & 0xFFFF
        fmt = stat.S_IFMT(mode)
        if info.create_system == 3 and fmt not in (0, stat.S_IFREG, stat.S_IFDIR):
            raise ArchiveError("archive has a symbolic link or special-file member")
        if is_dir:
            if fmt == stat.S_IFREG or info.file_size:
                raise ArchiveError("archive directory member carries file data")
            dirs.add(parts)
            continue
        if fmt == stat.S_IFDIR:
            raise ArchiveError("archive member is marked as a directory but named as a file")
        if info.file_size > limits.max_member_bytes:
            raise ArchiveError("archive member exceeds the per-file size limit")
        if info.file_size > limits.max_compression_ratio * max(info.compress_size, 1):
            raise ArchiveError("archive member exceeds the compression-ratio limit")
        total += info.file_size
        if total > limits.max_total_bytes:
            raise ArchiveError("archive exceeds the total uncompressed size limit")
        files.append((parts, info))
        for i in range(1, len(parts)):
            dirs.add(parts[:i])
    file_keys = {"/".join(p) for p, _ in files}
    for d in dirs:
        if "/".join(d) in file_keys:
            raise ArchiveError("archive has a file and a directory with the same path")
    return files, dirs, total


def extract_archive(archive_path, dest_parent, published_md5=None, limits=None):
    """Verify ``archive_path`` and extract it to ``dest_parent/source``.

    ``dest_parent`` must be an existing, empty, real directory outside any
    Git work tree. All members are validated before anything is written.
    Extraction goes to a private staging directory that is renamed to
    ``source`` only after every member was written within its declared
    size and its CRC verified. On any failure the staging directory is
    removed and ``ArchiveError`` is raised. Returns ``ArchiveInfo``.
    """
    limits = limits or Limits()
    if published_md5 is not None and (type(published_md5) is not str or not _HEX32_RE.match(published_md5)):
        raise ArchiveError("published_md5 must be 32 lowercase hex digits")
    try:
        st = os.lstat(archive_path)
    except (OSError, TypeError, ValueError):
        raise ArchiveError("archive does not exist")
    if not stat.S_ISREG(st.st_mode):
        raise ArchiveError("archive must be a regular file, not a symlink")
    try:
        _check_fresh_dir(dest_parent, "destination")
    except AuditError as exc:
        raise ArchiveError(str(exc))
    if os.listdir(dest_parent):
        raise ArchiveError("destination must be empty")

    sha, md5, size = _hashes_file(archive_path)
    if published_md5 is not None and md5 != published_md5:
        raise ArchiveError("archive MD5 does not match the published value; stop and investigate")

    try:
        zf = zipfile.ZipFile(archive_path, "r")
    except (zipfile.BadZipFile, OSError):
        raise ArchiveError("archive is not a readable ZIP file")
    staging = None
    try:
        with zf:
            files, dirs, total = _validate_members(zf, limits)
            staging = tempfile.mkdtemp(prefix=".extract-staging-", dir=dest_parent)
            for d in sorted(dirs, key=len):
                os.mkdir(os.path.join(staging, *d), 0o700)
            for parts, info in files:
                _extract_one(zf, info, os.path.join(staging, *parts))
            final = os.path.join(dest_parent, "source")
            os.rename(staging, final)
            staging = None
    except ArchiveError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, EOFError, RuntimeError, ValueError):
        raise ArchiveError("archive extraction failed (corrupt member, CRC mismatch or I/O error)")
    finally:
        if staging is not None:
            _remove_tree(staging)
    return ArchiveInfo(sha256=sha, md5=md5, size_bytes=size,
                       md5_matches_published=(True if published_md5 is not None else None),
                       n_files=len(files), n_directories=len(dirs),
                       total_uncompressed_bytes=total, extracted_root=final)


def _extract_one(zf, info, target):
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC, 0o600)
    written = 0
    try:
        with zf.open(info, "r") as src:
            while True:
                chunk = src.read(_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > info.file_size:
                    raise ArchiveError("archive member expands beyond its declared size")
                view = memoryview(chunk)
                while view:
                    n = os.write(fd, view)
                    view = view[n:]
        if written != info.file_size:
            raise ArchiveError("archive member is shorter than its declared size")
        os.fsync(fd)
    finally:
        os.close(fd)


def _remove_tree(root):
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for n in filenames:
            try:
                os.unlink(os.path.join(dirpath, n))
            except OSError:
                pass
        for n in dirnames:
            p = os.path.join(dirpath, n)
            try:
                if os.path.islink(p):
                    os.unlink(p)
                else:
                    os.rmdir(p)
            except OSError:
                pass
    try:
        os.rmdir(root)
    except OSError:
        pass


# --------------------------------------------------------------------------
# 2. Inventory against the layout
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Inventory:
    images: types.MappingProxyType       # case -> relpath
    labels: types.MappingProxyType       # case -> relpath
    alternates: types.MappingProxyType   # case -> tuple of (version, relpath)
    n_ignored: int
    findings: tuple


def _finding(code, severity, cases=(), detail=""):
    return {"code": code, "severity": severity,
            "cases": sorted(set(cases), key=_case_sort_key), "detail": detail}


def _walk(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for n in dirnames + filenames:
            p = os.path.join(dirpath, n)
            mode = os.lstat(p).st_mode
            if stat.S_ISLNK(mode):
                raise AuditError("extracted tree contains a symbolic link")
            if n in filenames and not stat.S_ISREG(mode):
                raise AuditError("extracted tree contains a special file")
        for n in filenames:
            out.append(os.path.relpath(os.path.join(dirpath, n), root).replace(os.sep, "/"))
    return sorted(out)


def inventory(root, layout):
    """Classify every file under ``root`` against ``layout``.

    Returns an ``Inventory``. Unexpected files, ambiguous matches, invalid
    case IDs, repeated roles and unpaired images or labels are recorded as
    fatal findings; nothing is skipped silently.
    """
    if not isinstance(layout, AuditLayout):
        raise LayoutError("layout must be an AuditLayout")
    _check_fresh_dir(root, "extracted root")
    image_rx, label_rx, alt_rx, ignore_rx = layout.compiled()
    images, labels, alternates = {}, {}, {}
    findings = []
    n_ignored = 0
    unexpected = 0
    for rel in _walk(root):
        hits = []
        for role, rx in ((ROLE_IMAGE, image_rx), (ROLE_LABEL, label_rx), (ROLE_ALTERNATE, alt_rx)):
            m = rx.fullmatch(rel) if rx is not None else None
            if m:
                hits.append((role, m))
        ignored = any(rx.fullmatch(rel) for rx in ignore_rx)
        if len(hits) + (1 if ignored else 0) > 1:
            findings.append(_finding("ambiguous_layout_match", SEVERITY_FATAL,
                                     detail="a file matches more than one layout pattern"))
            continue
        if ignored:
            n_ignored += 1
            continue
        if not hits:
            unexpected += 1
            continue
        role, m = hits[0]
        case = m.group("case")
        if case is None or not _ID_RE.match(case):
            findings.append(_finding("invalid_case_id", SEVERITY_FATAL,
                                     detail="a layout match yields an invalid case identifier"))
            continue
        if role == ROLE_ALTERNATE:
            version = m.group("version")
            if version is None or not _ID_RE.match(version):
                findings.append(_finding("invalid_case_id", SEVERITY_FATAL, [case],
                                         "alternate label version is not an identifier"))
                continue
            alternates.setdefault(case, []).append((version, rel))
            continue
        table = images if role == ROLE_IMAGE else labels
        if case in table:
            findings.append(_finding("repeated_%s" % role, SEVERITY_FATAL, [case],
                                     "more than one %s file for the case" % role))
            continue
        table[case] = rel
    if unexpected:
        findings.append(_finding("unexpected_files", SEVERITY_FATAL,
                                 detail="%d file(s) match no layout pattern" % unexpected))
    for case in set(images) - set(labels):
        findings.append(_finding("image_without_label", SEVERITY_FATAL, [case]))
    for case in set(labels) - set(images):
        findings.append(_finding("label_without_image", SEVERITY_FATAL, [case]))
    for case in set(alternates) - set(images):
        findings.append(_finding("alternate_without_image", SEVERITY_FATAL, [case]))
    alts = {}
    for case, lst in alternates.items():
        versions = [v for v, _ in lst]
        if len(set(versions)) != len(versions):
            findings.append(_finding("repeated_alternate_version", SEVERITY_FATAL, [case]))
        alts[case] = tuple(sorted(lst))
    return Inventory(images=types.MappingProxyType(images), labels=types.MappingProxyType(labels),
                     alternates=types.MappingProxyType(alts), n_ignored=n_ignored,
                     findings=tuple(findings))


# --------------------------------------------------------------------------
# 3. Volume inspection (NiBabel, lazily imported)
# --------------------------------------------------------------------------

def _nibabel():
    try:
        import nibabel
    except ImportError:  # pragma: no cover - exercised only without the audit environment
        raise AuditError("nibabel is not installed; use the hash-pinned env/reference/requirements-s2-audit.lock")
    return nibabel


def _float_hex_list(a):
    return [[float(x).hex() for x in row] for row in np.asarray(a, dtype=np.float64)]


def _gzip_size_within(path, limit):
    total = 0
    with gzip.open(path, "rb") as f:
        while True:
            chunk = f.read(_CHUNK)
            if not chunk:
                return True
            total += len(chunk)
            if total > limit:
                return False


@dataclasses.dataclass
class _Loaded:
    """In-memory view of one volume. Never serialized."""

    stored: np.ndarray            # unscaled stored values, native little-endian, stored axis order
    canonical: np.ndarray         # stored values reoriented to the closest RAS axes (lossless)
    canonical_affine: np.ndarray
    slope: float
    inter: float


def _scaling(img):
    """Scaling as applied by the reader. NiBabel moves scl_slope/scl_inter from the
    header into the array proxy on load, so read them from there."""
    def norm(v, default):
        if v is None:
            return default
        v = float(v)
        return default if math.isnan(v) else v
    proxy = img.dataobj
    return norm(getattr(proxy, "slope", None), 1.0), norm(getattr(proxy, "inter", None), 0.0)


def inspect_volume(path, role, limits=None):
    """Validate one NIfTI volume. Returns (facts, loaded, problems).

    ``facts`` is a JSON-ready dict for the private audit; ``loaded`` holds
    arrays for comparison (None if the volume could not be read);
    ``problems`` is a list of (code, severity, detail). Nothing is resampled,
    rounded or clipped.
    """
    limits = limits or Limits()
    nib = _nibabel()
    problems = []
    facts = {"file_sha256": _sha256_file(path), "file_bytes": os.path.getsize(path)}
    if path.endswith(".gz"):
        try:
            if not _gzip_size_within(path, 8 * limits.max_voxels + 1024 * 1024):
                problems.append(("volume_too_large", SEVERITY_FATAL, "decompressed size above limit"))
                return facts, None, problems
        except (OSError, EOFError, ValueError):
            problems.append(("unreadable_volume", SEVERITY_FATAL, "gzip stream is corrupt"))
            return facts, None, problems
    with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        try:
            img = nib.load(path)
        except Exception as exc:  # NiBabel raises many types for malformed headers
            problems.append(("unreadable_volume", SEVERITY_FATAL, type(exc).__name__))
            return facts, None, problems
        if type(img) not in (nib.Nifti1Image, nib.Nifti2Image):
            problems.append(("not_nifti", SEVERITY_FATAL, type(img).__name__))
            return facts, None, problems
        hdr = img.header
        shape = tuple(int(s) for s in img.shape)
        dtype = np.dtype(hdr.get_data_dtype())
        qaff, qcode = hdr.get_qform(coded=True)
        saff, scode = hdr.get_sform(coded=True)
        spatial_unit = hdr.get_xyzt_units()[0]
        slope, inter = _scaling(img)
        effective_affine = np.array(img.affine, dtype=np.float64)
    if caught:
        problems.append(("reader_warning", SEVERITY_REVIEW,
                         "; ".join(sorted({w.category.__name__ for w in caught}))))
    facts.update({
        "format": type(img).__name__, "shape": list(shape), "dtype": dtype.str.lstrip("<>|="),
        "qform_code": int(qcode), "sform_code": int(scode), "spatial_unit": spatial_unit,
        "scl_slope": float(slope).hex(), "scl_inter": float(inter).hex(),
    })
    if len(shape) != 3:
        problems.append(("not_3d", SEVERITY_FATAL, "shape has %d dimensions" % len(shape)))
        return facts, None, problems
    if min(shape) < 1 or int(np.prod(shape, dtype=np.int64)) > limits.max_voxels:
        problems.append(("volume_too_large", SEVERITY_FATAL, "voxel count outside limits"))
        return facts, None, problems
    zooms = [float(z) for z in hdr.get_zooms()[:3]]
    if not all(math.isfinite(z) and z > 0 for z in zooms):
        problems.append(("invalid_geometry", SEVERITY_FATAL, "voxel sizes not finite and positive"))
        return facts, None, problems
    try:
        affine = _inverse.validate_affine(effective_affine)
    except _inverse.GeometryError as exc:
        problems.append(("invalid_geometry", SEVERITY_FATAL, str(exc)))
        return facts, None, problems
    facts["affine"] = _float_hex_list(affine)
    facts["spacing_mm"] = [float(s).hex() for s in _inverse.Grid(shape, affine).spacing_mm()]
    if qcode == 0 and scode == 0:
        problems.append(("no_coded_orientation", SEVERITY_REVIEW, "qform_code and sform_code are 0"))
    if qcode > 0 and scode > 0 and qaff is not None and saff is not None:
        if not np.all(np.isfinite(qaff)) or not np.all(np.isfinite(saff)) or \
                float(np.max(np.abs(np.asarray(qaff) - np.asarray(saff)))) > GEOMETRY_ATOL_MM:
            problems.append(("qform_sform_disagree", SEVERITY_REVIEW,
                             "qform and sform differ by more than %g mm" % GEOMETRY_ATOL_MM))
    if spatial_unit != "mm":
        problems.append(("spatial_unit_not_mm", SEVERITY_REVIEW, "spatial unit is %r" % spatial_unit))
    if dtype.kind not in ("i", "u", "f") or dtype.fields is not None:
        problems.append(("unsupported_dtype", SEVERITY_FATAL, dtype.str))
        return facts, None, problems
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stored = np.asarray(img.dataobj.get_unscaled())
    except Exception as exc:
        problems.append(("unreadable_volume", SEVERITY_FATAL, type(exc).__name__))
        return facts, None, problems
    stored = np.ascontiguousarray(stored, dtype=stored.dtype.newbyteorder("<"))
    if stored.shape != shape:
        problems.append(("unreadable_volume", SEVERITY_FATAL, "data shape differs from header"))
        return facts, None, problems
    nib_or = nib.orientations
    ornt = nib_or.io_orientation(affine)
    canonical = np.ascontiguousarray(nib_or.apply_orientation(stored, ornt))
    canon_aff = affine.dot(nib_or.inv_ornt_aff(ornt, shape))
    facts["stored_axcodes"] = "".join(nib_or.aff2axcodes(affine))
    facts["canonical_shape"] = list(canonical.shape)
    facts["canonical_affine"] = _float_hex_list(canon_aff)
    facts["voxel_digest"] = _voxel_digest(stored, slope, inter, "stored")
    facts["canonical_voxel_digest"] = _voxel_digest(canonical, slope, inter, "canonical")

    if dtype.kind == "f" and not bool(np.all(np.isfinite(stored))):
        sev = SEVERITY_FATAL if role != ROLE_IMAGE else SEVERITY_REVIEW
        problems.append(("nonfinite_voxels", sev, "stored data has NaN or infinity"))
        if role != ROLE_IMAGE:
            return facts, None, problems
    if role == ROLE_IMAGE:
        if (slope, inter) != (1.0, 0.0):
            problems.append(("image_scaled", SEVERITY_REVIEW, "non-identity scl_slope/scl_inter"))
    else:
        if (slope, inter) != (1.0, 0.0):
            problems.append(("label_scaled", SEVERITY_FATAL, "label volume has non-identity scaling"))
            return facts, None, problems
        if dtype.kind == "f":
            if not bool(np.all(stored == np.floor(stored))):
                problems.append(("label_not_integral", SEVERITY_FATAL, "non-integer label values"))
                return facts, None, problems
        ints = stored.astype(np.int64)
        try:
            _labels.validate_source_labels(ints)
        except _labels.UnexpectedLabelError as exc:
            problems.append(("label_outside_source_set", SEVERITY_FATAL,
                             "values %s outside 0..10" % (list(exc.unexpected),)))
            return facts, None, problems
        present = sorted(int(v) for v in np.unique(ints))
        facts["label_values"] = present
        facts["target_voxels"] = int(np.count_nonzero(ints == _labels.TARGET_SOURCE_LABEL))
        facts["target_empty"] = facts["target_voxels"] == 0
        if facts["target_empty"]:
            problems.append(("target_label_empty", SEVERITY_REVIEW, "no source label 3 voxels"))
        stored = ints
        canonical = np.ascontiguousarray(nib_or.apply_orientation(ints, ornt))
    loaded = _Loaded(stored=stored, canonical=canonical, canonical_affine=canon_aff,
                     slope=slope, inter=inter)
    return facts, loaded, problems


def _voxel_digest(arr, slope, inter, order):
    h = hashlib.sha256()
    head = "%s|order=%s|dtype=%s|shape=%s|slope=%s|inter=%s|" % (
        VOXEL_DIGEST_VERSION, order, arr.dtype.str, "x".join(str(s) for s in arr.shape),
        float(slope).hex(), float(inter).hex())
    h.update(head.encode("ascii"))
    h.update(np.ascontiguousarray(arr).tobytes(order="C"))
    return h.hexdigest()


# --------------------------------------------------------------------------
# 4. Comparisons
# --------------------------------------------------------------------------

def _same_geometry(a, b):
    return a.canonical.shape == b.canonical.shape and bool(
        np.all(np.abs(a.canonical_affine - b.canonical_affine) <= GEOMETRY_ATOL_MM))


def _label_comparison(a, b, kind):
    """Annotation-version comparison of two label volumes on a verified common grid."""
    if not _same_geometry(a, b):
        return {"kind": kind, "compared": False, "reason": "grids differ; not resampled"}
    grid = _inverse.Grid(a.canonical.shape, a.canonical_affine)
    ta = a.canonical == _labels.TARGET_SOURCE_LABEL
    tb = b.canonical == _labels.TARGET_SOURCE_LABEL
    return {"kind": kind, "compared": True,
            "identical": bool(np.array_equal(a.canonical, b.canonical)),
            "target_dice": _metrics.dice(ta, tb, grid),
            "voxels_differing": int(np.count_nonzero(a.canonical != b.canonical))}


def _correlation(x, y):
    x = x.astype(np.float64).ravel()
    y = y.astype(np.float64).ravel()
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    x = x - x.mean()
    y = y - y.mean()
    den = math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)))
    if den == 0.0:
        return None
    return float(np.dot(x, y)) / den


# --------------------------------------------------------------------------
# 5. The audit
# --------------------------------------------------------------------------

def run_audit(root, layout, archive=None, identity=None, limits=None, data_class="synthetic"):
    """Audit the extracted tree at ``root``. Returns the private audit dict.

    ``archive`` is the ``ArchiveInfo`` from ``extract_archive`` (or None for
    a pre-extracted synthetic tree). ``identity`` is optional
    ``IdentityEvidence``. ``data_class`` is ``"synthetic"`` or
    ``"restricted"``; it labels the output and grants nothing.
    """
    limits = limits or Limits()
    if data_class not in ("synthetic", "restricted"):
        raise AuditError("data_class must be 'synthetic' or 'restricted'")
    if identity is not None and not isinstance(identity, IdentityEvidence):
        raise AuditError("identity must be IdentityEvidence or None")
    inv = inventory(root, layout)
    findings = list(inv.findings)
    cases = {}
    loaded = {}

    def load(case, role, rel, key):
        facts, arrays, problems = inspect_volume(os.path.join(root, *rel.split("/")), role, limits)
        for code, sev, detail in problems:
            findings.append(_finding(code, sev, [case], "%s: %s" % (role, detail)))
        if arrays is not None:
            loaded[key] = arrays
        return facts

    for case in sorted(set(inv.images) | set(inv.labels), key=_case_sort_key):
        rec = {"case_id": case, "numeric_id": _numeric_or_none(case)}
        if case in inv.images:
            rec["image"] = load(case, ROLE_IMAGE, inv.images[case], (case, ROLE_IMAGE))
        if case in inv.labels:
            rec["label"] = load(case, ROLE_LABEL, inv.labels[case], (case, ROLE_LABEL))
        rec["alternate_labels"] = []
        for version, rel in inv.alternates.get(case, ()):
            f = load(case, ROLE_ALTERNATE, rel, (case, ROLE_ALTERNATE, version))
            f["version"] = version
            rec["alternate_labels"].append(f)
        cases[case] = rec

    # Image-label alignment for every pair that loaded.
    for case, rec in cases.items():
        img = loaded.get((case, ROLE_IMAGE))
        for key in [(case, ROLE_LABEL)] + [(case, ROLE_ALTERNATE, a["version"]) for a in rec["alternate_labels"]]:
            lab = loaded.get(key)
            if img is not None and lab is not None:
                aligned = _same_geometry(img, lab)
                (rec["label"] if key[1] == ROLE_LABEL else
                 next(a for a in rec["alternate_labels"] if a["version"] == key[2]))["aligned_with_image"] = aligned
                if not aligned:
                    findings.append(_finding("image_label_misaligned", SEVERITY_FATAL, [case], key[1]))

    groups = _duplicate_groups(cases, loaded, findings)
    near = _near_duplicates(cases, loaded, groups, limits, findings)
    _annotation_versions(cases, loaded, groups)
    identity_block = _identity(cases, groups, identity, findings)

    n_pairs = sum(1 for c in cases.values() if "image" in c and "label" in c)
    n_excluded = sum(len(g["members"]) - 1 for g in groups)
    counts = {
        "image_label_pairs": n_pairs,
        "volumes_opened": sum(1 for c in cases.values() for k in ("image", "label") if k in c)
        + sum(len(c["alternate_labels"]) for c in cases.values()),
        "alternate_label_files": sum(len(c["alternate_labels"]) for c in cases.values()),
        "ignored_files": inv.n_ignored,
        "duplicate_image_groups": len(groups),
        "excluded_files": n_excluded,
        "unique_images": len([c for c in cases if "image" in cases[c]]) - n_excluded,
        "near_duplicate_pairs": len(near),
    }
    matches = {k: counts[k] == v for k, v in REPORTED_COUNTS.items()}
    if not all(matches.values()):
        findings.append(_finding("counts_differ_from_report", SEVERITY_REVIEW, detail=", ".join(
            "%s %d (reported %d)" % (k, counts[k], REPORTED_COUNTS[k]) for k in REPORTED_COUNTS
            if not matches[k])))
    findings.sort(key=lambda f: (f["severity"] != SEVERITY_FATAL, f["code"], f["cases"]))
    fatal = any(f["severity"] == SEVERITY_FATAL for f in findings)
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "tool_version": AUDIT_TOOL_VERSION,
        "data_class": data_class,
        "status": STATUS_BLOCKED if fatal else STATUS_REVIEW,
        "status_note": "an audit is never resolved by this tool: canonical selection, patient "
                       "identity and eligibility need recorded scientific approval (D32)",
        "archive": None if archive is None else {
            "sha256": archive.sha256, "md5": archive.md5, "size_bytes": archive.size_bytes,
            "md5_matches_published": archive.md5_matches_published, "n_files": archive.n_files,
            "total_uncompressed_bytes": archive.total_uncompressed_bytes},
        "layout": layout.as_dict(),
        "limits": dataclasses.asdict(limits),
        "geometry_atol_mm": float(GEOMETRY_ATOL_MM).hex(),
        "near_duplicate_correlation": float(NEAR_DUPLICATE_CORRELATION).hex(),
        "reported_counts": dict(REPORTED_COUNTS),
        "counts": counts,
        "counts_match_report": matches,
        "cases": [_jsonable(cases[c]) for c in sorted(cases, key=_case_sort_key)],
        "duplicate_groups": groups,
        "near_duplicates": near,
        "identity": identity_block,
        "findings": findings,
    }


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float):
        return obj.hex()  # no floats in canonical JSON
    return obj


def _duplicate_groups(cases, loaded, findings):
    by_digest = {}
    for case in cases:
        img = loaded.get((case, ROLE_IMAGE))
        if img is not None:
            by_digest.setdefault(cases[case]["image"]["canonical_voxel_digest"], []).append(case)
    groups = []
    for members in by_digest.values():
        if len(members) < 2:
            continue
        members = sorted(members, key=_case_sort_key)
        first = loaded[(members[0], ROLE_IMAGE)]
        confirmed = [members[0]]
        for other in members[1:]:
            o = loaded[(other, ROLE_IMAGE)]
            # Independent of the digest: compare the arrays themselves.
            if first.canonical.shape == o.canonical.shape and first.canonical.dtype == o.canonical.dtype \
                    and (first.slope, first.inter) == (o.slope, o.inter) \
                    and bool(np.array_equal(first.canonical, o.canonical)):
                confirmed.append(other)
            else:
                findings.append(_finding("digest_confirmation_failed", SEVERITY_FATAL, [members[0], other]))
        if len(confirmed) < 2:
            continue
        geometry_equal = all(_same_geometry(first, loaded[(m, ROLE_IMAGE)]) for m in confirmed[1:])
        stored_equal = all(cases[m]["image"]["voxel_digest"] == cases[confirmed[0]]["image"]["voxel_digest"]
                           for m in confirmed[1:])
        numeric = [cases[m]["numeric_id"] for m in confirmed]
        candidate = None
        if all(n is not None for n in numeric) and len(set(numeric)) == len(numeric):
            candidate = confirmed[numeric.index(min(numeric))]
        group = {
            "members": confirmed,
            "classification": "exact" if geometry_equal else "voxels_equal_geometry_differs",
            "stored_order_identical": stored_equal,
            "candidate_canonical": candidate,
            "candidate_rule": "lowest numeric case ID (unapproved candidate; plan v1.2 section 3.2)",
            "candidate_approved": False,
            "label_versions": [],
        }
        if not geometry_equal:
            findings.append(_finding("duplicate_geometry_differs", SEVERITY_REVIEW, confirmed,
                                     "identical voxels, different affine"))
        if not stored_equal:
            findings.append(_finding("duplicate_storage_orientation_differs", SEVERITY_REVIEW, confirmed))
        if candidate is None:
            findings.append(_finding("no_candidate_canonical", SEVERITY_REVIEW, confirmed,
                                     "case IDs are not distinct integers"))
        groups.append(group)
    groups.sort(key=lambda g: _case_sort_key(g["members"][0]))
    for i, g in enumerate(groups):
        g["group_id"] = "dup%03d" % (i + 1)
    return groups


def _near_duplicates(cases, loaded, groups, limits, findings):
    group_of = {m: g["group_id"] for g in groups for m in g["members"]}
    firsts = {g["members"][0] for g in groups}
    reps = [c for c in sorted(cases, key=_case_sort_key)
            if (c, ROLE_IMAGE) in loaded and (c not in group_of or c in firsts)]
    by_shape = {}
    for c in reps:
        by_shape.setdefault(loaded[(c, ROLE_IMAGE)].canonical.shape, []).append(c)
    out = []
    n_pairs = 0
    for shape in sorted(by_shape):
        members = by_shape[shape]
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                n_pairs += 1
                if n_pairs > limits.max_near_duplicate_pairs:
                    findings.append(_finding("near_duplicate_screen_incomplete", SEVERITY_REVIEW,
                                             detail="pair limit reached"))
                    return out
                a = loaded[(members[i], ROLE_IMAGE)]
                b = loaded[(members[j], ROLE_IMAGE)]
                r = _correlation(a.canonical * a.slope + a.inter, b.canonical * b.slope + b.inter)
                if r is not None and r >= NEAR_DUPLICATE_CORRELATION:
                    out.append({"cases": [members[i], members[j]], "correlation": float(r).hex(),
                                "same_geometry": _same_geometry(a, b)})
                    findings.append(_finding("suspicious_near_duplicate", SEVERITY_REVIEW,
                                             [members[i], members[j]],
                                             "not identical; correlation at or above threshold"))
    return out


def _annotation_versions(cases, loaded, groups):
    """Label-version comparisons: within each duplicate group and against alternates.

    Reported as annotation-version variability only, never as reader variability.
    """
    for g in groups:
        ms = g["members"]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                a = loaded.get((ms[i], ROLE_LABEL))
                b = loaded.get((ms[j], ROLE_LABEL))
                if a is None or b is None:
                    continue
                cmp_ = _jsonable(_label_comparison(a, b, "duplicate_group_labels"))
                cmp_["cases"] = [ms[i], ms[j]]
                g["label_versions"].append(cmp_)
    for case, rec in cases.items():
        primary = loaded.get((case, ROLE_LABEL))
        for alt in rec["alternate_labels"]:
            other = loaded.get((case, ROLE_ALTERNATE, alt["version"]))
            if primary is not None and other is not None:
                alt["comparison_with_primary"] = _jsonable(
                    _label_comparison(primary, other, "alternate_vs_primary"))


def _identity(cases, groups, identity, findings):
    if identity is None:
        findings.append(_finding("patient_identity_unknown", SEVERITY_REVIEW, detail=(
            "no authoritative patient grouping supplied; distinct images are not proof of "
            "distinct patients and no patient ID is inferred")))
        return {"source": None, "status": "unknown", "cases_with_patient": 0, "group_status": []}
    known = {c: identity.patient_of[c] for c in cases if c in identity.patient_of}
    extra = sorted(set(identity.patient_of) - set(cases), key=_case_sort_key)
    if extra:
        findings.append(_finding("identity_for_unknown_case", SEVERITY_FATAL, extra))
    missing = sorted(set(cases) - set(known), key=_case_sort_key)
    if missing:
        findings.append(_finding("patient_identity_incomplete", SEVERITY_REVIEW, missing))
    group_status = []
    for g in groups:
        ps = [known.get(m) for m in g["members"]]
        if any(p is None for p in ps):
            st = "unknown"
        elif len(set(ps)) == 1:
            st = "same_patient"
        else:
            st = "conflict"
            findings.append(_finding("duplicate_identity_conflict", SEVERITY_REVIEW, g["members"],
                                     "identical image under different patient IDs"))
        group_status.append({"group_id": g["group_id"], "status": st})
    reps = {}
    in_group = {m for g in groups for m in g["members"][1:]}
    for c, p in known.items():
        if c not in in_group:
            reps.setdefault(p, []).append(c)
    repeated = [cs for cs in reps.values() if len(cs) > 1]
    for cs in repeated:
        findings.append(_finding("repeated_patient", SEVERITY_REVIEW, cs,
                                 "more than one distinct image for one patient"))
    for c in cases:
        if c in known:
            cases[c]["patient_id"] = known[c]
    return {"source": identity.source,
            "status": "complete" if not missing else ("partial" if known else "unknown"),
            "cases_with_patient": len(known), "repeated_patient_sets": len(repeated),
            "group_status": group_status}


# --------------------------------------------------------------------------
# 6. Private output and public summary
# --------------------------------------------------------------------------

AUDIT_FILE = "dataset_audit.json"
AUDIT_SIDECAR = AUDIT_FILE + ".sha256"


def audit_bytes(audit):
    """Canonical JSON bytes of an audit dict and the ``sha256sum`` sidecar line."""
    data = canonical_json_bytes(audit)
    return data, ("%s  %s\n" % (hashlib.sha256(data).hexdigest(), AUDIT_FILE)).encode("ascii")


def write_private_audit(parent, name, audit):
    """Write ``parent/name/{dataset_audit.json,.sha256}`` with mode 0600.

    ``parent`` must be a normalized real directory outside any Git work
    tree, and ``parent/name`` must not exist. Never overwrites.
    """
    if type(name) is not str or not _ID_RE.match(name):
        raise AuditWriteError("name must be an identifier")
    try:
        _check_fresh_dir(parent, "parent")
    except AuditError as exc:
        raise AuditWriteError(str(exc))
    target = os.path.join(parent, name)
    data, sidecar = audit_bytes(audit)
    try:
        os.mkdir(target, 0o700)
    except FileExistsError:
        raise AuditWriteError("parent/name already exists; audits are never overwritten")
    for fname, payload in ((AUDIT_FILE, data), (AUDIT_SIDECAR, sidecar)):
        fd = os.open(os.path.join(target, fname),
                     os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC, 0o600)
        try:
            view = memoryview(payload)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
    return target


def _dice_values(audit):
    vals = []
    for g in audit["duplicate_groups"]:
        for lv in g["label_versions"]:
            if lv.get("compared"):
                vals.append(float.fromhex(lv["target_dice"]))
    for c in audit["cases"]:
        for alt in c["alternate_labels"]:
            cmp_ = alt.get("comparison_with_primary")
            if cmp_ and cmp_.get("compared"):
                vals.append(float.fromhex(cmp_["target_dice"]))
    return sorted(vals)


def public_summary(audit):
    """Aggregate-only Markdown for ``reports/duplicate_audit.md``.

    Built from integers, booleans and fixed finding codes only: no case or
    patient identifier, digest, path, pattern or per-case detail can reach it.
    """
    c = audit["counts"]
    fatal = sum(1 for f in audit["findings"] if f["severity"] == SEVERITY_FATAL)
    review = sum(1 for f in audit["findings"] if f["severity"] == SEVERITY_REVIEW)
    codes = {}
    for f in audit["findings"]:
        codes[f["code"]] = codes.get(f["code"], 0) + 1
    classes = {}
    for g in audit["duplicate_groups"]:
        classes[g["classification"]] = classes.get(g["classification"], 0) + 1
    dice = _dice_values(audit)
    lines = [
        "# Dataset audit summary (aggregate only)",
        "",
        "- Audit status: `%s`" % audit["status"],
        "- Data class: `%s`" % audit["data_class"],
        "- Tool: `%s`, schema `%s`" % (AUDIT_TOOL_VERSION, AUDIT_SCHEMA_VERSION),
        "- Published archive checksum matched: %s" % (
            "not checked" if audit["archive"] is None or audit["archive"]["md5_matches_published"] is None
            else "yes"),
        "",
        "| Quantity | Re-derived | Reported (v1.1, unverified) | Match |",
        "|---|---|---|---|",
    ]
    for k in REPORTED_COUNTS:
        lines.append("| %s | %d | %d | %s |" % (k.replace("_", " "), c[k], REPORTED_COUNTS[k],
                                                 "yes" if audit["counts_match_report"][k] else "**no**"))
    lines += [
        "",
        "- Alternate label files: %d; ignored files: %d" % (c["alternate_label_files"], c["ignored_files"]),
        "- Duplicate groups by class: %s" % (", ".join("%s %d" % (k, classes[k]) for k in sorted(classes))
                                             or "none"),
        "- Suspicious near-duplicate pairs: %d" % c["near_duplicate_pairs"],
        "- Patient identity: `%s`" % audit["identity"]["status"],
        "- Label-version comparisons (annotation-version variability, not reader variability): %d%s" % (
            len(dice), "" if not dice else "; target Dice min %.3f, median %.3f, max %.3f" % (
                dice[0], dice[len(dice) // 2] if len(dice) % 2 else
                (dice[len(dice) // 2 - 1] + dice[len(dice) // 2]) / 2.0, dice[-1])),
        "- Findings: %d fatal, %d for review" % (fatal, review),
        "",
        "| Finding code | Count |",
        "|---|---|",
    ]
    for k in sorted(codes):
        lines.append("| `%s` | %d |" % (k, codes[k]))
    lines += ["", "Candidate canonical selections are unapproved. Identifiers, digests and per-case "
                  "details are in the private audit only (D31)."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# 7. Command line (owner use in restricted storage only)
# --------------------------------------------------------------------------

def _load_identity(path):
    with open(path, "rb") as f:
        d = json.loads(f.read().decode("utf-8"))
    if type(d) is not dict or set(d) != {"source", "patient_of"}:
        raise AuditError("identity file must be an object with source and patient_of")
    return IdentityEvidence(d["source"], d["patient_of"])


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m bowelnca.audit",
        description="Stage 2 dataset audit. Restricted storage only; never run on a development "
                    "host, the Xavier or an agent environment.")
    p.add_argument("--archive", required=True)
    p.add_argument("--published-md5")
    p.add_argument("--extract-parent", required=True, help="empty directory outside any Git tree")
    p.add_argument("--layout", required=True, help="JSON layout file confirmed by the owner")
    p.add_argument("--identity", help="optional JSON patient grouping from an authoritative source")
    p.add_argument("--out-parent", required=True)
    p.add_argument("--name", required=True)
    args = p.parse_args(argv)
    with open(args.layout, "rb") as f:
        layout = AuditLayout.from_dict(json.loads(f.read().decode("utf-8")))
    identity = _load_identity(args.identity) if args.identity else None
    info = extract_archive(args.archive, args.extract_parent, args.published_md5)
    audit = run_audit(info.extracted_root, layout, archive=info, identity=identity,
                      data_class="restricted")
    write_private_audit(args.out_parent, args.name, audit)
    sys.stdout.write(public_summary(audit))
    return 0 if audit["status"] != STATUS_BLOCKED else 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
