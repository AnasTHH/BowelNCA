"""Stage 2 duplicate and identity audit tooling (S2-1, issue #29).

Synthetic-only development code. It is written for the owner-run Stage 2
audit in restricted storage (D32), but nothing in this repository runs it on
real data, and no agent may. Every test uses synthetic NIfTI volumes
written to pytest's ``tmp_path``.

What it does, in order (contract: docs/DATASET_AUDIT.md):

1. ``extract_archive``: hash and parse one opened regular archive (optional
   published MD5), validate every member *before* writing anything (no
   traversal, links, special files, duplicates, encryption or unbounded
   expansion), then extract into a fresh private directory, streaming with
   byte limits and recording each extracted file's digest.
2. ``inventory``: walk the extracted tree (no symlinks or special files)
   and classify every file against an explicit owner-confirmed layout of
   image, label and alternate-label patterns. Unexpected files block.
3. ``run_audit``: open each volume with NiBabel (the only NIfTI reader,
   imported lazily), validate geometry, units, orientation metadata,
   scaling, dtype and label values, and hash raw files, stored and decoded
   voxel values. Arrays are not retained: comparisons reload at most two
   volumes at a time within an explicit working-memory budget. It finds
   exact, encoding-differing and suspicious near-duplicate images, compares
   label versions only on a verified common millimetre grid, and attaches
   patient-identity evidence *only* if the owner supplies it. It never
   mints patient IDs, never resamples, never rounds labels, never converts
   units and never chooses a canonical scan: the lowest numeric case ID is
   an unapproved candidate only.
4. ``audit_bytes`` / ``write_private_audit`` / ``read_private_audit``:
   canonical JSON with a SHA-256 sidecar, published as one atomically
   visible private pair outside any Git work tree (D31).
5. ``public_summary``: aggregate counts only, from a trusted audit record,
   for human review before publication.

The audit result is never a resolved P7 ``SplitAudit`` and never
establishes eligibility. Turning an approved reconciliation into P7 input
is S2-2 work.
"""

import argparse
import dataclasses
import errno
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

AUDIT_TOOL_VERSION = "bowelnca.audit/1.3.0"
AUDIT_SCHEMA_VERSION = "bowelnca.dataset-audit/2"
VOXEL_DIGEST_VERSION = "bowelnca.audit.voxels/1"
DECODED_DIGEST_VERSION = "bowelnca.audit.decoded/1"

#: Counts reported by the 25 Nov v1.1 source document (plan v1.2 section 3.2).
#: Preliminary external observations to be re-derived, never assumed. Each
#: re-derived value is compared only when the evidence for that particular
#: quantity is complete (see ``_counts``); otherwise its match is ``None``.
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
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_NUMERIC_RE = re.compile(r"[0-9]{1,9}\Z")
_DRIVE_RE = re.compile(r"[A-Za-z]:")
_STAGING_PREFIX = ".audit-staging-"
_STAGING_RE = re.compile(re.escape(_STAGING_PREFIX) + r"[A-Za-z0-9_]+\Z")
_MAX_PATH_CHARS = 1024
_MAX_COMPONENT_BYTES = 255
_MAX_AUDIT_BYTES = 256 * 1024 * 1024
_CHUNK = 1 << 20

_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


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


class AuditReadError(AuditError):
    """A private audit pair is missing, incomplete or fails verification."""


@dataclasses.dataclass(frozen=True)
class Limits:
    """Resource bounds. The owner confirms the real budget privately before acquisition.

    ``max_working_bytes`` bounds the estimated arrays and scratch held for one
    volume or one pairwise comparison (at most two volumes are resident).
    ``max_retained_bytes`` bounds everything kept across the whole audit (the
    near-duplicate screening subsamples). ``screen_max_voxels`` bounds one
    subsample. The working and retained bounds are additive (peak estimate
    is about their sum) and they are estimates of the arrays the audit
    holds, not an absolute cap on process RSS: interpreter, library and
    decompression overheads come on top.
    """

    max_members: int = 2000
    max_member_bytes: int = 2 * 1024 ** 3
    max_total_bytes: int = 20 * 1024 ** 3
    max_compression_ratio: int = 200
    max_voxels: int = 200_000_000
    max_near_duplicate_pairs: int = 20000
    max_working_bytes: int = 4 * 1024 ** 3
    max_retained_bytes: int = 512 * 1024 ** 2
    screen_max_voxels: int = 262144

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


def canonical_json_bytes(obj):
    """Canonical JSON bytes, as used by P7: sorted keys, compact, ASCII, no NaN."""
    return _splits.canonical_json_bytes(obj)


def _no_duplicate_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise AuditError("JSON object has duplicate keys")
    return dict(pairs)


def _reject_constant(name):
    raise AuditError("JSON constant %s is not allowed" % name)


def strict_json_loads(data):
    """Parse UTF-8 JSON, rejecting duplicate keys and NaN/Infinity."""
    if isinstance(data, bytes):
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError:
            raise AuditError("JSON is not valid UTF-8")
    try:
        return json.loads(data, object_pairs_hook=_no_duplicate_keys, parse_constant=_reject_constant)
    except ValueError as exc:
        if isinstance(exc, AuditError):
            raise
        raise AuditError("invalid JSON: %s" % exc.__class__.__name__)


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


def _int_prod(values):
    out = 1
    for v in values:
        out *= int(v)
    return out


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
    #: relative POSIX path -> SHA-256 of the bytes written during extraction
    extracted_files: types.MappingProxyType


def _check_member_name(info):
    name = info.filename
    orig = getattr(info, "orig_filename", name)
    if type(name) is not str or not name or len(name) > _MAX_PATH_CHARS:
        raise ArchiveError("archive member has an empty or overlong name")
    if "\x00" in name or "\x00" in orig or "\\" in name or orig != name and not orig.startswith(name):
        raise ArchiveError("archive member name contains NUL or a backslash")
    if orig != name:
        raise ArchiveError("archive member name was altered by the reader (NUL or separator)")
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
    seen = set()
    files = []
    dirs = set()
    total = 0
    for info in infos:
        parts, is_dir = _check_member_name(info)
        key = "/".join(parts)
        if key in seen:
            raise ArchiveError("archive has a duplicate member name")
        seen.add(key)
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
            for i in range(1, len(parts)):
                dirs.add(parts[:i])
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
    dir_keys = {"/".join(d) for d in dirs}
    if file_keys & dir_keys:
        raise ArchiveError("archive has a file and a directory with the same path")
    # Case-folding collisions across every path, implicit parent directories included.
    folded = {}
    for k in file_keys | dir_keys:
        f = k.casefold()
        if f in folded and folded[f] != k:
            raise ArchiveError("archive has paths that differ only by case")
        folded[f] = k
    return files, dirs, total


def _same_file_state(a, b):
    return (a.st_dev, a.st_ino, a.st_size, a.st_mtime_ns) == (b.st_dev, b.st_ino, b.st_size, b.st_mtime_ns)


def extract_archive(archive_path, dest_parent, published_md5=None, limits=None):
    """Verify ``archive_path`` and extract it to ``dest_parent/source``.

    The archive is opened once (no symlink following) and the same open file
    is hashed and parsed; its identity is re-checked after extraction
    (trusted local POSIX storage). ``dest_parent`` must be an existing,
    empty, real directory outside any Git work tree. All members are
    validated before anything is written. Extraction goes to a private
    staging directory that is renamed to ``source`` only after every member
    was written within its declared size and its CRC verified. On any
    failure the staging directory is removed and ``ArchiveError`` is raised.
    """
    limits = limits or Limits()
    if published_md5 is not None and (type(published_md5) is not str or not _HEX32_RE.match(published_md5)):
        raise ArchiveError("published_md5 must be 32 lowercase hex digits")
    try:
        _check_fresh_dir(dest_parent, "destination")
    except AuditError as exc:
        raise ArchiveError(str(exc))
    if os.listdir(dest_parent):
        raise ArchiveError("destination must be empty")
    try:
        fd = os.open(archive_path, os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC | getattr(os, "O_NONBLOCK", 0))
    except (OSError, TypeError, ValueError):
        raise ArchiveError("archive does not exist or is a symlink")
    with os.fdopen(fd, "rb") as fobj:
        before = os.fstat(fobj.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ArchiveError("archive must be a regular file, not a symlink")
        sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
        for chunk in iter(lambda: fobj.read(_CHUNK), b""):
            sha.update(chunk)
            md5.update(chunk)
            size += len(chunk)
        sha, md5 = sha.hexdigest(), md5.hexdigest()
        if size != before.st_size:
            raise ArchiveError("archive changed while it was hashed")
        if published_md5 is not None and md5 != published_md5:
            raise ArchiveError("archive MD5 does not match the published value; stop and investigate")
        fobj.seek(0)
        staging = None
        extracted = {}
        try:
            try:
                zf = zipfile.ZipFile(fobj, "r")
            except (zipfile.BadZipFile, OSError):
                raise ArchiveError("archive is not a readable ZIP file")
            with zf:
                files, dirs, total = _validate_members(zf, limits)
                staging = tempfile.mkdtemp(prefix=".extract-staging-", dir=dest_parent)
                for d in sorted(dirs, key=len):
                    os.mkdir(os.path.join(staging, *d), 0o700)
                for parts, info in files:
                    extracted["/".join(parts)] = _extract_one(zf, info, os.path.join(staging, *parts))
            if not _same_file_state(before, os.fstat(fobj.fileno())):
                raise ArchiveError("archive changed during extraction")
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
                       total_uncompressed_bytes=total, extracted_root=final,
                       extracted_files=types.MappingProxyType(extracted))


def _extract_one(zf, info, target):
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC, 0o600)
    written = 0
    h = hashlib.sha256()
    try:
        with zf.open(info, "r") as src:
            while True:
                chunk = src.read(_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > info.file_size:
                    raise ArchiveError("archive member expands beyond its declared size")
                h.update(chunk)
                view = memoryview(chunk)
                while view:
                    n = os.write(fd, view)
                    view = view[n:]
        if written != info.file_size:
            raise ArchiveError("archive member is shorter than its declared size")
        os.fsync(fd)
    finally:
        os.close(fd)
    return h.hexdigest()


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
    all_files: tuple                     # every relative path found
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
    files = _walk(root)
    for rel in files:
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
                     all_files=tuple(files), findings=tuple(findings))


# --------------------------------------------------------------------------
# 3. Volume inspection (NiBabel, lazily imported)
# --------------------------------------------------------------------------

def _nibabel():
    try:
        import nibabel
    except ImportError:  # pragma: no cover - exercised only without the audit environment
        raise AuditError("nibabel is not installed; use the hash-pinned "
                         "env/reference/requirements-s2-audit.lock")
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
class _Volume:
    """One loaded volume. Held only transiently; never serialized or retained."""

    canonical: np.ndarray   # stored values (labels as uint8) reoriented to the closest RAS axes
    slope: float
    inter: float


def _scaling(img):
    """Scaling as applied by the reader. NiBabel moves scl_slope/scl_inter from the
    header into the array proxy on load, so read them from there. Returns
    (slope, inter, finite) where unset values (None or NaN) mean identity."""
    proxy = img.dataobj
    out = []
    finite = True
    for name, default in (("slope", 1.0), ("inter", 0.0)):
        v = getattr(proxy, name, None)
        v = default if v is None else float(v)
        if math.isnan(v):
            v = default
        if not math.isfinite(v):
            finite = False
        out.append(v)
    if out[0] == 0.0:
        finite = False
    return out[0], out[1], finite


def _working_bytes(n_voxels, itemsize):
    """Conservative working set for one loaded volume: stored copy, canonical copy and
    a float64 decoded copy plus one float64 scratch buffer."""
    return n_voxels * (2 * itemsize + 16)


def _open_volume(path, role, limits, want_arrays, expect_sha=None):
    """Open and validate one NIfTI volume.

    Returns (facts, problems, volume, extras). ``volume`` (a ``_Volume``) is
    returned only when ``want_arrays`` is true and the volume is usable;
    ``extras`` holds the screening subsample for images (pass 1 only).
    Nothing is resampled, rounded, clipped or unit-converted.
    """
    nib = _nibabel()
    problems = []
    facts = {"file_sha256": _sha256_file(path), "file_bytes": os.path.getsize(path)}
    if expect_sha is not None and facts["file_sha256"] != expect_sha:
        problems.append(("file_changed_during_audit", SEVERITY_FATAL, "file digest changed"))
        return facts, problems, None, None
    if path.endswith(".gz"):
        try:
            if not _gzip_size_within(path, 8 * limits.max_voxels + 1024 * 1024):
                problems.append(("volume_too_large", SEVERITY_FATAL, "decompressed size above limit"))
                return facts, problems, None, None
        except (OSError, EOFError, ValueError, zlib_error()):
            problems.append(("unreadable_volume", SEVERITY_FATAL, "gzip stream is corrupt"))
            return facts, problems, None, None
    with warnings.catch_warnings(record=True) as caught, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        try:
            img = nib.load(path)
        except Exception as exc:  # NiBabel raises many types for malformed headers
            problems.append(("unreadable_volume", SEVERITY_FATAL, type(exc).__name__))
            return facts, problems, None, None
        if type(img) not in (nib.Nifti1Image, nib.Nifti2Image):
            problems.append(("not_nifti", SEVERITY_FATAL, type(img).__name__))
            return facts, problems, None, None
        try:
            hdr = img.header
            shape = tuple(int(s) for s in img.shape)
            dtype = np.dtype(hdr.get_data_dtype())
            qaff, qcode = hdr.get_qform(coded=True)
            saff, scode = hdr.get_sform(coded=True)
            spatial_unit = hdr.get_xyzt_units()[0]
            slope, inter, scaling_finite = _scaling(img)
            with nib.openers.ImageOpener(path) as fh:
                raw = type(hdr).from_fileobj(fh, check=False)
            raw_slope, raw_inter = float(raw["scl_slope"]), float(raw["scl_inter"])
            zooms = [float(z) for z in hdr.get_zooms()[:3]]
            effective_affine = np.array(img.affine, dtype=np.float64)
        except Exception as exc:
            problems.append(("header_uninterpretable", SEVERITY_FATAL, type(exc).__name__))
            return facts, problems, None, None
    if caught:
        problems.append(("reader_warning", SEVERITY_REVIEW,
                         "; ".join(sorted({w.category.__name__ for w in caught}))))
    facts.update({
        "format": type(img).__name__, "shape": list(shape), "dtype": dtype.str.lstrip("<>|="),
        "qform_code": int(qcode), "sform_code": int(scode), "spatial_unit": spatial_unit,
        "scl_slope": float(slope).hex(), "scl_inter": float(inter).hex(),
        "raw_scl_slope": float(raw_slope).hex(), "raw_scl_inter": float(raw_inter).hex(),
    })
    # NIfTI: a slope of 0 or NaN means "no scaling". An infinite raw field is
    # invalid even where the reader would silently ignore it.
    if math.isinf(raw_slope) or (raw_slope not in (0.0,) and not math.isnan(raw_slope)
                                 and math.isinf(raw_inter)):
        scaling_finite = False
    if len(shape) != 3:
        problems.append(("not_3d", SEVERITY_FATAL, "shape has %d dimensions" % len(shape)))
        return facts, problems, None, None
    n_vox = _int_prod(shape)
    if min(shape) < 1 or n_vox > limits.max_voxels:
        problems.append(("volume_too_large", SEVERITY_FATAL, "voxel count outside limits"))
        return facts, problems, None, None
    if dtype.kind not in ("i", "u", "f") or dtype.fields is not None or dtype.subdtype is not None:
        problems.append(("unsupported_dtype", SEVERITY_FATAL, dtype.str))
        return facts, problems, None, None
    if _working_bytes(n_vox, dtype.itemsize) > limits.max_working_bytes:
        problems.append(("resource_budget_exceeded", SEVERITY_FATAL,
                         "one volume exceeds the working-memory budget"))
        return facts, problems, None, None
    if not scaling_finite:
        problems.append(("invalid_scaling", SEVERITY_FATAL, "scaling slope/intercept not finite or zero"))
        return facts, problems, None, None
    if not all(math.isfinite(z) and z > 0 for z in zooms):
        problems.append(("invalid_geometry", SEVERITY_FATAL, "voxel sizes not finite and positive"))
        return facts, problems, None, None
    try:
        affine = _inverse.validate_affine(effective_affine)
    except _inverse.GeometryError as exc:
        problems.append(("invalid_geometry", SEVERITY_FATAL, str(exc)))
        return facts, problems, None, None

    # Geometry is "verified" only with a coded orientation, consistent
    # qform/sform and millimetre units. Anything else blocks physical claims.
    unresolved = []
    if qcode == 0 and scode == 0:
        problems.append(("no_coded_orientation", SEVERITY_REVIEW, "qform_code and sform_code are 0"))
        unresolved.append("no coded orientation")
    if qcode > 0 and scode > 0:
        if qaff is None or saff is None or not np.all(np.isfinite(qaff)) or not np.all(np.isfinite(saff)) \
                or float(np.max(np.abs(np.asarray(qaff) - np.asarray(saff)))) > GEOMETRY_ATOL_MM:
            problems.append(("qform_sform_disagree", SEVERITY_REVIEW,
                             "qform and sform differ by more than %g (native units)" % GEOMETRY_ATOL_MM))
            unresolved.append("qform/sform disagree")
    if spatial_unit != "mm":
        problems.append(("spatial_unit_not_mm", SEVERITY_REVIEW, "spatial unit is %r" % spatial_unit))
        unresolved.append("spatial unit %r" % spatial_unit)
    verified = not unresolved
    facts["geometry_verified_mm"] = verified
    if not verified:
        problems.append(("geometry_unresolved", SEVERITY_FATAL,
                         "no physical-grid claim possible: " + ", ".join(unresolved)))
    facts["affine_native_units"] = _float_hex_list(affine)
    spacing = [float(s).hex() for s in _inverse.Grid(shape, affine).spacing_mm()]
    facts["spacing_mm" if verified else "spacing_native_units"] = spacing

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stored = np.asarray(img.dataobj.get_unscaled())
        stored = np.ascontiguousarray(stored, dtype=stored.dtype.newbyteorder("<"))
        nib_or = nib.orientations
        ornt = nib_or.io_orientation(affine)
        canon_aff = affine.dot(nib_or.inv_ornt_aff(ornt, shape))
        axcodes = "".join(nib_or.aff2axcodes(affine))
    except Exception as exc:
        problems.append(("orientation_or_data_failed", SEVERITY_FATAL, type(exc).__name__))
        return facts, problems, None, None
    if stored.shape != shape:
        problems.append(("unreadable_volume", SEVERITY_FATAL, "data shape differs from header"))
        return facts, problems, None, None
    canonical = np.ascontiguousarray(nib_or.apply_orientation(stored, ornt))
    facts["stored_axcodes"] = axcodes
    facts["canonical_shape"] = list(canonical.shape)
    facts["canonical_affine_native_units"] = _float_hex_list(canon_aff)
    facts["voxel_digest"] = _voxel_digest(stored, slope, inter, "stored")
    facts["canonical_voxel_digest"] = _voxel_digest(canonical, slope, inter, "canonical")
    del stored

    if dtype.kind == "f" and not bool(np.all(np.isfinite(canonical))):
        sev = SEVERITY_FATAL if role != ROLE_IMAGE else SEVERITY_REVIEW
        problems.append(("nonfinite_voxels", sev, "stored data has NaN or infinity"))
        if role != ROLE_IMAGE:
            return facts, problems, None, None
    extras = None
    if role == ROLE_IMAGE:
        if (slope, inter) != (1.0, 0.0):
            problems.append(("image_scaled", SEVERITY_REVIEW, "non-identity scl_slope/scl_inter"))
        with np.errstate(all="ignore"):
            decoded = canonical.astype(np.float64) * slope + inter
        if bool(np.all(np.isfinite(decoded))):
            facts["decoded_digest"] = _decoded_digest(decoded)
            if not want_arrays:
                step = max(1, int(math.ceil((n_vox / float(limits.screen_max_voxels)) ** (1.0 / 3.0))))
                while _int_prod(len(range(0, s, step)) for s in decoded.shape) > limits.screen_max_voxels:
                    step += 1
                extras = np.ascontiguousarray(decoded[::step, ::step, ::step])
        else:
            facts["decoded_digest"] = None
            if dtype.kind != "f" or bool(np.all(np.isfinite(canonical))):
                problems.append(("nonfinite_decoded_values", SEVERITY_REVIEW,
                                 "scaling produces non-finite values"))
        del decoded
    else:
        if (slope, inter) != (1.0, 0.0):
            problems.append(("label_scaled", SEVERITY_FATAL, "label volume has non-identity scaling"))
            return facts, problems, None, None
        if dtype.kind == "f" and not bool(np.all(canonical == np.floor(canonical))):
            problems.append(("label_not_integral", SEVERITY_FATAL, "non-integer label values"))
            return facts, problems, None, None
        lo, hi = float(canonical.min()), float(canonical.max())
        if lo < _labels.SOURCE_LABELS[0] or hi > _labels.SOURCE_LABELS[-1]:
            bad = np.unique(canonical[(canonical < _labels.SOURCE_LABELS[0]) |
                                      (canonical > _labels.SOURCE_LABELS[-1])])[:16]
            problems.append(("label_outside_source_set", SEVERITY_FATAL,
                             "values %s outside 0..10" % ([int(v) for v in bad],)))
            return facts, problems, None, None
        canonical = canonical.astype(np.uint8)   # validated 0..10; no int64 retention
        _labels.validate_source_labels(canonical)
        facts["label_values"] = [int(v) for v in np.unique(canonical)]
        facts["target_voxels"] = int(np.count_nonzero(canonical == _labels.TARGET_SOURCE_LABEL))
        facts["target_empty"] = facts["target_voxels"] == 0
        if facts["target_empty"]:
            problems.append(("target_label_empty", SEVERITY_REVIEW, "no source label 3 voxels"))
    volume = _Volume(canonical=canonical, slope=slope, inter=inter) if want_arrays else None
    return facts, problems, volume, extras


def zlib_error():
    import zlib
    return zlib.error


def inspect_volume(path, role, limits=None):
    """Validate one NIfTI volume. Returns (facts, problems). Arrays are not kept."""
    facts, problems, _, _ = _open_volume(path, role, limits or Limits(), want_arrays=False)
    return facts, problems


def _voxel_digest(arr, slope, inter, order):
    h = hashlib.sha256()
    head = "%s|order=%s|dtype=%s|shape=%s|slope=%s|inter=%s|" % (
        VOXEL_DIGEST_VERSION, order, arr.dtype.str, "x".join(str(s) for s in arr.shape),
        float(slope).hex(), float(inter).hex())
    h.update(head.encode("ascii"))
    h.update(np.ascontiguousarray(arr).tobytes(order="C"))
    return h.hexdigest()


def _decoded_digest(decoded):
    """Digest of decoded (scaled) float64 values in canonical order, independent of encoding.
    Negative zero is normalized to zero."""
    h = hashlib.sha256()
    h.update(("%s|shape=%s|" % (DECODED_DIGEST_VERSION, "x".join(str(s) for s in decoded.shape)))
             .encode("ascii"))
    v = decoded + 0.0
    h.update(np.ascontiguousarray(v, dtype="<f8").tobytes(order="C"))
    return h.hexdigest()


# --------------------------------------------------------------------------
# 4. Geometry relations (from recorded facts; no arrays)
# --------------------------------------------------------------------------

def _affine_from(facts, key):
    return np.array([[float.fromhex(x) for x in row] for row in facts[key]], dtype=np.float64)


def _grid_relation(fa, fb):
    """Relation of two volumes' grids. Physical equality is claimed only when both
    have verified millimetre geometry."""
    if not (fa.get("geometry_verified_mm") and fb.get("geometry_verified_mm")):
        return {"verified": False, "canonical_grid_equal": None, "stored_grid_equal": None}
    ca = _affine_from(fa, "canonical_affine_native_units")
    cb = _affine_from(fb, "canonical_affine_native_units")
    canon = fa["canonical_shape"] == fb["canonical_shape"] and bool(
        np.all(np.abs(ca - cb) <= GEOMETRY_ATOL_MM))
    sa = _affine_from(fa, "affine_native_units")
    sb = _affine_from(fb, "affine_native_units")
    stored = fa["shape"] == fb["shape"] and bool(np.all(np.abs(sa - sb) <= GEOMETRY_ATOL_MM))
    return {"verified": True, "canonical_grid_equal": canon, "stored_grid_equal": stored}


def _correlation(x, y):
    """Pearson correlation, or None when undefined (non-finite or constant input)."""
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return None
    x = x.ravel() - x.mean()
    y = y.ravel() - y.mean()
    den = math.sqrt(float(np.dot(x, x)) * float(np.dot(y, y)))
    if den == 0.0:
        return None
    return float(np.dot(x, y)) / den


# --------------------------------------------------------------------------
# 5. The audit
# --------------------------------------------------------------------------

class _Ctx:
    """Mutable state of one audit run."""

    def __init__(self, root, limits):
        self.root = root
        self.limits = limits
        self.findings = []
        self.paths = {}        # volume key -> relpath
        self.facts = {}        # volume key -> facts
        self.ok = set()        # volume keys that loaded and validated without a fatal problem
        self.limitations = {"comparisons_refused_budget": 0, "comparisons_refused_geometry": 0,
                            "correlation_undefined": 0, "near_duplicate_pairs_screened": 0,
                            "near_duplicate_screen_complete": True,
                            "images_not_screened_unique_shape": 0,
                            "images_without_decoded_digest": 0,
                            "exact_group_confirmations_incomplete": 0,
                            "near_duplicate_confirmations_incomplete": 0}

    def load_pair(self, ka, kb):
        """Reload two volumes for a comparison, within the working budget."""
        need = 0
        for k in (ka, kb):
            f = self.facts[k]
            need += _working_bytes(_int_prod(f["shape"]), np.dtype(f["dtype"]).itemsize)
        if need > self.limits.max_working_bytes:
            self.limitations["comparisons_refused_budget"] += 1
            self.findings.append(_finding("resource_budget_exceeded", SEVERITY_FATAL,
                                          [ka[0], kb[0]], "pairwise comparison exceeds the working budget"))
            return None
        out = []
        for k in (ka, kb):
            facts, problems, vol, _ = _open_volume(
                os.path.join(self.root, *self.paths[k].split("/")), k[1], self.limits,
                want_arrays=True, expect_sha=self.facts[k]["file_sha256"])
            if vol is None:
                for code, sev, detail in problems:
                    if sev == SEVERITY_FATAL:
                        self.findings.append(_finding(code, sev, [k[0]], "reload: " + detail))
                return None
            out.append(vol)
        return out


def _hash_regular_file(path):
    """SHA-256 of a regular file opened without following links."""
    fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular file")
        h = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as f:
            for chunk in iter(lambda: f.read(_CHUNK), b""):
                h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


def _verify_extraction(root, inv, archive):
    """Compare the complete inventoried file set and every file digest with the
    extraction record (ignored files included). Trusted local POSIX storage."""
    expected = archive.extracted_files
    found = set(inv.all_files)
    out = {"checked_files": 0,
           "missing": sorted(set(expected) - found),
           "unexpected": sorted(found - set(expected)),
           "changed": [], "unreadable": []}
    for rel in sorted(found & set(expected)):
        try:
            digest = _hash_regular_file(os.path.join(root, *rel.split("/")))
        except OSError:
            out["unreadable"].append(rel)
            continue
        out["checked_files"] += 1
        if digest != expected[rel]:
            out["changed"].append(rel)
    out["verified"] = not (out["missing"] or out["unexpected"] or out["changed"] or out["unreadable"])
    return out


def run_audit(root, layout, archive=None, identity=None, limits=None, data_class="synthetic"):
    """Audit the extracted tree at ``root``. Returns the private audit dict.

    ``archive`` is the ``ArchiveInfo`` from ``extract_archive``; it is
    required for ``data_class="restricted"`` and then binds the audit to the
    verified archive: the root must be its extraction root, the published
    MD5 must have matched, and the tree must be exactly the extracted files
    with unchanged digests. ``identity`` is optional ``IdentityEvidence``.
    ``data_class`` labels the output and grants nothing.
    """
    limits = limits or Limits()
    if data_class not in ("synthetic", "restricted"):
        raise AuditError("data_class must be 'synthetic' or 'restricted'")
    if identity is not None and not isinstance(identity, IdentityEvidence):
        raise AuditError("identity must be IdentityEvidence or None")
    if archive is not None and not isinstance(archive, ArchiveInfo):
        raise AuditError("archive must be ArchiveInfo or None")
    if data_class == "restricted":
        if archive is None or archive.md5_matches_published is not True:
            raise AuditError("a restricted audit needs an archive verified against its published MD5")
    if archive is not None and os.path.realpath(archive.extracted_root) != os.path.realpath(root):
        raise AuditError("root is not the archive's extraction root")
    inv = inventory(root, layout)
    ctx = _Ctx(root, limits)
    ctx.findings.extend(inv.findings)
    # Bind the whole tree (ignored files included) to the extraction record
    # before any volume is decoded; on drift or I/O failure nothing is decoded.
    binding = None if archive is None else _verify_extraction(root, inv, archive)
    if binding is not None and not binding["verified"]:
        ctx.findings.append(_finding("extracted_tree_modified", SEVERITY_FATAL, detail=(
            "tree differs from the extraction record (%d missing, %d unexpected, %d changed, "
            "%d unreadable); no volume was decoded" % (
                len(binding["missing"]), len(binding["unexpected"]), len(binding["changed"]),
                len(binding["unreadable"])))))

    cases = {}
    screens = {}
    retained = 0

    def visit(case, role, rel, key):
        nonlocal retained
        ctx.paths[key] = rel
        facts, problems, _, sub = _open_volume(os.path.join(root, *rel.split("/")), role, limits,
                                               want_arrays=False)
        facts["path"] = rel
        if archive is not None and archive.extracted_files.get(rel) != facts["file_sha256"]:
            problems.append(("extracted_tree_modified", SEVERITY_FATAL, "file digest differs from extraction"))
        for code, sev, detail in problems:
            ctx.findings.append(_finding(code, sev, [case], "%s: %s" % (role, detail)))
        ctx.facts[key] = facts
        facts["opened_ok"] = not any(sev == SEVERITY_FATAL for _, sev, _ in problems)
        if facts["opened_ok"]:
            ctx.ok.add(key)
        if sub is not None and facts["opened_ok"]:
            if retained + sub.nbytes > limits.max_retained_bytes:
                ctx.limitations["near_duplicate_screen_complete"] = False
                ctx.findings.append(_finding("resource_budget_exceeded", SEVERITY_FATAL, [case],
                                             "screening subsamples exceed the retained-memory budget"))
            else:
                retained += sub.nbytes
                screens[case] = sub
        return facts

    decodable = sorted(set(inv.images) | set(inv.labels), key=_case_sort_key)
    if binding is not None and not binding["verified"]:
        decodable = []
    for case in decodable:
        rec = {"case_id": case, "numeric_id": _numeric_or_none(case)}
        if case in inv.images:
            rec["image"] = visit(case, ROLE_IMAGE, inv.images[case], (case, ROLE_IMAGE))
        if case in inv.labels:
            rec["label"] = visit(case, ROLE_LABEL, inv.labels[case], (case, ROLE_LABEL))
        rec["alternate_labels"] = []
        for version, rel in inv.alternates.get(case, ()):
            f = visit(case, ROLE_ALTERNATE, rel, (case, ROLE_ALTERNATE, version))
            f["version"] = version
            rec["alternate_labels"].append(f)
        cases[case] = rec

    # Image-label alignment from recorded geometry facts.
    for case, rec in cases.items():
        img_key = (case, ROLE_IMAGE)
        targets = [((case, ROLE_LABEL), rec.get("label"))] + [
            ((case, ROLE_ALTERNATE, a["version"]), a) for a in rec["alternate_labels"]]
        for key, lab_facts in targets:
            if lab_facts is None:
                continue
            if img_key not in ctx.ok or key not in ctx.ok:
                lab_facts["alignment"] = {"verified": False, "reason": "volume not usable"}
                continue
            rel = _grid_relation(ctx.facts[img_key], ctx.facts[key])
            lab_facts["alignment"] = rel
            if not rel["verified"]:
                ctx.limitations["comparisons_refused_geometry"] += 1
            elif not rel["canonical_grid_equal"]:
                ctx.findings.append(_finding("image_label_misaligned", SEVERITY_FATAL, [case], key[1]))
            elif not rel["stored_grid_equal"]:
                ctx.findings.append(_finding("image_label_stored_grid_differs", SEVERITY_REVIEW, [case],
                                             "%s: same canonical grid, different stored axis order" % key[1]))

    groups = _duplicate_groups(ctx, cases)
    decoded = _decoded_equal(ctx, cases, groups)
    near = _near_duplicates(ctx, cases, groups, screens)
    screens.clear()
    _annotation_versions(ctx, cases, groups)
    identity_block = _identity(ctx, cases, groups, identity)
    counts, coverage, matches = _counts(ctx, inv, cases, groups, decoded, near, binding)
    findings = ctx.findings
    if any(v is False for v in matches.values()):
        findings.append(_finding("counts_differ_from_report", SEVERITY_REVIEW, detail=", ".join(
            "%s %d (reported %d)" % (k, counts[k], REPORTED_COUNTS[k]) for k in REPORTED_COUNTS
            if matches[k] is False)))
    if any(v is None for v in matches.values()):
        findings.append(_finding("coverage_incomplete", SEVERITY_REVIEW, detail=(
            "not established, so not compared with the report: " + ", ".join(
                k for k in REPORTED_COUNTS if matches[k] is None))))
    findings.sort(key=lambda f: (f["severity"] != SEVERITY_FATAL, f["code"], f["cases"], f["detail"]))
    fatal = any(f["severity"] == SEVERITY_FATAL for f in findings)
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "tool_version": AUDIT_TOOL_VERSION,
        "data_class": data_class,
        "status": STATUS_BLOCKED if fatal else STATUS_REVIEW,
        "status_note": "an audit is never resolved by this tool: canonical selection, patient "
                       "identity and eligibility need recorded scientific approval (D32)",
        "eligibility_established": False,
        "archive": None if archive is None else {
            "sha256": archive.sha256, "md5": archive.md5, "size_bytes": archive.size_bytes,
            "md5_matches_published": archive.md5_matches_published, "n_files": archive.n_files,
            "total_uncompressed_bytes": archive.total_uncompressed_bytes,
            "extracted_files": {k: archive.extracted_files[k] for k in sorted(archive.extracted_files)}},
        "extraction_binding": binding,
        "layout": layout.as_dict(),
        "limits": dataclasses.asdict(limits),
        "geometry_atol_mm": float(GEOMETRY_ATOL_MM).hex(),
        "near_duplicate_correlation": float(NEAR_DUPLICATE_CORRELATION).hex(),
        "reported_counts": dict(REPORTED_COUNTS),
        "counts": counts,
        "coverage": coverage,
        "counts_match_report": matches,
        "cases": [_jsonable(cases[c]) for c in sorted(cases, key=_case_sort_key)],
        "duplicate_groups": groups,
        "decoded_equal_candidates": decoded,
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


def _duplicate_groups(ctx, cases):
    """Exact duplicate images: equal canonical voxel digest, confirmed array by array.
    Encoding (dtype, scaling) is part of exactness by design; see ``_decoded_equal``."""
    by_digest = {}
    for case in cases:
        if (case, ROLE_IMAGE) in ctx.ok:
            by_digest.setdefault(cases[case]["image"]["canonical_voxel_digest"], []).append(case)
    groups = []
    for members in by_digest.values():
        if len(members) < 2:
            continue
        members = sorted(members, key=_case_sort_key)
        confirmed = [members[0]]
        for other in members[1:]:
            pair = ctx.load_pair((members[0], ROLE_IMAGE), (other, ROLE_IMAGE))
            if pair is None:
                ctx.limitations["exact_group_confirmations_incomplete"] += 1
                continue
            a, b = pair
            # Independent of the digest: compare the arrays themselves.
            if a.canonical.shape == b.canonical.shape and a.canonical.dtype == b.canonical.dtype \
                    and (a.slope, a.inter) == (b.slope, b.inter) \
                    and bool(np.array_equal(a.canonical, b.canonical)):
                confirmed.append(other)
            else:
                ctx.limitations["exact_group_confirmations_incomplete"] += 1
                ctx.findings.append(_finding("digest_confirmation_failed", SEVERITY_FATAL, [members[0], other]))
            del pair, a, b
        if len(confirmed) < 2:
            continue
        rels = [_grid_relation(cases[confirmed[0]]["image"], cases[m]["image"]) for m in confirmed[1:]]
        if not all(r["verified"] for r in rels):
            classification = "voxels_equal_geometry_unverified"
        elif all(r["canonical_grid_equal"] for r in rels):
            classification = "exact"
        else:
            classification = "voxels_equal_geometry_differs"
        stored_equal = all(cases[m]["image"]["voxel_digest"] == cases[confirmed[0]]["image"]["voxel_digest"]
                           for m in confirmed[1:])
        numeric = [cases[m]["numeric_id"] for m in confirmed]
        candidate = None
        if all(n is not None for n in numeric) and len(set(numeric)) == len(numeric):
            candidate = confirmed[numeric.index(min(numeric))]
        group = {
            "members": confirmed,
            "classification": classification,
            "stored_order_identical": stored_equal,
            "candidate_canonical": candidate,
            "candidate_rule": "lowest numeric case ID (unapproved candidate; plan v1.2 section 3.2)",
            "candidate_approved": False,
            "label_versions": [],
        }
        if classification == "voxels_equal_geometry_differs":
            ctx.findings.append(_finding("duplicate_geometry_differs", SEVERITY_REVIEW, confirmed,
                                         "identical voxels, different affine"))
        if not stored_equal:
            ctx.findings.append(_finding("duplicate_storage_orientation_differs", SEVERITY_REVIEW, confirmed))
        if candidate is None:
            ctx.findings.append(_finding("no_candidate_canonical", SEVERITY_REVIEW, confirmed,
                                         "case IDs are not distinct integers"))
        groups.append(group)
    groups.sort(key=lambda g: _case_sort_key(g["members"][0]))
    for i, g in enumerate(groups):
        g["group_id"] = "dup%03d" % (i + 1)
    return groups


def _decoded_equal(ctx, cases, groups):
    """Images whose decoded values are equal but whose encoding differs (dtype or
    scaling), so they are not exact duplicates. Review candidates; never merged."""
    group_of = {m: g["group_id"] for g in groups for m in g["members"]}
    by_digest = {}
    for case in sorted(cases, key=_case_sort_key):
        if (case, ROLE_IMAGE) not in ctx.ok:
            continue
        d = cases[case]["image"].get("decoded_digest")
        if d is None:
            ctx.limitations["images_without_decoded_digest"] += 1
            continue
        by_digest.setdefault(d, []).append(case)
    out = []
    for members in by_digest.values():
        units = {group_of.get(m, m) for m in members}
        if len(units) < 2:
            continue
        out.append({"cases": members})
        ctx.findings.append(_finding("decoded_equal_encoding_differs", SEVERITY_REVIEW, members,
                                     "equal decoded values under different encoding; not merged"))
    return out


def _near_duplicates(ctx, cases, groups, screens):
    """Screen on bounded strided subsamples, then confirm on full arrays (two at a time)."""
    limits = ctx.limits
    group_firsts = {g["members"][0] for g in groups}
    in_group = {m for g in groups for m in g["members"]}
    reps = [c for c in sorted(cases, key=_case_sort_key)
            if (c, ROLE_IMAGE) in ctx.ok and (c not in in_group or c in group_firsts)]
    by_shape = {}
    for c in reps:
        by_shape.setdefault(tuple(cases[c]["image"]["canonical_shape"]), []).append(c)
    out = []
    n_pairs = 0
    for shape in sorted(by_shape):
        members = by_shape[shape]
        if len(members) == 1:
            ctx.limitations["images_not_screened_unique_shape"] += 1
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                if n_pairs >= limits.max_near_duplicate_pairs:
                    if ctx.limitations["near_duplicate_screen_complete"]:
                        ctx.findings.append(_finding("near_duplicate_screen_incomplete", SEVERITY_REVIEW,
                                                     detail="pair limit reached"))
                    ctx.limitations["near_duplicate_screen_complete"] = False
                    return out
                if a not in screens or b not in screens:
                    ctx.limitations["near_duplicate_screen_complete"] = False
                    continue
                n_pairs += 1
                ctx.limitations["near_duplicate_pairs_screened"] = n_pairs
                if cases[a]["image"].get("decoded_digest") is not None and \
                        cases[a]["image"].get("decoded_digest") == cases[b]["image"].get("decoded_digest"):
                    continue  # already a decoded-equal candidate
                r = _correlation(screens[a], screens[b])
                if r is None:
                    ctx.limitations["correlation_undefined"] += 1
                    continue
                if r < NEAR_DUPLICATE_CORRELATION:
                    continue
                pair = ctx.load_pair((a, ROLE_IMAGE), (b, ROLE_IMAGE))
                if pair is None:
                    ctx.limitations["near_duplicate_confirmations_incomplete"] += 1
                    continue
                va, vb = pair
                with np.errstate(all="ignore"):
                    full = _correlation(va.canonical.astype(np.float64) * va.slope + va.inter,
                                        vb.canonical.astype(np.float64) * vb.slope + vb.inter)
                del pair, va, vb
                if full is None:
                    ctx.limitations["correlation_undefined"] += 1
                    continue
                if full >= NEAR_DUPLICATE_CORRELATION:
                    out.append({"cases": [a, b], "correlation": float(full).hex(),
                                "grid": _grid_relation(cases[a]["image"], cases[b]["image"])})
                    ctx.findings.append(_finding("suspicious_near_duplicate", SEVERITY_REVIEW, [a, b],
                                                 "not identical; correlation at or above threshold"))
    return out


def _label_comparison(ctx, fa, fb, ka, kb, kind):
    """Annotation-version comparison, only on a verified common millimetre grid."""
    if ka not in ctx.ok or kb not in ctx.ok:
        return {"kind": kind, "compared": False, "reason": "volume not usable"}
    rel = _grid_relation(fa, fb)
    if not rel["verified"]:
        ctx.limitations["comparisons_refused_geometry"] += 1
        return {"kind": kind, "compared": False, "reason": "geometry unresolved; not compared"}
    if not rel["canonical_grid_equal"]:
        return {"kind": kind, "compared": False, "reason": "grids differ; not resampled"}
    pair = ctx.load_pair(ka, kb)
    if pair is None:
        return {"kind": kind, "compared": False, "reason": "comparison not completed"}
    a, b = pair
    grid = _inverse.Grid(tuple(a.canonical.shape), _affine_from(fa, "canonical_affine_native_units"))
    ta = a.canonical == _labels.TARGET_SOURCE_LABEL
    tb = b.canonical == _labels.TARGET_SOURCE_LABEL
    return {"kind": kind, "compared": True, "stored_grid_equal": rel["stored_grid_equal"],
            "identical": bool(np.array_equal(a.canonical, b.canonical)),
            "target_dice": _metrics.dice(ta, tb, grid),
            "voxels_differing": int(np.count_nonzero(a.canonical != b.canonical))}


def _annotation_versions(ctx, cases, groups):
    """Label-version comparisons: within each duplicate group and against alternates.

    Reported as annotation-version variability only, never as reader variability.
    """
    for g in groups:
        ms = g["members"]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                fa, fb = cases[ms[i]].get("label"), cases[ms[j]].get("label")
                if fa is None or fb is None:
                    continue
                cmp_ = _jsonable(_label_comparison(ctx, fa, fb, (ms[i], ROLE_LABEL), (ms[j], ROLE_LABEL),
                                                   "duplicate_group_labels"))
                cmp_["cases"] = [ms[i], ms[j]]
                g["label_versions"].append(cmp_)
    for case, rec in cases.items():
        primary = rec.get("label")
        for alt in rec["alternate_labels"]:
            if primary is not None:
                alt["comparison_with_primary"] = _jsonable(_label_comparison(
                    ctx, primary, alt, (case, ROLE_LABEL), (case, ROLE_ALTERNATE, alt["version"]),
                    "alternate_vs_primary"))


def _identity(ctx, cases, groups, identity):
    findings = ctx.findings
    if identity is None:
        findings.append(_finding("patient_identity_unknown", SEVERITY_REVIEW, detail=(
            "no authoritative patient grouping supplied; distinct images are not proof of "
            "distinct patients and no patient ID is inferred")))
        return {"source": None, "status": "unknown", "cases_with_patient": 0,
                "repeated_patient_sets": 0, "group_status": []}
    known = {c: identity.patient_of[c] for c in cases if c in identity.patient_of}
    extra = sorted(set(identity.patient_of) - set(cases), key=_case_sort_key)
    if extra:
        findings.append(_finding("identity_for_unknown_case", SEVERITY_FATAL, extra))
    missing = sorted(set(cases) - set(known), key=_case_sort_key)
    if missing:
        findings.append(_finding("patient_identity_incomplete", SEVERITY_REVIEW, missing))
    group_status = []
    image_unit = {}
    for g in groups:
        # Known conflicts are reported first; missing evidence is recorded
        # separately and never hides them, and no patient is inferred.
        distinct = {known[m] for m in g["members"] if m in known}
        n_missing = sum(1 for m in g["members"] if m not in known)
        if len(distinct) > 1:
            st = "conflict"
            findings.append(_finding("duplicate_identity_conflict", SEVERITY_REVIEW, g["members"],
                                     "identical image under %d different patient IDs%s" % (
                                         len(distinct), "" if not n_missing else
                                         "; %d alias(es) without evidence" % n_missing)))
        elif n_missing:
            st = "unknown"
        else:
            st = "same_patient"
        group_status.append({"group_id": g["group_id"], "status": st,
                             "known_distinct_patients": len(distinct),
                             "members_without_patient": n_missing})
        for m in g["members"]:
            image_unit[m] = g["group_id"]
    # Every known case contributes (aliases included): patient -> distinct image units.
    units_of = {}
    for c, p in known.items():
        units_of.setdefault(p, {}).setdefault(image_unit.get(c, "case:" + c), []).append(c)
    repeated = []
    for p in sorted(units_of):
        if len(units_of[p]) > 1:
            cs = sorted({c for lst in units_of[p].values() for c in lst}, key=_case_sort_key)
            repeated.append(cs)
            findings.append(_finding("repeated_patient", SEVERITY_REVIEW, cs,
                                     "one patient linked to %d distinct images" % len(units_of[p])))
    for c in cases:
        if c in known:
            cases[c]["patient_id"] = known[c]
    return {"source": identity.source,
            "status": "complete" if not missing else ("partial" if known else "unknown"),
            "cases_with_patient": len(known), "repeated_patient_sets": len(repeated),
            "group_status": group_status}


def _counts(ctx, inv, cases, groups, decoded, near, binding):
    """Re-derived counts, scoped coverage and per-quantity report matches.

    Each reported quantity is compared only when the evidence for that
    quantity is complete; otherwise its match is ``None`` (not established).
    Near-duplicate evidence is a screen and is never exhaustive.
    """
    def ok(c, role):
        return (c, role) in ctx.ok

    lim = dict(ctx.limitations)
    verified_pairs = 0
    pairs_all_verified = True
    for c, rec in cases.items():
        if "image" not in rec or "label" not in rec:
            continue
        al = rec["label"].get("alignment") or {}
        if not al.get("verified"):
            pairs_all_verified = False
        if ok(c, ROLE_IMAGE) and ok(c, ROLE_LABEL) and al.get("verified") and al.get("canonical_grid_equal"):
            verified_pairs += 1
    images_ok = sum(1 for c in cases if ok(c, ROLE_IMAGE))
    labels_ok = sum(1 for c in cases if ok(c, ROLE_LABEL))
    excluded = sum(len(g["members"]) - 1 for g in groups)
    counts = {
        "inventoried_image_files": len(inv.images),
        "inventoried_label_files": len(inv.labels),
        "inventoried_pairs": len(set(inv.images) & set(inv.labels)),
        "alternate_label_files": sum(len(v) for v in inv.alternates.values()),
        "ignored_files": inv.n_ignored,
        "images_opened_ok": images_ok,
        "labels_opened_ok": labels_ok,
        "alternates_opened_ok": sum(1 for k in ctx.ok if k[1] == ROLE_ALTERNATE),
        "image_label_pairs": verified_pairs,
        "duplicate_image_groups": len(groups),
        "excluded_files": excluded,
        "unique_images": images_ok - excluded,
        "decoded_equal_candidates": len(decoded),
        "near_duplicate_pairs": len(near),
    }
    extraction_ok = binding is None or binding["verified"]
    # A fatal layout finding (ambiguous, unexpected, repeated or unpaired
    # files) means the classified files are only a subset of the archive, so
    # no quantity is established as a full-archive reconciliation.
    layout_complete = not any(f["severity"] == SEVERITY_FATAL for f in inv.findings)
    extraction_ok = extraction_ok and layout_complete
    images_complete = extraction_ok and images_ok == len(inv.images)
    labels_complete = extraction_ok and labels_ok == len(inv.labels)
    pair_complete = images_complete and labels_complete and pairs_all_verified
    exact_complete = images_complete and lim["exact_group_confirmations_incomplete"] == 0
    decoded_complete = exact_complete and lim["images_without_decoded_digest"] == 0
    screen_within_method = (images_complete and lim["near_duplicate_screen_complete"]
                            and lim["correlation_undefined"] == 0
                            and lim["near_duplicate_confirmations_incomplete"] == 0)
    unique_established = (exact_complete and decoded_complete and screen_within_method
                          and not decoded and not near)
    established = {"image_label_pairs": pair_complete, "duplicate_image_groups": exact_complete,
                   "excluded_files": exact_complete, "unique_images": unique_established}
    matches = {k: (counts[k] == v if established[k] else None) for k, v in REPORTED_COUNTS.items()}
    coverage = dict(lim)
    coverage.update({
        "volumes_inventoried": (len(inv.images) + len(inv.labels)
                                + sum(len(v) for v in inv.alternates.values())),
        "volumes_attempted": len(ctx.facts),
        "volumes_opened_ok": len(ctx.ok),
        "layout_complete": layout_complete,
        "extraction_verified": None if binding is None else binding["verified"],
        "pair_accounting_complete": pair_complete,
        "exact_group_accounting_complete": exact_complete,
        "decoded_equal_check_complete": decoded_complete,
        "near_duplicate_screen": {
            "status": "method_limited" if screen_within_method else "incomplete",
            "complete_within_method": screen_within_method,
            "method": "subsample correlation screen within the same canonical shape, full-array "
                      "confirmation; different-shape and resampled near-duplicates are not examined"},
        "unique_images_established": unique_established,
        "duplicate_investigation_exhaustive": False,
        "scope": {
            "image_label_pairs": "verified, aligned pairs; established when every image and label "
                                 "opened and every pair's geometry was verified",
            "duplicate_image_groups": "exact groups (dtype and scaling are part of identity); "
                                      "established when every image opened and every group was confirmed",
            "excluded_files": "aliases in exact groups; same condition as duplicate_image_groups",
            "unique_images": "images opened minus exact aliases, an estimate; established only when "
                             "exact accounting and the decoded-equal check are complete, the screen "
                             "is complete within its method and no candidate remains unresolved; "
                             "never an eligibility determination",
        },
    })
    return counts, coverage, matches


# --------------------------------------------------------------------------
# 6. Private output and public summary
# --------------------------------------------------------------------------

AUDIT_FILE = "dataset_audit.json"
AUDIT_SIDECAR = AUDIT_FILE + ".sha256"
_SIDECAR_RE = re.compile(rb"([0-9a-f]{64})  " + re.escape(AUDIT_FILE.encode("ascii")) + rb"\n\Z")


def audit_bytes(audit):
    """Canonical JSON bytes of an audit dict and the ``sha256sum`` sidecar line."""
    data = canonical_json_bytes(audit)
    return data, ("%s  %s\n" % (hashlib.sha256(data).hexdigest(), AUDIT_FILE)).encode("ascii")


def _check_output_destination(parent, name):
    if type(name) is not str or not _ID_RE.match(name):
        raise AuditWriteError("name must be an identifier")
    try:
        _check_fresh_dir(parent, "parent")
    except AuditError as exc:
        raise AuditWriteError(str(exc))
    if os.path.lexists(os.path.join(parent, name)):
        raise AuditWriteError("parent/name already exists; audits are never overwritten")


def _write_private_file(dir_path, fname, payload):
    fd = os.open(os.path.join(dir_path, fname),
                 os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC, 0o600)
    try:
        view = memoryview(payload)
        while view:
            n = os.write(fd, view)
            if n <= 0:
                raise OSError(errno.EIO, "short write")
            view = view[n:]
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | _O_DIRECTORY | _O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_private_audit(parent, name, audit):
    """Publish ``parent/name`` -> a private staging directory holding the audit pair.

    Follows the P7 publication pattern (trusted local POSIX filesystem):
    both files are written (0600, O_EXCL) and fsynced in a 0700 staging
    directory, then one ``symlink`` makes the complete pair visible. It never
    overwrites. On failure before the commit only this call's staging is
    removed. If only the final directory fsync fails, the pair is visible and
    ``AuditWriteError`` says durability is unconfirmed.
    """
    _check_output_destination(parent, name)
    data, sidecar = audit_bytes(audit)
    final = os.path.join(parent, name)
    staging = tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=parent)
    committed = False
    try:
        _write_private_file(staging, AUDIT_FILE, data)
        _write_private_file(staging, AUDIT_SIDECAR, sidecar)
        _fsync_dir(staging)
        try:
            os.symlink(os.path.basename(staging), final)
        except FileExistsError:
            raise AuditWriteError("parent/name already exists; audits are never overwritten")
        committed = True
    except AuditWriteError:
        raise
    except OSError as exc:
        raise AuditWriteError("private audit write failed before publication (%s); nothing was "
                              "published" % exc.__class__.__name__)
    finally:
        if not committed:
            for f in (AUDIT_FILE, AUDIT_SIDECAR):
                try:
                    os.unlink(os.path.join(staging, f))
                except OSError:
                    pass
            try:
                os.rmdir(staging)
            except OSError:
                pass
    try:
        _fsync_dir(parent)
    except OSError:
        raise AuditWriteError("private audit pair is published but durability is unconfirmed")
    return final


def read_private_audit(parent, name):
    """Read and verify a pair written by ``write_private_audit``. Returns the audit dict."""
    if type(name) is not str or not _ID_RE.match(name) or not _splits._normalized_parent(parent):
        raise AuditReadError("invalid parent or name")
    final = os.path.join(parent, name)
    try:
        target = os.readlink(final)
    except OSError:
        raise AuditReadError("no published audit at parent/name")
    if not _STAGING_RE.match(target):
        raise AuditReadError("published name points outside a private staging directory")
    d = os.path.join(parent, target)
    try:
        st = os.lstat(d)
    except OSError:
        raise AuditReadError("published audit target is missing")
    if not stat.S_ISDIR(st.st_mode) or sorted(os.listdir(d)) != sorted([AUDIT_FILE, AUDIT_SIDECAR]):
        raise AuditReadError("published audit directory is incomplete or has extra files")
    blobs = {}
    for f in (AUDIT_FILE, AUDIT_SIDECAR):
        p = os.path.join(d, f)
        fst = os.lstat(p)
        if not stat.S_ISREG(fst.st_mode) or fst.st_size > _MAX_AUDIT_BYTES:
            raise AuditReadError("published audit file is not a bounded regular file")
        fd = os.open(p, os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC)
        with os.fdopen(fd, "rb") as fh:
            blobs[f] = fh.read(_MAX_AUDIT_BYTES + 1)
    m = _SIDECAR_RE.match(blobs[AUDIT_SIDECAR])
    if not m or hashlib.sha256(blobs[AUDIT_FILE]).hexdigest().encode("ascii") != m.group(1):
        raise AuditReadError("audit sidecar does not match")
    audit = strict_json_loads(blobs[AUDIT_FILE])
    if canonical_json_bytes(audit) != blobs[AUDIT_FILE]:
        raise AuditReadError("audit is not canonical JSON")
    if type(audit) is not dict or audit.get("schema_version") != AUDIT_SCHEMA_VERSION:
        raise AuditReadError("unsupported audit schema")
    return audit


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
    """Aggregate-only Markdown draft for ``reports/duplicate_audit.md``.

    Intended for an audit record produced by ``run_audit`` (trusted), and for
    human review before publication; it is not a general redactor. Built
    from integers, booleans and fixed finding codes only.
    """
    c = audit["counts"]
    cov = audit["coverage"]
    fatal = sum(1 for f in audit["findings"] if f["severity"] == SEVERITY_FATAL)
    review = sum(1 for f in audit["findings"] if f["severity"] == SEVERITY_REVIEW)
    codes = {}
    for f in audit["findings"]:
        codes[f["code"]] = codes.get(f["code"], 0) + 1
    classes = {}
    for g in audit["duplicate_groups"]:
        classes[g["classification"]] = classes.get(g["classification"], 0) + 1
    dice = _dice_values(audit)

    def match(k):
        v = audit["counts_match_report"][k]
        return "not established" if v is None else ("yes" if v else "**no**")

    def yn(v):
        return "yes" if v else "**no**"

    lines = [
        "# Dataset audit summary (aggregate only, draft for human review)",
        "",
        "- Audit status: `%s`; eligibility established: no" % audit["status"],
        "- Data class: `%s`" % audit["data_class"],
        "- Tool: `%s`, schema `%s`" % (AUDIT_TOOL_VERSION, AUDIT_SCHEMA_VERSION),
        "- Published archive checksum matched: %s" % (
            "not checked" if audit["archive"] is None or audit["archive"]["md5_matches_published"] is None
            else "yes"),
        "- Extraction re-verified before decoding: %s" % (
            "not applicable" if cov["extraction_verified"] is None
            else ("yes" if cov["extraction_verified"] else "**no** (nothing decoded)")),
        "- Layout complete: %s; volumes opened %d of %d inventoried (%d attempted)" % (
            yn(cov["layout_complete"]), cov["volumes_opened_ok"], cov["volumes_inventoried"],
            cov["volumes_attempted"]),
        "- Pair accounting complete: %s; exact-group accounting "
        "complete: %s; decoded-equal check complete: %s" % (
            yn(cov["pair_accounting_complete"]),
            yn(cov["exact_group_accounting_complete"]), yn(cov["decoded_equal_check_complete"])),
        "- Near-duplicate evidence: %s (complete within method: %s); duplicate investigation "
        "exhaustive: no; unique-image count established: %s" % (
            cov["near_duplicate_screen"]["status"].replace("_", "-"),
            yn(cov["near_duplicate_screen"]["complete_within_method"]),
            yn(cov["unique_images_established"])),
        "",
        "| Quantity | Re-derived | Reported (v1.1, unverified) | Match |",
        "|---|---|---|---|",
    ]
    for k in REPORTED_COUNTS:
        lines.append("| %s | %d | %d | %s |" % (k.replace("_", " "), c[k], REPORTED_COUNTS[k], match(k)))
    lines += [
        "",
        "- Inventoried: %d image files, %d label files, %d pairs, %d alternate label files, %d ignored" % (
            c["inventoried_image_files"], c["inventoried_label_files"], c["inventoried_pairs"],
            c["alternate_label_files"], c["ignored_files"]),
        "- Opened and validated: %d images, %d labels, %d alternate labels" % (
            c["images_opened_ok"], c["labels_opened_ok"], c["alternates_opened_ok"]),
        "- Duplicate groups by class: %s" % (", ".join("%s %d" % (k, classes[k]) for k in sorted(classes))
                                             or "none"),
        "- Decoded-equal (encoding differs) candidate sets: %d; suspicious near-duplicate pairs: %d" % (
            len(audit["decoded_equal_candidates"]), len(audit["near_duplicates"])),
        "- Near-duplicate screen: %d pairs screened, complete: %s, undefined correlations: %d, "
        "images with a unique shape (not screened): %d" % (
            cov["near_duplicate_pairs_screened"], "yes" if cov["near_duplicate_screen_complete"] else "no",
            cov["correlation_undefined"], cov["images_not_screened_unique_shape"]),
        "- Comparisons refused: %d for unresolved geometry, %d for the memory budget" % (
            cov["comparisons_refused_geometry"], cov["comparisons_refused_budget"]),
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
    lines += ["", "Exact grouping treats dtype and scaling as part of identity; this is not an "
                  "exhaustive unique-image determination. Candidate canonical selections are "
                  "unapproved. Identifiers, digests and per-case details are in the private audit "
                  "only (D31)."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# 7. Command line (owner use in restricted storage only)
# --------------------------------------------------------------------------

def _read_json_file(path):
    with open(path, "rb") as f:
        return strict_json_loads(f.read(1024 * 1024 + 1))


def _load_identity(path):
    d = _read_json_file(path)
    if type(d) is not dict or set(d) != {"source", "patient_of"} or type(d["patient_of"]) is not dict:
        raise AuditError("identity file must be an object with source and patient_of")
    return IdentityEvidence(d["source"], d["patient_of"])


def _load_limits(path):
    """Owner-confirmed private resource budget: a JSON object with a subset of
    the ``Limits`` fields, each a positive integer; unknown keys are refused."""
    d = _read_json_file(path)
    names = {f.name for f in dataclasses.fields(Limits)}
    if type(d) is not dict or not set(d) <= names:
        raise AuditError("limits file must be an object with only these keys: " + ", ".join(sorted(names)))
    return Limits(**d)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="python -m bowelnca.audit",
        description="Stage 2 dataset audit. Restricted storage only; never run on a development "
                    "host, the Xavier or an agent environment.")
    p.add_argument("--archive", required=True)
    p.add_argument("--published-md5", required=True)
    p.add_argument("--extract-parent", required=True, help="empty directory outside any Git tree")
    p.add_argument("--layout", required=True, help="JSON layout file confirmed by the owner")
    p.add_argument("--identity", help="optional JSON patient grouping from an authoritative source")
    p.add_argument("--limits", help="optional JSON resource budget confirmed privately by the owner; "
                                     "the same limits apply to extraction and audit")
    p.add_argument("--out-parent", required=True)
    p.add_argument("--name", required=True)
    args = p.parse_args(argv)
    # Validate every input and the output destination before touching the archive.
    _check_output_destination(args.out_parent, args.name)
    layout = AuditLayout.from_dict(_read_json_file(args.layout))
    identity = _load_identity(args.identity) if args.identity else None
    limits = _load_limits(args.limits) if args.limits else Limits()
    info = extract_archive(args.archive, args.extract_parent, args.published_md5, limits=limits)
    audit = run_audit(info.extracted_root, layout, archive=info, identity=identity, limits=limits,
                      data_class="restricted")
    write_private_audit(args.out_parent, args.name, audit)
    sys.stdout.write(public_summary(audit))
    return 0 if audit["status"] != STATUS_BLOCKED else 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
