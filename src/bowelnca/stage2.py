"""Stage 2 S2-2: real-split builder and allowed-transfer manifest (synthetic development only).

Issue #29. Standard library only. Three pieces:

1. ``build_real_split(audit_bytes, reconciliation, ...)`` turns a reconciled
   private ``bowelnca.dataset-audit/2`` record into a P7 schema-2 manifest
   (``synthetic: false``). It refuses blocked audits, schema-1 audits, audits
   whose report comparison is not established or differs (unless the owner's
   reconciliation names that exact quantity), incomplete identity evidence,
   unreconciled duplicate groups or candidates, and cases whose geometry or
   image-label alignment is not verified. It never infers a patient, never
   chooses a canonical scan and never forces a count. Two approved-amendment
   inputs exist: merging named decoded-equal sets into duplicate groups (the
   merged counts must then equal the report) and the ``unique_image`` patient
   rule (only when the audit carries no identity evidence at all).
2. ``build_transfer_manifest(split, audit_bytes, reconciliation, ...)``
   first re-derives the split from the trusted audit and reconciliation (all
   builder gates, so a blocked audit is refused on every entry point) and
   requires byte equality, then lists exactly the 50 development cases
   (image and label per case, role, relative path and SHA-256 from the
   audit's extraction record). Test cases, alternate labels, duplicate
   aliases and ignored files are refused by construction and checked again.
   The manifest is a draft until the owner records approval.
3. Two-sided delivery check that keeps private inputs off the Xavier:
   ``measure_delivered_tree(root)`` runs at the destination with only the
   delivered tree and returns path and digest evidence (fail closed on any
   traversal error); ``compare_transfer_evidence`` (engineering check) and
   ``accept_transfer_evidence`` (operational, bound to the owner-recorded
   frozen split and authorized transfer digests) run in restricted storage.
   ``verify_transfer_tree`` combines both for restricted-side staging.

Everything here is provisional (D29 strata, allocation, canonical rule and
identity rule need recorded scientific approval) and private (D31): real
manifests, identifiers and digests never go into Git, CI or issue text.
No function here reads images, contacts storage or moves data.

Contract: docs/STAGE2_SPLIT_AND_TRANSFER.md.
"""

import dataclasses
import decimal
import errno
import hashlib
import json
import math
import os
import re
import stat
import tempfile
import types

from bowelnca import splits as _splits

STAGE2_VERSION = "bowelnca.stage2/1.1.0"
TRANSFER_SCHEMA_VERSION = "bowelnca.transfer-manifest/1"
DATASET_AUDIT_SCHEMA = _splits.SOURCE_DATASET_AUDIT_SCHEMA
TRANSFER_PARTITION = "development50"
TRANSFER_FILE = "transfer.json"
TRANSFER_SIDECAR = TRANSFER_FILE + ".sha256"
EVIDENCE_SCHEMA_VERSION = "bowelnca.transfer-evidence/1"
TRANSFER_DRAFT_STATUS = ("draft: operational use needs the owner-recorded frozen split and "
                         "authorized transfer digests (S2-4, S2-5)")
MAX_EVIDENCE_ENTRIES = 10000
TRANSFER_NOTES = types.MappingProxyType({
    "scope": "exactly the development50 image and label files; test cases, alternate labels, "
             "duplicate aliases and ignored files are never listed",
    "binding": "split re-derived from the trusted audit and reconciliation; split manifest and "
               "dataset audit SHA-256; internal consistency, not provenance",
    "status": "provisional until the split is approved and frozen (D29, D32)",
})
#: Reported quantities from the dataset audit that the reconciliation may except.
REPORTED_QUANTITIES = ("image_label_pairs", "duplicate_image_groups", "excluded_files",
                       "unique_images")
#: How patient IDs are obtained (see ``Reconciliation.patient_rule``).
PATIENT_RULES = ("audit_evidence", "unique_image")
#: Prefix of patient IDs under the ``unique_image`` rule (one ID per unique image).
UNIQUE_IMAGE_PATIENT_PREFIX = "img-"
#: Geometry tolerance for merged candidates, equal to the audit's grid tolerance.
GEOMETRY_ATOL_MM = 1e-4
AXIS_INDEX = types.MappingProxyType({"R": 0, "A": 1, "S": 2})
MAX_AUDIT_BYTES = 256 * 1024 * 1024
MAX_TRANSFER_BYTES = 4 * 1024 * 1024
_STAGING_PREFIX = ".transfer-staging-"
_STAGING_RE = re.compile(re.escape(_STAGING_PREFIX) + r"[A-Za-z0-9_]+\Z")
_SIDECAR_RE = re.compile(rb"([0-9a-f]{64})  " + re.escape(TRANSFER_FILE.encode("ascii")) + rb"\n\Z")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_COMPONENT_RE = re.compile(r"[A-Za-z0-9._-]{1,255}\Z")
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


class Stage2Error(ValueError):
    """Base class for refusals in this module."""


class ReconciliationError(Stage2Error):
    """The audit plus reconciliation cannot yield a split."""


class TransferError(Stage2Error):
    """The transfer manifest cannot be built, written or read."""


class TransferMismatchError(Stage2Error):
    """A delivered tree does not match the trusted transfer manifest."""


# --------------------------------------------------------------------------
# Strict audit parsing
# --------------------------------------------------------------------------

def _no_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ReconciliationError("dataset audit: duplicate JSON key")
        out[k] = v
    return out


def _reject_constant(name):
    raise ReconciliationError("dataset audit: %s is not allowed" % name)


def parse_dataset_audit(audit_bytes):
    """Strictly parse private dataset-audit bytes (schema 2, canonical JSON).

    Refuses schema 1 and any other version, non-canonical bytes, duplicate
    keys and NaN or Infinity. Returns the audit dict.
    """
    if type(audit_bytes) is not bytes or len(audit_bytes) > MAX_AUDIT_BYTES:
        raise ReconciliationError("dataset audit must be bytes within %d bytes" % MAX_AUDIT_BYTES)
    try:
        audit = json.loads(audit_bytes.decode("ascii"), object_pairs_hook=_no_duplicate_keys,
                           parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, Stage2Error):
            raise
        raise ReconciliationError("dataset audit: not strict JSON")
    if type(audit) is not dict:
        raise ReconciliationError("dataset audit must be a JSON object")
    if audit.get("schema_version") != DATASET_AUDIT_SCHEMA:
        raise ReconciliationError("dataset audit schema must be %s; older or unknown schemas are "
                                  "refused" % DATASET_AUDIT_SCHEMA)
    if _splits.canonical_json_bytes(audit) != audit_bytes:
        raise ReconciliationError("dataset audit bytes are not canonical JSON")
    return audit


# --------------------------------------------------------------------------
# Reconciliation input and real-split builder
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Reconciliation:
    """The owner's private reconciliation of one dataset audit (D32).

    Every field is an explicit human statement; none is inferred.

    ``reference``: identifier of the private reconciliation record.
    ``dataset_version``: identifier for the dataset version.
    ``canonical_rule``: ``"lowest_numeric_case_id"`` (each choice must equal
    the audit's candidate) or ``"explicit_per_group"``.
    ``canonical_of_group``: duplicate group id -> chosen member, for every group.
    ``in_plane_axes``: canonical (RAS) axis pair used for in-plane spacing:
    ``"RA"`` (axial), ``"RS"`` (coronal) or ``"AS"`` (sagittal).
    ``accepted_count_exceptions``: reported quantities whose comparison is
    not established or differs and that the reconciliation accepts.
    ``distinct_candidates``: each decoded-equal set and near-duplicate pair
    in the audit, acknowledged as distinct scans.
    ``merged_candidates``: decoded-equal sets (never near-duplicate pairs) that
    an approved amendment treats as copies of one image. Every audit candidate
    is in exactly one of ``distinct_candidates`` and ``merged_candidates``.
    ``patient_rule``: ``"audit_evidence"`` (patients come from the audit's
    identity evidence) or ``"unique_image"`` (an approved amendment: with no
    identity evidence at all, each unique image counts as one patient).
    ``amendment_reference``: identifier of the private approval record;
    required exactly when ``merged_candidates`` or ``"unique_image"`` is used.
    """

    reference: str
    dataset_version: str
    canonical_rule: str
    canonical_of_group: types.MappingProxyType
    in_plane_axes: str
    accepted_count_exceptions: tuple = ()
    distinct_candidates: tuple = ()
    merged_candidates: tuple = ()
    patient_rule: str = "audit_evidence"
    amendment_reference: object = None

    def __post_init__(self):
        for f in ("reference", "dataset_version"):
            v = getattr(self, f)
            if type(v) is not str or not _ID_RE.match(v):
                raise ReconciliationError("%s must be an identifier" % f)
        if self.canonical_rule not in _splits.SOURCE_CANONICAL_RULES:
            raise ReconciliationError("canonical_rule must be one of %s"
                                      % list(_splits.SOURCE_CANONICAL_RULES))
        if self.in_plane_axes not in _splits.SOURCE_IN_PLANE_AXES:
            raise ReconciliationError("in_plane_axes must be one of %s"
                                      % list(_splits.SOURCE_IN_PLANE_AXES))
        if not isinstance(self.canonical_of_group, (dict, types.MappingProxyType)):
            raise ReconciliationError("canonical_of_group must be a mapping")
        for k, v in self.canonical_of_group.items():
            if type(k) is not str or type(v) is not str or not _ID_RE.match(k) or not _ID_RE.match(v):
                raise ReconciliationError("canonical_of_group keys and values must be identifiers")
        object.__setattr__(self, "canonical_of_group",
                           types.MappingProxyType(dict(self.canonical_of_group)))
        exc = tuple(self.accepted_count_exceptions)
        if any(k not in REPORTED_QUANTITIES for k in exc) or len(set(exc)) != len(exc):
            raise ReconciliationError("accepted_count_exceptions must be distinct names from %s"
                                      % list(REPORTED_QUANTITIES))
        object.__setattr__(self, "accepted_count_exceptions", exc)
        cands = []
        for c in self.distinct_candidates:
            fs = frozenset(c)
            if len(fs) < 2 or any(type(x) is not str or not _ID_RE.match(x) for x in fs):
                raise ReconciliationError("each distinct candidate must name two or more case IDs")
            cands.append(fs)
        if len(set(cands)) != len(cands):
            raise ReconciliationError("distinct_candidates repeats a set")
        object.__setattr__(self, "distinct_candidates", tuple(cands))
        merged = []
        for c in self.merged_candidates:
            fs = frozenset(c)
            if len(fs) < 2 or any(type(x) is not str or not _ID_RE.match(x) for x in fs):
                raise ReconciliationError("each merged candidate must name two or more case IDs")
            merged.append(fs)
        if len(set(merged)) != len(merged):
            raise ReconciliationError("merged_candidates repeats a set")
        if set(merged) & set(cands):
            raise ReconciliationError("a candidate cannot be both distinct and merged")
        object.__setattr__(self, "merged_candidates", tuple(merged))
        if self.patient_rule not in PATIENT_RULES:
            raise ReconciliationError("patient_rule must be one of %s" % list(PATIENT_RULES))
        amended = bool(merged) or self.patient_rule != "audit_evidence"
        ref = self.amendment_reference
        if amended and (type(ref) is not str or not _ID_RE.match(ref)):
            raise ReconciliationError("merged candidates or the unique_image rule need an "
                                      "amendment_reference identifier")
        if not amended and ref is not None:
            raise ReconciliationError("amendment_reference given without an amendment")


def _refuse(what):
    raise ReconciliationError(what)


def _decimal_mm(x):
    """Positive finite float -> decimal string with at most 6 places (ROUND_HALF_UP)."""
    if not math.isfinite(x) or x <= 0:
        _refuse("in-plane spacing must be positive and finite")
    with decimal.localcontext() as ctx:
        ctx.prec = 40
        d = decimal.Decimal(repr(x)).quantize(decimal.Decimal("0.000001"), rounding=decimal.ROUND_HALF_UP)
        text = format(d, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _in_plane_spacing(facts, axes):
    """In-plane spacing on the canonical (RAS) grid, from the verified affine."""
    if facts.get("geometry_verified_mm") is not True:
        _refuse("a case's image geometry is not verified in mm")
    aff = facts.get("canonical_affine_native_units")
    try:
        a = [[float.fromhex(v) for v in row] for row in aff]
        out = []
        for ax in axes:
            c = AXIS_INDEX[ax]
            out.append(_decimal_mm(math.sqrt(sum(a[r][c] ** 2 for r in range(3)))))
    except (TypeError, ValueError, IndexError, OverflowError):
        _refuse("a case's canonical affine is malformed")
    return tuple(out)


def _check_audit_gates(audit, allow_synthetic_audit):
    if audit.get("status") == "blocked":
        _refuse("the dataset audit is blocked; a blocked audit is never consumed")
    if audit.get("status") != "ready_for_human_review":
        _refuse("the dataset audit status is not ready_for_human_review")
    dc = audit.get("data_class")
    if dc not in _splits.SOURCE_DATA_CLASSES or (dc == "synthetic" and not allow_synthetic_audit):
        _refuse("the dataset audit must be restricted (synthetic only in tests)")
    arc = audit.get("archive")
    if type(arc) is not dict or type(arc.get("extracted_files")) is not dict \
            or type(arc.get("sha256")) is not str or not _HEX64_RE.match(arc["sha256"]):
        _refuse("the dataset audit has no archive extraction record")
    if dc == "restricted" and arc.get("md5_matches_published") is not True:
        _refuse("the archive was not verified against its published MD5")
    binding = audit.get("extraction_binding")
    if type(binding) is not dict or binding.get("verified") is not True:
        _refuse("the extracted tree was not re-verified before decoding")
    cov = audit.get("coverage")
    if type(cov) is not dict or cov.get("layout_complete") is not True:
        _refuse("the archive layout is not complete (fatal layout findings or an older audit)")
    if any(type(f) is dict and f.get("severity") == "fatal" for f in audit.get("findings", ())):
        _refuse("the dataset audit has fatal findings")


def _check_counts(audit, rec, reconciled=frozenset()):
    """``reconciled``: quantities re-derived after an approved merge and found
    equal to the report; they count as matching."""
    matches = audit.get("counts_match_report")
    if type(matches) is not dict or set(matches) != set(REPORTED_QUANTITIES):
        _refuse("the dataset audit has no report comparison")
    matches = dict(matches)
    for k in reconciled:
        matches[k] = True
    for k in REPORTED_QUANTITIES:
        if matches[k] is True:
            if k in rec.accepted_count_exceptions:
                _refuse("exception for %s, which matches the report: remove it" % k)
        elif k not in rec.accepted_count_exceptions:
            _refuse("%s is %s the report and is not accepted by the reconciliation"
                    % (k, "not established against" if matches[k] is None else "different from"))


def _check_candidates(audit, rec):
    decoded = {frozenset(d["cases"]) for d in audit.get("decoded_equal_candidates", ())}
    near = {frozenset(d["cases"]) for d in audit.get("near_duplicates", ())}
    if not set(rec.merged_candidates) <= decoded:
        _refuse("only the audit's decoded-equal sets can be merged (never near-duplicate pairs)")
    if decoded | near != set(rec.distinct_candidates) | set(rec.merged_candidates):
        _refuse("every decoded-equal and near-duplicate candidate must be acknowledged as "
                "distinct or merged, and nothing else")


def _grid(facts):
    if type(facts) is not dict or facts.get("geometry_verified_mm") is not True:
        _refuse("a merged candidate's image geometry is not verified in mm")
    shape = facts.get("canonical_shape")
    try:
        aff = [[float.fromhex(v) for v in row] for row in facts["canonical_affine_native_units"]]
        if len(aff) != 4 or any(len(r) != 4 or not all(math.isfinite(v) for v in r) for r in aff):
            raise ValueError
    except (KeyError, TypeError, ValueError, OverflowError):
        _refuse("a merged candidate's canonical affine is malformed")
    if type(shape) is not list or len(shape) != 3 or any(type(n) is not int for n in shape):
        _refuse("a merged candidate has no canonical shape")
    return shape, aff


def _same_grid(fa, fb):
    sa, aa = _grid(fa)
    sb, ab = _grid(fb)
    return sa == sb and all(abs(x - y) <= GEOMETRY_ATOL_MM
                            for ra, rb in zip(aa, ab) for x, y in zip(ra, rb))


def _numeric_id(case):
    n = case.get("numeric_id")
    return n if type(n) is int else None


def duplicate_units(audit, merged_candidates=()):
    """Duplicate groups after merging approved decoded-equal sets.

    Exact audit groups keep their ID unless merged. A merged unit is the union
    of its decoded-equal set(s) and any exact group sharing a member; merged
    units get IDs ``mrg001``... in order of their lowest member. Every member
    of a merged unit must lie on the same verified canonical grid. Returns a
    list of ``{"group_id", "members", "candidate_canonical"}`` with members
    sorted and the candidate the lowest numeric case ID (``None`` when IDs
    are not distinct integers). Reads only the audit record.
    """
    cases = {c["case_id"]: c for c in audit.get("cases", ())}
    exact = [(g["group_id"], frozenset(g["members"])) for g in audit.get("duplicate_groups", ())]
    pending = [frozenset(m) for m in merged_candidates]
    for m in pending:
        if not m <= set(cases):
            _refuse("a merged candidate names a case that is not in the audit")
    # Merge overlapping sets, then absorb every exact group they touch;
    # repeat until stable so an exact group can bridge two merged sets.
    units = [set(m) for m in pending]
    kept = list(exact)
    while True:
        units = _coalesce(units)
        touching = [(gid, ms) for gid, ms in kept if any(u & ms for u in units)]
        if not touching:
            break
        for gid, ms in touching:
            units.append(set(ms))
        kept = [(gid, ms) for gid, ms in kept if (gid, ms) not in touching]
    kept = [(gid, sorted(ms, key=_sort_key(cases))) for gid, ms in kept]
    key = _sort_key(cases)
    merged = sorted((sorted(u, key=key) for u in units), key=lambda ms: key(ms[0]))
    out = [{"group_id": gid, "members": ms} for gid, ms in kept]
    for k, ms in enumerate(merged):
        first = cases[ms[0]].get("image")
        for other in ms[1:]:
            if not _same_grid(first, cases[other].get("image")):
                _refuse("merged candidate members are not on the same canonical grid")
        out.append({"group_id": "mrg%03d" % (k + 1), "members": ms})
    for g in out:
        nums = [_numeric_id(cases[m]) for m in g["members"]]
        g["candidate_canonical"] = (g["members"][nums.index(min(nums))]
                                    if None not in nums and len(set(nums)) == len(nums) else None)
    return out


def _coalesce(sets):
    out = []
    for s in sets:
        s = set(s)
        rest = []
        for o in out:
            if o & s:
                s |= o
            else:
                rest.append(o)
        out = rest + [s]
    return out


def _sort_key(cases):
    def key(cid):
        n = _numeric_id(cases[cid])
        return (0, n, cid) if n is not None else (1, 0, cid)
    return key


def _check_merged_counts(audit, units):
    reported = audit.get("reported_counts")
    if type(reported) is not dict:
        _refuse("the dataset audit has no reported counts to check the merge against")
    n_images = sum(1 for c in audit.get("cases", ()) if (c.get("image") or {}).get("opened_ok") is True)
    excluded = sum(len(u["members"]) - 1 for u in units)
    derived = {"duplicate_image_groups": len(units), "excluded_files": excluded,
               "unique_images": n_images - excluded}
    for k, v in derived.items():
        if reported.get(k) != v:
            _refuse("after merging, %s is %d but the report says %s" % (k, v, reported.get(k)))
    return set(derived)


def build_real_split(audit_bytes, reconciliation, policy=None, allow_synthetic_audit=False):
    """Build a P7 schema-2 ``SplitResult`` from a reconciled dataset audit.

    Provisional by construction: the manifest's ``source.status`` and notes
    say that recorded scientific approval is required before any freeze.
    """
    if type(reconciliation) is not Reconciliation:
        raise ReconciliationError("reconciliation must be a Reconciliation")
    audit = parse_dataset_audit(audit_bytes)
    _check_audit_gates(audit, allow_synthetic_audit)
    rec = reconciliation
    _check_candidates(audit, rec)
    for g in audit.get("duplicate_groups", ()):
        if g.get("classification") != "exact":
            _refuse("duplicate group %s is not an exact duplicate; resolving it is an amendment"
                    % g["group_id"])
    if rec.merged_candidates:
        groups = duplicate_units(audit, rec.merged_candidates)
        _check_counts(audit, rec, _check_merged_counts(audit, groups))
    else:
        groups = audit.get("duplicate_groups", ())
        _check_counts(audit, rec)
    ident = audit.get("identity") or {}
    if rec.patient_rule == "unique_image":
        if ident.get("status") != "unknown" or ident.get("cases_with_patient", 0) != 0 \
                or any(type(c.get("patient_id")) is str for c in audit.get("cases", ())):
            _refuse("the unique_image rule applies only when the audit has no identity evidence")
    else:
        if ident.get("status") != "complete":
            _refuse("patient identity evidence is not complete; no patient is inferred")
        if any(g.get("status") != "same_patient" for g in ident.get("group_status", ())):
            _refuse("a duplicate group has conflicting or unknown patient evidence")

    cases = {c["case_id"]: c for c in audit.get("cases", ())}
    if set(rec.canonical_of_group) != {g["group_id"] for g in groups}:
        _refuse("canonical_of_group must name exactly the audit's duplicate groups")
    alias_of = {}
    group_of = {}
    for g in groups:
        choice = rec.canonical_of_group[g["group_id"]]
        if choice not in g["members"]:
            _refuse("the choice for group %s is not a member" % g["group_id"])
        if rec.canonical_rule == "lowest_numeric_case_id" and choice != g.get("candidate_canonical"):
            _refuse("the choice for group %s does not follow lowest_numeric_case_id" % g["group_id"])
        for m in g["members"]:
            group_of[m] = g["group_id"]
            if m != choice:
                alias_of[m] = choice

    axes = tuple(rec.in_plane_axes)
    records = []
    for cid in sorted(cases):
        c = cases[cid]
        img, lab = c.get("image"), c.get("label")
        if img is None or lab is None or img.get("opened_ok") is not True or lab.get("opened_ok") is not True:
            _refuse("case %s lacks a validated image and label" % cid)
        al = lab.get("alignment") or {}
        if al.get("verified") is not True or al.get("canonical_grid_equal") is not True:
            _refuse("case %s has no verified image-label alignment" % cid)
        if rec.patient_rule == "unique_image":
            patient = UNIQUE_IMAGE_PATIENT_PREFIX + alias_of.get(cid, cid)
            if not _ID_RE.match(patient):
                _refuse("case %s is too long for a unique-image patient ID" % cid)
        else:
            patient = c.get("patient_id")
        if type(patient) is not str:
            _refuse("case %s has no patient evidence" % cid)
        records.append(_splits.CaseRecord(
            case_id=cid, patient_id=patient, duplicate_group=group_of.get(cid),
            status="excluded" if cid in alias_of else "canonical",
            canonical_case_id=alias_of.get(cid),
            in_plane_spacing_mm=_in_plane_spacing(img, axes)))
    source = {
        "dataset_audit_schema_version": DATASET_AUDIT_SCHEMA,
        "dataset_audit_tool_version": audit.get("tool_version"),
        "dataset_audit_sha256": hashlib.sha256(audit_bytes).hexdigest(),
        "dataset_audit_data_class": audit["data_class"],
        "canonical_rule": rec.canonical_rule,
        "in_plane_axes": rec.in_plane_axes,
        "reconciliation_reference": rec.reference,
        "status": _splits.SOURCE_STATUS,
    }
    try:
        split_audit = _splits.SplitAudit(
            dataset_version=rec.dataset_version,
            source_fingerprint_sha256=audit["archive"]["sha256"],
            audit_verified=True, records=tuple(records))
        return _splits.make_splits(split_audit, policy=policy, source=source)
    except _splits.SplitError as exc:
        raise ReconciliationError("P7 refused the reconciled audit: %s" % exc)


# --------------------------------------------------------------------------
# Allowed-transfer manifest
# --------------------------------------------------------------------------

def _safe_relpath(path):
    if type(path) is not str or not path or len(path) > 1024 or path.startswith("/"):
        return False
    parts = path.split("/")
    return all(_COMPONENT_RE.match(p) and p not in (".", "..") for p in parts)


def _require_real_split(split):
    if type(split) is not _splits.SplitResult or split.source is None:
        raise TransferError("a schema-2 (real) SplitResult is required")


def _rederive_split(split, audit_bytes, reconciliation, policy, allow_synthetic_audit):
    """Re-derive the split from the trusted audit and reconciliation; require byte equality.

    Every audit gate of ``build_real_split`` applies here too, whatever path
    produced ``split`` (a schema-2 split built directly with P7 is not trusted).
    """
    _require_real_split(split)
    if type(audit_bytes) is not bytes or \
            hashlib.sha256(audit_bytes).hexdigest() != split.source["dataset_audit_sha256"]:
        raise TransferError("the dataset audit is not the one this split is bound to")
    try:
        expected = build_real_split(audit_bytes, reconciliation, policy=policy,
                                    allow_synthetic_audit=allow_synthetic_audit)
    except ReconciliationError as exc:
        raise TransferError("the trusted audit and reconciliation do not yield a split: %s" % exc)
    if expected.manifest_bytes() != split.manifest_bytes():
        raise TransferError("the split differs from the one re-derived from the trusted audit and "
                            "reconciliation")
    return expected


def build_transfer_manifest(split, audit_bytes, reconciliation, policy=None,
                            allow_synthetic_audit=False):
    """Canonical draft transfer-manifest bytes and sidecar for exactly development50.

    Restricted side only. The split is first re-derived from ``audit_bytes``
    and ``reconciliation`` (all ``build_real_split`` gates, including the
    blocked-audit refusal) and must be byte-identical; a split that P7 can
    replay but that does not follow from the audit and reconciliation is
    refused. Every listed path and digest comes from the audit's extraction
    record and case facts. The result is a draft: operational acceptance
    needs the owner's recorded approval (``accept_transfer_evidence``).
    """
    split = _rederive_split(split, audit_bytes, reconciliation, policy, allow_synthetic_audit)
    audit = parse_dataset_audit(audit_bytes)
    extracted = audit["archive"]["extracted_files"]
    cases = {c["case_id"]: c for c in audit["cases"]}
    dev = list(split.partitions[TRANSFER_PARTITION])
    canonical = {r.case_id for r in split.audit.records if r.status == "canonical"}
    test = set(split.partitions["test52"])
    if len(dev) != _splits.N_DEVELOPMENT or set(dev) & test or not set(dev) <= canonical:
        raise TransferError("development50 is not 50 canonical non-test cases")
    # Paths that must never be listed: test cases, aliases, alternates, ignored files.
    allowed_roles = {}
    forbidden = set()
    for cid, c in cases.items():
        for role in ("image", "label"):
            f = c.get(role)
            if f is not None:
                if cid in dev:
                    allowed_roles[(cid, role)] = f
                else:
                    forbidden.add(f["path"])
        for alt in c.get("alternate_labels", ()):
            forbidden.add(alt["path"])
    listed_paths = {f["path"] for f in allowed_roles.values()}
    forbidden |= set(extracted) - listed_paths - forbidden
    files = []
    for cid in dev:
        for role in ("image", "label"):
            f = allowed_roles.get((cid, role))
            if f is None:
                raise TransferError("a development case lacks its %s" % role)
            path, digest = f.get("path"), f.get("file_sha256")
            if not _safe_relpath(path) or path in forbidden:
                raise TransferError("a development %s path is unsafe or forbidden" % role)
            if type(digest) is not str or not _HEX64_RE.match(digest) or extracted.get(path) != digest:
                raise TransferError("a development %s digest differs from the extraction record" % role)
            files.append({"case_id": cid, "role": role, "path": path, "sha256": digest})
    if len({f["path"] for f in files}) != len(files):
        raise TransferError("two transfer entries share a path")
    obj = {
        "schema_version": TRANSFER_SCHEMA_VERSION,
        "tool_version": STAGE2_VERSION,
        "status": TRANSFER_DRAFT_STATUS,
        "partition": TRANSFER_PARTITION,
        "n_cases": len(dev),
        "split_manifest_sha256": hashlib.sha256(split.manifest_bytes()).hexdigest(),
        "dataset_audit_sha256": split.source["dataset_audit_sha256"],
        "dataset_audit_data_class": split.source["dataset_audit_data_class"],
        "archive_sha256": split.audit.source_fingerprint_sha256,
        "files": files,
        "notes": dict(TRANSFER_NOTES),
    }
    data = _splits.canonical_json_bytes(obj)
    if len(data) > MAX_TRANSFER_BYTES:
        raise TransferError("transfer manifest exceeds %d bytes" % MAX_TRANSFER_BYTES)
    sidecar = ("%s  %s\n" % (hashlib.sha256(data).hexdigest(), TRANSFER_FILE)).encode("ascii")
    return data, sidecar


def _hash_regular(path):
    fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC | _O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        h = hashlib.sha256()
        with os.fdopen(fd, "rb", closefd=False) as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


# --------------------------------------------------------------------------
# Destination-side measurement and restricted-side comparison
# --------------------------------------------------------------------------

def _inventory(root):
    """Relative paths of every regular file under ``root``; fails closed.

    Any traversal or stat error (an unreadable nested directory included), a
    symlink, a special file or an unsafe name refuses the whole tree.
    Messages never name a path.
    """
    if type(root) is not str or os.path.normpath(root) != root or os.path.islink(root) \
            or not os.path.isdir(root):
        raise TransferMismatchError("root must be a normalized real directory")
    found = []
    pending = [""]
    try:
        while pending:
            rel = pending.pop()
            with os.scandir(os.path.join(root, *rel.split("/")) if rel else root) as it:
                entries = list(it)
            for e in entries:
                if type(e.name) is not str or not _COMPONENT_RE.match(e.name) or e.name in (".", ".."):
                    raise TransferMismatchError("delivered tree holds an unsafe name")
                mode = e.stat(follow_symlinks=False).st_mode
                r = e.name if not rel else rel + "/" + e.name
                if stat.S_ISDIR(mode):
                    pending.append(r)
                elif stat.S_ISREG(mode):
                    found.append(r)
                else:
                    raise TransferMismatchError("delivered tree holds a symlink or special file")
                if len(found) + len(pending) > MAX_EVIDENCE_ENTRIES:
                    raise TransferMismatchError("delivered tree has more than %d entries"
                                                % MAX_EVIDENCE_ENTRIES)
    except OSError as exc:
        raise TransferMismatchError("delivered tree could not be fully traversed (%s)"
                                    % exc.__class__.__name__)
    return sorted(found)


def measure_delivered_tree(root):
    """Destination side: canonical evidence bytes for the tree under ``root``.

    Needs nothing but the delivered tree: no audit, split, transfer manifest
    or restricted digest. Lists every regular file's relative path and
    SHA-256 (no-follow opens). Fails closed on any traversal, stat or read
    error, symlink, special file or unsafe name. The evidence is carried back
    to restricted storage and compared there (``compare_transfer_evidence``).
    """
    files = []
    for rel in _inventory(root):
        try:
            digest = _hash_regular(os.path.join(root, *rel.split("/")))
        except OSError as exc:
            raise TransferMismatchError("a delivered file could not be read (%s)"
                                        % exc.__class__.__name__)
        files.append({"path": rel, "sha256": digest})
    return _splits.canonical_json_bytes({
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "tool_version": STAGE2_VERSION,
        "n_files": len(files),
        "files": files,
    })


def _parse_evidence(evidence_bytes):
    if type(evidence_bytes) is not bytes or len(evidence_bytes) > MAX_TRANSFER_BYTES:
        raise TransferMismatchError("evidence must be bounded bytes")
    try:
        obj = json.loads(evidence_bytes.decode("ascii"), object_pairs_hook=_no_duplicate_keys,
                         parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError):
        raise TransferMismatchError("evidence is not strict JSON")
    if type(obj) is not dict or set(obj) != {"schema_version", "tool_version", "n_files", "files"} \
            or obj["schema_version"] != EVIDENCE_SCHEMA_VERSION \
            or _splits.canonical_json_bytes(obj) != evidence_bytes:
        raise TransferMismatchError("unsupported or non-canonical evidence")
    files = obj["files"]
    if type(files) is not list or type(obj["n_files"]) is not int or obj["n_files"] != len(files):
        raise TransferMismatchError("evidence file list is malformed")
    out = {}
    for f in files:
        if type(f) is not dict or set(f) != {"path", "sha256"} or not _safe_relpath(f["path"]) \
                or type(f["sha256"]) is not str or not _HEX64_RE.match(f["sha256"]) \
                or f["path"] in out:
            raise TransferMismatchError("evidence file entry is malformed")
        out[f["path"]] = f["sha256"]
    if list(out) != sorted(out):
        raise TransferMismatchError("evidence file list is not sorted")
    return out


def compare_transfer_evidence(evidence_bytes, transfer_bytes, transfer_sidecar):
    """Restricted side: compare destination evidence with a transfer manifest.

    The delivered set must equal the listed set exactly, with equal digests.
    Engineering check of a draft only; it is not operational acceptance.
    Messages report counts only. Returns the number of matching files.
    """
    try:
        t = _check_pair(transfer_bytes, transfer_sidecar)
    except TransferError as exc:
        raise TransferMismatchError(str(exc))
    want = {f["path"]: f["sha256"] for f in t["files"]}
    got = _parse_evidence(evidence_bytes)
    if set(got) != set(want):
        raise TransferMismatchError("delivered file set differs: %d missing, %d extra"
                                    % (len(set(want) - set(got)), len(set(got) - set(want))))
    bad = sum(1 for p in want if got[p] != want[p])
    if bad:
        raise TransferMismatchError("%d delivered file(s) differ" % bad)
    return len(want)


@dataclasses.dataclass(frozen=True)
class OwnerTransferApproval:
    """Digests the owner records in the private approval record after sign-off.

    ``frozen_split_sha256`` is the frozen split manifest's SHA-256 (S2-4) and
    ``authorized_transfer_sha256`` the authorized transfer manifest's (S2-5).
    They are copied from that record, never recomputed from a delivery, a
    manifest in hand or a sidecar. ``reference`` names the private record.
    """

    reference: str
    frozen_split_sha256: str
    authorized_transfer_sha256: str

    def __post_init__(self):
        if type(self.reference) is not str or not _ID_RE.match(self.reference):
            raise TransferError("approval reference must be an identifier")
        for f in ("frozen_split_sha256", "authorized_transfer_sha256"):
            v = getattr(self, f)
            if type(v) is not str or not _HEX64_RE.match(v):
                raise TransferError("%s must be 64 lowercase hex characters" % f)


def accept_transfer_evidence(evidence_bytes, transfer_bytes, transfer_sidecar, approval,
                             allow_synthetic_audit=False):
    """Restricted side: operational acceptance of a delivered development tree.

    Requires the owner's recorded approval: the transfer manifest's SHA-256
    must equal ``approval.authorized_transfer_sha256`` and the split it
    binds must equal ``approval.frozen_split_sha256``. A manifest built from
    a synthetic audit is refused unless ``allow_synthetic_audit`` (tests).
    Then the evidence must match exactly. Returns the number of files.
    """
    if type(approval) is not OwnerTransferApproval:
        raise TransferMismatchError("operational acceptance needs the owner's recorded approval")
    try:
        t = _check_pair(transfer_bytes, transfer_sidecar)
    except TransferError as exc:
        raise TransferMismatchError(str(exc))
    if hashlib.sha256(transfer_bytes).hexdigest() != approval.authorized_transfer_sha256:
        raise TransferMismatchError("transfer manifest is not the one the owner authorized")
    if t.get("split_manifest_sha256") != approval.frozen_split_sha256:
        raise TransferMismatchError("transfer manifest is not bound to the frozen split")
    if t.get("dataset_audit_data_class") != "restricted" and not allow_synthetic_audit:
        raise TransferMismatchError("a transfer from a synthetic audit is never operational")
    return compare_transfer_evidence(evidence_bytes, transfer_bytes, transfer_sidecar)


def verify_transfer_tree(root, transfer_bytes, transfer_sidecar, trusted_split, trusted_audit_bytes,
                         reconciliation, policy=None, allow_synthetic_audit=False):
    """Restricted-side staging check of a tree against the trusted private inputs.

    Rebuilds the transfer manifest from ``trusted_split``,
    ``trusted_audit_bytes`` and ``reconciliation`` (never from the delivery)
    and requires equality with ``transfer_bytes`` and its sidecar, then
    measures ``root`` (``measure_delivered_tree``) and compares. Never run
    this on the Xavier: it needs the private split and audit. Messages report
    counts only. Returns the number of verified files.
    """
    expected, expected_sidecar = build_transfer_manifest(
        trusted_split, trusted_audit_bytes, reconciliation, policy=policy,
        allow_synthetic_audit=allow_synthetic_audit)
    if transfer_bytes != expected or transfer_sidecar != expected_sidecar:
        raise TransferMismatchError("transfer manifest differs from the trusted split and audit")
    return compare_transfer_evidence(measure_delivered_tree(root), expected, expected_sidecar)


# --------------------------------------------------------------------------
# Private publication of the transfer pair (P7 pattern, trusted local POSIX)
# --------------------------------------------------------------------------

def _check_destination(parent, name):
    if type(name) is not str or not _ID_RE.match(name):
        raise TransferError("name must be an identifier")
    if type(parent) is not str or not _splits._normalized_parent(parent):
        raise TransferError("parent must be a normalized path")
    if os.path.islink(parent) or not os.path.isdir(parent):
        raise TransferError("parent must be an existing real directory")
    if _splits._inside_git_tree(parent):
        raise TransferError("parent is inside a Git work tree; transfer manifests stay private")
    if os.path.lexists(os.path.join(parent, name)):
        raise TransferError("parent/name already exists; transfer manifests are never overwritten")


def _write_private(dir_path, fname, payload):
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


def publish_transfer_manifest(parent, name, transfer_bytes, transfer_sidecar):
    """Publish ``parent/name`` -> a private staging directory holding the pair.

    Validates the pair first, writes both files (0600, O_EXCL, fsynced) into
    a 0700 staging directory, then commits with one ``symlink``. Never
    overwrites; on failure before the commit only this call's staging is
    removed.
    """
    _check_pair(transfer_bytes, transfer_sidecar)
    _check_destination(parent, name)
    final = os.path.join(parent, name)
    staging = tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=parent)
    committed = False
    try:
        _write_private(staging, TRANSFER_FILE, transfer_bytes)
        _write_private(staging, TRANSFER_SIDECAR, transfer_sidecar)
        _fsync_dir(staging)
        try:
            os.symlink(os.path.basename(staging), final)
        except FileExistsError:
            raise TransferError("parent/name already exists; transfer manifests are never overwritten")
        committed = True
    except TransferError:
        raise
    except OSError as exc:
        raise TransferError("transfer manifest write failed before publication (%s); nothing was "
                            "published" % exc.__class__.__name__)
    finally:
        if not committed:
            for f in (TRANSFER_FILE, TRANSFER_SIDECAR):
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
        raise TransferError("transfer manifest is published but durability is unconfirmed")
    return final


def _check_pair(data, sidecar):
    if type(data) is not bytes or type(sidecar) is not bytes or len(data) > MAX_TRANSFER_BYTES:
        raise TransferError("transfer manifest and sidecar must be bounded bytes")
    m = _SIDECAR_RE.match(sidecar)
    if not m or hashlib.sha256(data).hexdigest().encode("ascii") != m.group(1):
        raise TransferError("transfer sidecar does not match")
    try:
        obj = json.loads(data.decode("ascii"), object_pairs_hook=_no_duplicate_keys,
                         parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError):
        raise TransferError("transfer manifest is not strict JSON")
    if type(obj) is not dict or obj.get("schema_version") != TRANSFER_SCHEMA_VERSION \
            or _splits.canonical_json_bytes(obj) != data:
        raise TransferError("unsupported or non-canonical transfer manifest")
    return obj


def read_transfer_manifest(parent, name):
    """Read a pair published by ``publish_transfer_manifest``; returns (bytes, sidecar).

    Structural checks only. Content is checked with ``compare_transfer_evidence``
    or ``accept_transfer_evidence`` on the restricted side.
    """
    if type(name) is not str or not _ID_RE.match(name) or type(parent) is not str \
            or not _splits._normalized_parent(parent):
        raise TransferError("invalid parent or name")
    final = os.path.join(parent, name)
    try:
        target = os.readlink(final)
    except OSError:
        raise TransferError("no published transfer manifest at parent/name")
    if not _STAGING_RE.match(target):
        raise TransferError("published name points outside a private staging directory")
    d = os.path.join(parent, target)
    try:
        st = os.lstat(d)
    except OSError:
        raise TransferError("published transfer target is missing")
    if not stat.S_ISDIR(st.st_mode) or sorted(os.listdir(d)) != sorted([TRANSFER_FILE, TRANSFER_SIDECAR]):
        raise TransferError("published transfer directory is incomplete or has extra files")
    blobs = {}
    for f in (TRANSFER_FILE, TRANSFER_SIDECAR):
        p = os.path.join(d, f)
        fst = os.lstat(p)
        if not stat.S_ISREG(fst.st_mode) or fst.st_size > MAX_TRANSFER_BYTES:
            raise TransferError("published transfer file is not a bounded regular file")
        fd = os.open(p, os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC)
        with os.fdopen(fd, "rb") as fh:
            blobs[f] = fh.read(MAX_TRANSFER_BYTES + 1)
    _check_pair(blobs[TRANSFER_FILE], blobs[TRANSFER_SIDECAR])
    return blobs[TRANSFER_FILE], blobs[TRANSFER_SIDECAR]


# --------------------------------------------------------------------------
# Destination command (standard library only; needs nothing but the tree)
# --------------------------------------------------------------------------

def main(argv=None):
    """``python -m bowelnca.stage2 measure-tree ROOT``: evidence bytes on stdout."""
    import sys
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 2 or args[0] != "measure-tree":
        sys.stderr.write("usage: python -m bowelnca.stage2 measure-tree ROOT\n")
        return 2
    try:
        evidence = measure_delivered_tree(args[1])
    except TransferMismatchError as exc:
        sys.stderr.write("refused: %s\n" % exc)
        return 1
    sys.stdout.buffer.write(evidence)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
