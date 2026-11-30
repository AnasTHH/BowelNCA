"""Deterministic patient-disjoint split tooling (D19 package P7, synthetic only).

This module turns a validated, resolved dataset audit of exactly 102
canonical independent scans into the nested protocol partitions
(test52, development50, validation10, train40, train30, train20 and the
exploratory selection30), serializes them as a canonical JSON manifest
with a SHA-256 sidecar, validates such a manifest strictly, and publishes
or reads the pair as one atomically visible directory.

Scope (D19, D31): synthetic metadata only. Standard library only. It reads
no images, compares no images, resolves no patient identities and selects
no canonical scans: those are Stage 2 audit work done elsewhere. Real case
identifiers, real manifests and real digests never belong in Git (D31).
The stratum policy is provisional (D29) and the allocation algorithm is an
engineering proposal; neither is approved for a real-data split.

Manifest schema version 1 (``synthetic: true``) is unchanged. Version 2
(``synthetic: false``, Stage 2 S2-2, issue #29) adds a ``source`` block that
binds the split to a reconciled ``bowelnca.dataset-audit/2`` record; it is
built by ``bowelnca.stage2`` and stays provisional until the stratum
policy, allocation, canonical rule and identity evidence are approved.

Contract: docs/SPLIT_TOOLING.md.
"""

import dataclasses
import decimal
import errno
import hashlib
import json
import os
import re
import stat
import tempfile
import types

SPLITS_ALGORITHM_VERSION = "bowelnca.splits/1.0.0"
MANIFEST_SCHEMA_VERSION = "bowelnca.splits-manifest/1"
MANIFEST_SCHEMA_VERSION_REAL = "bowelnca.splits-manifest/2"
AUDIT_SCHEMA_VERSION = "bowelnca.split-audit/1"
STRATUM_POLICY_VERSION = "bowelnca.stratum-policy/1-provisional"
STRATUM_POLICY_STATUS = "provisional: D29 parameters pending confirmation"
PROTOCOL_SEED = 42

N_CANONICAL = 102
N_TEST = 52
N_DEVELOPMENT = 50
N_VALIDATION = 10
N_TRAIN40 = 40
N_TRAIN30 = 30
N_TRAIN20 = 20
N_SELECTION30 = 30

PARTITION_NAMES = ("test52", "development50", "validation10", "train40", "train30", "train20",
                   "selection30")
PARTITION_SIZES = types.MappingProxyType({
    "test52": N_TEST, "development50": N_DEVELOPMENT, "validation10": N_VALIDATION,
    "train40": N_TRAIN40, "train30": N_TRAIN30, "train20": N_TRAIN20,
    "selection30": N_SELECTION30,
})

MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MANIFEST_NAME = "splits.json"
SIDECAR_NAME = "splits.json.sha256"
STAGING_PREFIX = ".splits-staging-"

ORDERING_NOTE = "case_id ascending (bytewise ASCII) within every list; strata by stratum key"
NOTES = types.MappingProxyType({
    "selection30": "exploratory design-selection set (D30): validation10 plus train40 minus "
                   "train20; not an independent validation cohort",
    "test52": "cohort assignment only; frozen test storage isolation is enforced outside this "
              "library (D10, D31, D32)",
    "audit_digest": "SHA-256 of the canonical audit bytes; establishes internal consistency, "
                    "not provenance; source_fingerprint_sha256 is an unauthenticated label",
    "stratum_policy": "provisional synthetic default; not an approval of D29",
})
#: Version 2 notes: same meaning, worded for a real-data (provisional) split.
NOTES_REAL = types.MappingProxyType(dict(NOTES, **{
    "stratum_policy": "provisional; D29 parameters, allocation and canonical rule need recorded "
                      "scientific approval before any split is frozen",
    "source": "binds this split to a reconciled dataset audit by SHA-256; establishes internal "
              "consistency, not provenance; real manifests stay private (D31)",
}))

#: Version 2 ``source`` block: exact keys and their rules.
SOURCE_DATASET_AUDIT_SCHEMA = "bowelnca.dataset-audit/2"
SOURCE_STATUS = "provisional: recorded scientific approval required before freeze (D29, D32)"
SOURCE_CANONICAL_RULES = ("lowest_numeric_case_id", "explicit_per_group")
SOURCE_IN_PLANE_AXES = ("RA", "RS", "AS")
SOURCE_DATA_CLASSES = ("restricted", "synthetic")
SOURCE_KEYS = ("dataset_audit_schema_version", "dataset_audit_tool_version", "dataset_audit_sha256",
               "dataset_audit_data_class", "canonical_rule", "in_plane_axes",
               "reconciliation_reference", "status")
_TOOL_VERSION_RE = re.compile(r"bowelnca\.audit/[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\Z")

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_SPACING_RE = re.compile(r"[0-9]{1,3}(\.[0-9]{1,6})?\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_STAGING_RE = re.compile(re.escape(STAGING_PREFIX) + r"[A-Za-z0-9_]+\Z")
_SIDECAR_RE = re.compile(rb"([0-9a-f]{64})  " + re.escape(MANIFEST_NAME.encode("ascii")) + rb"\n\Z")
_P1_SPACING_RE = re.compile(r"([0-9]{1,3}\.[0-9]{2})x([0-9]{1,3}\.[0-9]{2})x([0-9]{1,3}\.[0-9]{2})\Z")
_JSON_STRING_RE = re.compile(r'"(?:[^"\\]|\\.)*"')
_JSON_BRACKET_RE = re.compile(r"[\[\]{}]")
MAX_JSON_DEPTH = 8
MAX_JSON_INT_DIGITS = 10
_SPACING_MIN = decimal.Decimal("0.05")
_SPACING_MAX = decimal.Decimal("50")
_ROUNDING_MIN = decimal.Decimal("0.001")
_ROUNDING_MAX = decimal.Decimal("1")
_ROUNDING_MODES = ("ROUND_HALF_UP", "ROUND_HALF_EVEN")
_STATUSES = ("canonical", "excluded")
_LEVELS = ("test", "validation", "train30", "train20")


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------

class SplitError(ValueError):
    """Base class for every P7 failure. Nothing partial is ever returned."""


class AuditValidationError(SplitError):
    """The audit input violates the P7 input contract."""


class IdentityConflictError(AuditValidationError):
    """A duplicate-image group has missing or conflicting patient identity.

    This needs offline Stage 2 reconciliation; P7 never resolves it.
    """


class CohortSizeError(AuditValidationError):
    """The number of canonical independent scans is not exactly 102 (D07)."""


class PolicyError(SplitError):
    """The stratum policy is outside its accepted values."""


class AllocationError(SplitError):
    """An allocation request is infeasible."""


class ManifestValidationError(SplitError):
    """A manifest or sidecar failed strict validation."""


class ManifestExistsError(SplitError):
    """The destination name already exists; nothing was overwritten."""


class ManifestWriteError(SplitError):
    """Publication was refused or failed."""


class ManifestNotReadyError(SplitError):
    """No complete published manifest pair exists under that name."""


# --------------------------------------------------------------------------
# Small validators
# --------------------------------------------------------------------------

def _identifier(value, what, error=AuditValidationError):
    if type(value) is not str or not _ID_RE.match(value):
        raise error("%s must be a str matching [A-Za-z0-9][A-Za-z0-9._-]{0,63}" % what)
    return value


def _optional_identifier(value, what):
    return None if value is None else _identifier(value, what)


def _spacing_value(value, what):
    if type(value) is not str or not _SPACING_RE.match(value):
        raise AuditValidationError("%s must be a decimal string like '1.25' (floats are rejected)"
                                   % what)
    d = decimal.Decimal(value)
    if not _SPACING_MIN <= d <= _SPACING_MAX:
        raise AuditValidationError("%s must be between 0.05 and 50 mm" % what)
    return value


def _check_seed(seed):
    if type(seed) is not int or seed != PROTOCOL_SEED:
        raise SplitError("seed must be the int %d (protocol seed)" % PROTOCOL_SEED)
    return seed


# --------------------------------------------------------------------------
# Audit input contract
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class CaseRecord:
    """One audited scan record (identifiers are synthetic under D19).

    status "canonical": an independent scan eligible for the split.
    status "excluded": a duplicate-image alias of the canonical member of its
    duplicate_group, named by canonical_case_id. Aliases never enter any
    partition.
    """

    case_id: str
    patient_id: object
    duplicate_group: object
    status: str
    canonical_case_id: object
    in_plane_spacing_mm: tuple

    def __post_init__(self):
        _identifier(self.case_id, "case_id")
        _optional_identifier(self.patient_id, "patient_id")
        _optional_identifier(self.duplicate_group, "duplicate_group")
        if type(self.status) is not str or self.status not in _STATUSES:
            raise AuditValidationError("status must be 'canonical' or 'excluded'")
        if self.status == "canonical":
            if self.canonical_case_id is not None:
                raise AuditValidationError("canonical record %s must have canonical_case_id None"
                                           % self.case_id)
        else:
            if self.duplicate_group is None:
                raise AuditValidationError("excluded record %s must name its duplicate_group"
                                           % self.case_id)
            _identifier(self.canonical_case_id, "canonical_case_id")
            if self.canonical_case_id == self.case_id:
                raise AuditValidationError("excluded record %s cannot be its own canonical case"
                                           % self.case_id)
        sp = self.in_plane_spacing_mm
        if type(sp) is not tuple or len(sp) != 2:
            raise AuditValidationError("in_plane_spacing_mm of %s must be a tuple of two decimal "
                                       "strings" % self.case_id)
        for v in sp:
            _spacing_value(v, "in_plane_spacing_mm of %s" % self.case_id)


@dataclasses.dataclass(frozen=True)
class SplitAudit:
    """A resolved dataset audit. Construction validates the whole input.

    audit_verified must be literally True: the caller's attestation that the
    (synthetic) audit was completed. It proves no provenance and is no access
    boundary. source_fingerprint_sha256 is an unauthenticated label.
    Records are stored sorted by case_id, so input order never matters.
    """

    dataset_version: str
    source_fingerprint_sha256: str
    audit_verified: bool
    records: tuple

    def __post_init__(self):
        _identifier(self.dataset_version, "dataset_version")
        if type(self.source_fingerprint_sha256) is not str or not _HEX64_RE.match(
                self.source_fingerprint_sha256):
            raise AuditValidationError("source_fingerprint_sha256 must be 64 lowercase hex digits")
        if self.audit_verified is not True:
            raise AuditValidationError("audit_verified must be True")
        if type(self.records) not in (tuple, list):
            raise AuditValidationError("records must be a tuple or list of CaseRecord")
        records = tuple(self.records)
        for r in records:
            if type(r) is not CaseRecord:
                raise AuditValidationError("every record must be a CaseRecord")
        records = tuple(sorted(records, key=lambda r: r.case_id))
        _validate_records(records)
        object.__setattr__(self, "records", records)

    def canonical_records(self):
        return tuple(r for r in self.records if r.status == "canonical")


def _validate_records(records):
    """Invariants over the whole record set (records sorted by case_id)."""
    seen = set()
    for r in records:
        if r.case_id in seen:
            raise AuditValidationError("duplicate case_id %s" % r.case_id)
        seen.add(r.case_id)

    groups = {}
    for r in records:
        if r.duplicate_group is not None:
            groups.setdefault(r.duplicate_group, []).append(r)
    for g in sorted(groups):
        members = groups[g]
        ids = ", ".join(m.case_id for m in members)
        canon = [m for m in members if m.status == "canonical"]
        if len(canon) != 1:
            raise AuditValidationError(
                "duplicate group %s is unresolved: %d canonical members (need exactly 1): %s"
                % (g, len(canon), ids))
        if any(m.patient_id is None for m in members):
            raise IdentityConflictError(
                "duplicate group %s has a member with unknown patient identity (%s); "
                "reconcile in the Stage 2 audit before P7" % (g, ids))
        if len({m.patient_id for m in members}) != 1:
            raise IdentityConflictError(
                "duplicate group %s spans different patient identities (%s); "
                "reconcile in the Stage 2 audit before P7" % (g, ids))
        for m in members:
            if m.status == "excluded" and m.canonical_case_id != canon[0].case_id:
                raise AuditValidationError(
                    "excluded record %s must point at its group's canonical case %s"
                    % (m.case_id, canon[0].case_id))

    patients = set()
    n_canonical = 0
    for r in records:
        if r.status != "canonical":
            continue
        n_canonical += 1
        if r.patient_id is None:
            raise AuditValidationError("canonical record %s has unknown patient identity"
                                       % r.case_id)
        if r.patient_id in patients:
            raise AuditValidationError(
                "canonical record %s repeats a patient of another canonical record; P7 needs "
                "independent scans and never regroups" % r.case_id)
        patients.add(r.patient_id)
    if n_canonical != N_CANONICAL:
        raise CohortSizeError("need exactly %d canonical independent scans, got %d"
                              % (N_CANONICAL, n_canonical))


def _record_json(r):
    return {
        "case_id": r.case_id,
        "patient_id": r.patient_id,
        "duplicate_group": r.duplicate_group,
        "status": r.status,
        "canonical_case_id": r.canonical_case_id,
        "in_plane_spacing_mm": list(r.in_plane_spacing_mm),
    }


def canonical_json_bytes(obj):
    """The canonical serializer shared by audit and manifest bytes."""
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                       allow_nan=False) + "\n").encode("ascii")


def _audit_object(dataset_version, fingerprint, record_dicts):
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "source_fingerprint_sha256": fingerprint,
        "audit_verified": True,
        "records": sorted(record_dicts, key=lambda d: d["case_id"]),
    }


def audit_canonical_bytes(audit):
    """Canonical bytes of the full audit, including excluded aliases."""
    if type(audit) is not SplitAudit:
        raise AuditValidationError("audit must be a SplitAudit")
    return canonical_json_bytes(_audit_object(
        audit.dataset_version, audit.source_fingerprint_sha256,
        [_record_json(r) for r in audit.records]))


def audit_digest(audit):
    """SHA-256 hex digest of audit_canonical_bytes(audit). Recomputed, never supplied."""
    return hashlib.sha256(audit_canonical_bytes(audit)).hexdigest()


# --------------------------------------------------------------------------
# Stratum policy (provisional, D29)
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class StratumPolicy:
    """Provisional stratum policy. Not an approval of the D29 parameters."""

    rounding_mm: str = "0.01"
    rounding_mode: str = "ROUND_HALF_UP"
    min_stratum_size: int = 3
    pooled_name: str = "other"
    use_through_plane: bool = False

    def __post_init__(self):
        if type(self.rounding_mm) is not str or not _SPACING_RE.match(self.rounding_mm):
            raise PolicyError("rounding_mm must be a decimal string")
        if not _ROUNDING_MIN <= decimal.Decimal(self.rounding_mm) <= _ROUNDING_MAX:
            raise PolicyError("rounding_mm must be between 0.001 and 1")
        if type(self.rounding_mode) is not str or self.rounding_mode not in _ROUNDING_MODES:
            raise PolicyError("rounding_mode must be ROUND_HALF_UP or ROUND_HALF_EVEN")
        if type(self.min_stratum_size) is not int or not 1 <= self.min_stratum_size <= N_CANONICAL:
            raise PolicyError("min_stratum_size must be an int from 1 to %d" % N_CANONICAL)
        _identifier(self.pooled_name, "pooled_name", PolicyError)
        if self.pooled_name.lower().startswith("ip"):
            raise PolicyError("pooled_name must not start with 'ip' (reserved for spacing keys)")
        if self.use_through_plane is not False:
            raise PolicyError("use_through_plane must be False in policy version 1 "
                              "(open scientific decision)")

    def raw_key(self, in_plane_spacing_mm):
        step = decimal.Decimal(self.rounding_mm)
        mode = getattr(decimal, self.rounding_mode)
        vals = []
        for v in in_plane_spacing_mm:
            q = (decimal.Decimal(v) / step).to_integral_value(rounding=mode) * step
            vals.append(q.quantize(step))
        vals.sort()
        return "ip" + "x".join(format(v, "f") for v in vals)

    def as_json(self):
        return {
            "version": STRATUM_POLICY_VERSION,
            "status": STRATUM_POLICY_STATUS,
            "rounding_mm": self.rounding_mm,
            "rounding_mode": self.rounding_mode,
            "min_stratum_size": self.min_stratum_size,
            "pooled_name": self.pooled_name,
            "use_through_plane": False,
        }


def _with_decimal_context(fn, *args):
    with decimal.localcontext(decimal.Context(prec=28)):
        return fn(*args)


def assign_strata(canonical_records, policy):
    """Map case_id -> stratum, and stratum -> sorted raw keys pooled into it."""
    raw = {r.case_id: _with_decimal_context(policy.raw_key, r.in_plane_spacing_mm)
           for r in canonical_records}
    counts = {}
    for key in raw.values():
        counts[key] = counts.get(key, 0) + 1
    small = {k for k, n in counts.items() if n < policy.min_stratum_size}
    strata = {cid: (policy.pooled_name if key in small else key) for cid, key in raw.items()}
    sources = {}
    for key in counts:
        sources.setdefault(policy.pooled_name if key in small else key, set()).add(key)
    return strata, {s: tuple(sorted(v)) for s, v in sources.items()}


# --------------------------------------------------------------------------
# Ranking and allocation
# --------------------------------------------------------------------------

def rank_key(seed, level, case_id):
    """Integer rank of a case at one level: SHA-256, no PRNG state."""
    msg = "bowelnca.splits/1|seed=%d|level=%s|case=%s" % (seed, level, case_id)
    return int.from_bytes(hashlib.sha256(msg.encode("ascii")).digest(), "big")


def stratum_rank_key(seed, level, stratum):
    msg = "bowelnca.splits/1|seed=%d|level=%s|stratum=%s" % (seed, level, stratum)
    return int.from_bytes(hashlib.sha256(msg.encode("ascii")).digest(), "big")


def hamilton_quotas(counts, k, seed, level):
    """Largest-remainder quotas in integer arithmetic.

    counts: mapping stratum -> n_s (n_s >= 0). Each stratum gets
    floor(n_s*k/N); the leftover seats go to the largest remainders
    (n_s*k) mod N, ties broken by stratum_rank_key, then stratum key.
    """
    if type(k) is not int or type(seed) is not int:
        raise AllocationError("k and seed must be int")
    for s, n in counts.items():
        if type(n) is not int or n < 0:
            raise AllocationError("stratum sizes must be non-negative ints")
    total = sum(counts.values())
    if k < 0 or k > total:
        raise AllocationError("cannot allocate %d of %d" % (k, total))
    if total == 0:
        return {s: 0 for s in counts}
    quotas = {s: (n * k) // total for s, n in counts.items()}
    rem = {s: (n * k) % total for s, n in counts.items()}
    left = k - sum(quotas.values())
    order = sorted(counts, key=lambda s: (-rem[s], stratum_rank_key(seed, level, s), s))
    for s in order[:left]:
        quotas[s] += 1
    if sum(quotas.values()) != k or any(quotas[s] > counts[s] for s in counts):
        raise AllocationError("internal allocation inconsistency")
    return quotas


def allocate_level(pool, strata, k, seed, level):
    """Select k cases of pool (iterable of case IDs), stratified by strata[case]."""
    by_stratum = {}
    for cid in sorted(pool):
        by_stratum.setdefault(strata[cid], []).append(cid)
    quotas = hamilton_quotas({s: len(v) for s, v in by_stratum.items()}, k, seed, level)
    chosen = set()
    for s in sorted(by_stratum):
        ranked = sorted(by_stratum[s], key=lambda c: (rank_key(seed, level, c), c))
        chosen.update(ranked[:quotas[s]])
    return chosen


def _partitions(canonical_ids, strata, seed):
    everything = set(canonical_ids)
    test = allocate_level(everything, strata, N_TEST, seed, "test")
    development = everything - test
    validation = allocate_level(development, strata, N_VALIDATION, seed, "validation")
    train40 = development - validation
    train30 = allocate_level(train40, strata, N_TRAIN30, seed, "train30")
    train20 = allocate_level(train30, strata, N_TRAIN20, seed, "train20")
    selection30 = validation | (train40 - train20)
    parts = {"test52": test, "development50": development, "validation10": validation,
             "train40": train40, "train30": train30, "train20": train20,
             "selection30": selection30}
    for name, members in parts.items():
        if len(members) != PARTITION_SIZES[name]:
            raise AllocationError("partition %s has %d cases" % (name, len(members)))
    return {name: tuple(sorted(v)) for name, v in parts.items()}


# --------------------------------------------------------------------------
# Result and manifest
# --------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, eq=False)
class SplitResult:
    """Output of make_splits. Immutable; partitions are sorted tuples."""

    audit: SplitAudit
    policy: StratumPolicy
    seed: int
    audit_digest_sha256: str
    record_strata: types.MappingProxyType
    partitions: types.MappingProxyType
    strata: tuple
    source: object = None   # None: schema 1 (synthetic); MappingProxyType: schema 2 (real)

    def manifest_object(self):
        records = []
        for r in self.audit.records:
            d = _record_json(r)
            d["stratum"] = self.record_strata.get(r.case_id)
            records.append(d)
        return {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "algorithm_version": SPLITS_ALGORITHM_VERSION,
            "synthetic": True,
            "seed": self.seed,
            "dataset": {
                "version": self.audit.dataset_version,
                "source_fingerprint_sha256": self.audit.source_fingerprint_sha256,
                "audit_schema_version": AUDIT_SCHEMA_VERSION,
                "audit_verified": True,
                "audit_digest_sha256": self.audit_digest_sha256,
            },
            "stratum_policy": self.policy.as_json(),
            "records": records,
            "partitions": {k: list(v) for k, v in self.partitions.items()},
            "strata": [{k: (list(v) if type(v) is tuple else v) for k, v in row.items()}
                       for row in self.strata],
            "ordering": ORDERING_NOTE,
            "notes": dict(NOTES),
        } if self.source is None else self._manifest_object_real(records)

    def _manifest_object_real(self, records):
        obj = {
            "schema_version": MANIFEST_SCHEMA_VERSION_REAL,
            "algorithm_version": SPLITS_ALGORITHM_VERSION,
            "synthetic": False,
            "seed": self.seed,
            "dataset": {
                "version": self.audit.dataset_version,
                "source_fingerprint_sha256": self.audit.source_fingerprint_sha256,
                "audit_schema_version": AUDIT_SCHEMA_VERSION,
                "audit_verified": True,
                "audit_digest_sha256": self.audit_digest_sha256,
            },
            "source": dict(self.source),
            "stratum_policy": self.policy.as_json(),
            "records": records,
            "partitions": {k: list(v) for k, v in self.partitions.items()},
            "strata": [{k: (list(v) if type(v) is tuple else v) for k, v in row.items()}
                       for row in self.strata],
            "ordering": ORDERING_NOTE,
            "notes": dict(NOTES_REAL),
        }
        return obj

    def manifest_bytes(self):
        data = canonical_json_bytes(self.manifest_object())
        if len(data) > MAX_MANIFEST_BYTES:
            raise ManifestWriteError("manifest exceeds %d bytes" % MAX_MANIFEST_BYTES)
        return data

    def sidecar_bytes(self):
        digest = hashlib.sha256(self.manifest_bytes()).hexdigest()
        return ("%s  %s\n" % (digest, MANIFEST_NAME)).encode("ascii")


def _strata_table(strata, sources, parts, policy):
    rows = []
    for s in sorted(sources):
        members = {c for c, v in strata.items() if v == s}
        row = {"stratum": s, "n": len(members), "pooled": s == policy.pooled_name,
               "below_min_size": len(members) < policy.min_stratum_size,
               "source_strata": tuple(sources[s])}
        for name in PARTITION_NAMES:
            row[name] = len(members & set(parts[name]))
        rows.append(types.MappingProxyType(row))
    return tuple(rows)


def check_source(source):
    """Validate a schema-2 ``source`` block; return it as a read-only mapping.

    Recorded statements only: the values are checked for form, never for
    truth. ``status`` is fixed: no source block can claim approval.
    """
    def bad(what):
        raise SplitError("source: %s" % what)

    if type(source) not in (dict, types.MappingProxyType) or set(source) != set(SOURCE_KEYS):
        bad("must have exactly keys %s" % sorted(SOURCE_KEYS))
    if source["dataset_audit_schema_version"] != SOURCE_DATASET_AUDIT_SCHEMA:
        bad("dataset audit schema must be %s" % SOURCE_DATASET_AUDIT_SCHEMA)
    v = source["dataset_audit_tool_version"]
    if type(v) is not str or not _TOOL_VERSION_RE.match(v):
        bad("dataset_audit_tool_version has the wrong form")
    if type(source["dataset_audit_sha256"]) is not str or not _HEX64_RE.match(source["dataset_audit_sha256"]):
        bad("dataset_audit_sha256 must be 64 lowercase hex digits")
    for key, allowed in (("dataset_audit_data_class", SOURCE_DATA_CLASSES),
                         ("canonical_rule", SOURCE_CANONICAL_RULES),
                         ("in_plane_axes", SOURCE_IN_PLANE_AXES)):
        if type(source[key]) is not str or source[key] not in allowed:
            bad("%s must be one of %s" % (key, list(allowed)))
    _identifier(source["reconciliation_reference"], "reconciliation_reference", SplitError)
    if source["status"] != SOURCE_STATUS:
        bad("status must be the fixed provisional text")
    return types.MappingProxyType({k: source[k] for k in SOURCE_KEYS})


def make_splits(audit, seed=PROTOCOL_SEED, policy=None, source=None):
    """Deterministic nested partitions for a validated 102-case audit.

    ``source=None`` gives a schema-1 (synthetic) manifest, unchanged. A
    ``source`` block (see ``check_source``) gives a schema-2 manifest with
    ``synthetic: false``; the allocation itself is identical.
    """
    _check_seed(seed)
    if source is not None:
        source = check_source(source)
    if type(audit) is not SplitAudit:
        raise AuditValidationError("audit must be a SplitAudit")
    if policy is None:
        policy = StratumPolicy()
    if type(policy) is not StratumPolicy:
        raise PolicyError("policy must be a StratumPolicy")
    canonical = audit.canonical_records()
    strata, sources = assign_strata(canonical, policy)
    parts = _partitions([r.case_id for r in canonical], strata, seed)
    return SplitResult(
        audit=audit, policy=policy, seed=seed, audit_digest_sha256=audit_digest(audit),
        record_strata=types.MappingProxyType(dict(strata)),
        partitions=types.MappingProxyType(parts),
        strata=_strata_table(strata, sources, parts, policy), source=source)


# --------------------------------------------------------------------------
# Strict manifest validation
# --------------------------------------------------------------------------

def _reject_constant(name):
    raise ManifestValidationError("not canonical JSON: constant %s is not allowed" % name)


def _reject_float(text):
    raise ManifestValidationError("not canonical JSON: float %s is not allowed" % text)


def _reject_long_int(text):
    if len(text.lstrip("-")) > MAX_JSON_INT_DIGITS:
        raise ManifestValidationError("not canonical JSON: integer token longer than %d digits"
                                      % MAX_JSON_INT_DIGITS)
    return int(text)


def _check_depth(text):
    """Reject nesting deeper than MAX_JSON_DEPTH before json.loads recurses.

    Strings are removed first, so brackets inside them do not count. Malformed
    text is left for json.loads to reject.
    """
    depth = 0
    for ch in _JSON_BRACKET_RE.findall(_JSON_STRING_RE.sub("", text)):
        if ch in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise ManifestValidationError("not canonical JSON: nesting deeper than %d"
                                              % MAX_JSON_DEPTH)
        else:
            depth -= 1


def _no_duplicates(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ManifestValidationError("not canonical JSON: duplicate key %r" % k)
        out[k] = v
    return out


def _strict_parse(data):
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        raise ManifestValidationError("not canonical JSON: manifest is not ASCII")
    _check_depth(text)
    try:
        obj = json.loads(text, object_pairs_hook=_no_duplicates, parse_float=_reject_float,
                         parse_int=_reject_long_int, parse_constant=_reject_constant)
    except ManifestValidationError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ManifestValidationError("not canonical JSON: %s" % type(exc).__name__)
    try:
        again = canonical_json_bytes(obj)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ManifestValidationError("not canonical JSON: %s" % exc)
    if again != data:
        raise ManifestValidationError("not canonical JSON: bytes differ from canonical form")
    return obj


def _schema(cond, what):
    if not cond:
        raise ManifestValidationError("schema: %s" % what)


def _keys(obj, keys, what):
    _schema(type(obj) is dict and set(obj) == set(keys), "%s must have exactly keys %s"
            % (what, sorted(keys)))


def _is_str(v):
    return type(v) is str


def _is_opt_str(v):
    return v is None or type(v) is str


def _check_schema(m):
    _schema(type(m) is dict, "manifest must be an object")
    real = m.get("schema_version") == MANIFEST_SCHEMA_VERSION_REAL
    top = ("schema_version", "algorithm_version", "synthetic", "seed", "dataset",
           "stratum_policy", "records", "partitions", "strata", "ordering", "notes")
    _keys(m, top + (("source",) if real else ()), "manifest")
    _schema(m["schema_version"] in (MANIFEST_SCHEMA_VERSION, MANIFEST_SCHEMA_VERSION_REAL),
            "unsupported schema_version")
    _schema(m["algorithm_version"] == SPLITS_ALGORITHM_VERSION, "unsupported algorithm_version")
    if real:
        _schema(m["synthetic"] is False, "synthetic must be false in schema version 2")
        try:
            check_source(m["source"])
        except SplitError as exc:
            raise ManifestValidationError("schema: %s" % exc)
    else:
        _schema(m["synthetic"] is True, "synthetic must be true in schema version 1")
    _schema(type(m["seed"]) is int and m["seed"] == PROTOCOL_SEED, "seed must be 42")
    d = m["dataset"]
    _keys(d, ("version", "source_fingerprint_sha256", "audit_schema_version", "audit_verified",
              "audit_digest_sha256"), "dataset")
    _schema(_is_str(d["version"]), "dataset.version must be a string")
    _schema(_is_str(d["source_fingerprint_sha256"]), "source fingerprint must be a string")
    _schema(d["audit_schema_version"] == AUDIT_SCHEMA_VERSION, "unsupported audit_schema_version")
    _schema(d["audit_verified"] is True, "audit_verified must be true")
    _schema(_is_str(d["audit_digest_sha256"]) and _HEX64_RE.match(d["audit_digest_sha256"]),
            "audit_digest_sha256 must be 64 lowercase hex digits")
    p = m["stratum_policy"]
    _keys(p, ("version", "status", "rounding_mm", "rounding_mode", "min_stratum_size",
              "pooled_name", "use_through_plane"), "stratum_policy")
    _schema(p["version"] == STRATUM_POLICY_VERSION, "unsupported stratum policy version")
    _schema(p["status"] == STRATUM_POLICY_STATUS, "stratum policy status changed")
    _schema(p["use_through_plane"] is False, "use_through_plane must be false")
    _schema(type(m["records"]) is list, "records must be a list")
    for r in m["records"]:
        _keys(r, ("case_id", "patient_id", "duplicate_group", "status", "canonical_case_id",
                  "in_plane_spacing_mm", "stratum"), "record")
        _schema(_is_str(r["case_id"]) and _is_str(r["status"]), "record field types")
        _schema(all(_is_opt_str(r[k]) for k in ("patient_id", "duplicate_group",
                                                 "canonical_case_id", "stratum")),
                "record field types")
        sp = r["in_plane_spacing_mm"]
        _schema(type(sp) is list and len(sp) == 2 and all(_is_str(v) for v in sp),
                "in_plane_spacing_mm must be two strings")
    parts = m["partitions"]
    _keys(parts, PARTITION_NAMES, "partitions")
    for name in PARTITION_NAMES:
        _schema(type(parts[name]) is list and all(_is_str(c) for c in parts[name]),
                "partition %s must be a list of strings" % name)
    _schema(type(m["strata"]) is list, "strata must be a list")
    for row in m["strata"]:
        _keys(row, ("stratum", "n", "pooled", "below_min_size", "source_strata")
              + PARTITION_NAMES, "stratum row")
        _schema(_is_str(row["stratum"]) and type(row["pooled"]) is bool
                and type(row["below_min_size"]) is bool, "stratum row types")
        _schema(type(row["source_strata"]) is list and all(_is_str(s) for s in row["source_strata"]),
                "source_strata must be a list of strings")
        _schema(all(type(row[k]) is int for k in ("n",) + PARTITION_NAMES),
                "stratum counts must be ints")
    _schema(m["ordering"] == ORDERING_NOTE, "ordering note changed")
    _schema(m["notes"] == dict(NOTES_REAL if real else NOTES), "notes changed")


def _check_partitions(m, audit, strata):
    """Partition invariants checked directly, independent of the allocator."""
    def bad(what):
        raise ManifestValidationError("partition invariant: %s" % what)

    parts = {k: list(v) for k, v in m["partitions"].items()}
    for name, members in parts.items():
        if members != sorted(members) or len(set(members)) != len(members):
            bad("%s must be sorted and duplicate-free" % name)
        if len(members) != PARTITION_SIZES[name]:
            bad("%s must have %d cases, has %d" % (name, PARTITION_SIZES[name], len(members)))
    by_id = {r.case_id: r for r in audit.records}
    canonical = {r.case_id for r in audit.records if r.status == "canonical"}
    for name, members in parts.items():
        for c in members:
            if c not in by_id:
                bad("%s holds unknown case %s" % (name, c))
            if c not in canonical:
                bad("%s holds excluded alias %s" % (name, c))
    test, dev = set(parts["test52"]), set(parts["development50"])
    val, t40 = set(parts["validation10"]), set(parts["train40"])
    t30, t20, sel = set(parts["train30"]), set(parts["train20"]), set(parts["selection30"])
    if test & dev or test | dev != canonical:
        bad("test52 and development50 must partition the canonical cases")
    if val & t40 or val | t40 != dev:
        bad("validation10 and train40 must partition development50")
    if not t20 <= t30 <= t40:
        bad("train20 within train30 within train40 is violated")
    if sel != val | (t40 - t20):
        bad("selection30 must equal validation10 plus train40 minus train20")
    if sel & t20 or sel & test:
        bad("selection30 overlaps train20 or test52")
    # Leakage through identities: map every record (aliases included) to its
    # canonical case, then require patients and groups not to cross partitions.
    def canon_of(r):
        return r.case_id if r.status == "canonical" else r.canonical_case_id
    owner = {}
    for name, members in (("test52", test), ("validation10", val), ("train40", t40)):
        for c in members:
            owner[c] = name
    patient_home, group_home = {}, {}
    for r in audit.records:
        home = owner[canon_of(r)]
        for table, key, what in ((patient_home, r.patient_id, "patient"),
                                 (group_home, r.duplicate_group, "duplicate group")):
            if key is None:
                continue
            if table.setdefault(key, home) != home:
                bad("a %s crosses %s and %s" % (what, table[key], home))
    rows = {row["stratum"]: row for row in m["strata"]}
    expected = {}
    for c, s in strata.items():
        expected.setdefault(s, set()).add(c)
    if set(rows) != set(expected):
        bad("strata table does not match the records")
    for s, members in expected.items():
        row = rows[s]
        if row["n"] != len(members):
            bad("stratum %s count is wrong" % s)
        for name in PARTITION_NAMES:
            if row[name] != len(members & set(parts[name])):
                bad("stratum %s count for %s is wrong" % (s, name))


def validate_split_manifest(manifest_bytes, sidecar_bytes):
    """Strictly validate a manifest pair; return the replayed SplitResult.

    Layers: size and sidecar integrity; canonical strict JSON; schema; the
    audit digest recomputed from the embedded audit; audit invariants;
    partition invariants; finally an exact algorithm replay. This proves
    internal consistency only: whoever rewrites the audit, its digest and the
    sidecar consistently is not detected (no provenance authentication).
    """
    if type(manifest_bytes) is not bytes or type(sidecar_bytes) is not bytes:
        raise ManifestValidationError("manifest and sidecar must be bytes")
    if len(manifest_bytes) > MAX_MANIFEST_BYTES:
        raise ManifestValidationError("manifest exceeds %d bytes" % MAX_MANIFEST_BYTES)
    mt = _SIDECAR_RE.match(sidecar_bytes)
    if not mt:
        raise ManifestValidationError("sidecar: must be exactly '<64 hex>  %s\\n'" % MANIFEST_NAME)
    if hashlib.sha256(manifest_bytes).hexdigest().encode("ascii") != mt.group(1):
        raise ManifestValidationError("sidecar: digest does not match the manifest")
    m = _strict_parse(manifest_bytes)
    _check_schema(m)

    d = m["dataset"]
    plain = [{k: v for k, v in r.items() if k != "stratum"} for r in m["records"]]
    recomputed = hashlib.sha256(canonical_json_bytes(_audit_object(
        d["version"], d["source_fingerprint_sha256"], plain))).hexdigest()
    if recomputed != d["audit_digest_sha256"]:
        raise ManifestValidationError("audit digest: does not match the embedded audit")

    if [r["case_id"] for r in m["records"]] != sorted(r["case_id"] for r in m["records"]):
        raise ManifestValidationError("audit invariant: records must be sorted by case_id")
    try:
        audit = SplitAudit(
            dataset_version=d["version"], source_fingerprint_sha256=d["source_fingerprint_sha256"],
            audit_verified=True,
            records=tuple(CaseRecord(
                case_id=r["case_id"], patient_id=r["patient_id"],
                duplicate_group=r["duplicate_group"], status=r["status"],
                canonical_case_id=r["canonical_case_id"],
                in_plane_spacing_mm=tuple(r["in_plane_spacing_mm"])) for r in m["records"]))
        p = m["stratum_policy"]
        policy = StratumPolicy(rounding_mm=p["rounding_mm"], rounding_mode=p["rounding_mode"],
                               min_stratum_size=p["min_stratum_size"],
                               pooled_name=p["pooled_name"], use_through_plane=False)
    except IdentityConflictError as exc:
        raise ManifestValidationError("audit invariant (identity conflict): %s" % exc)
    except SplitError as exc:
        raise ManifestValidationError("audit invariant: %s" % exc)

    strata, _ = assign_strata(audit.canonical_records(), policy)
    for r in m["records"]:
        if r["stratum"] != strata.get(r["case_id"]):
            raise ManifestValidationError("partition invariant: stratum of %s is wrong"
                                          % r["case_id"])
    _check_partitions(m, audit, strata)

    result = make_splits(audit, seed=m["seed"], policy=policy, source=m.get("source"))
    if result.manifest_bytes() != manifest_bytes:
        raise ManifestValidationError("replay: the algorithm does not reproduce this manifest")
    return result


# --------------------------------------------------------------------------
# Publication of the pair as one directory (POSIX, local filesystem)
# --------------------------------------------------------------------------

# Indirection points so tests can inject failures.
_fsync = os.fsync
_write = os.write
_symlink = os.symlink
_lstat = os.lstat
_readlink = os.readlink

_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def _inside_git_tree(path):
    cur = os.path.realpath(path)
    while True:
        if os.path.lexists(os.path.join(cur, ".git")):
            return True
        parent = os.path.dirname(cur)
        if parent == cur:
            return False
        cur = parent


def _normalized_parent(parent):
    """True when parent is a str path in normal form.

    A trailing slash, an empty, '.' or '..' component would let a symlinked
    final component resolve as a directory, so such spellings are refused
    rather than normalized. Only the final component is checked for being a
    symlink; ancestor directories are trusted (local temp directories).
    """
    return type(parent) is str and parent != "" and os.path.normpath(parent) == parent and \
        ".." not in parent.split("/") and (parent == "/" or parent.split("/")[-1] not in
                                          ("", ".", ".."))


def _check_destination(parent, name):
    if type(parent) is not str or type(name) is not str:
        raise ManifestWriteError("parent and name must be str paths")
    if not _normalized_parent(parent):
        raise ManifestWriteError("parent must be a normalized path (no trailing slash, '.' or "
                                 "'..' components)")
    if not _ID_RE.match(name):
        raise ManifestWriteError("name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
    try:
        st = os.lstat(parent)
    except OSError:
        raise ManifestWriteError("parent directory does not exist")
    if not stat.S_ISDIR(st.st_mode):
        raise ManifestWriteError("parent must be a real directory, not a symlink or file")


def _write_file(dir_path, name, data):
    fd = os.open(os.path.join(dir_path, name),
                 os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC, 0o600)
    try:
        view = memoryview(data)
        while view:
            n = _write(fd, view)
            if n <= 0:
                raise OSError(errno.EIO, "short write")
            view = view[n:]
        _fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | _O_DIRECTORY | _O_CLOEXEC)
    try:
        _fsync(fd)
    finally:
        os.close(fd)


def publish_split_manifest(parent, name, result):
    """Publish result as parent/name -> a complete staging directory.

    The pair is written and fsynced inside a private staging directory, then
    made visible by one no-clobber symlink. Readers see nothing or a complete
    pair. This is atomic name visibility on a local POSIX filesystem, not
    immutability or access control. Returns the final path.
    """
    if type(result) is not SplitResult:
        raise ManifestWriteError("result must be a SplitResult")
    _check_destination(parent, name)
    if _inside_git_tree(parent):
        raise ManifestWriteError("refusing to publish inside a Git work tree")
    final = os.path.join(parent, name)
    if os.path.lexists(final):
        raise ManifestExistsError("destination name already exists; nothing was written")
    manifest = result.manifest_bytes()
    sidecar = result.sidecar_bytes()
    validate_split_manifest(manifest, sidecar)

    staging = tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=parent)
    base = os.path.basename(staging)
    created = []

    def cleanup():
        for fname in created:
            try:
                os.unlink(os.path.join(staging, fname))
            except FileNotFoundError:
                pass
        os.rmdir(staging)

    try:
        for fname, data in ((MANIFEST_NAME, manifest), (SIDECAR_NAME, sidecar)):
            created.append(fname)
            _write_file(staging, fname, data)
        _fsync_dir(staging)
    except BaseException as exc:
        cleanup()   # before the commit: nothing is visible, remove only our own files
        if isinstance(exc, OSError):
            raise ManifestWriteError("publication failed: %s" % exc.strerror)
        raise

    try:
        _symlink(base, final)
    except BaseException as exc:
        # The commit outcome is decided by what the name now points at, not
        # by the exception: the symlink may exist even though the call raised.
        state = _commit_state(final, base)
        if state == "not_ours":
            cleanup()   # not ours: the staging directory was never visible
        if isinstance(exc, OSError):
            if state == "ours":
                raise ManifestWriteError("the commit reported an error but the pair is published "
                                         "and complete; durability is not confirmed")
            if state == "unknown":
                raise ManifestWriteError("publication outcome unknown; the staging directory %s "
                                         "is kept for operator inspection and may already be "
                                         "published" % base)
            if isinstance(exc, FileExistsError):
                raise ManifestExistsError("destination name already exists; nothing was written")
            raise ManifestWriteError("publication failed: %s" % exc.strerror)
        raise   # interrupts propagate; a published pair is never removed
    try:
        _fsync_dir(parent)
    except OSError as exc:
        raise ManifestWriteError("published, but the parent directory fsync failed (%s); "
                                 "durability is not confirmed" % exc.strerror)
    return final


def _commit_state(final, base):
    """Classify the final name after a commit attempt.

    "not_ours" only when the name is positively absent (FileNotFoundError) or
    positively something else; "ours" only when it is a symlink whose target
    is base; any other inspection error is "unknown" (keep the staging
    directory, which may already be referenced).
    """
    try:
        st = _lstat(final)
    except FileNotFoundError:
        return "not_ours"
    except OSError:
        return "unknown"
    if not stat.S_ISLNK(st.st_mode):
        return "not_ours"
    try:
        target = _readlink(final)
    except OSError:
        return "unknown"
    return "ours" if target == base else "not_ours"


def _read_bounded(dir_fd, fname, limit):
    try:
        fd = os.open(fname, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC, dir_fd=dir_fd)
    except OSError:
        raise ManifestNotReadyError("%s is missing or not a regular file" % fname)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ManifestNotReadyError("%s is not a regular file" % fname)
        if st.st_size > limit:
            raise ManifestValidationError("%s exceeds %d bytes" % (fname, limit))
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ManifestValidationError("%s exceeds %d bytes" % (fname, limit))
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_split_manifest(parent, name):
    """Read and strictly validate a published pair; fail closed otherwise.

    parent must be a real directory, name a symlink to a sibling staging
    directory holding exactly the two regular files. Lookups are relative to
    directory file descriptors with no-follow flags.
    """
    if not _normalized_parent(parent) or type(name) is not str or not _ID_RE.match(name):
        raise ManifestNotReadyError("invalid parent or name")
    try:
        dfd = os.open(parent, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    except OSError:
        raise ManifestNotReadyError("parent is missing or not a real directory")
    try:
        try:
            st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
        except FileNotFoundError:
            raise ManifestNotReadyError("no published manifest under this name")
        if not stat.S_ISLNK(st.st_mode):
            raise ManifestNotReadyError("published name must be a symlink to a staging directory")
        target = os.readlink(name, dir_fd=dfd)
        if not _STAGING_RE.match(target):
            raise ManifestNotReadyError("symlink target is not a sibling staging directory")
        try:
            tfd = os.open(target, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                          dir_fd=dfd)
        except OSError:
            raise ManifestNotReadyError("staging directory is missing or not a real directory")
        try:
            if sorted(os.listdir(tfd)) != sorted([MANIFEST_NAME, SIDECAR_NAME]):
                raise ManifestNotReadyError("staging directory must hold exactly %s and %s"
                                            % (MANIFEST_NAME, SIDECAR_NAME))
            manifest = _read_bounded(tfd, MANIFEST_NAME, MAX_MANIFEST_BYTES)
            sidecar = _read_bounded(tfd, SIDECAR_NAME, 4096)
        finally:
            os.close(tfd)
    finally:
        os.close(dfd)
    return validate_split_manifest(manifest, sidecar)


# --------------------------------------------------------------------------
# Synthetic adapter (P1 cohorts)
# --------------------------------------------------------------------------

def synthetic_audit_from_cohort(cases, dataset_version, source_fingerprint_sha256):
    """Build a SplitAudit from a clean P1 synthetic cohort.

    Reads P1's spacing_group "a.bbxc.ddxe.ff" as synthetic declared metadata
    and takes the first two tokens as the in-plane pair by P1 fixture
    convention only (not a clinical header). Every record is canonical.
    Duplicate groups, unknown and repeated patients are rejected.
    """
    from bowelnca.synthetic import SyntheticCase   # lazy: keeps this module NumPy-free

    if type(cases) not in (tuple, list):
        raise AuditValidationError("cases must be a tuple or list of SyntheticCase")
    groups = {}
    records = []
    for c in cases:
        if type(c) is not SyntheticCase:
            raise AuditValidationError("cases must be SyntheticCase instances")
        sg = c.spacing_group
        mt = _P1_SPACING_RE.match(sg) if type(sg) is str else None
        if not mt:
            raise AuditValidationError("spacing_group of %s does not match the P1 grammar"
                                       % c.case_id)
        if c.duplicate_group is not None:
            groups.setdefault(c.duplicate_group, []).append(c)
        records.append((c, (mt.group(1), mt.group(2))))
    for g in sorted(groups):
        members = groups[g]
        ids = ", ".join(sorted(m.case_id for m in members))
        if len({m.patient_id for m in members}) != 1 or any(m.patient_id is None for m in members):
            raise IdentityConflictError(
                "duplicate group %s spans different or unknown patient identities (%s); "
                "reconcile in the Stage 2 audit before P7" % (g, ids))
        raise AuditValidationError("duplicate group %s is unresolved; the synthetic adapter "
                                   "does not choose canonical scans" % g)
    return SplitAudit(
        dataset_version=dataset_version, source_fingerprint_sha256=source_fingerprint_sha256,
        audit_verified=True,
        records=tuple(CaseRecord(case_id=c.case_id, patient_id=c.patient_id,
                                 duplicate_group=None, status="canonical",
                                 canonical_case_id=None, in_plane_spacing_mm=sp)
                      for c, sp in records))


__all__ = [
    "AUDIT_SCHEMA_VERSION", "MANIFEST_NAME", "MANIFEST_SCHEMA_VERSION", "MAX_JSON_DEPTH",
    "MAX_JSON_INT_DIGITS", "MAX_MANIFEST_BYTES",
    "NOTES", "N_CANONICAL", "ORDERING_NOTE", "PARTITION_NAMES", "PARTITION_SIZES",
    "PROTOCOL_SEED", "SIDECAR_NAME", "SPLITS_ALGORITHM_VERSION", "STAGING_PREFIX",
    "STRATUM_POLICY_STATUS", "STRATUM_POLICY_VERSION",
    "AllocationError", "AuditValidationError", "CaseRecord", "CohortSizeError",
    "IdentityConflictError", "ManifestExistsError", "ManifestNotReadyError",
    "ManifestValidationError", "ManifestWriteError", "PolicyError", "SplitAudit", "SplitError",
    "SplitResult", "StratumPolicy",
    "allocate_level", "assign_strata", "audit_canonical_bytes", "audit_digest",
    "canonical_json_bytes", "hamilton_quotas", "make_splits", "publish_split_manifest",
    "rank_key", "read_split_manifest", "stratum_rank_key", "synthetic_audit_from_cohort",
    "validate_split_manifest",
]
