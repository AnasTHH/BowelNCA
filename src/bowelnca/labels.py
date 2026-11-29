"""Validated source-label mapping (D19 package P2).

Synthetic development package: no I/O, no real-data loader, no dependency
beyond NumPy. See docs/LABEL_MAPPING.md for the contract, which follows
plan v1.2 section 3.1:

* Source labels are the integers 0 to 10. The target is source label 3,
  jejunum-ileum (small intestine excluding duodenum). It is class 1 in
  every mapping and the only scored class.
* Binary mapping (Arms A and B): source 3 -> 1, every other valid source
  label (including 2, duodenum) -> 0.
* Arm D mapping: 0 -> 0 background; 3 -> 1 jejunum-ileum; 4 to 10 -> 2
  lower-GI context (including appendix and rectum); 1 and 2 -> 3 upper-GI
  context (stomach and duodenum). Auxiliary classes are not clinical
  targets.
* Fail closed: the whole input is validated before anything is mapped.
  Anything that is not a non-empty plain ``numpy.ndarray`` of an integer
  dtype, or that holds a value outside 0 to 10, is rejected. Nothing is
  clipped, truncated, rounded or silently turned into background. Floating
  point label volumes (common in NIfTI files) must be converted explicitly
  and checked by the caller before they reach this module.
* The input is never modified. The output is a new, writeable, C-ordered
  ``uint8`` array of the same shape that shares no memory with the input.
"""

import types

import numpy as np

LABEL_MAPPING_VERSION = "bowelnca.labels/1.0.0"

#: Valid source labels, in order.
SOURCE_LABELS = tuple(range(11))

#: The single scored target source label (jejunum-ileum, excluding duodenum).
TARGET_SOURCE_LABEL = 3

#: Output class of the target in both mappings.
TARGET_CLASS = 1

#: Arm D class names.
ARM_D_CLASS_NAMES = types.MappingProxyType({
    0: "background",
    1: "jejunum-ileum (excluding duodenum)",
    2: "lower-GI context",
    3: "upper-GI context",
})

#: Binary class names (Arms A and B).
BINARY_CLASS_NAMES = types.MappingProxyType({
    0: "background (all other source labels, including duodenum)",
    1: "jejunum-ileum (excluding duodenum)",
})

#: source label -> binary class (Arms A and B).
BINARY_TABLE = types.MappingProxyType({s: (1 if s == TARGET_SOURCE_LABEL else 0) for s in SOURCE_LABELS})


def _arm_d_class(source):
    if source == 0:
        return 0
    if source == TARGET_SOURCE_LABEL:
        return 1
    if 4 <= source <= 10:
        return 2
    return 3  # 1 stomach, 2 duodenum


#: source label -> Arm D class.
ARM_D_TABLE = types.MappingProxyType({s: _arm_d_class(s) for s in SOURCE_LABELS})


def _lookup(table):
    lut = np.array([table[s] for s in SOURCE_LABELS], dtype=np.uint8)
    lut.setflags(write=False)
    return lut


_BINARY_LUT = _lookup(BINARY_TABLE)
_ARM_D_LUT = _lookup(ARM_D_TABLE)

#: Accepted input dtype kinds: signed and unsigned integers (any byte order).
#: Booleans, floats, complex numbers, objects, strings and structured dtypes
#: are rejected.
_INTEGER_KINDS = ("i", "u")


class LabelMappingError(ValueError):
    """Base class: the input cannot be mapped."""


class InvalidLabelArrayError(LabelMappingError, TypeError):
    """The input is not a non-empty integer ``numpy.ndarray``."""


class UnexpectedLabelError(LabelMappingError):
    """The input holds a value that is not a valid source label (0 to 10)."""

    def __init__(self, message, unexpected):
        super().__init__(message)
        #: Sorted unexpected values found (at most 16), as Python ints.
        self.unexpected = tuple(unexpected)


def validate_source_labels(labels):
    """Check a complete source-label array; raise if any part is invalid.

    Returns None. Raises ``InvalidLabelArrayError`` for a wrong type, dtype
    or an empty or zero-dimensional array, and ``UnexpectedLabelError`` if
    any value lies outside 0 to 10. The input is not modified.
    """
    if type(labels) is not np.ndarray:  # subclasses (masked arrays, matrix) rejected
        raise InvalidLabelArrayError(
            "source labels must be a plain numpy.ndarray, got %s" % type(labels).__name__)
    dtype = labels.dtype
    if dtype.kind not in _INTEGER_KINDS or dtype.fields is not None or dtype.subdtype is not None:
        raise InvalidLabelArrayError(
            "source labels must have an integer dtype, got %s; convert and check "
            "floating-point or boolean label volumes explicitly before mapping" % dtype)
    if labels.ndim == 0:
        raise InvalidLabelArrayError("source labels must have at least one dimension")
    if labels.size == 0:
        raise InvalidLabelArrayError("source labels must not be empty (shape %s)" % (labels.shape,))
    lo = int(labels.min())
    hi = int(labels.max())
    if lo < SOURCE_LABELS[0] or hi > SOURCE_LABELS[-1]:
        bad = np.unique(labels[(labels < SOURCE_LABELS[0]) | (labels > SOURCE_LABELS[-1])])
        found = [int(v) for v in bad[:16]]
        raise UnexpectedLabelError(
            "unexpected source label value(s) %s (%d distinct); valid source labels are "
            "%d to %d" % (found, bad.size, SOURCE_LABELS[0], SOURCE_LABELS[-1]),
            found)


def _apply(lut, labels):
    validate_source_labels(labels)
    # Validated values lie in 0..10, so the cast to uint8 is exact. astype
    # always copies here, and indexing returns a new C-ordered array.
    index = labels.astype(np.uint8, order="C", copy=True)
    return lut[index]


def map_binary(labels):
    """Binary map for Arms A and B: source 3 -> 1, other valid labels -> 0."""
    return _apply(_BINARY_LUT, labels)


def map_arm_d(labels):
    """Arm D map: 0 -> 0, 3 -> 1, 4 to 10 -> 2, 1 and 2 -> 3."""
    return _apply(_ARM_D_LUT, labels)


def target_mask(labels):
    """Boolean mask of the scored target (source label 3), after validation."""
    validate_source_labels(labels)
    return np.equal(labels, TARGET_SOURCE_LABEL, order="C")


__all__ = [
    "ARM_D_CLASS_NAMES", "ARM_D_TABLE", "BINARY_CLASS_NAMES", "BINARY_TABLE",
    "InvalidLabelArrayError", "LABEL_MAPPING_VERSION", "LabelMappingError",
    "SOURCE_LABELS", "TARGET_CLASS", "TARGET_SOURCE_LABEL",
    "UnexpectedLabelError", "map_arm_d", "map_binary", "target_mask",
    "validate_source_labels",
]
