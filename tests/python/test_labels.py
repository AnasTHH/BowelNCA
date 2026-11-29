"""Acceptance tests for bowelnca.labels (D19 package P2, issue #10).

Synthetic data only: inputs are P1 synthetic presets or small in-memory
arrays. Nothing is written to disk.
"""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bowelnca import labels as lab
from bowelnca import synthetic as syn

# Expected mappings, written out by hand from plan v1.2 section 3.1 and
# issue #10 (not derived from the module's own tables).
EXPECTED_BINARY = {0: 0, 1: 0, 2: 0, 3: 1, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0}
EXPECTED_ARM_D = {0: 0, 1: 3, 2: 3, 3: 1, 4: 2, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2, 10: 2}

INTEGER_DTYPES = [np.uint8, np.uint16, np.uint32, np.uint64,
                  np.int8, np.int16, np.int32, np.int64]
BYTE_ORDERS = ["<", ">"]
MAPPERS = [lab.map_binary, lab.map_arm_d]
EXPECTED = {lab.map_binary: EXPECTED_BINARY, lab.map_arm_d: EXPECTED_ARM_D}
VALID_PRESETS = [n for n in syn.PRESET_NAMES if n != "unexpected_label"]


def reference(mapping, arr):
    """Element-by-element pure-Python reference mapping."""
    flat = [mapping[int(v)] for v in np.asarray(arr).ravel(order="C")]
    return np.array(flat, dtype=np.uint8).reshape(np.shape(arr))


# --------------------------------------------------------------------------
# 1. The mapping tables
# --------------------------------------------------------------------------

def test_source_label_contract():
    assert lab.SOURCE_LABELS == tuple(range(11))
    assert lab.TARGET_SOURCE_LABEL == 3
    assert lab.TARGET_CLASS == 1
    assert lab.LABEL_MAPPING_VERSION == "bowelnca.labels/1.0.0"


def test_tables_match_the_plan_exactly():
    assert dict(lab.BINARY_TABLE) == EXPECTED_BINARY
    assert dict(lab.ARM_D_TABLE) == EXPECTED_ARM_D


@pytest.mark.parametrize("source", range(11))
@pytest.mark.parametrize("mapper", MAPPERS, ids=["binary", "arm_d"])
def test_every_valid_source_label(mapper, source):
    out = mapper(np.array([source], dtype=np.uint8))
    assert out.tolist() == [EXPECTED[mapper][source]]


def test_duodenum_is_excluded_from_the_target():
    duodenum = np.array([2], dtype=np.uint8)
    assert lab.map_binary(duodenum).tolist() == [0]
    assert lab.map_arm_d(duodenum).tolist() == [3]  # upper-GI context, not target
    assert not lab.target_mask(duodenum).any()


def test_target_is_the_only_source_of_class_1_in_both_mappings():
    for table in (lab.BINARY_TABLE, lab.ARM_D_TABLE):
        assert [s for s, c in table.items() if c == lab.TARGET_CLASS] == [3]


def test_arm_d_classes_partition_the_source_labels():
    groups = {}
    for s, c in lab.ARM_D_TABLE.items():
        groups.setdefault(c, []).append(s)
    assert groups == {0: [0], 1: [3], 2: [4, 5, 6, 7, 8, 9, 10], 3: [1, 2]}
    assert set(lab.ARM_D_CLASS_NAMES) == set(groups)
    assert set(lab.BINARY_CLASS_NAMES) == {0, 1}


def test_tables_are_read_only():
    with pytest.raises(TypeError):
        lab.BINARY_TABLE[3] = 0
    with pytest.raises(TypeError):
        lab.ARM_D_TABLE[2] = 1


# --------------------------------------------------------------------------
# 2. Output contract: dtype, shape, layout, non-mutation, determinism
# --------------------------------------------------------------------------

@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize("mapper", MAPPERS, ids=["binary", "arm_d"])
def test_accepted_integer_dtypes(mapper, dtype, order):
    src = np.arange(33, dtype=dtype).reshape(3, 11) % 11
    src = src.astype(np.dtype(dtype).newbyteorder(order))
    before = src.copy()
    out = mapper(src)
    assert out.dtype == np.uint8
    assert out.shape == src.shape
    np.testing.assert_array_equal(out, reference(EXPECTED[mapper], before))
    np.testing.assert_array_equal(src, before)
    assert src.dtype == before.dtype


@pytest.mark.parametrize("mapper", MAPPERS, ids=["binary", "arm_d"])
def test_output_is_a_new_writeable_c_ordered_array(mapper):
    src = (np.arange(4 * 5 * 6).reshape(4, 5, 6) % 11).astype(np.int16)
    for view in (src, np.asfortranarray(src), src.transpose(2, 0, 1), src[::2, :, ::-1]):
        out = mapper(view)
        assert out.flags.c_contiguous and out.flags.writeable and out.flags.owndata
        assert not np.shares_memory(out, view)
        assert out.shape == view.shape
        np.testing.assert_array_equal(out, reference(EXPECTED[mapper], view))


@pytest.mark.parametrize("mapper", MAPPERS, ids=["binary", "arm_d"])
def test_read_only_input_is_accepted_and_unchanged(mapper):
    vol = syn.preset("all_source_labels", seed=0)
    assert not vol.labels.flags.writeable  # P1 volumes are read-only
    before = vol.labels.copy()
    out = mapper(vol.labels)
    np.testing.assert_array_equal(vol.labels, before)
    out[...] = 0  # the output is the caller's to modify
    np.testing.assert_array_equal(vol.labels, before)


@pytest.mark.parametrize("mapper", MAPPERS, ids=["binary", "arm_d"])
def test_deterministic(mapper):
    src = syn.preset("tube_blob_ras", seed=0).labels
    first = mapper(src)
    for _ in range(3):
        np.testing.assert_array_equal(mapper(src), first)


@pytest.mark.parametrize("shape", [(1,), (7,), (3, 4), (2, 3, 4), (1, 1, 1), (2, 1, 3, 2)])
def test_any_non_empty_dimensionality(shape):
    src = (np.arange(int(np.prod(shape))) % 11).astype(np.uint8).reshape(shape)
    assert lab.map_binary(src).shape == shape
    assert lab.map_arm_d(src).shape == shape


# --------------------------------------------------------------------------
# 3. P1 synthetic presets
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", VALID_PRESETS)
def test_valid_presets_map_and_target_equals_source_3(name):
    vol = syn.preset(name, seed=0)
    src = vol.labels
    binary = lab.map_binary(src)
    arm_d = lab.map_arm_d(src)
    target = src == 3
    np.testing.assert_array_equal(binary == 1, target)
    np.testing.assert_array_equal(arm_d == 1, target)
    np.testing.assert_array_equal(lab.target_mask(src), target)
    np.testing.assert_array_equal(binary, reference(EXPECTED_BINARY, src))
    np.testing.assert_array_equal(arm_d, reference(EXPECTED_ARM_D, src))
    assert set(np.unique(binary).tolist()) <= {0, 1}
    assert set(np.unique(arm_d).tolist()) <= {0, 1, 2, 3}


def test_all_source_labels_preset_reaches_every_class():
    src = syn.preset("all_source_labels", seed=0).labels
    assert set(np.unique(src).tolist()) == set(range(11))
    assert set(np.unique(lab.map_binary(src)).tolist()) == {0, 1}
    assert set(np.unique(lab.map_arm_d(src)).tolist()) == {0, 1, 2, 3}
    # Duodenum (2) shares a face with the target (3) in this preset.
    assert not np.any(lab.map_binary(src)[src == 2])
    assert np.all(lab.map_arm_d(src)[src == 2] == 3)


def test_empty_target_preset_has_no_target_class():
    src = syn.preset("empty_target", seed=0).labels
    assert not np.any(src == 3)
    assert not np.any(lab.map_binary(src))
    assert not np.any(lab.map_arm_d(src) == 1)
    assert not lab.target_mask(src).any()


@pytest.mark.parametrize("fn", [lab.map_binary, lab.map_arm_d, lab.target_mask,
                                lab.validate_source_labels])
def test_unexpected_label_preset_is_rejected(fn):
    src = syn.preset("unexpected_label", seed=0).labels
    before = src.copy()
    with pytest.raises(lab.UnexpectedLabelError) as info:
        fn(src)
    assert info.value.unexpected == (11,)
    assert "11" in str(info.value)
    np.testing.assert_array_equal(src, before)


# --------------------------------------------------------------------------
# 4. Edge cases: all background, target only, mixed
# --------------------------------------------------------------------------

def test_all_background_volume():
    src = np.zeros((4, 5, 6), dtype=np.uint8)
    assert not lab.map_binary(src).any()
    assert not lab.map_arm_d(src).any()
    assert not lab.target_mask(src).any()


def test_target_only_volume():
    src = np.full((3, 3, 3), 3, dtype=np.int32)
    assert lab.map_binary(src).all()
    assert (lab.map_arm_d(src) == 1).all()
    assert lab.target_mask(src).all()


def test_mixed_labels_random_volume():
    rng = np.random.default_rng(20261129)
    src = rng.integers(0, 11, size=(9, 8, 7), dtype=np.int64)
    np.testing.assert_array_equal(lab.map_binary(src), reference(EXPECTED_BINARY, src))
    np.testing.assert_array_equal(lab.map_arm_d(src), reference(EXPECTED_ARM_D, src))
    np.testing.assert_array_equal(lab.target_mask(src), src == 3)


@given(st.lists(st.integers(0, 10), min_size=1, max_size=200),
       st.sampled_from(INTEGER_DTYPES), st.sampled_from(BYTE_ORDERS))
def test_property_mapping_equals_reference(values, dtype, order):
    src = np.array(values, dtype=np.dtype(dtype).newbyteorder(order))
    before = src.copy()
    for mapper in MAPPERS:
        np.testing.assert_array_equal(mapper(src), reference(EXPECTED[mapper], values))
        np.testing.assert_array_equal(mapper(src) == 1, src == 3)
    np.testing.assert_array_equal(src, before)


@given(st.lists(st.integers(0, 10), min_size=1, max_size=50),
       st.one_of(st.integers(-(2 ** 63), -1), st.integers(11, 2 ** 63 - 1)))
def test_property_one_bad_value_rejects_the_whole_array(values, bad):
    for position in (0, len(values) // 2, len(values)):
        src = np.array(values[:position] + [bad] + values[position:], dtype=np.int64)
        for fn in (lab.map_binary, lab.map_arm_d, lab.target_mask):
            with pytest.raises(lab.UnexpectedLabelError) as info:
                fn(src)
            assert info.value.unexpected == (bad,)


# --------------------------------------------------------------------------
# 5. Invalid values and types are rejected, never coerced
# --------------------------------------------------------------------------

@pytest.mark.parametrize("values,dtype,unexpected", [
    ([0, 3, -1], np.int8, (-1,)),
    ([0, 3, -128], np.int8, (-128,)),
    ([3, 11], np.uint8, (11,)),
    ([3, 255], np.uint8, (255,)),
    ([12, 11, 3, 11], np.int16, (11, 12)),
    ([3, 2 ** 63], np.uint64, (2 ** 63,)),
    ([3, 2 ** 64 - 1], np.uint64, (2 ** 64 - 1,)),
    ([3, -(2 ** 63)], np.int64, (-(2 ** 63),)),
    ([3, 2 ** 31 - 1, -(2 ** 31)], np.int32, (-(2 ** 31), 2 ** 31 - 1)),
    ([3, 256], np.uint16, (256,)),
    ([3, 267], np.uint16, (267,)),  # 267 % 256 == 11; 259 % 256 == 3 below
    ([259], np.uint16, (259,)),
])
def test_out_of_range_values_rejected(values, dtype, unexpected):
    src = np.array(values, dtype=dtype)
    before = src.copy()
    for fn in (lab.map_binary, lab.map_arm_d, lab.target_mask, lab.validate_source_labels):
        with pytest.raises(lab.UnexpectedLabelError) as info:
            fn(src)
        assert info.value.unexpected == unexpected
        assert isinstance(info.value, ValueError)
    np.testing.assert_array_equal(src, before)


def test_many_unexpected_values_are_summarised():
    src = np.arange(11, 111, dtype=np.int32)
    with pytest.raises(lab.UnexpectedLabelError) as info:
        lab.map_binary(src)
    assert info.value.unexpected == tuple(range(11, 27))
    assert "100 distinct" in str(info.value)


class _Subclass(np.ndarray):
    """A plain ndarray subclass; subclasses are rejected like masked arrays."""


def _bad_inputs():
    return [
        ("float64 integral", np.array([0.0, 3.0])),
        ("float32 integral", np.array([3.0], dtype=np.float32)),
        ("float16", np.array([3.0], dtype=np.float16)),
        ("fractional", np.array([2.5, 3.0])),
        ("negative half", np.array([-0.5])),
        ("nan", np.array([3.0, np.nan])),
        ("inf", np.array([3.0, np.inf])),
        ("bool", np.array([True, False])),
        ("complex", np.array([3 + 0j])),
        ("object ints", np.array([3, 1], dtype=object)),
        ("unicode", np.array(["3"])),
        ("bytes", np.array([b"3"])),
        ("structured", np.zeros(2, dtype=[("a", np.uint8)])),
        ("datetime", np.array(["2026-01-01"], dtype="datetime64[D]")),
        ("timedelta", np.array([3], dtype="timedelta64[s]")),
        ("python list", [0, 3]),
        ("python tuple", (0, 3)),
        ("python int", 3),
        ("numpy scalar", np.uint8(3)),
        ("none", None),
        ("zero-dimensional", np.array(3, dtype=np.uint8)),
        ("empty 1-d", np.zeros((0,), dtype=np.uint8)),
        ("empty 3-d", np.zeros((4, 0, 2), dtype=np.int16)),
        ("masked array", np.ma.masked_array([3, 11], mask=[False, True], dtype=np.uint8)),
        ("ndarray subclass", np.array([3, 0], dtype=np.uint8).view(_Subclass)),
    ]


@pytest.mark.parametrize("what,value", _bad_inputs(), ids=[w for w, _ in _bad_inputs()])
@pytest.mark.parametrize("fn", [lab.map_binary, lab.map_arm_d, lab.target_mask,
                                lab.validate_source_labels],
                         ids=["binary", "arm_d", "target_mask", "validate"])
def test_invalid_types_rejected_without_coercion(fn, what, value):
    snapshot = value.copy() if isinstance(value, np.ndarray) else None
    with pytest.raises(lab.InvalidLabelArrayError):
        fn(value)
    if snapshot is not None:
        assert value.dtype == snapshot.dtype
        np.testing.assert_array_equal(value, snapshot)


def test_error_hierarchy():
    assert issubclass(lab.UnexpectedLabelError, lab.LabelMappingError)
    assert issubclass(lab.InvalidLabelArrayError, lab.LabelMappingError)
    assert issubclass(lab.LabelMappingError, ValueError)
    assert issubclass(lab.InvalidLabelArrayError, TypeError)
    assert not issubclass(lab.UnexpectedLabelError, TypeError)


def test_validate_returns_none_for_valid_input():
    assert lab.validate_source_labels(np.arange(11, dtype=np.uint8)) is None


def test_no_io_and_no_extra_dependencies():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(lab))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module.split(".")[0])
    assert imported == {"numpy", "types"}
    source = inspect.getsource(lab)
    for forbidden in ("open(", "np.load", "np.save", "nibabel", "os.", "pathlib"):
        assert forbidden not in source
