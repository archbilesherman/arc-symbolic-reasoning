import numpy as np
import pytest

from src.arc_symbolic.objects import ARCObject, extract_objects
from src.arc_symbolic.multicolor import (
    MultiColorObject,
    extract_multicolor_objects,
)
from src.arc_symbolic.symbolic.types import (
    SymbolicType,
    SymbolicValueError,
    is_compatible,
    is_valid_value,
    normalize_value,
)


T = SymbolicType


@pytest.mark.parametrize("symbolic_type", list(T))
def test_type_compatible_with_itself(symbolic_type):
    assert is_compatible(symbolic_type, symbolic_type)


@pytest.mark.parametrize(
    "actual, expected",
    [
        (T.INTEGER, T.COLOR),
        (T.COLOR, T.INTEGER),
        (T.BOOLEAN, T.INTEGER),
        (T.POSITION, T.VECTOR),
        (T.VECTOR, T.POSITION),
        (T.OBJECT, T.MULTICOLOR_OBJECT),
        (T.OBJECT_SET, T.MULTICOLOR_OBJECT_SET),
        (T.CELL, T.POSITION),
        (T.REGION, T.OBJECT_SET),
    ],
)
def test_distinct_semantic_types_are_incompatible(actual, expected):
    assert not is_compatible(actual, expected)


def test_invalid_type_compatibility():
    assert not is_compatible("integer", T.INTEGER)
    assert not is_compatible(T.INTEGER, None)


@pytest.mark.parametrize(
    "value, symbolic_type, expected",
    [
        (True, T.BOOLEAN, True),
        (False, T.BOOLEAN, False),
        (np.bool_(True), T.BOOLEAN, True),
        (5, T.INTEGER, 5),
        (-10, T.INTEGER, -10),
        (np.int64(7), T.INTEGER, 7),
        (0, T.COLOR, 0),
        (9, T.COLOR, 9),
        (np.int64(3), T.COLOR, 3),
        ((2, 4), T.POSITION, (2, 4)),
        ([2, 4], T.POSITION, (2, 4)),
        ((-2, 4), T.VECTOR, (-2, 4)),
        ([0, -3], T.VECTOR, (0, -3)),
        ((2, 4, 3), T.CELL, (2, 4, 3)),
        ([2, 4, 3], T.CELL, (2, 4, 3)),
        ([], T.REGION, frozenset()),
        (
            [(0, 1), (2, 3)],
            T.REGION,
            frozenset({(0, 1), (2, 3)}),
        ),
    ],
)
def test_valid_value_normalization(value, symbolic_type, expected):
    result = normalize_value(value, symbolic_type)

    assert result == expected
    assert type(result) is type(expected)
    assert is_valid_value(value, symbolic_type)


@pytest.mark.parametrize(
    "value, symbolic_type",
    [
        (1, T.BOOLEAN),
        ("True", T.BOOLEAN),
        (True, T.INTEGER),
        (np.bool_(False), T.INTEGER),
        (1.5, T.INTEGER),
        ("3", T.INTEGER),
        (-1, T.COLOR),
        (10, T.COLOR),
        (True, T.COLOR),
        (3.0, T.COLOR),
        ((-1, 2), T.POSITION),
        ((1, -2), T.POSITION),
        ((1,), T.POSITION),
        ((1, 2, 3), T.POSITION),
        ((1.5, 2), T.POSITION),
        ((True, 2), T.POSITION),
        ((0, 1.5), T.VECTOR),
        ((1,), T.VECTOR),
        ((0, 1, 10), T.CELL),
        ((-1, 0, 2), T.CELL),
        ((0, 1), T.CELL),
        ([(0, -1)], T.REGION),
        ([(0, 1, 2)], T.REGION),
        ("region", T.REGION),
        (None, T.OBJECT),
        (None, T.MULTICOLOR_OBJECT),
    ],
)
def test_invalid_runtime_values(value, symbolic_type):
    assert not is_valid_value(value, symbolic_type)

    with pytest.raises(SymbolicValueError):
        normalize_value(value, symbolic_type)


def test_invalid_symbolic_type():
    with pytest.raises(SymbolicValueError):
        normalize_value(3, "integer")


def test_region_removes_duplicate_positions():
    region = normalize_value(
        [(0, 1), (0, 1), (2, 3)],
        T.REGION,
    )

    assert region == frozenset({(0, 1), (2, 3)})


def test_region_isolated_from_original_collection():
    positions = [[0, 1], [2, 3]]

    region = normalize_value(positions, T.REGION)

    positions[0][0] = 10
    positions.append([4, 5])

    assert region == frozenset({(0, 1), (2, 3)})


@pytest.mark.parametrize(
    "grid",
    [
        [[0, 1], [2, 3]],
        ((0, 1), (2, 3)),
        np.array([[0, 1], [2, 3]]),
        np.array([[0, 1], [2, 3]], dtype=np.uint8),
    ],
)
def test_valid_grid_normalization(grid):
    result = normalize_value(grid, T.GRID)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int64
    assert result.shape == (2, 2)
    assert np.array_equal(result, [[0, 1], [2, 3]])
    assert not result.flags.writeable


@pytest.mark.parametrize(
    "grid",
    [
        [],
        [[]],
        [1, 2, 3],
        [[1, 2], [3]],
        [[-1]],
        [[10]],
        [[True]],
        [[True, 1]],
        [[1.0]],
        [["1"]],
        np.array([[True]]),
        np.array([[1.5]]),
        np.array([1, 2, 3]),
        np.zeros((0, 2), dtype=int),
        np.zeros((2, 0), dtype=int),
        np.zeros((31, 2), dtype=int),
        np.zeros((2, 31), dtype=int),
        np.zeros((2, 2, 2), dtype=int),
        np.array([[1]], dtype=object),
    ],
)
def test_invalid_grid_values(grid):
    with pytest.raises(SymbolicValueError):
        normalize_value(grid, T.GRID)


def test_grid_boundary_dimensions():
    grid = np.zeros((30, 30), dtype=int)

    result = normalize_value(grid, T.GRID)

    assert result.shape == (30, 30)


def test_grid_isolated_from_original_input():
    original = np.array([[0, 1], [2, 3]])

    normalized = normalize_value(original, T.GRID)

    original[0, 0] = 9

    assert normalized[0, 0] == 0


def test_grid_rejects_in_place_mutation():
    grid = normalize_value([[0, 1]], T.GRID)

    with pytest.raises(ValueError):
        grid[0, 0] = 9


def test_grid_cannot_be_made_writeable():
    grid = normalize_value([[0, 1]], T.GRID)

    with pytest.raises(ValueError):
        grid.setflags(write=True)


def test_existing_monochromatic_object_compatibility():
    obj = ARCObject(
        id=0,
        color=2,
        cells=((0, 0), (0, 1)),
    )

    assert normalize_value(obj, T.OBJECT) is obj
    assert is_valid_value(obj, T.OBJECT)
    assert not is_valid_value(obj, T.MULTICOLOR_OBJECT)


def test_existing_multicolor_object_compatibility():
    obj = MultiColorObject(
        id=0,
        colored_cells=((0, 0, 1), (0, 1, 2)),
    )

    assert normalize_value(obj, T.MULTICOLOR_OBJECT) is obj
    assert is_valid_value(obj, T.MULTICOLOR_OBJECT)
    assert not is_valid_value(obj, T.OBJECT)


@pytest.mark.parametrize(
    "obj",
    [
        ARCObject(-1, 2, ((0, 0),)),
        ARCObject(0, 10, ((0, 0),)),
        ARCObject(0, 2, ()),
        ARCObject(0, 2, ((-1, 0),)),
        ARCObject(0, 2, ((0, 0), (0, 0))),
        ARCObject(0, 2, [(0, 0)]),
        ARCObject(0, 2, ([0, 0],)),
    ],
)
def test_invalid_monochromatic_objects(obj):
    with pytest.raises(SymbolicValueError):
        normalize_value(obj, T.OBJECT)


@pytest.mark.parametrize(
    "obj",
    [
        MultiColorObject(-1, ((0, 0, 1),)),
        MultiColorObject(0, ()),
        MultiColorObject(0, ((0, 0, 10),)),
        MultiColorObject(0, ((-1, 0, 2),)),
        MultiColorObject(0, ((0, 0, 1), (0, 0, 2))),
        MultiColorObject(0, [(0, 0, 1)]),
        MultiColorObject(0, ([0, 0, 1],)),
    ],
)
def test_invalid_multicolor_objects(obj):
    with pytest.raises(SymbolicValueError):
        normalize_value(obj, T.MULTICOLOR_OBJECT)


def test_object_collection_normalization():
    objects = extract_objects([
        [1, 1, 0],
        [0, 0, 2],
    ])

    result = normalize_value(objects, T.OBJECT_SET)

    assert isinstance(result, tuple)
    assert result == tuple(objects)
    assert len(result) == 2


def test_multicolor_collection_normalization():
    objects = extract_multicolor_objects([
        [1, 2, 0],
        [0, 0, 3],
    ])

    result = normalize_value(
        objects,
        T.MULTICOLOR_OBJECT_SET,
    )

    assert isinstance(result, tuple)
    assert result == tuple(objects)
    assert len(result) == 2


@pytest.mark.parametrize(
    "symbolic_type",
    [T.OBJECT_SET, T.MULTICOLOR_OBJECT_SET],
)
def test_empty_object_collections_are_valid(symbolic_type):
    assert normalize_value([], symbolic_type) == ()


def test_object_collection_preserves_order():
    first = ARCObject(0, 1, ((0, 0),))
    second = ARCObject(1, 2, ((0, 1),))

    result = normalize_value(
        [second, first],
        T.OBJECT_SET,
    )

    assert result == (second, first)


def test_object_collection_isolation():
    obj = ARCObject(0, 1, ((0, 0),))
    original = [obj]

    result = normalize_value(original, T.OBJECT_SET)

    original.clear()

    assert result == (obj,)


def test_duplicate_objects_are_rejected():
    obj = ARCObject(0, 1, ((0, 0),))

    with pytest.raises(SymbolicValueError):
        normalize_value([obj, obj], T.OBJECT_SET)


def test_mixed_object_collection_is_rejected():
    mono = ARCObject(0, 1, ((0, 0),))
    multi = MultiColorObject(1, ((0, 1, 2),))

    with pytest.raises(SymbolicValueError):
        normalize_value([mono, multi], T.OBJECT_SET)


def test_unordered_object_collection_is_rejected():
    obj = ARCObject(0, 1, ((0, 0),))

    with pytest.raises(SymbolicValueError):
        normalize_value({obj}, T.OBJECT_SET)