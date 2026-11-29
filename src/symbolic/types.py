"""Semantic value types and runtime validation for the symbolic language."""

from enum import Enum
from typing import Any

import numpy as np

from ..objects import ARCObject
from ..multicolor import MultiColorObject


class SymbolicType(Enum):
    """Semantic categories supported by the symbolic language."""

    BOOLEAN = "boolean"
    INTEGER = "integer"
    COLOR = "color"

    GRID = "grid"
    POSITION = "position"
    VECTOR = "vector"
    CELL = "cell"
    REGION = "region"

    OBJECT = "object"
    OBJECT_SET = "object_set"

    MULTICOLOR_OBJECT = "multicolor_object"
    MULTICOLOR_OBJECT_SET = "multicolor_object_set"

    OBJECT_GROUPS = "object_groups"
    MULTICOLOR_OBJECT_GROUPS = "multicolor_object_groups"

COLLECTION_ELEMENT_TYPES = {
    SymbolicType.OBJECT_SET: SymbolicType.OBJECT,
    SymbolicType.MULTICOLOR_OBJECT_SET: SymbolicType.MULTICOLOR_OBJECT,
    SymbolicType.OBJECT_GROUPS: SymbolicType.OBJECT_SET,
    SymbolicType.MULTICOLOR_OBJECT_GROUPS: SymbolicType.MULTICOLOR_OBJECT_SET,
}

COLLECTION_TYPES_BY_ELEMENT = {
    element_type: collection_type
    for collection_type, element_type in COLLECTION_ELEMENT_TYPES.items()
}

GROUP_RESULT_TYPES = {
    SymbolicType.OBJECT_SET: SymbolicType.OBJECT_GROUPS,
    SymbolicType.MULTICOLOR_OBJECT_SET: SymbolicType.MULTICOLOR_OBJECT_GROUPS,
}

GROUP_KEY_TYPES = frozenset({
    SymbolicType.BOOLEAN,
    SymbolicType.INTEGER,
    SymbolicType.COLOR,
    SymbolicType.POSITION,
    SymbolicType.VECTOR,
    SymbolicType.CELL,
    SymbolicType.REGION,
})

class SymbolicValueError(ValueError):
    """A runtime value does not conform to its declared symbolic type."""


# Type Compatibility

def is_compatible(
    actual: SymbolicType,
    expected: SymbolicType,
) -> bool:
    """Determine whether two symbolic types are compatible.

    The initial language uses exact type compatibility.
    Implicit conversions and subtyping are not supported.
    """

    return (
        isinstance(actual, SymbolicType)
        and isinstance(expected, SymbolicType)
        and actual is expected
    )


# Scalar Validation

def _is_integer(value: Any) -> bool:
    """Accept integer values while excluding Boolean values."""

    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, (bool, np.bool_))
    )


def _is_color(value: Any) -> bool:
    """ARC colors are integers between 0 and 9."""

    return _is_integer(value) and 0 <= value <= 9


# Spatial Validation

def _normalize_pair(
    value: Any,
    *,
    nonnegative: bool,
) -> tuple[int, int]:
    """Normalize a row-column coordinate or displacement."""

    if not isinstance(value, (tuple, list)):
        raise SymbolicValueError(
            "Expected a row-column pair"
        )

    if len(value) != 2:
        raise SymbolicValueError(
            "A row-column pair must contain two values"
        )

    row, col = value

    if not _is_integer(row) or not _is_integer(col):
        raise SymbolicValueError(
            "Row-column values must be integers"
        )

    row, col = int(row), int(col)

    if nonnegative and (row < 0 or col < 0):
        raise SymbolicValueError(
            "Position coordinates must be nonnegative"
        )

    return row, col


def _normalize_cell(
    value: Any,
) -> tuple[int, int, int]:
    """Normalize a colored cell represented as (row, col, color)."""

    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise SymbolicValueError(
            "A cell must contain row, column, and color"
        )

    row, col, color = value

    row, col = _normalize_pair(
        (row, col),
        nonnegative=True,
    )

    if not _is_color(color):
        raise SymbolicValueError(
            "Invalid cell color"
        )

    return row, col, int(color)


def _normalize_region(
    value: Any,
) -> frozenset[tuple[int, int]]:
    """Normalize a region into an immutable set of positions."""

    if not isinstance(
        value,
        (tuple, list, set, frozenset),
    ):
        raise SymbolicValueError(
            "A region must contain a collection of positions"
        )

    return frozenset(
        _normalize_pair(position, nonnegative=True)
        for position in value
    )


# Grid Validation

def _normalize_grid(value: Any) -> np.ndarray:
    """Validate and isolate an ARC-compatible grid.

    Returns a read-only int64 NumPy array backed by immutable bytes.
    This prevents symbolic operations from mutating their input grids.
    """

    if isinstance(value, (list, tuple)):
        if not value:
            raise SymbolicValueError(
                "A grid cannot be empty"
            )

        for row in value:
            if not isinstance(row, (list, tuple)):
                raise SymbolicValueError(
                    "A grid must contain rows"
                )

            if not row:
                raise SymbolicValueError(
                    "Grid rows cannot be empty"
                )

            if not all(_is_color(cell) for cell in row):
                raise SymbolicValueError(
                    "Grid cells must contain valid ARC colors"
                )

    elif not isinstance(value, np.ndarray):
        raise SymbolicValueError(
            "Expected a grid array or nested sequence"
        )

    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SymbolicValueError(
            "Unable to construct a rectangular grid"
        ) from exc

    if array.ndim != 2:
        raise SymbolicValueError(
            "A grid must be two-dimensional"
        )

    if any(size < 1 or size > 30 for size in array.shape):
        raise SymbolicValueError(
            "ARC grid dimensions must be between 1 and 30"
        )

    if array.dtype.kind not in ("i", "u"):
        raise SymbolicValueError(
            "Grid values must be integers"
        )

    if np.any((array < 0) | (array > 9)):
        raise SymbolicValueError(
            "Grid colors must be between 0 and 9"
        )

    array = np.ascontiguousarray(
        array,
        dtype=np.int64,
    )

    return np.frombuffer(
        array.tobytes(),
        dtype=np.int64,
    ).reshape(array.shape)


# Object Validation

def _validate_object(value: Any) -> ARCObject:
    """Validate an existing monochromatic object representation."""

    if not isinstance(value, ARCObject):
        raise SymbolicValueError(
            "Expected an ARCObject"
        )

    if not _is_integer(value.id) or value.id < 0:
        raise SymbolicValueError(
            "Invalid object identifier"
        )

    if not _is_color(value.color):
        raise SymbolicValueError(
            "Invalid object color"
        )

    if not isinstance(value.cells, tuple) or not value.cells:
        raise SymbolicValueError(
            "An object requires an immutable, nonempty cell collection"
        )

    for cell in value.cells:
        if not isinstance(cell, tuple):
            raise SymbolicValueError(
                "Object positions must be immutable"
            )

        _normalize_pair(
            cell,
            nonnegative=True,
        )

    if len(set(value.cells)) != len(value.cells):
        raise SymbolicValueError(
            "An object cannot contain duplicate positions"
        )

    return value


def _validate_multicolor_object(
    value: Any,
) -> MultiColorObject:
    """Validate an existing multicolor object representation."""

    if not isinstance(value, MultiColorObject):
        raise SymbolicValueError(
            "Expected a MultiColorObject"
        )

    if not _is_integer(value.id) or value.id < 0:
        raise SymbolicValueError(
            "Invalid multicolor object identifier"
        )

    if (
        not isinstance(value.colored_cells, tuple)
        or not value.colored_cells
    ):
        raise SymbolicValueError(
            "A multicolor object requires immutable colored cells"
        )

    positions = set()

    for cell in value.colored_cells:
        if not isinstance(cell, tuple):
            raise SymbolicValueError(
                "Multicolor object cells must be immutable"
            )

        row, col, _ = _normalize_cell(cell)

        position = (row, col)

        if position in positions:
            raise SymbolicValueError(
                "A multicolor object cannot contain duplicate positions"
            )

        positions.add(position)

    return value


def _normalize_object_set(
    value: Any,
    *,
    multicolor: bool,
) -> tuple:
    """Normalize an object collection into an immutable sequence."""

    if not isinstance(value, (list, tuple)):
        raise SymbolicValueError(
            "An object collection must be an ordered sequence"
        )

    validator = (
        _validate_multicolor_object
        if multicolor
        else _validate_object
    )

    objects = tuple(
        validator(obj)
        for obj in value
    )

    if len(set(objects)) != len(objects):
        raise SymbolicValueError(
            "An object collection cannot contain duplicate objects"
        )

    return objects


def _normalize_groups(
    value: Any,
    *,
    multicolor: bool,
) -> tuple:
    """Normalize a partition of objects into immutable groups."""
    if not isinstance(value, (tuple, list)):
        raise SymbolicValueError(
            "Object groups must be an ordered sequence"
        )

    groups = tuple(
        _normalize_object_set(group, multicolor=multicolor)
        for group in value
    )

    seen = set()

    for group in groups:
        if not group:
            raise SymbolicValueError(
                "An individual object group cannot be empty"
            )

        for obj in group:
            if obj in seen:
                raise SymbolicValueError(
                    "Object groups cannot contain overlapping members"
                )

            seen.add(obj)

    return groups

# Public Runtime Validation

def normalize_value(
    value: Any,
    symbolic_type: SymbolicType,
) -> Any:
    """Validate and normalize a concrete symbolic value.

    The returned value conforms to the runtime representation
    associated with the declared symbolic type.

    Mutable spatial collections and grids are isolated from
    their original inputs.
    """

    if not isinstance(symbolic_type, SymbolicType):
        raise SymbolicValueError(
            f"Invalid symbolic type: {symbolic_type!r}"
        )

    if symbolic_type is SymbolicType.BOOLEAN:
        if not isinstance(value, (bool, np.bool_)):
            raise SymbolicValueError(
                "Expected a Boolean value"
            )

        return bool(value)

    if symbolic_type is SymbolicType.INTEGER:
        if not _is_integer(value):
            raise SymbolicValueError(
                "Expected an Integer value"
            )

        return int(value)

    if symbolic_type is SymbolicType.COLOR:
        if not _is_color(value):
            raise SymbolicValueError(
                "Expected an ARC color between 0 and 9"
            )

        return int(value)

    if symbolic_type is SymbolicType.GRID:
        return _normalize_grid(value)

    if symbolic_type is SymbolicType.POSITION:
        return _normalize_pair(
            value,
            nonnegative=True,
        )

    if symbolic_type is SymbolicType.VECTOR:
        return _normalize_pair(
            value,
            nonnegative=False,
        )

    if symbolic_type is SymbolicType.CELL:
        return _normalize_cell(value)

    if symbolic_type is SymbolicType.REGION:
        return _normalize_region(value)

    if symbolic_type is SymbolicType.OBJECT:
        return _validate_object(value)

    if symbolic_type is SymbolicType.MULTICOLOR_OBJECT:
        return _validate_multicolor_object(value)

    if symbolic_type is SymbolicType.OBJECT_SET:
        return _normalize_object_set(
            value,
            multicolor=False,
        )

    if symbolic_type is SymbolicType.MULTICOLOR_OBJECT_SET:
        return _normalize_object_set(
            value,
            multicolor=True,
        )

    if symbolic_type is SymbolicType.OBJECT_GROUPS:
        return _normalize_groups(
            value,
            multicolor=False,
        )

    if symbolic_type is SymbolicType.MULTICOLOR_OBJECT_GROUPS:
        return _normalize_groups(
            value,
            multicolor=True,
        )
    
    raise SymbolicValueError(
        f"Unsupported symbolic type: {symbolic_type}"
    )


def is_valid_value(
    value: Any,
    symbolic_type: SymbolicType,
) -> bool:
    """Determine whether a value conforms to a symbolic type."""

    try:
        normalize_value(value, symbolic_type)
    except SymbolicValueError:
        return False

    return True