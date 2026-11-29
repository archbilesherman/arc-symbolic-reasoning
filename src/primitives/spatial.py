"""Spatial arithmetic and region operations for symbolic reasoning."""

import numpy as np

from ..symbolic.registry import Primitive, PrimitiveApplicabilityError
from ..symbolic.types import SymbolicType


T = SymbolicType

Position = tuple[int, int]
Vector = tuple[int, int]
Region = frozenset[Position]


# Position and vector arithmetic

def make_position(row: int, col: int) -> Position:
    if row < 0 or col < 0:
        raise PrimitiveApplicabilityError(
            "Position coordinates must be nonnegative"
        )

    return row, col


def make_vector(row: int, col: int) -> Vector:
    return row, col


def row_of(position: Position) -> int:
    return position[0]


def column_of(position: Position) -> int:
    return position[1]


def vector_row(vector: Vector) -> int:
    return vector[0]


def vector_column(vector: Vector) -> int:
    return vector[1]


def subtract_positions(a: Position, b: Position) -> Vector:
    """Compute the displacement from position B to position A."""
    return a[0] - b[0], a[1] - b[1]


def add_vector(position: Position, vector: Vector) -> Position:
    """Apply a displacement to an absolute position."""
    return make_position(
        position[0] + vector[0],
        position[1] + vector[1],
    )


def add_vectors(a: Vector, b: Vector) -> Vector:
    return a[0] + b[0], a[1] + b[1]


def negate_vector(vector: Vector) -> Vector:
    return -vector[0], -vector[1]


# Region algebra

def singleton_region(position: Position) -> Region:
    return frozenset({position})


def region_union(a: Region, b: Region) -> Region:
    return a | b


def region_intersection(a: Region, b: Region) -> Region:
    return a & b


def region_difference(a: Region, b: Region) -> Region:
    return a - b


def region_contains(region: Region, position: Position) -> bool:
    return position in region


def region_area(region: Region) -> int:
    return len(region)


# Region geometry

def _region_bounds(region: Region) -> tuple[int, int, int, int]:
    if not region:
        raise PrimitiveApplicabilityError(
            "An empty region has no bounding box"
        )

    rows, cols = zip(*region)

    return min(rows), min(cols), max(rows), max(cols)


def region_top_left(region: Region) -> Position:
    top, left, _, _ = _region_bounds(region)
    return top, left


def region_width(region: Region) -> int:
    _, left, _, right = _region_bounds(region)
    return right - left + 1


def region_height(region: Region) -> int:
    top, _, bottom, _ = _region_bounds(region)
    return bottom - top + 1


def bounding_box_region(region: Region) -> Region:
    """Construct the complete rectangular region enclosing a region."""
    top, left, bottom, right = _region_bounds(region)

    height = bottom - top + 1
    width = right - left + 1

    if height > 30 or width > 30:
        raise PrimitiveApplicabilityError(
            "Bounding box exceeds ARC grid dimensions"
        )

    return frozenset(
        (row, col)
        for row in range(top, bottom + 1)
        for col in range(left, right + 1)
    )


def normalize_region(region: Region) -> Region:
    """Translate a region so its bounding box begins at the origin."""
    if not region:
        return frozenset()

    top, left = region_top_left(region)

    return frozenset(
        (row - top, col - left)
        for row, col in region
    )


def translate_region(region: Region, vector: Vector) -> Region:
    """Translate every position in a region by the same displacement."""
    return frozenset(
        add_vector(position, vector)
        for position in region
    )


def region_in_grid(grid: np.ndarray, region: Region) -> bool:
    """Determine whether all region positions lie inside a grid."""
    height, width = grid.shape

    return all(
        0 <= row < height and 0 <= col < width
        for row, col in region
    )


SPATIAL_PRIMITIVES = (
    Primitive(
        "make_position",
        (T.INTEGER, T.INTEGER),
        T.POSITION,
        make_position,
    ),
    Primitive(
        "make_vector",
        (T.INTEGER, T.INTEGER),
        T.VECTOR,
        make_vector,
    ),
    Primitive(
        "row_of",
        (T.POSITION,),
        T.INTEGER,
        row_of,
    ),
    Primitive(
        "column_of",
        (T.POSITION,),
        T.INTEGER,
        column_of,
    ),
    Primitive(
        "vector_row",
        (T.VECTOR,),
        T.INTEGER,
        vector_row,
    ),
    Primitive(
        "vector_column",
        (T.VECTOR,),
        T.INTEGER,
        vector_column,
    ),
    Primitive(
        "subtract_positions",
        (T.POSITION, T.POSITION),
        T.VECTOR,
        subtract_positions,
    ),
    Primitive(
        "add_vector",
        (T.POSITION, T.VECTOR),
        T.POSITION,
        add_vector,
    ),
    Primitive(
        "add_vectors",
        (T.VECTOR, T.VECTOR),
        T.VECTOR,
        add_vectors,
    ),
    Primitive(
        "negate_vector",
        (T.VECTOR,),
        T.VECTOR,
        negate_vector,
    ),
    Primitive(
        "singleton_region",
        (T.POSITION,),
        T.REGION,
        singleton_region,
    ),
    Primitive(
        "region_union",
        (T.REGION, T.REGION),
        T.REGION,
        region_union,
    ),
    Primitive(
        "region_intersection",
        (T.REGION, T.REGION),
        T.REGION,
        region_intersection,
    ),
    Primitive(
        "region_difference",
        (T.REGION, T.REGION),
        T.REGION,
        region_difference,
    ),
    Primitive(
        "region_contains",
        (T.REGION, T.POSITION),
        T.BOOLEAN,
        region_contains,
    ),
    Primitive(
        "region_area",
        (T.REGION,),
        T.INTEGER,
        region_area,
    ),
    Primitive(
        "region_top_left",
        (T.REGION,),
        T.POSITION,
        region_top_left,
    ),
    Primitive(
        "region_width",
        (T.REGION,),
        T.INTEGER,
        region_width,
    ),
    Primitive(
        "region_height",
        (T.REGION,),
        T.INTEGER,
        region_height,
    ),
    Primitive(
        "bounding_box_region",
        (T.REGION,),
        T.REGION,
        bounding_box_region,
    ),
    Primitive(
        "normalize_region",
        (T.REGION,),
        T.REGION,
        normalize_region,
    ),
    Primitive(
        "translate_region",
        (T.REGION, T.VECTOR),
        T.REGION,
        translate_region,
    ),
    Primitive(
        "region_in_grid",
        (T.GRID, T.REGION),
        T.BOOLEAN,
        region_in_grid,
    ),
)