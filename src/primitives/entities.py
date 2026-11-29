"""Symbolic primitives for extracting entities and regions from ARC grids."""

import numpy as np

from ..objects import extract_objects
from ..multicolor import extract_multicolor_objects

from ..symbolic.registry import Primitive, PrimitiveApplicabilityError
from ..symbolic.types import SymbolicType


T = SymbolicType


def _validate_connectivity(connectivity: int) -> None:
    if connectivity not in (4, 8):
        raise PrimitiveApplicabilityError(
            "Connectivity must be 4 or 8"
        )


def objects(grid: np.ndarray, connectivity: int) -> tuple:
    """Extract monochromatic connected components."""
    _validate_connectivity(connectivity)
    return tuple(extract_objects(grid, connectivity))


def multicolor_objects(grid: np.ndarray, connectivity: int) -> tuple:
    """Extract foreground-connected multicolor components."""
    _validate_connectivity(connectivity)
    return tuple(extract_multicolor_objects(grid, connectivity))


def grid_region(grid: np.ndarray) -> frozenset:
    """Return every position within the grid."""
    height, width = grid.shape

    return frozenset(
        (row, col)
        for row in range(height)
        for col in range(width)
    )


def color_region(grid: np.ndarray, color: int) -> frozenset:
    """Return all positions containing the specified color."""
    return frozenset(
        (int(row), int(col))
        for row, col in np.argwhere(grid == color)
    )


def foreground_region(grid: np.ndarray) -> frozenset:
    """Return all nonzero positions using the legacy background convention."""
    return frozenset(
        (int(row), int(col))
        for row, col in np.argwhere(grid != 0)
    )


def cell_at(grid: np.ndarray, position: tuple[int, int]) -> tuple[int, int, int]:
    """Retrieve the colored cell at an absolute position."""
    row, col = position
    height, width = grid.shape

    if not (0 <= row < height and 0 <= col < width):
        raise PrimitiveApplicabilityError(
            f"Position {position} lies outside the grid"
        )

    return row, col, int(grid[row, col])


ENTITY_PRIMITIVES = (
    Primitive(
        "objects",
        (T.GRID, T.INTEGER),
        T.OBJECT_SET,
        objects,
    ),
    Primitive(
        "multicolor_objects",
        (T.GRID, T.INTEGER),
        T.MULTICOLOR_OBJECT_SET,
        multicolor_objects,
    ),
    Primitive(
        "grid_region",
        (T.GRID,),
        T.REGION,
        grid_region,
    ),
    Primitive(
        "color_region",
        (T.GRID, T.COLOR),
        T.REGION,
        color_region,
    ),
    Primitive(
        "foreground_region",
        (T.GRID,),
        T.REGION,
        foreground_region,
    ),
    Primitive(
        "cell_at",
        (T.GRID, T.POSITION),
        T.CELL,
        cell_at,
    ),
)