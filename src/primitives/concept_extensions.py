"""Reusable color and spatial concepts for V6c."""

from collections import Counter

import numpy as np

from ..symbolic.registry import (
    Primitive,
    PrimitiveApplicabilityError,
)
from ..symbolic.types import SymbolicType as T

from .colors import _rank_color
from .spatial import _region_bounds, region_in_grid


def count_distinct_colors(grid):
    """Count distinct colors, including background if present."""
    return int(np.unique(grid).size)


def _region_color_counts(grid, region):
    if not region or not region_in_grid(grid, region):
        raise PrimitiveApplicabilityError(
            "Expected a nonempty region inside the grid"
        )

    return Counter(
        int(grid[row, col])
        for row, col in region
    )


def most_common_region_color(grid, region):
    """Return the uniquely most frequent color in a region."""
    return _rank_color(
        _region_color_counts(grid, region),
        largest=True,
    )


def least_common_region_color(grid, region):
    """Return the uniquely least frequent color in a region."""
    return _rank_color(
        _region_color_counts(grid, region),
        largest=False,
    )


def region_bottom_right(region):
    """Return the bottom-right corner of a bounding rectangle."""
    if not region:
        raise PrimitiveApplicabilityError(
            "Expected a nonempty region"
        )

    _, _, bottom, right = _region_bounds(region)

    return bottom, right


def region_center(region):
    """Return the unique integer center of a bounding rectangle."""
    if not region:
        raise PrimitiveApplicabilityError(
            "Expected a nonempty region"
        )

    top, left, bottom, right = _region_bounds(region)

    if (top + bottom) % 2 or (left + right) % 2:
        raise PrimitiveApplicabilityError(
            "Region has no unique integer center"
        )

    return (
        (top + bottom) // 2,
        (left + right) // 2,
    )


CONCEPT_PRIMITIVES = (
    Primitive(
        "count_distinct_colors",
        (T.GRID,),
        T.INTEGER,
        count_distinct_colors,
    ),
    Primitive(
        "most_common_region_color",
        (T.GRID, T.REGION),
        T.COLOR,
        most_common_region_color,
    ),
    Primitive(
        "least_common_region_color",
        (T.GRID, T.REGION),
        T.COLOR,
        least_common_region_color,
    ),
    Primitive(
        "region_bottom_right",
        (T.REGION,),
        T.POSITION,
        region_bottom_right,
    ),
    Primitive(
        "region_center",
        (T.REGION,),
        T.POSITION,
        region_center,
    ),
)

CONCEPT_PRIMITIVE_NAMES = frozenset(
    primitive.name
    for primitive in CONCEPT_PRIMITIVES
)