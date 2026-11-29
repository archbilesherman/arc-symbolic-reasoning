"""Symbolic color extraction and frequency computations."""

import numpy as np

from ..symbolic.registry import Primitive, PrimitiveApplicabilityError
from ..symbolic.types import SymbolicType
from .spatial import region_in_grid


T = SymbolicType


def _color_counts(grid: np.ndarray, foreground_only: bool) -> dict[int, int]:
    colors, counts = np.unique(grid, return_counts=True)

    return {
        int(color): int(count)
        for color, count in zip(colors, counts)
        if not foreground_only or color != 0
    }


def _rank_color(counts: dict[int, int], largest: bool) -> int:
    if not counts:
        raise PrimitiveApplicabilityError("No colors available")

    best_count = (max if largest else min)(counts.values())

    selected = [
        color
        for color, count in counts.items()
        if count == best_count
    ]

    if len(selected) != 1:
        raise PrimitiveApplicabilityError(
            "Color frequency ranking is ambiguous"
        )

    return selected[0]


def unique_foreground_color(grid: np.ndarray) -> int:
    """Return the only nonzero color in the grid."""
    counts = _color_counts(grid, foreground_only=True)

    if len(counts) != 1:
        raise PrimitiveApplicabilityError(
            "Expected exactly one foreground color"
        )

    return next(iter(counts))


def most_common_color(grid: np.ndarray) -> int:
    """Return the unique most frequent color, including background."""
    return _rank_color(
        _color_counts(grid, foreground_only=False),
        largest=True,
    )


def most_common_foreground_color(grid: np.ndarray) -> int:
    return _rank_color(
        _color_counts(grid, foreground_only=True),
        largest=True,
    )


def least_common_foreground_color(grid: np.ndarray) -> int:
    return _rank_color(
        _color_counts(grid, foreground_only=True),
        largest=False,
    )


def unique_region_color(grid: np.ndarray, region: frozenset) -> int:
    """Return the only color present within a spatial region."""
    if not region_in_grid(grid, region):
        raise PrimitiveApplicabilityError(
            "Region lies outside the grid"
        )

    colors = {
        int(grid[row, col])
        for row, col in region
    }

    if len(colors) != 1:
        raise PrimitiveApplicabilityError(
            "Expected a nonempty, single-color region"
        )

    return next(iter(colors))


def count_color(grid: np.ndarray, color: int) -> int:
    return int(np.count_nonzero(grid == color))


COLOR_PRIMITIVES = (
    Primitive(
        "unique_foreground_color",
        (T.GRID,),
        T.COLOR,
        unique_foreground_color,
    ),
    Primitive(
        "most_common_color",
        (T.GRID,),
        T.COLOR,
        most_common_color,
    ),
    Primitive(
        "most_common_foreground_color",
        (T.GRID,),
        T.COLOR,
        most_common_foreground_color,
    ),
    Primitive(
        "least_common_foreground_color",
        (T.GRID,),
        T.COLOR,
        least_common_foreground_color,
    ),
    Primitive(
        "unique_region_color",
        (T.GRID, T.REGION),
        T.COLOR,
        unique_region_color,
    ),
    Primitive(
        "count_color",
        (T.GRID, T.COLOR),
        T.INTEGER,
        count_color,
    ),
)