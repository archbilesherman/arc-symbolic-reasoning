"""Grid-producing transformations with dynamically computed parameters."""

import numpy as np

from ..pixels import GEOMETRIC_OPS, PixelOperator

from ..symbolic.registry import Primitive, PrimitiveApplicabilityError
from ..symbolic.types import SymbolicType

from .spatial import (
    region_in_grid,
    region_top_left,
    region_height,
    region_width,
)


T = SymbolicType

Position = tuple[int, int]
Vector = tuple[int, int]
Region = frozenset[Position]


# Validation helpers

def _require_dimensions(height: int, width: int) -> None:
    if not (1 <= height <= 30 and 1 <= width <= 30):
        raise PrimitiveApplicabilityError(
            "Grid dimensions must be between 1 and 30"
        )


def _require_region(grid: np.ndarray, region: Region) -> None:
    if not region_in_grid(grid, region):
        raise PrimitiveApplicabilityError(
            "Region lies outside the grid"
        )


# Grid construction

def solid_grid(height: int, width: int, color: int) -> np.ndarray:
    """Construct a uniformly colored grid."""
    _require_dimensions(height, width)

    return np.full(
        (height, width),
        color,
        dtype=np.int64,
    )


# Region editing

def fill_region(
    grid: np.ndarray,
    region: Region,
    color: int,
) -> np.ndarray:
    """Assign a color to every position in a region."""
    _require_region(grid, region)

    result = grid.copy()

    for row, col in region:
        result[row, col] = color

    return result


def erase_region(grid: np.ndarray, region: Region) -> np.ndarray:
    """Replace every selected position with the background color."""
    return fill_region(grid, region, 0)


def keep_region(grid: np.ndarray, region: Region) -> np.ndarray:
    """Preserve selected cells and erase everything else."""
    _require_region(grid, region)

    result = np.zeros_like(grid)

    for row, col in region:
        result[row, col] = grid[row, col]

    return result


def recolor_grid(
    grid: np.ndarray,
    source: int,
    target: int,
) -> np.ndarray:
    """Replace every occurrence of a source color."""
    operator = PixelOperator(
        kind="recolor",
        source=source,
        target=target,
    )

    return operator.apply(grid)


# Cropping

def crop_region(grid: np.ndarray, region: Region) -> np.ndarray:
    """Crop the grid to the bounding rectangle of a region."""
    _require_region(grid, region)

    top, left = region_top_left(region)
    height = region_height(region)
    width = region_width(region)

    return grid[
        top:top + height,
        left:left + width,
    ].copy()


def crop_selected_region(
    grid: np.ndarray,
    region: Region,
) -> np.ndarray:
    """Crop to a region while removing unselected cells."""
    selected = keep_region(grid, region)

    return crop_region(selected, region)


# Movement and duplication

def _transfer_region(
    grid: np.ndarray,
    region: Region,
    displacement: Vector,
    *,
    erase_source: bool,
    overwrite: bool,
) -> np.ndarray:
    """Transfer selected cells using their original colors."""
    _require_region(grid, region)

    dr, dc = displacement
    height, width = grid.shape

    destinations = []

    for row, col in region:
        new_row = row + dr
        new_col = col + dc

        if not (
            0 <= new_row < height
            and 0 <= new_col < width
        ):
            raise PrimitiveApplicabilityError(
                "Region transfer exceeds grid bounds"
            )

        destinations.append((
            new_row,
            new_col,
            int(grid[row, col]),
        ))

    result = grid.copy()

    if erase_source:
        for row, col in region:
            result[row, col] = 0

    if not overwrite:
        if any(
            result[row, col] != 0
            for row, col, _ in destinations
        ):
            raise PrimitiveApplicabilityError(
                "Region transfer collides with occupied cells"
            )

    for row, col, color in destinations:
        result[row, col] = color

    return result


def move_region(
    grid: np.ndarray,
    region: Region,
    displacement: Vector,
) -> np.ndarray:
    """Move cells without overwriting occupied destinations."""
    return _transfer_region(
        grid,
        region,
        displacement,
        erase_source=True,
        overwrite=False,
    )


def copy_region(
    grid: np.ndarray,
    region: Region,
    displacement: Vector,
) -> np.ndarray:
    """Duplicate cells without overwriting occupied destinations."""
    return _transfer_region(
        grid,
        region,
        displacement,
        erase_source=False,
        overwrite=False,
    )


def move_region_overwrite(
    grid: np.ndarray,
    region: Region,
    displacement: Vector,
) -> np.ndarray:
    """Move cells while permitting destination overwrites."""
    return _transfer_region(
        grid,
        region,
        displacement,
        erase_source=True,
        overwrite=True,
    )


def copy_region_overwrite(
    grid: np.ndarray,
    region: Region,
    displacement: Vector,
) -> np.ndarray:
    """Duplicate cells while permitting destination overwrites."""
    return _transfer_region(
        grid,
        region,
        displacement,
        erase_source=False,
        overwrite=True,
    )


# Grid composition

def paste_grid(
    grid: np.ndarray,
    patch: np.ndarray,
    position: Position,
) -> np.ndarray:
    """Paste a complete patch, including its background cells."""
    row, col = position
    height, width = patch.shape

    if (
        row < 0
        or col < 0
        or row + height > grid.shape[0]
        or col + width > grid.shape[1]
    ):
        raise PrimitiveApplicabilityError(
            "Patch exceeds destination grid bounds"
        )

    result = grid.copy()

    result[
        row:row + height,
        col:col + width,
    ] = patch

    return result


# Scaling and repetition

def scale_grid(
    grid: np.ndarray,
    row_factor: int,
    col_factor: int,
) -> np.ndarray:
    """Expand individual cells into larger rectangular blocks."""
    if row_factor < 1 or col_factor < 1:
        raise PrimitiveApplicabilityError(
            "Scale factors must be positive"
        )

    _require_dimensions(
        grid.shape[0] * row_factor,
        grid.shape[1] * col_factor,
    )

    return np.repeat(
        np.repeat(grid, row_factor, axis=0),
        col_factor,
        axis=1,
    )


def tile_grid(
    grid: np.ndarray,
    row_repetitions: int,
    col_repetitions: int,
) -> np.ndarray:
    """Repeat the complete grid in a rectangular arrangement."""
    if row_repetitions < 1 or col_repetitions < 1:
        raise PrimitiveApplicabilityError(
            "Repetition counts must be positive"
        )

    _require_dimensions(
        grid.shape[0] * row_repetitions,
        grid.shape[1] * col_repetitions,
    )

    return np.tile(
        grid,
        (row_repetitions, col_repetitions),
    )


# Reuse the existing pixel geometry implementations

GEOMETRY_PRIMITIVES = tuple(
    Primitive(
        operation,
        (T.GRID,),
        T.GRID,
        PixelOperator(
            kind="geometry",
            operation=operation,
        ).apply,
    )
    for operation in GEOMETRIC_OPS
)


TRANSFORMATION_PRIMITIVES = (
    *GEOMETRY_PRIMITIVES,
    Primitive(
        "solid_grid",
        (T.INTEGER, T.INTEGER, T.COLOR),
        T.GRID,
        solid_grid,
    ),
    Primitive(
        "fill_region",
        (T.GRID, T.REGION, T.COLOR),
        T.GRID,
        fill_region,
    ),
    Primitive(
        "erase_region",
        (T.GRID, T.REGION),
        T.GRID,
        erase_region,
    ),
    Primitive(
        "keep_region",
        (T.GRID, T.REGION),
        T.GRID,
        keep_region,
    ),
    Primitive(
        "recolor_grid",
        (T.GRID, T.COLOR, T.COLOR),
        T.GRID,
        recolor_grid,
    ),
    Primitive(
        "crop_region",
        (T.GRID, T.REGION),
        T.GRID,
        crop_region,
    ),
    Primitive(
        "crop_selected_region",
        (T.GRID, T.REGION),
        T.GRID,
        crop_selected_region,
    ),
    Primitive(
        "move_region",
        (T.GRID, T.REGION, T.VECTOR),
        T.GRID,
        move_region,
    ),
    Primitive(
        "copy_region",
        (T.GRID, T.REGION, T.VECTOR),
        T.GRID,
        copy_region,
    ),
    Primitive(
        "move_region_overwrite",
        (T.GRID, T.REGION, T.VECTOR),
        T.GRID,
        move_region_overwrite,
    ),
    Primitive(
        "copy_region_overwrite",
        (T.GRID, T.REGION, T.VECTOR),
        T.GRID,
        copy_region_overwrite,
    ),
    Primitive(
        "paste_grid",
        (T.GRID, T.GRID, T.POSITION),
        T.GRID,
        paste_grid,
    ),
    Primitive(
        "scale_grid",
        (T.GRID, T.INTEGER, T.INTEGER),
        T.GRID,
        scale_grid,
    ),
    Primitive(
        "tile_grid",
        (T.GRID, T.INTEGER, T.INTEGER),
        T.GRID,
        tile_grid,
    ),
)