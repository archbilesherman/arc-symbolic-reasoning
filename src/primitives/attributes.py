"""Symbolic attribute access for grids, cells, and represented objects."""

from ..objects import ARCObject
from ..multicolor import MultiColorObject

from ..symbolic.registry import Primitive
from ..symbolic.types import SymbolicType


T = SymbolicType

SceneObject = ARCObject | MultiColorObject


def area(obj: SceneObject) -> int:
    return obj.area


def width(obj: SceneObject) -> int:
    return obj.width


def height(obj: SceneObject) -> int:
    return obj.height


def color_of(obj: ARCObject) -> int:
    return obj.color


def position_of(obj: SceneObject) -> tuple[int, int]:
    """Return the top-left position of the object's bounding box."""
    top, left, _, _ = obj.bounding_box
    return top, left


def occupied_region(obj: SceneObject) -> frozenset:
    """Return the absolute positions occupied by an object."""
    return frozenset(obj.cells)


def normalized_shape(obj: SceneObject) -> frozenset:
    """Represent shape independently of absolute position and color."""
    return frozenset(obj.normalized_shape)


def multicolor_color_region(
    obj: MultiColorObject,
    color: int,
) -> frozenset:
    """Return the positions of a specified color within an object."""
    return frozenset(
        (row, col)
        for row, col, value in obj.colored_cells
        if value == color
    )


def grid_height(grid) -> int:
    return grid.shape[0]


def grid_width(grid) -> int:
    return grid.shape[1]


def cell_position(cell: tuple[int, int, int]) -> tuple[int, int]:
    row, col, _ = cell
    return row, col


def cell_color(cell: tuple[int, int, int]) -> int:
    return cell[2]


# Shared geometric properties for both object representations
GEOMETRIC_ATTRIBUTES = (
    ("area", T.INTEGER, area),
    ("width", T.INTEGER, width),
    ("height", T.INTEGER, height),
    ("position_of", T.POSITION, position_of),
    ("occupied_region", T.REGION, occupied_region),
    ("normalized_shape", T.REGION, normalized_shape),
)


ATTRIBUTE_PRIMITIVES = (
    *(
        Primitive(
            name,
            (T.OBJECT,),
            return_type,
            implementation,
        )
        for name, return_type, implementation
        in GEOMETRIC_ATTRIBUTES
    ),
    *(
        Primitive(
            f"multicolor_{name}",
            (T.MULTICOLOR_OBJECT,),
            return_type,
            implementation,
        )
        for name, return_type, implementation
        in GEOMETRIC_ATTRIBUTES
    ),
    Primitive(
        "color_of",
        (T.OBJECT,),
        T.COLOR,
        color_of,
    ),
    Primitive(
        "multicolor_color_region",
        (T.MULTICOLOR_OBJECT, T.COLOR),
        T.REGION,
        multicolor_color_region,
    ),
    Primitive(
        "grid_height",
        (T.GRID,),
        T.INTEGER,
        grid_height,
    ),
    Primitive(
        "grid_width",
        (T.GRID,),
        T.INTEGER,
        grid_width,
    ),
    Primitive(
        "cell_position",
        (T.CELL,),
        T.POSITION,
        cell_position,
    ),
    Primitive(
        "cell_color",
        (T.CELL,),
        T.COLOR,
        cell_color,
    ),
)