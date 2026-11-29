"""Bounded production grammar for symbolic hypothesis synthesis."""

from itertools import islice

from .types import SymbolicType
from .expressions import (
    Expression,
    Variable,
    Call,
    CollectionQuery,
    integer,
    color,
    argmax,
    argmin,
    filter_by,
    group_by,
    children,
    walk,
    format_expression,
)


T = SymbolicType

GRID = Variable("grid", T.GRID)
OBJ = Variable("obj", T.OBJECT)
OTHER = Variable("other", T.OBJECT)
MULTI = Variable("multi", T.MULTICOLOR_OBJECT)
GROUP = Variable("group", T.OBJECT_SET)


def call(name: str, *arguments: Expression) -> Call:
    return Call(name, tuple(arguments))


def expression_size(expression: Expression) -> int:
    """Count executable nodes in an expression tree."""
    return sum(1 for _ in walk(expression))


def expression_depth(expression: Expression) -> int:
    descendants = children(expression)

    if not descendants:
        return 1

    return 1 + max(
        expression_depth(child)
        for child in descendants
    )


def expression_key(expression: Expression) -> tuple:
    """Temporary search ordering, independent of legacy complexity."""
    return (
        expression_size(expression),
        expression_depth(expression),
        format_expression(expression),
    )


def unique_expressions(expressions):
    """Remove structural duplicates while preserving generation order."""
    seen = set()

    for expression in expressions:
        if expression not in seen:
            seen.add(expression)
            yield expression


def bounded_expressions(
    expressions,
    *,
    limit: int,
    max_nodes: int,
    max_depth: int,
):
    """Retain a bounded sequence of structurally distinct expressions."""
    eligible = (
        expression
        for expression in unique_expressions(expressions)
        if expression_size(expression) <= max_nodes
        and expression_depth(expression) <= max_depth
    )

    return tuple(islice(eligible, limit))


# Color expressions

def color_expressions(colors: tuple[int, ...]):
    """Generate literal and input-dependent colors."""
    for name in (
        "unique_foreground_color",
        "most_common_foreground_color",
        "least_common_foreground_color",
        "most_common_color",
    ):
        yield call(name, GRID)

    for value in colors:
        yield color(value)


# Object collection expressions

def object_collection_expressions(input_colors: tuple[int, ...]):
    """Generate reusable object selection expressions."""
    for connectivity in (4, 8):
        objects = call("objects", GRID, integer(connectivity))

        yield objects

        for attribute in ("area", "width", "height"):
            score = call(attribute, OBJ)

            yield argmax(objects, OBJ, score)
            yield argmin(objects, OBJ, score)

        for target_color in input_colors:
            if target_color == 0:
                continue

            predicate = call(
                "equal_color",
                call("color_of", OBJ),
                color(target_color),
            )

            yield filter_by(objects, OBJ, predicate)

        width = call("width", OBJ)
        height = call("height", OBJ)
        area = call("area", OBJ)

        for predicate in (
            call("equal_integer", width, height),
            call("greater_than", width, height),
            call("less_than", width, height),
            call("equal_integer", area, call("multiply", width, height)),
        ):
            yield filter_by(objects, OBJ, predicate)
            yield filter_by(
                objects,
                OBJ,
                call("not_bool", predicate),
            )


def grouped_collection_expressions():
    """Generate selections based on shared computed properties."""
    objects = call("objects", GRID, integer(4))

    for attribute in (
        "normalized_shape",
        "color_of",
        "area",
        "width",
        "height",
    ):
        groups = group_by(
            objects,
            OBJ,
            call(attribute, OBJ),
        )

        score = call("count_objects", GROUP)

        for rank in (argmax, argmin):
            selected = rank(groups, GROUP, score)

            yield call(
                "unique_object_group",
                selected,
            )


def relational_collection_expressions():
    """Construct nested predicates over pairs of objects."""
    objects = call("objects", GRID, integer(4))

    same_color = call(
        "equal_color",
        call("color_of", OBJ),
        call("color_of", OTHER),
    )

    for attribute in ("area", "width", "height"):
        for comparison in ("greater_than", "less_than"):
            relation = call(
                comparison,
                call(attribute, OTHER),
                call(attribute, OBJ),
            )

            related_objects = filter_by(
                objects,
                OTHER,
                call("and_bool", same_color, relation),
            )

            exists = call(
                "greater_than",
                call("count_objects", related_objects),
                integer(0),
            )

            yield filter_by(objects, OBJ, exists)


def multicolor_collection_expressions():
    for connectivity in (4, 8):
        objects = call(
            "multicolor_objects",
            GRID,
            integer(connectivity),
        )

        yield objects

        for attribute in (
            "multicolor_area",
            "multicolor_width",
            "multicolor_height",
        ):
            score = call(attribute, MULTI)

            yield argmax(objects, MULTI, score)
            yield argmin(objects, MULTI, score)


# Region expressions

def base_region_expressions(input_colors: tuple[int, ...]):
    """Generate spatial selections from the input scene."""
    yield call("foreground_region", GRID)

    for expression in color_expressions(input_colors):
        yield call("color_region", GRID, expression)

    # Prioritize simple ranking expressions before larger vocabularies.
    for connectivity in (4, 8):
        objects = call("objects", GRID, integer(connectivity))

        for rank in (argmax, argmin):
            yield call(
                "object_set_region",
                rank(objects, OBJ, call("area", OBJ)),
            )

        multicolor_objects = call(
            "multicolor_objects",
            GRID,
            integer(connectivity),
        )

        for rank in (argmax, argmin):
            yield call(
                "multicolor_object_set_region",
                rank(
                    multicolor_objects,
                    MULTI,
                    call("multicolor_area", MULTI),
                ),
            )

    for collection in grouped_collection_expressions():
        yield call("object_set_region", collection)

    for collection in relational_collection_expressions():
        yield call("object_set_region", collection)

    for collection in object_collection_expressions(input_colors):
        yield call("object_set_region", collection)

    for collection in multicolor_collection_expressions():
        yield call("multicolor_object_set_region", collection)


def region_expressions(input_colors: tuple[int, ...]):
    """Compose spatial selections with region algebra."""
    base = tuple(unique_expressions(
        base_region_expressions(input_colors)
    ))

    # Preserve some budget for derived regions.
    for region in base[:16]:
        yield region

    for region in base[:12]:
        bounding_box = call("bounding_box_region", region)

        yield bounding_box

        yield call(
            "region_difference",
            bounding_box,
            region,
        )

    yield from base[16:]

    for region in base[:12]:
        yield call(
            "region_difference",
            call("grid_region", GRID),
            region,
        )


# Integer expressions

def integer_expressions(
    observed_values: tuple[int, ...],
    regions: tuple[Expression, ...],
):
    """Generate sizes, counts, dimensions, and small constants."""
    yield integer(1)
    yield integer(2)

    yield call("grid_height", GRID)
    yield call("grid_width", GRID)

    for connectivity in (4, 8):
        objects = call("objects", GRID, integer(connectivity))

        yield call("count_objects", objects)

        multicolor_objects = call(
            "multicolor_objects",
            GRID,
            integer(connectivity),
        )

        yield call("count_multicolor_objects", multicolor_objects)

    for value in observed_values:
        yield integer(value)

    for region in regions[:12]:
        yield call("region_area", region)
        yield call("region_height", region)
        yield call("region_width", region)

    for name in ("grid_height", "grid_width"):
        dimension = call(name, GRID)

        yield call("multiply", dimension, integer(2))
        yield call("floor_divide", dimension, integer(2))


# Grid expressions

def grid_expressions(
    regions: tuple[Expression, ...],
    geometry_names: tuple[str, ...],
):
    """Generate reusable intermediate grids."""
    yield GRID

    for name in geometry_names:
        if name != "identity":
            yield call(name, GRID)

    for region in regions:
        yield call("crop_selected_region", GRID, region)
        yield call("crop_region", GRID, region)