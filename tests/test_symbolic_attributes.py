import pytest

from src.arc_symbolic.objects import ARCObject
from src.arc_symbolic.multicolor import MultiColorObject
from src.arc_symbolic.symbolic import (
    SymbolicType,
    ExecutionContext,
    Variable,
    Call,
    color,
    position,
    evaluate,
    ValidationError,
)
from src.arc_symbolic.symbolic.primitives import build_registry


T = SymbolicType


@pytest.fixture
def registry():
    return build_registry()


@pytest.fixture
def mono():
    return ARCObject(
        id=0,
        color=2,
        cells=((2, 3), (3, 3), (3, 4)),
    )


@pytest.fixture
def multi():
    return MultiColorObject(
        id=0,
        colored_cells=(
            (2, 3, 1),
            (3, 3, 2),
            (3, 4, 1),
        ),
    )


@pytest.mark.parametrize(
    "name, expected, return_type",
    [
        ("area", 3, T.INTEGER),
        ("width", 2, T.INTEGER),
        ("height", 2, T.INTEGER),
        ("color_of", 2, T.COLOR),
        ("position_of", (2, 3), T.POSITION),
        (
            "occupied_region",
            frozenset({(2, 3), (3, 3), (3, 4)}),
            T.REGION,
        ),
        (
            "normalized_shape",
            frozenset({(0, 0), (1, 0), (1, 1)}),
            T.REGION,
        ),
    ],
)
def test_monochromatic_attributes(
    registry, mono, name, expected, return_type
):
    context = ExecutionContext().with_binding(
        "obj", mono, T.OBJECT
    )

    expression = Call(
        name,
        (Variable("obj", T.OBJECT),),
    )

    assert evaluate(
        expression, context, registry,
        expected_type=return_type,
    ) == expected


@pytest.mark.parametrize(
    "name, expected, return_type",
    [
        ("multicolor_area", 3, T.INTEGER),
        ("multicolor_width", 2, T.INTEGER),
        ("multicolor_height", 2, T.INTEGER),
        ("multicolor_position_of", (2, 3), T.POSITION),
        (
            "multicolor_occupied_region",
            frozenset({(2, 3), (3, 3), (3, 4)}),
            T.REGION,
        ),
        (
            "multicolor_normalized_shape",
            frozenset({(0, 0), (1, 0), (1, 1)}),
            T.REGION,
        ),
    ],
)
def test_multicolor_attributes(
    registry, multi, name, expected, return_type
):
    context = ExecutionContext().with_binding(
        "obj", multi, T.MULTICOLOR_OBJECT
    )

    expression = Call(
        name,
        (Variable("obj", T.MULTICOLOR_OBJECT),),
    )

    assert evaluate(
        expression, context, registry,
        expected_type=return_type,
    ) == expected


@pytest.mark.parametrize(
    "target_color, expected",
    [
        (1, frozenset({(2, 3), (3, 4)})),
        (2, frozenset({(3, 3)})),
        (9, frozenset()),
    ],
)
def test_multicolor_color_region(
    registry, multi, target_color, expected
):
    context = ExecutionContext().with_binding(
        "obj", multi, T.MULTICOLOR_OBJECT
    )

    expression = Call(
        "multicolor_color_region",
        (
            Variable("obj", T.MULTICOLOR_OBJECT),
            color(target_color),
        ),
    )

    assert evaluate(
        expression, context, registry
    ) == expected


def test_multicolor_has_no_implicit_single_color(registry, multi):
    context = ExecutionContext().with_binding(
        "obj", multi, T.MULTICOLOR_OBJECT
    )

    expression = Call(
        "color_of",
        (Variable("obj", T.MULTICOLOR_OBJECT),),
    )

    with pytest.raises(ValidationError):
        evaluate(expression, context, registry)


def test_monochromatic_and_multicolor_remain_distinct(
    registry, mono
):
    context = ExecutionContext().with_binding(
        "obj", mono, T.OBJECT
    )

    expression = Call(
        "multicolor_area",
        (Variable("obj", T.OBJECT),),
    )

    with pytest.raises(ValidationError):
        evaluate(expression, context, registry)


def test_normalized_shape_is_translation_invariant(registry):
    first = ARCObject(
        0, 1, ((0, 0), (1, 0), (1, 1))
    )

    second = ARCObject(
        1, 2, ((3, 4), (4, 4), (4, 5))
    )

    expression = Call(
        "normalized_shape",
        (Variable("obj", T.OBJECT),),
    )

    first_context = ExecutionContext().with_binding(
        "obj", first, T.OBJECT
    )

    second_context = ExecutionContext().with_binding(
        "obj", second, T.OBJECT
    )

    assert evaluate(
        expression, first_context, registry
    ) == evaluate(
        expression, second_context, registry
    )


@pytest.mark.parametrize(
    "name, expected",
    [
        ("grid_height", 2),
        ("grid_width", 3),
    ],
)
def test_grid_dimensions(registry, name, expected):
    context = ExecutionContext.from_grid([
        [0, 1, 2],
        [3, 4, 5],
    ])

    expression = Call(
        name,
        (Variable("grid", T.GRID),),
    )

    assert evaluate(
        expression, context, registry
    ) == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("cell_position", (1, 0)),
        ("cell_color", 7),
    ],
)
def test_composed_cell_attributes(registry, name, expected):
    context = ExecutionContext.from_grid([
        [0, 1],
        [7, 3],
    ])

    expression = Call(
        name,
        (
            Call(
                "cell_at",
                (
                    Variable("grid", T.GRID),
                    position(1, 0),
                ),
            ),
        ),
    )

    assert evaluate(
        expression, context, registry
    ) == expected


def test_attributes_do_not_modify_objects(registry, mono):
    original_cells = mono.cells

    context = ExecutionContext().with_binding(
        "obj", mono, T.OBJECT
    )

    variable = Variable("obj", T.OBJECT)

    for name in (
        "area", "width", "height", "color_of",
        "position_of", "occupied_region", "normalized_shape",
    ):
        evaluate(
            Call(name, (variable,)),
            context, registry,
        )

    assert mono.cells == original_cells
    assert mono.color == 2