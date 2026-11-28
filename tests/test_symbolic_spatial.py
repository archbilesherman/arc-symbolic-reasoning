import pytest

from src.arc_symbolic.symbolic import (
    SymbolicType,
    Binding,
    ExecutionContext,
    Variable,
    Call,
    color,
    position,
    vector,
    evaluate,
    ApplicabilityError,
    ValidationError,
)
from src.arc_symbolic.symbolic.primitives import build_registry


T = SymbolicType

A = frozenset({(0, 0), (0, 1), (1, 0)})
B = frozenset({(0, 1), (1, 1), (2, 1)})
EMPTY = frozenset()


@pytest.fixture
def registry():
    return build_registry()


def invoke(registry, name, *typed_arguments):
    """Evaluate a primitive using explicitly typed runtime bindings."""
    bindings = {}
    arguments = []

    for index, (value, symbolic_type) in enumerate(typed_arguments):
        variable_name = f"arg{index}"

        bindings[variable_name] = Binding(value, symbolic_type)
        arguments.append(
            Variable(variable_name, symbolic_type)
        )

    return evaluate(
        Call(name, tuple(arguments)),
        ExecutionContext(bindings),
        registry,
    )


@pytest.mark.parametrize(
    "name, arguments, expected",
    [
        (
            "make_position",
            ((2, T.INTEGER), (3, T.INTEGER)),
            (2, 3),
        ),
        (
            "make_vector",
            ((-2, T.INTEGER), (3, T.INTEGER)),
            (-2, 3),
        ),
        (
            "row_of",
            (((2, 3), T.POSITION),),
            2,
        ),
        (
            "column_of",
            (((2, 3), T.POSITION),),
            3,
        ),
        (
            "vector_row",
            (((-2, 3), T.VECTOR),),
            -2,
        ),
        (
            "vector_column",
            (((-2, 3), T.VECTOR),),
            3,
        ),
        (
            "subtract_positions",
            (((1, 5), T.POSITION), ((4, 2), T.POSITION)),
            (-3, 3),
        ),
        (
            "add_vector",
            (((4, 2), T.POSITION), ((-3, 3), T.VECTOR)),
            (1, 5),
        ),
        (
            "add_vectors",
            (((-2, 3), T.VECTOR), ((4, -1), T.VECTOR)),
            (2, 2),
        ),
        (
            "negate_vector",
            (((-2, 3), T.VECTOR),),
            (2, -3),
        ),
    ],
)
def test_spatial_arithmetic(
    registry, name, arguments, expected
):
    assert invoke(
        registry, name, *arguments
    ) == expected


def test_make_position_rejects_negative_coordinates(registry):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            "make_position",
            (-1, T.INTEGER),
            (2, T.INTEGER),
        )


def test_displacement_cannot_create_negative_position(registry):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            "add_vector",
            ((0, 0), T.POSITION),
            ((-1, 2), T.VECTOR),
        )


def test_positions_and_vectors_are_not_interchangeable(registry):
    expression = Call(
        "subtract_positions",
        (
            position(2, 3),
            vector(1, 1),
        ),
    )

    with pytest.raises(ValidationError):
        evaluate(
            expression,
            ExecutionContext(),
            registry,
        )


def test_position_vector_round_trip(registry):
    start = position(4, 2)
    end = position(1, 5)

    displacement = Call(
        "subtract_positions",
        (end, start),
    )

    expression = Call(
        "add_vector",
        (start, displacement),
    )

    assert evaluate(
        expression,
        ExecutionContext(),
        registry,
    ) == (1, 5)


@pytest.mark.parametrize(
    "name, arguments, expected",
    [
        (
            "singleton_region",
            (((2, 3), T.POSITION),),
            frozenset({(2, 3)}),
        ),
        (
            "region_union",
            ((A, T.REGION), (B, T.REGION)),
            A | B,
        ),
        (
            "region_intersection",
            ((A, T.REGION), (B, T.REGION)),
            A & B,
        ),
        (
            "region_difference",
            ((A, T.REGION), (B, T.REGION)),
            A - B,
        ),
        (
            "region_contains",
            ((A, T.REGION), ((0, 1), T.POSITION)),
            True,
        ),
        (
            "region_contains",
            ((A, T.REGION), ((2, 2), T.POSITION)),
            False,
        ),
        (
            "region_area",
            ((A, T.REGION),),
            3,
        ),
        (
            "region_area",
            ((EMPTY, T.REGION),),
            0,
        ),
    ],
)
def test_region_algebra(
    registry, name, arguments, expected
):
    assert invoke(
        registry, name, *arguments
    ) == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("region_union", A),
        ("region_intersection", EMPTY),
        ("region_difference", A),
    ],
)
def test_region_operations_with_empty_region(
    registry, name, expected
):
    assert invoke(
        registry,
        name,
        (A, T.REGION),
        (EMPTY, T.REGION),
    ) == expected


def test_region_difference_is_directional(registry):
    first = invoke(
        registry,
        "region_difference",
        (A, T.REGION),
        (B, T.REGION),
    )

    second = invoke(
        registry,
        "region_difference",
        (B, T.REGION),
        (A, T.REGION),
    )

    assert first != second


@pytest.mark.parametrize(
    "name, expected",
    [
        ("region_top_left", (2, 3)),
        ("region_width", 3),
        ("region_height", 2),
        (
            "bounding_box_region",
            frozenset({
                (2, 3), (2, 4), (2, 5),
                (3, 3), (3, 4), (3, 5),
            }),
        ),
        (
            "normalize_region",
            frozenset({(0, 0), (1, 0), (1, 2)}),
        ),
    ],
)
def test_region_geometry(registry, name, expected):
    region = frozenset({
        (2, 3), (3, 3), (3, 5),
    })

    assert invoke(
        registry,
        name,
        (region, T.REGION),
    ) == expected


@pytest.mark.parametrize(
    "name",
    [
        "region_top_left",
        "region_width",
        "region_height",
        "bounding_box_region",
    ],
)
def test_empty_region_geometry_is_undefined(registry, name):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            name,
            (EMPTY, T.REGION),
        )


def test_normalize_empty_region(registry):
    assert invoke(
        registry,
        "normalize_region",
        (EMPTY, T.REGION),
    ) == EMPTY


def test_translate_empty_region(registry):
    assert invoke(
        registry,
        "translate_region",
        (EMPTY, T.REGION),
        ((-5, -5), T.VECTOR),
    ) == EMPTY


def test_bounding_box_of_single_position(registry):
    region = frozenset({(4, 5)})

    assert invoke(
        registry,
        "bounding_box_region",
        (region, T.REGION),
    ) == region


def test_bounding_box_at_arc_dimension_limit(registry):
    region = frozenset({(0, 0), (29, 29)})

    result = invoke(
        registry,
        "bounding_box_region",
        (region, T.REGION),
    )

    assert len(result) == 900
    assert (0, 29) in result
    assert (29, 0) in result


def test_oversized_bounding_box_rejected(registry):
    region = frozenset({(0, 0), (30, 30)})

    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            "bounding_box_region",
            (region, T.REGION),
        )


def test_translate_region(registry):
    region = frozenset({
        (2, 3), (3, 3), (3, 4),
    })

    result = invoke(
        registry,
        "translate_region",
        (region, T.REGION),
        ((-2, 1), T.VECTOR),
    )

    assert result == frozenset({
        (0, 4), (1, 4), (1, 5),
    })

    assert len(result) == len(region)


def test_translate_region_rejects_negative_positions(registry):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            "translate_region",
            (A, T.REGION),
            ((-1, 0), T.VECTOR),
        )


@pytest.mark.parametrize(
    "region, expected",
    [
        (frozenset({(0, 0), (1, 2)}), True),
        (frozenset({(2, 0)}), False),
        (frozenset({(0, 3)}), False),
        (EMPTY, True),
    ],
)
def test_region_grid_bounds(registry, region, expected):
    grid = [
        [0, 0, 0],
        [0, 0, 0],
    ]

    assert invoke(
        registry,
        "region_in_grid",
        (grid, T.GRID),
        (region, T.REGION),
    ) is expected


def test_normalization_is_translation_invariant(registry):
    original = frozenset({
        (1, 2), (2, 2), (2, 3),
    })

    translated = invoke(
        registry,
        "translate_region",
        (original, T.REGION),
        ((3, 4), T.VECTOR),
    )

    first = invoke(
        registry,
        "normalize_region",
        (original, T.REGION),
    )

    second = invoke(
        registry,
        "normalize_region",
        (translated, T.REGION),
    )

    assert first == second


def test_composed_rectangle_completion_region(registry):
    grid = Variable("grid", T.GRID)

    occupied = Call(
        "foreground_region",
        (grid,),
    )

    expression = Call(
        "region_difference",
        (
            Call("bounding_box_region", (occupied,)),
            occupied,
        ),
    )

    context = ExecutionContext.from_grid([
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1],
    ])

    result = evaluate(
        expression, context, registry,
        expected_type=T.REGION,
    )

    assert result == frozenset({(1, 1)})


def test_same_completion_expression_across_demonstrations(registry):
    occupied = Call(
        "foreground_region",
        (Variable("grid", T.GRID),),
    )

    expression = Call(
        "region_difference",
        (
            Call("bounding_box_region", (occupied,)),
            occupied,
        ),
    )

    demonstrations = [
        (
            [
                [1, 1, 1],
                [1, 0, 1],
                [1, 1, 1],
            ],
            frozenset({(1, 1)}),
        ),
        (
            [
                [2, 2, 2, 2],
                [2, 0, 0, 2],
                [2, 2, 2, 2],
            ],
            frozenset({(1, 1), (1, 2)}),
        ),
        (
            [
                [0, 0, 0],
                [0, 3, 3],
                [0, 3, 0],
            ],
            frozenset({(2, 2)}),
        ),
        (
            [
                [4, 4],
                [4, 4],
            ],
            EMPTY,
        ),
    ]

    for grid, expected in demonstrations:
        context = ExecutionContext.from_grid(grid)

        assert evaluate(
            expression, context, registry
        ) == expected


def test_dynamic_region_alignment_across_demonstrations(registry):
    grid = Variable("grid", T.GRID)

    source = Call(
        "color_region",
        (grid, color(2)),
    )

    reference = Call(
        "color_region",
        (grid, color(1)),
    )

    displacement = Call(
        "subtract_positions",
        (
            Call("region_top_left", (reference,)),
            Call("region_top_left", (source,)),
        ),
    )

    expression = Call(
        "translate_region",
        (source, displacement),
    )

    demonstrations = [
        (
            [[2, 2, 0, 1, 0]],
            frozenset({(0, 3), (0, 4)}),
        ),
        (
            [
                [0, 1, 0],
                [0, 0, 0],
                [2, 2, 0],
            ],
            frozenset({(0, 1), (0, 2)}),
        ),
    ]

    original_hash = hash(expression)

    for grid, expected in demonstrations:
        context = ExecutionContext.from_grid(grid)

        result = evaluate(
            expression, context, registry,
            expected_type=T.REGION,
        )

        assert result == expected

    assert hash(expression) == original_hash