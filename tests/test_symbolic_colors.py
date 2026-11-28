import pytest

from src.arc_symbolic.symbolic import (
    SymbolicType,
    ExecutionContext,
    Variable,
    Call,
    color,
    integer,
    evaluate,
    ApplicabilityError,
    ValidationError,
)
from src.arc_symbolic.symbolic.primitives import build_registry


T = SymbolicType
GRID = Variable("grid", T.GRID)


@pytest.fixture
def registry():
    return build_registry()


@pytest.mark.parametrize(
    "name, grid, expected",
    [
        ("unique_foreground_color", [[0, 2, 2]], 2),
        ("unique_foreground_color", [[7, 7]], 7),
        ("most_common_color", [[0, 0, 1]], 0),
        ("most_common_color", [[2, 2, 0]], 2),
        ("most_common_foreground_color", [[0, 1, 1, 2]], 1),
        ("most_common_foreground_color", [[0, 0, 0, 3]], 3),
        ("least_common_foreground_color", [[0, 1, 1, 2]], 2),
        ("least_common_foreground_color", [[0, 4, 4]], 4),
    ],
)
def test_color_extraction(registry, name, grid, expected):
    context = ExecutionContext.from_grid(grid)
    expression = Call(name, (GRID,))

    assert evaluate(
        expression, context, registry,
        expected_type=T.COLOR,
    ) == expected


@pytest.mark.parametrize(
    "name, grid",
    [
        ("unique_foreground_color", [[0, 0]]),
        ("unique_foreground_color", [[1, 2]]),
        ("most_common_color", [[0, 1]]),
        ("most_common_foreground_color", [[0, 0]]),
        ("most_common_foreground_color", [[1, 2]]),
        ("least_common_foreground_color", [[0, 0]]),
        ("least_common_foreground_color", [[1, 2]]),
    ],
)
def test_ambiguous_or_missing_colors(registry, name, grid):
    context = ExecutionContext.from_grid(grid)

    with pytest.raises(ApplicabilityError):
        evaluate(Call(name, (GRID,)), context, registry)


@pytest.mark.parametrize(
    "region, expected",
    [
        ({(0, 0)}, 1),
        ({(0, 0), (0, 1)}, 1),
        ({(1, 0)}, 0),
        ({(1, 1)}, 2),
    ],
)
def test_unique_region_color(registry, region, expected):
    context = ExecutionContext.from_grid([
        [1, 1],
        [0, 2],
    ]).with_binding("region", region, T.REGION)

    expression = Call(
        "unique_region_color",
        (GRID, Variable("region", T.REGION)),
    )

    assert evaluate(expression, context, registry) == expected


@pytest.mark.parametrize(
    "region",
    [
        set(),
        {(0, 0), (1, 1)},
        {(2, 0)},
    ],
)
def test_invalid_region_color_extraction(registry, region):
    context = ExecutionContext.from_grid([
        [1, 1],
        [0, 2],
    ]).with_binding("region", region, T.REGION)

    expression = Call(
        "unique_region_color",
        (GRID, Variable("region", T.REGION)),
    )

    with pytest.raises(ApplicabilityError):
        evaluate(expression, context, registry)


@pytest.mark.parametrize(
    "target, expected",
    [(0, 2), (1, 3), (2, 1), (9, 0)],
)
def test_count_color(registry, target, expected):
    context = ExecutionContext.from_grid([
        [0, 1, 1],
        [2, 0, 1],
    ])

    expression = Call(
        "count_color",
        (GRID, color(target)),
    )

    assert evaluate(
        expression, context, registry,
        expected_type=T.INTEGER,
    ) == expected


def test_count_color_requires_color_type(registry):
    context = ExecutionContext.from_grid([[1]])

    expression = Call(
        "count_color",
        (GRID, integer(1)),
    )

    with pytest.raises(ValidationError):
        evaluate(expression, context, registry)


def test_dynamic_color_region(registry):
    dominant_color = Call(
        "most_common_foreground_color",
        (GRID,),
    )

    expression = Call(
        "color_region",
        (GRID, dominant_color),
    )

    demonstrations = [
        (
            [[1, 1, 2]],
            frozenset({(0, 0), (0, 1)}),
        ),
        (
            [[2, 3, 3]],
            frozenset({(0, 1), (0, 2)}),
        ),
    ]

    for grid, expected in demonstrations:
        context = ExecutionContext.from_grid(grid)

        assert evaluate(expression, context, registry) == expected