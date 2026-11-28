import pytest

from src.arc_symbolic.symbolic import (
    SymbolicType,
    ExecutionContext,
    Variable,
    Call,
    integer,
    color,
    position,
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
    "connectivity, expected_count",
    [(4, 2), (8, 1)],
)
def test_monochromatic_connectivity(
    registry, connectivity, expected_count
):
    context = ExecutionContext.from_grid([
        [1, 0],
        [0, 1],
    ])

    expression = Call(
        "objects",
        (GRID, integer(connectivity)),
    )

    result = evaluate(
        expression, context, registry,
        expected_type=T.OBJECT_SET,
    )

    assert len(result) == expected_count
    assert sum(obj.area for obj in result) == 2


@pytest.mark.parametrize(
    "connectivity, expected_count",
    [(4, 2), (8, 1)],
)
def test_multicolor_connectivity(
    registry, connectivity, expected_count
):
    context = ExecutionContext.from_grid([
        [1, 0],
        [0, 2],
    ])

    expression = Call(
        "multicolor_objects",
        (GRID, integer(connectivity)),
    )

    result = evaluate(
        expression, context, registry,
        expected_type=T.MULTICOLOR_OBJECT_SET,
    )

    assert len(result) == expected_count
    assert sum(obj.area for obj in result) == 2


def test_monochromatic_and_multicolor_differ(registry):
    context = ExecutionContext.from_grid([
        [1, 2],
        [0, 0],
    ])

    mono = evaluate(
        Call("objects", (GRID, integer(4))),
        context, registry,
    )

    multi = evaluate(
        Call("multicolor_objects", (GRID, integer(4))),
        context, registry,
    )

    assert len(mono) == 2
    assert len(multi) == 1
    assert multi[0].color_set == frozenset({1, 2})


@pytest.mark.parametrize(
    "name",
    ["objects", "multicolor_objects"],
)
def test_empty_scene(registry, name):
    context = ExecutionContext.from_grid([
        [0, 0],
        [0, 0],
    ])

    result = evaluate(
        Call(name, (GRID, integer(4))),
        context, registry,
    )

    assert result == ()


@pytest.mark.parametrize(
    "name",
    ["objects", "multicolor_objects"],
)
@pytest.mark.parametrize("connectivity", [-1, 0, 6, 9])
def test_invalid_connectivity(registry, name, connectivity):
    context = ExecutionContext.from_grid([[1]])

    expression = Call(
        name,
        (GRID, integer(connectivity)),
    )

    with pytest.raises(ApplicabilityError):
        evaluate(expression, context, registry)


def test_connectivity_requires_integer(registry):
    context = ExecutionContext.from_grid([[1]])

    expression = Call(
        "objects",
        (GRID, color(4)),
    )

    with pytest.raises(ValidationError):
        evaluate(expression, context, registry)


def test_grid_region(registry):
    context = ExecutionContext.from_grid([
        [0, 1, 2],
        [3, 0, 4],
    ])

    result = evaluate(
        Call("grid_region", (GRID,)),
        context, registry,
    )

    assert result == frozenset({
        (0, 0), (0, 1), (0, 2),
        (1, 0), (1, 1), (1, 2),
    })


@pytest.mark.parametrize(
    "target_color, expected",
    [
        (0, frozenset({(0, 0), (1, 1)})),
        (1, frozenset({(0, 1), (1, 2)})),
        (2, frozenset({(0, 2), (1, 0)})),
        (9, frozenset()),
    ],
)
def test_color_region(registry, target_color, expected):
    context = ExecutionContext.from_grid([
        [0, 1, 2],
        [2, 0, 1],
    ])

    expression = Call(
        "color_region",
        (GRID, color(target_color)),
    )

    assert evaluate(
        expression, context, registry
    ) == expected


def test_foreground_region(registry):
    context = ExecutionContext.from_grid([
        [0, 1],
        [2, 0],
    ])

    result = evaluate(
        Call("foreground_region", (GRID,)),
        context, registry,
    )

    assert result == frozenset({(0, 1), (1, 0)})


def test_empty_foreground_region(registry):
    context = ExecutionContext.from_grid([[0]])

    assert evaluate(
        Call("foreground_region", (GRID,)),
        context, registry,
    ) == frozenset()


def test_cell_at(registry):
    context = ExecutionContext.from_grid([
        [0, 1],
        [2, 3],
    ])

    result = evaluate(
        Call("cell_at", (GRID, position(1, 0))),
        context, registry,
        expected_type=T.CELL,
    )

    assert result == (1, 0, 2)


@pytest.mark.parametrize(
    "coordinates",
    [(2, 0), (0, 2), (10, 10)],
)
def test_cell_outside_grid(registry, coordinates):
    context = ExecutionContext.from_grid([
        [0, 1],
        [2, 3],
    ])

    expression = Call(
        "cell_at",
        (GRID, position(*coordinates)),
    )

    with pytest.raises(ApplicabilityError):
        evaluate(expression, context, registry)


def test_same_region_expression_across_inputs(registry):
    expression = Call(
        "color_region",
        (GRID, color(2)),
    )

    examples = [
        (
            [[2, 0], [0, 2]],
            frozenset({(0, 0), (1, 1)}),
        ),
        (
            [[0, 2, 2]],
            frozenset({(0, 1), (0, 2)}),
        ),
        (
            [[1, 1]],
            frozenset(),
        ),
    ]

    for grid, expected in examples:
        context = ExecutionContext.from_grid(grid)

        assert evaluate(
            expression, context, registry
        ) == expected


def test_production_registry_is_independent():
    first = build_registry()
    second = build_registry()

    assert first is not second
    assert first.names == second.names

    from src.arc_symbolic.symbolic import Primitive

    first.register(
        Primitive("constant", (), T.INTEGER, lambda: 1)
    )

    assert first.contains("constant")
    assert not second.contains("constant")


def test_all_primitive_families_registered(registry):
    from src.arc_symbolic.symbolic.primitives import (
        ENTITY_PRIMITIVES,
        ATTRIBUTE_PRIMITIVES,
        SPATIAL_PRIMITIVES,
        ARITHMETIC_PRIMITIVES,
        LOGIC_PRIMITIVES,
        COLLECTION_PRIMITIVES,
        COLOR_PRIMITIVES,
        TRANSFORMATION_PRIMITIVES,
    )

    expected = (
        ENTITY_PRIMITIVES
        + ATTRIBUTE_PRIMITIVES
        + SPATIAL_PRIMITIVES
        + ARITHMETIC_PRIMITIVES
        + LOGIC_PRIMITIVES
        + COLLECTION_PRIMITIVES
        + COLOR_PRIMITIVES
        + TRANSFORMATION_PRIMITIVES
    )

    assert len(registry) == len(expected)

    for primitive in expected:
        assert registry.get(primitive.name) is primitive