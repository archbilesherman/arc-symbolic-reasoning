import pytest

from src.arc_symbolic.symbolic import (
    SymbolicType,
    ExecutionContext,
    Variable,
    Call,
    integer,
    color,
    boolean,
    position,
    vector,
    evaluate,
    ValidationError,
    ApplicabilityError,
)
from src.arc_symbolic.symbolic.primitives import build_registry


T = SymbolicType


@pytest.fixture
def registry():
    return build_registry()


@pytest.mark.parametrize(
    "name, a, b, expected",
    [
        ("add", 2, 3, 5),
        ("subtract", 2, 3, -1),
        ("multiply", -2, 3, -6),
        ("floor_divide", 7, 2, 3),
        ("floor_divide", -7, 2, -4),
        ("modulo", 7, 2, 1),
        ("modulo", -7, 2, 1),
        ("minimum", 3, 5, 3),
        ("maximum", 3, 5, 5),
    ],
)
def test_binary_arithmetic(registry, name, a, b, expected):
    expression = Call(name, (integer(a), integer(b)))

    assert evaluate(
        expression, ExecutionContext(), registry,
        expected_type=T.INTEGER,
    ) == expected


@pytest.mark.parametrize(
    "name, value, expected",
    [
        ("absolute", -5, 5),
        ("absolute", 0, 0),
        ("absolute", 5, 5),
        ("negate", 5, -5),
        ("negate", -5, 5),
    ],
)
def test_unary_arithmetic(registry, name, value, expected):
    expression = Call(name, (integer(value),))

    assert evaluate(
        expression, ExecutionContext(), registry
    ) == expected


@pytest.mark.parametrize("name", ["floor_divide", "modulo"])
def test_zero_divisor(registry, name):
    expression = Call(name, (integer(5), integer(0)))

    with pytest.raises(ApplicabilityError):
        evaluate(expression, ExecutionContext(), registry)


@pytest.mark.parametrize(
    "name, left, right, expected",
    [
        ("equal_integer", integer(2), integer(2), True),
        ("equal_integer", integer(2), integer(3), False),
        ("not_equal_integer", integer(2), integer(3), True),
        ("not_equal_integer", integer(2), integer(2), False),
        ("equal_color", color(1), color(1), True),
        ("equal_color", color(1), color(2), False),
        ("not_equal_color", color(1), color(2), True),
        ("equal_boolean", boolean(True), boolean(True), True),
        ("equal_boolean", boolean(True), boolean(False), False),
        ("equal_position", position(1, 2), position(1, 2), True),
        ("equal_position", position(1, 2), position(2, 1), False),
        ("equal_vector", vector(-1, 2), vector(-1, 2), True),
        ("equal_vector", vector(-1, 2), vector(1, 2), False),
        ("less_than", integer(2), integer(3), True),
        ("less_than", integer(3), integer(3), False),
        ("less_equal", integer(3), integer(3), True),
        ("greater_than", integer(3), integer(2), True),
        ("greater_than", integer(2), integer(3), False),
        ("greater_equal", integer(3), integer(3), True),
    ],
)
def test_comparisons(registry, name, left, right, expected):
    expression = Call(name, (left, right))

    assert evaluate(
        expression, ExecutionContext(), registry,
        expected_type=T.BOOLEAN,
    ) is expected


@pytest.mark.parametrize("a", [True, False])
@pytest.mark.parametrize("b", [True, False])
def test_boolean_composition(registry, a, b):
    context = ExecutionContext()

    conjunction = Call(
        "and_bool",
        (boolean(a), boolean(b)),
    )

    disjunction = Call(
        "or_bool",
        (boolean(a), boolean(b)),
    )

    assert evaluate(
        conjunction, context, registry
    ) is (a and b)

    assert evaluate(
        disjunction, context, registry
    ) is (a or b)


@pytest.mark.parametrize("value", [True, False])
def test_boolean_negation(registry, value):
    expression = Call("not_bool", (boolean(value),))

    assert evaluate(
        expression, ExecutionContext(), registry
    ) is (not value)


@pytest.mark.parametrize(
    "expression",
    [
        Call("add", (integer(2), color(3))),
        Call("equal_integer", (color(2), integer(2))),
        Call("equal_position", (position(2, 3), vector(2, 3))),
        Call("greater_than", (boolean(True), integer(0))),
        Call("and_bool", (boolean(True), integer(1))),
    ],
)
def test_semantically_invalid_compositions(registry, expression):
    with pytest.raises(ValidationError):
        evaluate(expression, ExecutionContext(), registry)


def test_region_equality(registry):
    context = ExecutionContext().with_binding(
        "a", {(0, 0), (1, 1)}, T.REGION
    ).with_binding(
        "b", {(1, 1), (0, 0)}, T.REGION
    )

    expression = Call(
        "equal_region",
        (
            Variable("a", T.REGION),
            Variable("b", T.REGION),
        ),
    )

    assert evaluate(expression, context, registry) is True


@pytest.mark.parametrize(
    "other, expected",
    [
        ([[1, 2]], True),
        ([[1, 3]], False),
        ([[1], [2]], False),
    ],
)
def test_grid_equality(registry, other, expected):
    context = ExecutionContext.from_grid(
        [[1, 2]]
    ).with_binding(
        "other", other, T.GRID
    )

    expression = Call(
        "equal_grid",
        (
            Variable("grid", T.GRID),
            Variable("other", T.GRID),
        ),
    )

    assert evaluate(expression, context, registry) is expected


def test_boolean_calls_are_eager(registry):
    undefined = Call(
        "equal_integer",
        (
            Call("floor_divide", (integer(1), integer(0))),
            integer(1),
        ),
    )

    expression = Call(
        "and_bool",
        (boolean(False), undefined),
    )

    with pytest.raises(ApplicabilityError):
        evaluate(expression, ExecutionContext(), registry)


def test_nested_arithmetic_and_logic(registry):
    expression = Call(
        "greater_than",
        (
            Call(
                "multiply",
                (
                    Call("add", (integer(2), integer(3))),
                    integer(2),
                ),
            ),
            integer(8),
        ),
    )

    assert evaluate(
        expression, ExecutionContext(), registry
    ) is True


def test_constructed_square_concept(registry):
    grid = Variable("grid", T.GRID)

    obj = Call(
        "unique_object",
        (Call("objects", (grid, integer(4))),),
    )

    expression = Call(
        "equal_integer",
        (
            Call("width", (obj,)),
            Call("height", (obj,)),
        ),
    )

    demonstrations = [
        ([[1, 1], [1, 1]], True),
        ([[1, 1, 1]], False),
        ([[1, 1], [1, 0]], True),
    ]

    for input_grid, expected in demonstrations:
        context = ExecutionContext.from_grid(input_grid)

        assert evaluate(
            expression, context, registry
        ) is expected


def test_constructed_solid_rectangle_concept(registry):
    grid = Variable("grid", T.GRID)

    obj = Call(
        "unique_object",
        (Call("objects", (grid, integer(4))),),
    )

    expression = Call(
        "equal_integer",
        (
            Call("area", (obj,)),
            Call(
                "multiply",
                (
                    Call("width", (obj,)),
                    Call("height", (obj,)),
                ),
            ),
        ),
    )

    demonstrations = [
        ([[1, 1], [1, 1]], True),
        ([[1, 1, 1]], True),
        ([[1, 1], [1, 0]], False),
    ]

    for input_grid, expected in demonstrations:
        context = ExecutionContext.from_grid(input_grid)

        assert evaluate(
            expression, context, registry
        ) is expected