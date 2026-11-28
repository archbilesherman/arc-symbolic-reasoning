from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from src.arc_symbolic.symbolic.types import (
    SymbolicType,
    SymbolicValueError,
)
from src.arc_symbolic.symbolic.expressions import (
    Literal,
    Variable,
    Call,
    children,
    walk,
    format_expression,
    boolean,
    integer,
    color,
    position,
    vector,
    cell,
)


T = SymbolicType


@pytest.mark.parametrize(
    "expression, expected_value, expected_type",
    [
        (boolean(True), True, T.BOOLEAN),
        (boolean(False), False, T.BOOLEAN),
        (integer(5), 5, T.INTEGER),
        (integer(-3), -3, T.INTEGER),
        (color(2), 2, T.COLOR),
        (position(2, 4), (2, 4), T.POSITION),
        (vector(-2, 4), (-2, 4), T.VECTOR),
        (cell(1, 2, 3), (1, 2, 3), T.CELL),
    ],
)
def test_literal_constructors(
    expression,
    expected_value,
    expected_type,
):
    assert isinstance(expression, Literal)
    assert expression.value == expected_value
    assert expression.symbolic_type is expected_type


def test_literal_normalizes_numpy_integer():
    expression = integer(np.int64(5))

    assert expression.value == 5
    assert type(expression.value) is int


def test_literal_normalizes_mutable_position():
    coordinates = [2, 4]

    expression = Literal(coordinates, T.POSITION)

    coordinates[0] = 9

    assert expression.value == (2, 4)


@pytest.mark.parametrize(
    "value, symbolic_type",
    [
        (True, T.INTEGER),
        (10, T.COLOR),
        ((-1, 2), T.POSITION),
        ((0, 1, 10), T.CELL),
        (3, "integer"),
    ],
)
def test_invalid_literals(value, symbolic_type):
    with pytest.raises(SymbolicValueError):
        Literal(value, symbolic_type)


@pytest.mark.parametrize(
    "symbolic_type",
    [
        T.GRID,
        T.OBJECT,
        T.OBJECT_SET,
        T.MULTICOLOR_OBJECT,
        T.MULTICOLOR_OBJECT_SET,
        T.REGION,
    ],
)
def test_unsupported_literal_types(symbolic_type):
    with pytest.raises(SymbolicValueError):
        Literal(None, symbolic_type)


def test_variable_construction():
    variable = Variable("grid", T.GRID)

    assert variable.name == "grid"
    assert variable.symbolic_type is T.GRID


@pytest.mark.parametrize(
    "name",
    ["", "two words", "1variable", "a-b", None],
)
def test_invalid_variable_names(name):
    with pytest.raises(ValueError):
        Variable(name, T.INTEGER)


def test_invalid_variable_type():
    with pytest.raises(SymbolicValueError):
        Variable("value", "integer")


def test_call_construction():
    expression = Call(
        "add",
        (integer(2), integer(3)),
    )

    assert expression.name == "add"
    assert expression.arguments == (
        integer(2),
        integer(3),
    )


def test_zero_argument_call():
    expression = Call("constant")

    assert expression.arguments == ()


@pytest.mark.parametrize(
    "name",
    ["", "two words", "1primitive", "a-b", None],
)
def test_invalid_primitive_call_names(name):
    with pytest.raises(ValueError):
        Call(name)


def test_mutable_call_arguments_are_rejected():
    with pytest.raises(TypeError):
        Call("add", [integer(2), integer(3)])


@pytest.mark.parametrize(
    "arguments",
    [
        (1, 2),
        (integer(2), 3),
        (None,),
        ("variable",),
    ],
)
def test_invalid_call_arguments(arguments):
    with pytest.raises(TypeError):
        Call("operation", arguments)


def test_nested_expression_construction():
    expression = Call(
        "equal_integer",
        (
            Call("add", (integer(2), integer(3))),
            integer(5),
        ),
    )

    assert isinstance(expression.arguments[0], Call)
    assert isinstance(expression.arguments[1], Literal)


def test_literal_is_immutable():
    expression = integer(5)

    with pytest.raises(FrozenInstanceError):
        expression.value = 10


def test_variable_is_immutable():
    expression = Variable("grid", T.GRID)

    with pytest.raises(FrozenInstanceError):
        expression.name = "other"


def test_call_is_immutable():
    expression = Call("add", (integer(2), integer(3)))

    with pytest.raises(FrozenInstanceError):
        expression.arguments = (integer(5),)


def test_structural_equality():
    first = Call("add", (integer(2), integer(3)))
    second = Call("add", (integer(2), integer(3)))

    assert first == second
    assert first is not second


def test_structural_equality_preserves_argument_order():
    first = Call("add", (integer(2), integer(3)))
    second = Call("add", (integer(3), integer(2)))

    assert first != second


def test_nested_structural_equality():
    first = Call(
        "add",
        (
            Call("add", (integer(1), integer(2))),
            integer(3),
        ),
    )

    second = Call(
        "add",
        (
            Call("add", (integer(1), integer(2))),
            integer(3),
        ),
    )

    assert first == second


def test_semantically_distinct_literals():
    assert integer(3) != color(3)
    assert integer(1) != boolean(True)
    assert position(2, 4) != vector(2, 4)


def test_semantically_distinct_variables():
    assert Variable("value", T.INTEGER) != Variable(
        "value",
        T.COLOR,
    )


def test_expression_hashability():
    first = Call("add", (integer(2), integer(3)))
    second = Call("add", (integer(2), integer(3)))
    third = Call("add", (integer(3), integer(2)))

    assert hash(first) == hash(second)
    assert len({first, second, third}) == 2


@pytest.mark.parametrize(
    "expression",
    [
        boolean(True),
        integer(3),
        color(3),
        position(2, 4),
        vector(-2, 4),
        cell(1, 2, 3),
        Variable("grid", T.GRID),
        Call("constant"),
    ],
)
def test_supported_expression_hashability(expression):
    assert isinstance(hash(expression), int)


def test_expression_can_be_dictionary_key():
    expression = Call("add", (integer(2), integer(3)))

    cache = {expression: 5}

    equivalent = Call(
        "add",
        (integer(2), integer(3)),
    )

    assert cache[equivalent] == 5


def test_leaf_children():
    assert children(integer(3)) == ()
    assert children(Variable("grid", T.GRID)) == ()


def test_call_children():
    expression = Call("add", (integer(2), integer(3)))

    assert children(expression) == (
        integer(2),
        integer(3),
    )


def test_preorder_tree_traversal():
    inner = Call("add", (integer(2), integer(3)))

    expression = Call(
        "equal_integer",
        (inner, integer(5)),
    )

    assert list(walk(expression)) == [
        expression,
        inner,
        integer(2),
        integer(3),
        integer(5),
    ]


def test_walk_preserves_repeated_subexpressions():
    inner = Call("add", (integer(1), integer(2)))

    expression = Call("add", (inner, inner))

    assert len(list(walk(expression))) == 7


def test_invalid_expression_inspection():
    with pytest.raises(TypeError):
        children(5)

    with pytest.raises(TypeError):
        list(walk(5))

    with pytest.raises(TypeError):
        format_expression(5)


def test_literal_formatting():
    assert format_expression(integer(3)) == "integer(3)"
    assert format_expression(color(3)) == "color(3)"
    assert format_expression(boolean(True)) == "boolean(True)"


def test_variable_formatting():
    expression = Variable("grid", T.GRID)

    assert format_expression(expression) == "grid:grid"


def test_zero_argument_call_formatting():
    assert format_expression(Call("constant")) == "constant()"


def test_nested_expression_formatting():
    expression = Call(
        "equal_integer",
        (
            Call("add", (integer(2), integer(3))),
            integer(5),
        ),
    )

    assert format_expression(expression) == (
        "equal_integer(add(integer(2), integer(3)), integer(5))"
    )