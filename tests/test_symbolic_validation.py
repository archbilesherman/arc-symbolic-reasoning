import pytest

from src.arc_symbolic.symbolic import (
    SymbolicType,
    Primitive,
    PrimitiveRegistry,
    Variable,
    Call,
    integer,
    color,
    boolean,
    position,
    vector,
    ValidationError,
    validate_expression,
    is_well_typed,
)


T = SymbolicType


@pytest.fixture
def registry():
    return PrimitiveRegistry([
        Primitive(
            "add",
            (T.INTEGER, T.INTEGER),
            T.INTEGER,
            lambda a, b: a + b,
        ),
        Primitive(
            "equal_integer",
            (T.INTEGER, T.INTEGER),
            T.BOOLEAN,
            lambda a, b: a == b,
        ),
        Primitive(
            "subtract_positions",
            (T.POSITION, T.POSITION),
            T.VECTOR,
            lambda a, b: (
                a[0] - b[0],
                a[1] - b[1],
            ),
        ),
        Primitive(
            "identity_grid",
            (T.GRID,),
            T.GRID,
            lambda grid: grid,
        ),
        Primitive(
            "constant",
            (),
            T.INTEGER,
            lambda: 5,
        ),
    ])


@pytest.mark.parametrize(
    "expression, expected",
    [
        (integer(5), T.INTEGER),
        (color(3), T.COLOR),
        (boolean(True), T.BOOLEAN),
        (position(2, 4), T.POSITION),
        (vector(-2, 4), T.VECTOR),
    ],
)
def test_literal_type_inference(
    registry,
    expression,
    expected,
):
    assert validate_expression(
        expression,
        registry,
    ) is expected


def test_variable_type_inference(registry):
    expression = Variable("grid", T.GRID)

    assert validate_expression(
        expression,
        registry,
        {"grid": T.GRID},
    ) is T.GRID


def test_undeclared_variable(registry):
    expression = Variable("value", T.INTEGER)

    with pytest.raises(
        ValidationError,
        match="undeclared variable",
    ):
        validate_expression(expression, registry)


def test_variable_type_mismatch(registry):
    expression = Variable("value", T.INTEGER)

    with pytest.raises(
        ValidationError,
        match="declared type color",
    ):
        validate_expression(
            expression,
            registry,
            {"value": T.COLOR},
        )


def test_primitive_call_type_inference(registry):
    expression = Call(
        "add",
        (integer(2), integer(3)),
    )

    assert validate_expression(
        expression,
        registry,
    ) is T.INTEGER


def test_zero_argument_call_validation(registry):
    expression = Call("constant")

    assert validate_expression(
        expression,
        registry,
    ) is T.INTEGER


def test_nested_expression_validation(registry):
    expression = Call(
        "equal_integer",
        (
            Call("add", (integer(2), integer(3))),
            integer(5),
        ),
    )

    assert validate_expression(
        expression,
        registry,
    ) is T.BOOLEAN


@pytest.mark.parametrize(
    "arguments",
    [
        (),
        (integer(2),),
        (integer(1), integer(2), integer(3)),
    ],
)
def test_incorrect_argument_count(registry, arguments):
    expression = Call("add", arguments)

    with pytest.raises(
        ValidationError,
        match="expects 2 arguments",
    ):
        validate_expression(expression, registry)


def test_zero_argument_primitive_rejects_arguments(
    registry,
):
    expression = Call("constant", (integer(1),))

    with pytest.raises(
        ValidationError,
        match="expects 0 arguments",
    ):
        validate_expression(expression, registry)


def test_semantic_argument_type_mismatch(registry):
    expression = Call(
        "add",
        (integer(2), color(3)),
    )

    with pytest.raises(
        ValidationError,
        match="expected integer; received color",
    ):
        validate_expression(expression, registry)


def test_nested_argument_type_mismatch(registry):
    expression = Call(
        "add",
        (
            Call(
                "equal_integer",
                (integer(2), integer(2)),
            ),
            integer(3),
        ),
    )

    with pytest.raises(
        ValidationError,
        match="expected integer; received boolean",
    ):
        validate_expression(expression, registry)


def test_nested_validation_error_reports_path(registry):
    expression = Call(
        "equal_integer",
        (
            Call("add", (integer(2), color(3))),
            integer(5),
        ),
    )

    with pytest.raises(ValidationError) as error:
        validate_expression(expression, registry)

    assert "root.equal_integer[0].add[1]" in str(
        error.value
    )


def test_valid_spatial_composition(registry):
    expression = Call(
        "subtract_positions",
        (
            position(4, 5),
            position(1, 2),
        ),
    )

    assert validate_expression(
        expression,
        registry,
    ) is T.VECTOR


def test_position_vector_semantic_distinction(registry):
    expression = Call(
        "subtract_positions",
        (
            position(4, 5),
            vector(1, 2),
        ),
    )

    with pytest.raises(
        ValidationError,
        match="expected position; received vector",
    ):
        validate_expression(expression, registry)


def test_unknown_primitive(registry):
    expression = Call("unknown")

    with pytest.raises(
        ValidationError,
        match="unknown primitive",
    ):
        validate_expression(expression, registry)


def test_unknown_nested_primitive(registry):
    expression = Call(
        "add",
        (Call("unknown"), integer(3)),
    )

    with pytest.raises(ValidationError) as error:
        validate_expression(expression, registry)

    assert "root.add[0]" in str(error.value)


def test_expected_return_type(registry):
    expression = Call(
        "add",
        (integer(2), integer(3)),
    )

    assert validate_expression(
        expression,
        registry,
        expected_type=T.INTEGER,
    ) is T.INTEGER


def test_incorrect_expected_return_type(registry):
    expression = integer(5)

    with pytest.raises(
        ValidationError,
        match="returns integer; expected grid",
    ):
        validate_expression(
            expression,
            registry,
            expected_type=T.GRID,
        )


def test_grid_return_type(registry):
    expression = Call(
        "identity_grid",
        (Variable("grid", T.GRID),),
    )

    assert validate_expression(
        expression,
        registry,
        {"grid": T.GRID},
        expected_type=T.GRID,
    ) is T.GRID


def test_invalid_expected_type(registry):
    with pytest.raises(ValidationError):
        validate_expression(
            integer(3),
            registry,
            expected_type="integer",
        )


def test_invalid_registry():
    with pytest.raises(ValidationError):
        validate_expression(integer(3), {})


def test_invalid_variable_declaration_mapping(registry):
    with pytest.raises(ValidationError):
        validate_expression(
            integer(3),
            registry,
            [("value", T.INTEGER)],
        )


@pytest.mark.parametrize(
    "declarations",
    [
        {"invalid name": T.INTEGER},
        {"value": "integer"},
        {1: T.INTEGER},
    ],
)
def test_invalid_variable_declarations(
    registry,
    declarations,
):
    with pytest.raises(ValidationError):
        validate_expression(
            integer(3),
            registry,
            declarations,
        )


def test_unsupported_expression_type(registry):
    with pytest.raises(ValidationError):
        validate_expression(3, registry)


def test_is_well_typed_accepts_valid_expression(registry):
    assert is_well_typed(
        Call("add", (integer(2), integer(3))),
        registry,
    )


def test_is_well_typed_rejects_invalid_expression(
    registry,
):
    assert not is_well_typed(
        Call("add", (integer(2), color(3))),
        registry,
    )


def test_is_well_typed_checks_expected_type(registry):
    assert not is_well_typed(
        integer(3),
        registry,
        expected_type=T.GRID,
    )


def test_validation_does_not_execute_primitives():
    executions = []

    def implementation(value):
        executions.append(value)
        return value

    registry = PrimitiveRegistry([
        Primitive(
            "tracked",
            (T.INTEGER,),
            T.INTEGER,
            implementation,
        ),
    ])

    expression = Call("tracked", (integer(3),))

    assert validate_expression(
        expression,
        registry,
    ) is T.INTEGER

    assert executions == []


def test_validation_does_not_require_runtime_applicability():
    def undefined_operation():
        raise RuntimeError("This should not execute")

    registry = PrimitiveRegistry([
        Primitive(
            "undefined",
            (),
            T.INTEGER,
            undefined_operation,
        ),
    ])

    assert is_well_typed(
        Call("undefined"),
        registry,
    )