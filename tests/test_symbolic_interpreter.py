import numpy as np
import pytest

from src.arc_symbolic.objects import extract_objects
from src.arc_symbolic.multicolor import extract_multicolor_objects
from src.arc_symbolic.symbolic import (
    SymbolicType,
    Primitive,
    PrimitiveRegistry,
    ExecutionContext,
    Variable,
    Call,
    integer,
    color,
    boolean,
    position,
    vector,
    evaluate,
    validate_expression,
    is_well_typed,
    ValidationError,
    PrimitiveApplicabilityError,
    ApplicabilityError,
    PrimitiveResultError,
)


T = SymbolicType


def unique_object(objects):
    if len(objects) != 1:
        raise PrimitiveApplicabilityError(
            "Expected exactly one object"
        )

    return objects[0]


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
            "multiply",
            (T.INTEGER, T.INTEGER),
            T.INTEGER,
            lambda a, b: a * b,
        ),
        Primitive(
            "equal_integer",
            (T.INTEGER, T.INTEGER),
            T.BOOLEAN,
            lambda a, b: a == b,
        ),
        Primitive(
            "constant",
            (),
            T.INTEGER,
            lambda: 5,
        ),
        Primitive(
            "objects",
            (T.GRID,),
            T.OBJECT_SET,
            extract_objects,
        ),
        Primitive(
            "multicolor_objects",
            (T.GRID,),
            T.MULTICOLOR_OBJECT_SET,
            extract_multicolor_objects,
        ),
        Primitive(
            "count_multicolor_objects",
            (T.MULTICOLOR_OBJECT_SET,),
            T.INTEGER,
            len,
        ),
        Primitive(
            "unique_object",
            (T.OBJECT_SET,),
            T.OBJECT,
            unique_object,
        ),
        Primitive(
            "area",
            (T.OBJECT,),
            T.INTEGER,
            lambda obj: obj.area,
        ),
        Primitive(
            "color_of",
            (T.OBJECT,),
            T.COLOR,
            lambda obj: obj.color,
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
            "rotate_grid",
            (T.GRID,),
            T.GRID,
            lambda grid: np.rot90(grid),
        ),
    ])


@pytest.fixture
def empty_context():
    return ExecutionContext()


@pytest.mark.parametrize(
    "expression, expected",
    [
        (integer(5), 5),
        (color(3), 3),
        (boolean(True), True),
        (boolean(False), False),
        (position(2, 4), (2, 4)),
        (vector(-2, 4), (-2, 4)),
    ],
)
def test_literal_evaluation(
    registry,
    empty_context,
    expression,
    expected,
):
    result = evaluate(
        expression,
        empty_context,
        registry,
    )

    assert result == expected
    assert type(result) is type(expected)


def test_variable_evaluation(registry):
    context = ExecutionContext().with_binding(
        "value",
        7,
        T.INTEGER,
    )

    expression = Variable("value", T.INTEGER)

    assert evaluate(
        expression,
        context,
        registry,
    ) == 7


def test_unbound_variable_rejected(
    registry,
    empty_context,
):
    with pytest.raises(ValidationError):
        evaluate(
            Variable("missing", T.INTEGER),
            empty_context,
            registry,
        )


def test_variable_type_mismatch(registry):
    context = ExecutionContext().with_binding(
        "value",
        3,
        T.COLOR,
    )

    with pytest.raises(ValidationError):
        evaluate(
            Variable("value", T.INTEGER),
            context,
            registry,
        )


def test_zero_argument_primitive_execution(
    registry,
    empty_context,
):
    assert evaluate(
        Call("constant"),
        empty_context,
        registry,
    ) == 5


def test_primitive_execution(registry, empty_context):
    expression = Call(
        "add",
        (integer(2), integer(3)),
    )

    assert evaluate(
        expression,
        empty_context,
        registry,
    ) == 5


def test_nested_primitive_execution(
    registry,
    empty_context,
):
    expression = Call(
        "equal_integer",
        (
            Call("add", (integer(2), integer(3))),
            integer(5),
        ),
    )

    assert evaluate(
        expression,
        empty_context,
        registry,
    ) is True


def test_deeper_expression_execution(
    registry,
    empty_context,
):
    expression = Call(
        "multiply",
        (
            Call("add", (integer(2), integer(3))),
            Call("add", (integer(4), integer(5))),
        ),
    )

    assert evaluate(
        expression,
        empty_context,
        registry,
    ) == 45


def test_spatial_expression_execution(
    registry,
    empty_context,
):
    expression = Call(
        "subtract_positions",
        (
            position(1, 5),
            position(4, 2),
        ),
    )

    assert evaluate(
        expression,
        empty_context,
        registry,
        expected_type=T.VECTOR,
    ) == (-3, 3)


def test_expected_return_type(
    registry,
    empty_context,
):
    assert evaluate(
        integer(5),
        empty_context,
        registry,
        expected_type=T.INTEGER,
    ) == 5


def test_incorrect_expected_return_type(
    registry,
    empty_context,
):
    with pytest.raises(ValidationError):
        evaluate(
            integer(5),
            empty_context,
            registry,
            expected_type=T.GRID,
        )


def test_invalid_context_rejected(registry):
    with pytest.raises(TypeError):
        evaluate(
            integer(5),
            {},
            registry,
        )


def test_unknown_primitive_rejected(
    registry,
    empty_context,
):
    with pytest.raises(ValidationError):
        evaluate(
            Call("unknown"),
            empty_context,
            registry,
        )


def test_invalid_argument_type_rejected(
    registry,
    empty_context,
):
    expression = Call(
        "add",
        (integer(2), color(3)),
    )

    with pytest.raises(ValidationError):
        evaluate(
            expression,
            empty_context,
            registry,
        )


def test_validation_precedes_all_execution():
    executions = []

    def tracked():
        executions.append("tracked")
        return 2

    registry = PrimitiveRegistry([
        Primitive(
            "tracked",
            (),
            T.INTEGER,
            tracked,
        ),
        Primitive(
            "add",
            (T.INTEGER, T.INTEGER),
            T.INTEGER,
            lambda a, b: a + b,
        ),
    ])

    expression = Call(
        "add",
        (Call("tracked"), color(3)),
    )

    with pytest.raises(ValidationError):
        evaluate(
            expression,
            ExecutionContext(),
            registry,
        )

    assert executions == []


def test_eager_evaluation_order():
    executions = []

    def first():
        executions.append("first")
        return 2

    def second():
        executions.append("second")
        return 3

    def add(a, b):
        executions.append("add")
        return a + b

    registry = PrimitiveRegistry([
        Primitive("first", (), T.INTEGER, first),
        Primitive("second", (), T.INTEGER, second),
        Primitive(
            "add",
            (T.INTEGER, T.INTEGER),
            T.INTEGER,
            add,
        ),
    ])

    expression = Call(
        "add",
        (
            Call("first"),
            Call("second"),
        ),
    )

    assert evaluate(
        expression,
        ExecutionContext(),
        registry,
    ) == 5

    assert executions == [
        "first",
        "second",
        "add",
    ]


def test_runtime_applicability_failure(
    registry,
    empty_context,
):
    def undefined():
        raise PrimitiveApplicabilityError(
            "Operation cannot execute"
        )

    registry.register(
        Primitive(
            "undefined",
            (),
            T.INTEGER,
            undefined,
        ),
    )

    expression = Call("undefined")

    assert is_well_typed(expression, registry)

    with pytest.raises(
        ApplicabilityError,
        match="Operation cannot execute",
    ) as error:
        evaluate(
            expression,
            empty_context,
            registry,
        )

    assert isinstance(
        error.value.__cause__,
        PrimitiveApplicabilityError,
    )


@pytest.mark.parametrize(
    "result, return_type",
    [
        ("five", T.INTEGER),
        (True, T.INTEGER),
        (15, T.COLOR),
        (1, T.BOOLEAN),
        ((-1, 2), T.POSITION),
        ([], T.GRID),
        ([[10]], T.GRID),
        (None, T.OBJECT),
    ],
)
def test_invalid_primitive_return_values(
    result,
    return_type,
):
    registry = PrimitiveRegistry([
        Primitive(
            "invalid_result",
            (),
            return_type,
            lambda: result,
        ),
    ])

    expression = Call("invalid_result")

    assert is_well_typed(expression, registry)

    with pytest.raises(PrimitiveResultError):
        evaluate(
            expression,
            ExecutionContext(),
            registry,
        )


def test_invalid_nested_primitive_result_reports_path(
    registry,
    empty_context,
):
    registry.register(
        Primitive(
            "invalid_integer",
            (),
            T.INTEGER,
            lambda: "invalid",
        ),
    )

    expression = Call(
        "add",
        (
            Call("invalid_integer"),
            integer(3),
        ),
    )

    with pytest.raises(PrimitiveResultError) as error:
        evaluate(
            expression,
            empty_context,
            registry,
        )

    assert "root.add[0]" in str(error.value)


def test_invalid_child_result_prevents_parent_execution():
    executions = []

    def parent(value):
        executions.append(value)
        return value

    registry = PrimitiveRegistry([
        Primitive(
            "invalid",
            (),
            T.INTEGER,
            lambda: "not an integer",
        ),
        Primitive(
            "parent",
            (T.INTEGER,),
            T.INTEGER,
            parent,
        ),
    ])

    expression = Call(
        "parent",
        (Call("invalid"),),
    )

    with pytest.raises(PrimitiveResultError):
        evaluate(
            expression,
            ExecutionContext(),
            registry,
        )

    assert executions == []


@pytest.mark.parametrize(
    "exception_type",
    [RuntimeError, TypeError, ValueError, ZeroDivisionError],
)
def test_unexpected_implementation_errors_propagate(
    exception_type,
):
    def broken_implementation():
        raise exception_type("Implementation defect")

    registry = PrimitiveRegistry([
        Primitive(
            "broken",
            (),
            T.INTEGER,
            broken_implementation,
        ),
    ])

    with pytest.raises(
        exception_type,
        match="Implementation defect",
    ) as error:
        evaluate(
            Call("broken"),
            ExecutionContext(),
            registry,
        )

    assert type(error.value) is exception_type


def test_runtime_result_normalization():
    registry = PrimitiveRegistry([
        Primitive(
            "numpy_integer",
            (),
            T.INTEGER,
            lambda: np.int64(5),
        ),
    ])

    result = evaluate(
        Call("numpy_integer"),
        ExecutionContext(),
        registry,
    )

    assert result == 5
    assert type(result) is int


def test_grid_valued_expression(registry):
    context = ExecutionContext.from_grid([
        [0, 1],
        [2, 3],
    ])

    expression = Call(
        "identity_grid",
        (Variable("grid", T.GRID),),
    )

    result = evaluate(
        expression,
        context,
        registry,
        expected_type=T.GRID,
    )

    assert isinstance(result, np.ndarray)
    assert np.array_equal(result, context.grid)
    assert not result.flags.writeable


def test_grid_transformation_preserves_input(registry):
    original = np.array([
        [1, 2],
        [3, 4],
    ])

    context = ExecutionContext.from_grid(original)

    expression = Call(
        "rotate_grid",
        (Variable("grid", T.GRID),),
    )

    result = evaluate(
        expression,
        context,
        registry,
    )

    assert np.array_equal(
        result,
        [[2, 4], [1, 3]],
    )

    assert np.array_equal(
        context.grid,
        [[1, 2], [3, 4]],
    )

    assert np.array_equal(
        original,
        [[1, 2], [3, 4]],
    )


def test_grid_mutation_attempt_is_rejected():
    def mutate(grid):
        grid[0, 0] = 9
        return grid

    registry = PrimitiveRegistry([
        Primitive(
            "mutate",
            (T.GRID,),
            T.GRID,
            mutate,
        ),
    ])

    context = ExecutionContext.from_grid([[0, 1]])

    expression = Call(
        "mutate",
        (Variable("grid", T.GRID),),
    )

    with pytest.raises(ValueError):
        evaluate(
            expression,
            context,
            registry,
        )

    assert context.grid[0, 0] == 0


def test_existing_object_extraction(registry):
    context = ExecutionContext.from_grid([
        [1, 1, 0],
        [0, 0, 2],
    ])

    expression = Call(
        "objects",
        (Variable("grid", T.GRID),),
    )

    result = evaluate(
        expression,
        context,
        registry,
        expected_type=T.OBJECT_SET,
    )

    assert isinstance(result, tuple)
    assert len(result) == 2
    assert sorted(obj.area for obj in result) == [1, 2]


def test_existing_multicolor_extraction(registry):
    context = ExecutionContext.from_grid([
        [1, 2, 0],
        [0, 0, 3],
    ])

    expression = Call(
        "count_multicolor_objects",
        (
            Call(
                "multicolor_objects",
                (Variable("grid", T.GRID),),
            ),
        ),
    )

    assert evaluate(
        expression,
        context,
        registry,
    ) == 2


def test_composed_object_attributes(registry):
    context = ExecutionContext.from_grid([
        [0, 1, 1],
        [0, 0, 0],
    ])

    expression = Call(
        "area",
        (
            Call(
                "unique_object",
                (
                    Call(
                        "objects",
                        (Variable("grid", T.GRID),),
                    ),
                ),
            ),
        ),
    )

    assert evaluate(
        expression,
        context,
        registry,
    ) == 2


@pytest.mark.parametrize(
    "grid",
    [
        [[0, 0], [0, 0]],
        [[1, 0], [0, 2]],
    ],
)
def test_object_selection_applicability(registry, grid):
    context = ExecutionContext.from_grid(grid)

    expression = Call(
        "unique_object",
        (
            Call(
                "objects",
                (Variable("grid", T.GRID),),
            ),
        ),
    )

    assert is_well_typed(
        expression,
        registry,
        context.variable_types,
    )

    with pytest.raises(ApplicabilityError):
        evaluate(
            expression,
            context,
            registry,
        )


def test_same_expression_across_multiple_contexts(
    registry,
):
    expression = Call(
        "area",
        (
            Call(
                "unique_object",
                (
                    Call(
                        "objects",
                        (Variable("grid", T.GRID),),
                    ),
                ),
            ),
        ),
    )

    demonstrations = [
        ([[1, 1], [0, 0]], 2),
        ([[2, 2], [2, 0]], 3),
        ([[3, 3], [3, 3]], 4),
    ]

    original_hash = hash(expression)

    for grid, expected in demonstrations:
        context = ExecutionContext.from_grid(grid)

        assert evaluate(
            expression,
            context,
            registry,
        ) == expected

    assert hash(expression) == original_hash


def test_repeated_execution_is_deterministic(registry):
    context = ExecutionContext.from_grid([
        [1, 2],
        [3, 4],
    ])

    expression = Call(
        "rotate_grid",
        (Variable("grid", T.GRID),),
    )

    first = evaluate(
        expression,
        context,
        registry,
    )

    second = evaluate(
        expression,
        context,
        registry,
    )

    assert np.array_equal(first, second)


def test_same_expression_with_different_registry_vocabularies():
    expression = Call(
        "operation",
        (integer(2), integer(3)),
    )

    first = PrimitiveRegistry([
        Primitive(
            "operation",
            (T.INTEGER, T.INTEGER),
            T.INTEGER,
            lambda a, b: a + b,
        ),
    ])

    second = PrimitiveRegistry([
        Primitive(
            "operation",
            (T.INTEGER, T.INTEGER),
            T.INTEGER,
            lambda a, b: a * b,
        ),
    ])

    context = ExecutionContext()

    assert evaluate(expression, context, first) == 5
    assert evaluate(expression, context, second) == 6


def test_dynamic_grid_construction_from_object_attributes(
    registry,
):
    def solid_grid(height, width, color_value):
        return np.full(
            (height, width),
            color_value,
            dtype=np.int64,
        )

    registry.register(
        Primitive(
            "solid_grid",
            (T.INTEGER, T.INTEGER, T.COLOR),
            T.GRID,
            solid_grid,
        ),
    )

    grid_expression = Variable("grid", T.GRID)

    object_expression = Call(
        "unique_object",
        (
            Call(
                "objects",
                (grid_expression,),
            ),
        ),
    )

    expression = Call(
        "solid_grid",
        (
            integer(1),
            Call("area", (object_expression,)),
            Call("color_of", (object_expression,)),
        ),
    )

    demonstrations = [
        (
            [[0, 1, 1], [0, 0, 0]],
            [[1, 1]],
        ),
        (
            [[2, 2, 2], [2, 0, 0]],
            [[2, 2, 2, 2]],
        ),
        (
            [[3, 3], [3, 0]],
            [[3, 3, 3]],
        ),
    ]

    assert validate_expression(
        expression,
        registry,
        {"grid": T.GRID},
        expected_type=T.GRID,
    ) is T.GRID

    for input_grid, expected_output in demonstrations:
        context = ExecutionContext.from_grid(input_grid)

        result = evaluate(
            expression,
            context,
            registry,
            expected_type=T.GRID,
        )

        assert np.array_equal(
            result,
            expected_output,
        )

        assert np.array_equal(
            context.grid,
            input_grid,
        )