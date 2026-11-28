from dataclasses import FrozenInstanceError

import pytest

from src.arc_symbolic.objects import ARCObject
from src.arc_symbolic.symbolic import (
    SymbolicType,
    SymbolicValueError,
    ExecutionContext,
    Variable,
    Call,
    CollectionQuery,
    QueryOperation,
    Primitive,
    integer,
    color,
    boolean,
    filter_by,
    argmax,
    argmin,
    group_by,
    children,
    walk,
    format_expression,
    normalize_value,
    evaluate,
    validate_expression,
    ValidationError,
    ApplicabilityError,
)
from src.arc_symbolic.symbolic.primitives import build_registry


T = SymbolicType

GRID = Variable("grid", T.GRID)
OBJ = Variable("obj", T.OBJECT)
MULTI = Variable("multi", T.MULTICOLOR_OBJECT)
GROUP = Variable("group", T.OBJECT_SET)

OBJECTS = Call(
    "objects",
    (GRID, integer(4)),
)

MULTICOLOR_OBJECTS = Call(
    "multicolor_objects",
    (GRID, integer(4)),
)

AREA = Call("area", (OBJ,))
COLOR = Call("color_of", (OBJ,))


@pytest.fixture
def registry():
    return build_registry()


@pytest.fixture
def context():
    return ExecutionContext.from_grid([
        [1, 1, 0, 2, 0, 3],
        [1, 0, 0, 2, 0, 0],
    ])


def test_query_construction():
    expression = argmax(OBJECTS, OBJ, AREA)

    assert isinstance(expression, CollectionQuery)
    assert expression.operation is QueryOperation.ARGMAX
    assert expression.collection == OBJECTS
    assert expression.variable == OBJ
    assert expression.body == AREA


def test_query_immutability():
    expression = argmax(OBJECTS, OBJ, AREA)

    with pytest.raises(FrozenInstanceError):
        expression.body = integer(5)


def test_query_structural_equality():
    first = argmax(OBJECTS, OBJ, AREA)
    second = argmax(OBJECTS, OBJ, AREA)
    third = argmin(OBJECTS, OBJ, AREA)

    assert first == second
    assert first != third
    assert hash(first) == hash(second)
    assert len({first, second, third}) == 2


def test_query_children():
    expression = argmax(OBJECTS, OBJ, AREA)

    assert children(expression) == (OBJECTS, AREA)


def test_query_tree_traversal():
    expression = argmax(OBJECTS, OBJ, AREA)

    nodes = list(walk(expression))

    assert nodes == [
        expression,
        OBJECTS,
        GRID,
        integer(4),
        AREA,
        OBJ,
    ]


def test_query_formatting():
    expression = argmax(OBJECTS, OBJ, AREA)

    assert format_expression(expression) == (
        "argmax(objects(grid:grid, integer(4)), "
        "obj:object -> area(obj:object))"
    )


def test_filter_validation(registry):
    expression = filter_by(
        OBJECTS,
        OBJ,
        Call("greater_than", (AREA, integer(1))),
    )

    assert validate_expression(
        expression,
        registry,
        {"grid": T.GRID},
    ) is T.OBJECT_SET


def test_filter_by_area(registry, context):
    expression = filter_by(
        OBJECTS,
        OBJ,
        Call("greater_than", (AREA, integer(1))),
    )

    result = evaluate(expression, context, registry)

    assert tuple(obj.color for obj in result) == (1, 2)
    assert tuple(obj.area for obj in result) == (3, 2)


def test_filter_by_color(registry, context):
    expression = filter_by(
        OBJECTS,
        OBJ,
        Call("equal_color", (COLOR, color(2))),
    )

    result = evaluate(expression, context, registry)

    assert len(result) == 1
    assert result[0].color == 2


def test_filter_with_composed_predicate(registry, context):
    predicate = Call(
        "and_bool",
        (
            Call("greater_than", (AREA, integer(1))),
            Call("not_equal_color", (COLOR, color(1))),
        ),
    )

    expression = filter_by(OBJECTS, OBJ, predicate)

    result = evaluate(expression, context, registry)

    assert len(result) == 1
    assert result[0].color == 2


@pytest.mark.parametrize("predicate, count", [(True, 3), (False, 0)])
def test_constant_predicates(registry, context, predicate, count):
    expression = filter_by(
        OBJECTS,
        OBJ,
        boolean(predicate),
    )

    assert len(evaluate(expression, context, registry)) == count


def test_filter_empty_collection(registry):
    context = ExecutionContext.from_grid([[0]])

    expression = filter_by(OBJECTS, OBJ, boolean(True))

    assert evaluate(expression, context, registry) == ()


def test_filter_preserves_order(registry, context):
    expression = filter_by(
        OBJECTS,
        OBJ,
        boolean(True),
    )

    result = evaluate(expression, context, registry)

    assert tuple(obj.color for obj in result) == (1, 2, 3)


def test_argmax(registry, context):
    expression = argmax(OBJECTS, OBJ, AREA)

    result = evaluate(expression, context, registry)

    assert len(result) == 1
    assert result[0].area == 3
    assert result[0].color == 1


def test_argmin(registry, context):
    expression = argmin(OBJECTS, OBJ, AREA)

    result = evaluate(expression, context, registry)

    assert len(result) == 1
    assert result[0].area == 1
    assert result[0].color == 3


def test_ranking_preserves_all_ties(registry):
    context = ExecutionContext.from_grid([
        [1, 0, 2, 0, 3],
    ])

    for constructor in (argmax, argmin):
        expression = constructor(OBJECTS, OBJ, AREA)

        result = evaluate(expression, context, registry)

        assert tuple(obj.color for obj in result) == (1, 2, 3)


@pytest.mark.parametrize("constructor", [argmax, argmin])
def test_ranking_empty_collection(registry, constructor):
    expression = constructor(OBJECTS, OBJ, AREA)

    context = ExecutionContext.from_grid([[0]])

    with pytest.raises(ApplicabilityError, match="empty collection"):
        evaluate(expression, context, registry)


def test_ranking_by_computed_expression(registry):
    context = ExecutionContext.from_grid([
        [1, 1, 1, 0, 2, 0, 3, 3],
        [0, 0, 0, 0, 2, 0, 3, 3],
        [0, 0, 0, 0, 2, 0, 0, 0],
    ])

    score = Call(
        "subtract",
        (
            Call("width", (OBJ,)),
            Call("height", (OBJ,)),
        ),
    )

    expression = argmax(OBJECTS, OBJ, score)

    result = evaluate(expression, context, registry)

    assert len(result) == 1
    assert result[0].color == 1


def test_unique_member_after_ranking(registry, context):
    expression = Call(
        "unique_object",
        (argmax(OBJECTS, OBJ, AREA),),
    )

    result = evaluate(
        expression, context, registry,
        expected_type=T.OBJECT,
    )

    assert result.color == 1


@pytest.mark.parametrize(
    "grid",
    [
        [[0]],
        [[1, 0, 2]],
    ],
)
def test_unique_member_rejects_ambiguity(registry, grid):
    expression = Call("unique_object", (OBJECTS,))

    context = ExecutionContext.from_grid(grid)

    with pytest.raises(ApplicabilityError):
        evaluate(expression, context, registry)


def test_group_by_color(registry):
    context = ExecutionContext.from_grid([
        [1, 0, 2, 0, 1, 0, 3],
    ])

    expression = group_by(OBJECTS, OBJ, COLOR)

    groups = evaluate(
        expression, context, registry,
        expected_type=T.OBJECT_GROUPS,
    )

    assert len(groups) == 3
    assert tuple(len(group) for group in groups) == (2, 1, 1)

    assert tuple(
        tuple(obj.color for obj in group)
        for group in groups
    ) == ((1, 1), (2,), (3,))


def test_group_by_normalized_shape(registry):
    context = ExecutionContext.from_grid([
        [1, 1, 0, 2, 2],
        [1, 0, 0, 2, 0],
    ])

    expression = group_by(
        OBJECTS,
        OBJ,
        Call("normalized_shape", (OBJ,)),
    )

    groups = evaluate(expression, context, registry)

    assert len(groups) == 1
    assert len(groups[0]) == 2


def test_group_by_empty_collection(registry):
    context = ExecutionContext.from_grid([[0]])

    expression = group_by(OBJECTS, OBJ, COLOR)

    assert evaluate(expression, context, registry) == ()


def test_count_groups(registry):
    context = ExecutionContext.from_grid([
        [1, 0, 2, 0, 1],
    ])

    expression = Call(
        "count_object_groups",
        (group_by(OBJECTS, OBJ, COLOR),),
    )

    assert evaluate(expression, context, registry) == 2


def test_rank_object_groups(registry):
    context = ExecutionContext.from_grid([
        [1, 0, 2, 0, 1, 0, 3],
    ])

    groups = group_by(OBJECTS, OBJ, COLOR)

    largest_groups = argmax(
        groups,
        GROUP,
        Call("count_objects", (GROUP,)),
    )

    expression = Call(
        "unique_object_group",
        (largest_groups,),
    )

    result = evaluate(
        expression, context, registry,
        expected_type=T.OBJECT_SET,
    )

    assert tuple(obj.color for obj in result) == (1, 1)


def test_filter_object_groups(registry):
    context = ExecutionContext.from_grid([
        [1, 0, 2, 0, 1, 0, 3],
    ])

    groups = group_by(OBJECTS, OBJ, COLOR)

    expression = filter_by(
        groups,
        GROUP,
        Call(
            "greater_than",
            (
                Call("count_objects", (GROUP,)),
                integer(1),
            ),
        ),
    )

    result = evaluate(
        expression, context, registry,
        expected_type=T.OBJECT_GROUPS,
    )

    assert len(result) == 1
    assert len(result[0]) == 2


def test_combined_region_from_group(registry):
    context = ExecutionContext.from_grid([
        [1, 0, 2, 0, 1, 0, 3],
    ])

    largest_group = Call(
        "unique_object_group",
        (
            argmax(
                group_by(OBJECTS, OBJ, COLOR),
                GROUP,
                Call("count_objects", (GROUP,)),
            ),
        ),
    )

    expression = Call(
        "object_set_region",
        (largest_group,),
    )

    assert evaluate(
        expression, context, registry
    ) == frozenset({(0, 0), (0, 4)})


def test_multicolor_filter(registry):
    context = ExecutionContext.from_grid([
        [1, 2, 0, 3],
    ])

    expression = filter_by(
        MULTICOLOR_OBJECTS,
        MULTI,
        Call(
            "greater_than",
            (
                Call("multicolor_area", (MULTI,)),
                integer(1),
            ),
        ),
    )

    result = evaluate(
        expression, context, registry,
        expected_type=T.MULTICOLOR_OBJECT_SET,
    )

    assert len(result) == 1
    assert result[0].color_set == frozenset({1, 2})


def test_multicolor_grouping(registry):
    context = ExecutionContext.from_grid([
        [1, 2, 0, 3, 4, 0, 5],
    ])

    expression = group_by(
        MULTICOLOR_OBJECTS,
        MULTI,
        Call("multicolor_area", (MULTI,)),
    )

    result = evaluate(
        expression, context, registry,
        expected_type=T.MULTICOLOR_OBJECT_GROUPS,
    )

    assert tuple(len(group) for group in result) == (2, 1)


def test_query_variable_does_not_modify_parent(registry, context):
    expression = argmax(OBJECTS, OBJ, AREA)

    evaluate(expression, context, registry)

    assert not context.contains("obj")


def test_query_variable_can_shadow_parent(registry, context):
    extended = context.with_binding(
        "obj", 99, T.INTEGER
    )

    expression = argmax(OBJECTS, OBJ, AREA)

    result = evaluate(expression, extended, registry)

    assert result[0].area == 3
    assert extended.resolve("obj") == 99
    assert extended.type_of("obj") is T.INTEGER


def test_query_variable_does_not_escape_scope(registry):
    query = filter_by(
        OBJECTS,
        OBJ,
        boolean(True),
    )

    expression = Call(
        "add",
        (
            Call("count_objects", (query,)),
            AREA,
        ),
    )

    with pytest.raises(ValidationError, match="undeclared variable"):
        validate_expression(
            expression, registry,
            {"grid": T.GRID},
        )


def test_query_binder_not_available_in_collection_expression(registry):
    expression = filter_by(
        Variable("obj", T.OBJECT_SET),
        OBJ,
        boolean(True),
    )

    with pytest.raises(ValidationError, match="undeclared variable"):
        validate_expression(expression, registry)


def test_nested_relational_predicate(registry):
    other = Variable("other", T.OBJECT)

    matching_larger_objects = filter_by(
        OBJECTS,
        other,
        Call(
            "and_bool",
            (
                Call(
                    "equal_color",
                    (
                        Call("color_of", (other,)),
                        COLOR,
                    ),
                ),
                Call(
                    "greater_than",
                    (
                        Call("area", (other,)),
                        AREA,
                    ),
                ),
            ),
        ),
    )

    expression = filter_by(
        OBJECTS,
        OBJ,
        Call(
            "greater_than",
            (
                Call("count_objects", (matching_larger_objects,)),
                integer(0),
            ),
        ),
    )

    context = ExecutionContext.from_grid([
        [1, 0, 1, 1, 0, 2, 2, 2],
    ])

    result = evaluate(expression, context, registry)

    assert len(result) == 1
    assert result[0].color == 1
    assert result[0].area == 1


@pytest.mark.parametrize(
    "expression",
    [
        filter_by(OBJECTS, OBJ, integer(1)),
        argmax(OBJECTS, OBJ, boolean(True)),
        argmin(OBJECTS, OBJ, color(2)),
        filter_by(OBJECTS, MULTI, boolean(True)),
        filter_by(integer(2), OBJ, boolean(True)),
        group_by(OBJECTS, OBJ, GRID),
        group_by(
            group_by(OBJECTS, OBJ, COLOR),
            GROUP,
            Call("count_objects", (GROUP,)),
        ),
    ],
)
def test_invalid_query_types(registry, expression):
    with pytest.raises(ValidationError):
        validate_expression(
            expression,
            registry,
            {"grid": T.GRID},
        )


def test_query_validation_does_not_execute_body(registry):
    executions = []

    def tracked(obj):
        executions.append(obj)
        return True

    registry.register(
        Primitive(
            "tracked",
            (T.OBJECT,),
            T.BOOLEAN,
            tracked,
        )
    )

    expression = filter_by(
        OBJECTS,
        OBJ,
        Call("tracked", (OBJ,)),
    )

    assert validate_expression(
        expression, registry,
        {"grid": T.GRID},
    ) is T.OBJECT_SET

    assert executions == []


def test_query_body_applicability_error(registry, context):
    expression = argmax(
        OBJECTS,
        OBJ,
        Call("floor_divide", (AREA, integer(0))),
    )

    with pytest.raises(ApplicabilityError) as error:
        evaluate(expression, context, registry)

    assert "root.body[0]" in str(error.value)


def test_same_ranking_expression_across_inputs(registry):
    expression = Call(
        "unique_object",
        (argmax(OBJECTS, OBJ, AREA),),
    )

    demonstrations = [
        ([[1, 1, 0, 2]], 1),
        ([[1, 0, 2, 2]], 2),
        ([[3, 3, 0, 4]], 3),
    ]

    original_hash = hash(expression)

    for grid, expected_color in demonstrations:
        context = ExecutionContext.from_grid(grid)

        result = evaluate(expression, context, registry)

        assert result.color == expected_color

    assert hash(expression) == original_hash


def test_group_runtime_normalization():
    first = ARCObject(0, 1, ((0, 0),))
    second = ARCObject(1, 2, ((0, 1),))

    original = [[first], [second]]

    normalized = normalize_value(
        original,
        T.OBJECT_GROUPS,
    )

    original[0].clear()

    assert normalized == ((first,), (second,))


def test_group_runtime_rejects_empty_member():
    with pytest.raises(SymbolicValueError):
        normalize_value([[]], T.OBJECT_GROUPS)


def test_group_runtime_rejects_overlapping_members():
    obj = ARCObject(0, 1, ((0, 0),))

    with pytest.raises(SymbolicValueError):
        normalize_value(
            [[obj], [obj]],
            T.OBJECT_GROUPS,
        )


def test_empty_group_collection_is_valid():
    assert normalize_value([], T.OBJECT_GROUPS) == ()