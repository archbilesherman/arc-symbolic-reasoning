from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from src.arc_symbolic.objects import extract_objects
from src.arc_symbolic.symbolic.types import SymbolicType
from src.arc_symbolic.symbolic.context import (
    Binding,
    ExecutionContext,
    ContextError,
    UnboundVariableError,
    BindingTypeError,
)


T = SymbolicType


def test_binding_construction():
    binding = Binding(3, T.INTEGER)

    assert binding.value == 3
    assert binding.symbolic_type is T.INTEGER


def test_binding_normalization():
    binding = Binding([2, 4], T.POSITION)

    assert binding.value == (2, 4)


def test_binding_is_immutable():
    binding = Binding(3, T.INTEGER)

    with pytest.raises(FrozenInstanceError):
        binding.value = 5


@pytest.mark.parametrize(
    "value, symbolic_type",
    [
        (True, T.INTEGER),
        (10, T.COLOR),
        ((-1, 2), T.POSITION),
        (3, "integer"),
        (None, T.GRID),
    ],
)
def test_invalid_binding(value, symbolic_type):
    with pytest.raises(BindingTypeError):
        Binding(value, symbolic_type)


def test_empty_context():
    context = ExecutionContext()

    assert len(context.bindings) == 0
    assert len(context.variable_types) == 0
    assert not context.contains("grid")


def test_context_construction():
    context = ExecutionContext({
        "number": Binding(5, T.INTEGER),
        "color": Binding(2, T.COLOR),
    })

    assert context.resolve("number") == 5
    assert context.resolve("color") == 2


def test_context_from_grid():
    context = ExecutionContext.from_grid([
        [0, 1],
        [2, 3],
    ])

    assert context.contains("grid")
    assert context.type_of("grid") is T.GRID

    assert np.array_equal(
        context.grid,
        [[0, 1], [2, 3]],
    )


def test_context_rejects_invalid_grid():
    with pytest.raises(BindingTypeError):
        ExecutionContext.from_grid([[10]])


def test_context_requires_mapping():
    with pytest.raises(ContextError):
        ExecutionContext([("value", 3)])


def test_context_requires_binding_instances():
    with pytest.raises(BindingTypeError):
        ExecutionContext({"number": 3})


@pytest.mark.parametrize(
    "name",
    ["", "two words", "1value", "a-b", None],
)
def test_invalid_context_variable_names(name):
    with pytest.raises(ContextError):
        ExecutionContext({
            name: Binding(3, T.INTEGER),
        })


def test_context_copies_original_binding_mapping():
    original = {
        "value": Binding(3, T.INTEGER),
    }

    context = ExecutionContext(original)

    original["value"] = Binding(5, T.INTEGER)
    original["other"] = Binding(7, T.INTEGER)

    assert context.resolve("value") == 3
    assert not context.contains("other")


def test_context_binding_mapping_is_read_only():
    context = ExecutionContext({
        "value": Binding(3, T.INTEGER),
    })

    with pytest.raises(TypeError):
        context.bindings["value"] = Binding(5, T.INTEGER)


def test_context_is_immutable():
    context = ExecutionContext()

    with pytest.raises(FrozenInstanceError):
        context.bindings = {}


def test_get_binding():
    binding = Binding(3, T.INTEGER)

    context = ExecutionContext({"value": binding})

    assert context.get_binding("value") is binding


def test_type_of():
    context = ExecutionContext({
        "value": Binding(3, T.COLOR),
    })

    assert context.type_of("value") is T.COLOR


def test_variable_type_mapping():
    context = ExecutionContext({
        "number": Binding(5, T.INTEGER),
        "color": Binding(2, T.COLOR),
    })

    assert context.variable_types == {
        "number": T.INTEGER,
        "color": T.COLOR,
    }


def test_variable_type_mapping_is_read_only():
    context = ExecutionContext({
        "value": Binding(3, T.INTEGER),
    })

    with pytest.raises(TypeError):
        context.variable_types["value"] = T.COLOR


def test_missing_variable():
    context = ExecutionContext()

    with pytest.raises(UnboundVariableError):
        context.resolve("missing")


def test_missing_grid():
    context = ExecutionContext()

    with pytest.raises(UnboundVariableError):
        _ = context.grid


def test_resolve_with_expected_type():
    context = ExecutionContext({
        "value": Binding(3, T.INTEGER),
    })

    assert context.resolve("value", T.INTEGER) == 3


def test_resolve_rejects_semantic_type_mismatch():
    context = ExecutionContext({
        "value": Binding(3, T.COLOR),
    })

    with pytest.raises(BindingTypeError):
        context.resolve("value", T.INTEGER)


def test_resolve_rejects_invalid_expected_type():
    context = ExecutionContext({
        "value": Binding(3, T.INTEGER),
    })

    with pytest.raises(BindingTypeError):
        context.resolve("value", "integer")


def test_context_extension_preserves_parent():
    parent = ExecutionContext.from_grid([[0, 1]])

    child = parent.with_binding(
        "color",
        2,
        T.COLOR,
    )

    assert child.contains("grid")
    assert child.contains("color")
    assert child.resolve("color") == 2

    assert not parent.contains("color")


def test_context_extension_can_shadow_binding():
    parent = ExecutionContext({
        "value": Binding(3, T.INTEGER),
    })

    child = parent.with_binding(
        "value",
        5,
        T.INTEGER,
    )

    assert parent.resolve("value") == 3
    assert child.resolve("value") == 5


def test_context_extension_can_change_binding_type():
    parent = ExecutionContext({
        "value": Binding(3, T.INTEGER),
    })

    child = parent.with_binding(
        "value",
        3,
        T.COLOR,
    )

    assert parent.type_of("value") is T.INTEGER
    assert child.type_of("value") is T.COLOR


def test_sibling_contexts_are_independent():
    parent = ExecutionContext()

    first = parent.with_binding("value", 1, T.INTEGER)
    second = parent.with_binding("value", 2, T.INTEGER)

    assert first.resolve("value") == 1
    assert second.resolve("value") == 2
    assert not parent.contains("value")


def test_remove_binding():
    parent = ExecutionContext({
        "first": Binding(1, T.INTEGER),
        "second": Binding(2, T.INTEGER),
    })

    child = parent.without_binding("first")

    assert parent.contains("first")
    assert not child.contains("first")
    assert child.resolve("second") == 2


def test_remove_missing_binding():
    context = ExecutionContext()

    with pytest.raises(UnboundVariableError):
        context.without_binding("missing")


def test_grid_isolated_from_original_array():
    original = np.array([[0, 1], [2, 3]])

    context = ExecutionContext.from_grid(original)

    original[0, 0] = 9

    assert context.grid[0, 0] == 0


def test_resolved_grid_is_read_only():
    context = ExecutionContext.from_grid([[0, 1]])

    with pytest.raises(ValueError):
        context.grid[0, 0] = 9


def test_grid_resolutions_have_independent_metadata():
    context = ExecutionContext.from_grid([
        [0, 1],
        [2, 3],
    ])

    first = context.grid
    second = context.grid

    first.resize((1, 4))

    assert first.shape == (1, 4)
    assert second.shape == (2, 2)
    assert context.grid.shape == (2, 2)


def test_child_context_preserves_grid():
    parent = ExecutionContext.from_grid([[0, 1]])

    child = parent.with_binding(
        "color",
        2,
        T.COLOR,
    )

    assert np.array_equal(parent.grid, child.grid)
    assert not child.grid.flags.writeable


def test_existing_object_representation_binding():
    context = ExecutionContext.from_grid([
        [0, 1, 1],
        [0, 0, 0],
        [2, 2, 2],
    ])

    objects = extract_objects(context.grid)

    extended = context.with_binding(
        "objects",
        objects,
        T.OBJECT_SET,
    )

    result = extended.resolve(
        "objects",
        T.OBJECT_SET,
    )

    assert isinstance(result, tuple)
    assert len(result) == 2
    assert sorted(obj.area for obj in result) == [2, 3]
    assert not context.contains("objects")