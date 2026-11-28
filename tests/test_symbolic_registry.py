from dataclasses import FrozenInstanceError

import pytest

from src.arc_symbolic.symbolic.types import SymbolicType
from src.arc_symbolic.symbolic.registry import (
    Primitive,
    PrimitiveRegistry,
    RegistryError,
    DuplicatePrimitiveError,
    UnknownPrimitiveError,
)


T = SymbolicType


@pytest.fixture
def add_primitive():
    return Primitive(
        name="add",
        input_types=(T.INTEGER, T.INTEGER),
        return_type=T.INTEGER,
        implementation=lambda a, b: a + b,
    )


@pytest.fixture
def equal_primitive():
    return Primitive(
        name="equal_integer",
        input_types=(T.INTEGER, T.INTEGER),
        return_type=T.BOOLEAN,
        implementation=lambda a, b: a == b,
    )


def test_primitive_construction(add_primitive):
    assert add_primitive.name == "add"
    assert add_primitive.input_types == (
        T.INTEGER,
        T.INTEGER,
    )
    assert add_primitive.return_type is T.INTEGER
    assert add_primitive.arity == 2
    assert callable(add_primitive.implementation)


def test_primitive_implementation(add_primitive):
    assert add_primitive.implementation(2, 3) == 5


def test_primitive_is_immutable(add_primitive):
    with pytest.raises(FrozenInstanceError):
        add_primitive.name = "subtract"


def test_zero_argument_primitive():
    primitive = Primitive(
        name="constant",
        input_types=(),
        return_type=T.INTEGER,
        implementation=lambda: 5,
    )

    assert primitive.arity == 0
    assert primitive.accepts(())
    assert primitive.implementation() == 5


@pytest.mark.parametrize(
    "name",
    ["", "two words", "1primitive", "a-b", None],
)
def test_invalid_primitive_names(name):
    with pytest.raises(RegistryError):
        Primitive(
            name=name,
            input_types=(),
            return_type=T.INTEGER,
            implementation=lambda: 5,
        )


def test_primitive_rejects_mutable_signature():
    with pytest.raises(RegistryError):
        Primitive(
            "add",
            [T.INTEGER, T.INTEGER],
            T.INTEGER,
            lambda a, b: a + b,
        )


def test_primitive_rejects_invalid_input_type():
    with pytest.raises(RegistryError):
        Primitive(
            "add",
            ("integer", T.INTEGER),
            T.INTEGER,
            lambda a, b: a + b,
        )


def test_primitive_rejects_invalid_return_type():
    with pytest.raises(RegistryError):
        Primitive(
            "constant",
            (),
            "integer",
            lambda: 5,
        )


def test_primitive_requires_callable_implementation():
    with pytest.raises(RegistryError):
        Primitive(
            "constant",
            (),
            T.INTEGER,
            5,
        )


def test_primitive_accepts_matching_types(add_primitive):
    assert add_primitive.accepts(
        (T.INTEGER, T.INTEGER),
    )


@pytest.mark.parametrize(
    "argument_types",
    [
        (),
        (T.INTEGER,),
        (T.INTEGER, T.INTEGER, T.INTEGER),
        (T.INTEGER, T.COLOR),
        (T.BOOLEAN, T.INTEGER),
        ("integer", T.INTEGER),
    ],
)
def test_primitive_rejects_invalid_argument_types(
    add_primitive,
    argument_types,
):
    assert not add_primitive.accepts(argument_types)


def test_empty_registry():
    registry = PrimitiveRegistry()

    assert len(registry) == 0
    assert registry.names == ()
    assert registry.primitives == ()


def test_primitive_registration(add_primitive):
    registry = PrimitiveRegistry()

    registry.register(add_primitive)

    assert len(registry) == 1
    assert registry.contains("add")
    assert registry.get("add") is add_primitive


def test_registry_construction(
    add_primitive,
    equal_primitive,
):
    registry = PrimitiveRegistry([
        add_primitive,
        equal_primitive,
    ])

    assert len(registry) == 2
    assert registry.contains("add")
    assert registry.contains("equal_integer")


def test_duplicate_registration(add_primitive):
    registry = PrimitiveRegistry([add_primitive])

    with pytest.raises(DuplicatePrimitiveError):
        registry.register(add_primitive)

    assert len(registry) == 1


def test_duplicate_name_cannot_replace_implementation(
    add_primitive,
):
    registry = PrimitiveRegistry([add_primitive])

    replacement = Primitive(
        "add",
        (T.INTEGER, T.INTEGER),
        T.INTEGER,
        lambda a, b: a - b,
    )

    with pytest.raises(DuplicatePrimitiveError):
        registry.register(replacement)

    assert registry.get("add") is add_primitive


def test_duplicate_registration_during_construction(
    add_primitive,
):
    with pytest.raises(DuplicatePrimitiveError):
        PrimitiveRegistry([
            add_primitive,
            add_primitive,
        ])


def test_unknown_primitive():
    registry = PrimitiveRegistry()

    assert not registry.contains("missing")

    with pytest.raises(UnknownPrimitiveError):
        registry.get("missing")


def test_invalid_lookup_name():
    registry = PrimitiveRegistry()

    with pytest.raises(RegistryError):
        registry.get(None)


def test_invalid_contains_name():
    registry = PrimitiveRegistry()

    assert not registry.contains(None)


def test_invalid_registration():
    registry = PrimitiveRegistry()

    with pytest.raises(RegistryError):
        registry.register("add")


def test_registry_order_is_deterministic(
    add_primitive,
    equal_primitive,
):
    registry = PrimitiveRegistry([
        equal_primitive,
        add_primitive,
    ])

    assert registry.names == (
        "add",
        "equal_integer",
    )

    assert registry.primitives == (
        add_primitive,
        equal_primitive,
    )


def test_type_directed_primitive_discovery(
    add_primitive,
    equal_primitive,
):
    registry = PrimitiveRegistry([
        equal_primitive,
        add_primitive,
    ])

    assert registry.by_return_type(T.INTEGER) == (
        add_primitive,
    )

    assert registry.by_return_type(T.BOOLEAN) == (
        equal_primitive,
    )


def test_type_discovery_preserves_semantic_distinctions(
    add_primitive,
):
    registry = PrimitiveRegistry([add_primitive])

    assert registry.by_return_type(T.COLOR) == ()
    assert registry.by_return_type(T.GRID) == ()


def test_invalid_return_type_discovery():
    registry = PrimitiveRegistry()

    with pytest.raises(RegistryError):
        registry.by_return_type("integer")


def test_independent_registries(add_primitive):
    first = PrimitiveRegistry([add_primitive])
    second = PrimitiveRegistry()

    assert first.contains("add")
    assert not second.contains("add")


def test_multiple_primitives_with_same_return_type(
    add_primitive,
):
    subtract = Primitive(
        "subtract",
        (T.INTEGER, T.INTEGER),
        T.INTEGER,
        lambda a, b: a - b,
    )

    registry = PrimitiveRegistry([
        subtract,
        add_primitive,
    ])

    assert registry.by_return_type(T.INTEGER) == (
        add_primitive,
        subtract,
    )