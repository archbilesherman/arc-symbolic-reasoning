"""Immutable abstract syntax trees for symbolic computations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

from .types import (
    SymbolicType,
    SymbolicValueError,
    normalize_value,
)


# Literal expressions should contain immutable, reusable values.
# Example-specific grids and objects belong in execution contexts.

LITERAL_TYPES = frozenset({
    SymbolicType.BOOLEAN,
    SymbolicType.INTEGER,
    SymbolicType.COLOR,
    SymbolicType.POSITION,
    SymbolicType.VECTOR,
    SymbolicType.CELL,
})


# Literal Expressions

@dataclass(frozen=True, slots=True)
class Literal:
    """A constant symbolic value."""

    value: Any
    symbolic_type: SymbolicType

    def __post_init__(self) -> None:
        if not isinstance(self.symbolic_type, SymbolicType):
            raise SymbolicValueError(
                "A literal requires a valid symbolic type"
            )

        if self.symbolic_type not in LITERAL_TYPES:
            raise SymbolicValueError(
                f"Literals of type "
                f"{self.symbolic_type.value} are not supported"
            )

        normalized = normalize_value(
            self.value,
            self.symbolic_type,
        )

        object.__setattr__(
            self,
            "value",
            normalized,
        )


# Variable Expressions

@dataclass(frozen=True, slots=True)
class Variable:
    """A reference to a named runtime value."""

    name: str
    symbolic_type: SymbolicType

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.isidentifier()
        ):
            raise ValueError(
                f"Invalid variable name: {self.name!r}"
            )

        if not isinstance(self.symbolic_type, SymbolicType):
            raise SymbolicValueError(
                "A variable requires a valid symbolic type"
            )


# Primitive Call Expressions

@dataclass(frozen=True, slots=True)
class Call:
    """An application of a named primitive to child expressions."""

    name: str
    arguments: tuple[Expression, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.isidentifier()
        ):
            raise ValueError(
                f"Invalid primitive name: {self.name!r}"
            )

        if not isinstance(self.arguments, tuple):
            raise TypeError(
                "Primitive arguments must be an immutable tuple"
            )

        if not all(
            isinstance(argument, (Literal, Variable, Call))
            for argument in self.arguments
        ):
            raise TypeError(
                "Primitive arguments must be symbolic expressions"
            )


# Expression Types
Expression = Literal | Variable | Call


# Structural Inspection

def children(
    expression: Expression,
) -> tuple[Expression, ...]:
    """Return the immediate children of an expression."""

    if isinstance(expression, Call):
        return expression.arguments

    if isinstance(expression, (Literal, Variable)):
        return ()

    raise TypeError(
        f"Unsupported expression: {type(expression)}"
    )


def walk(
    expression: Expression,
) -> Iterator[Expression]:
    """Traverse an expression tree in preorder.

    Visits the current expression before recursively visiting
    its children from left to right.
    """

    descendants = children(expression)

    yield expression

    for child in descendants:
        yield from walk(child)


def format_expression(
    expression: Expression,
) -> str:
    """Return a deterministic, human-readable expression string."""

    if isinstance(expression, Literal):
        return (
            f"{expression.symbolic_type.value}"
            f"({expression.value!r})"
        )

    if isinstance(expression, Variable):
        return (
            f"{expression.name}:"
            f"{expression.symbolic_type.value}"
        )

    if isinstance(expression, Call):
        arguments = ", ".join(
            format_expression(argument)
            for argument in expression.arguments
        )

        return f"{expression.name}({arguments})"

    raise TypeError(
        f"Unsupported expression: {type(expression)}"
    )


# Literal Constructors

def boolean(value: bool) -> Literal:
    """Construct a Boolean literal."""

    return Literal(
        value,
        SymbolicType.BOOLEAN,
    )


def integer(value: int) -> Literal:
    """Construct an Integer literal."""

    return Literal(
        value,
        SymbolicType.INTEGER,
    )


def color(value: int) -> Literal:
    """Construct an ARC Color literal."""

    return Literal(
        value,
        SymbolicType.COLOR,
    )


def position(row: int, col: int) -> Literal:
    """Construct an absolute Position literal."""

    return Literal(
        (row, col),
        SymbolicType.POSITION,
    )


def vector(row: int, col: int) -> Literal:
    """Construct a relative Vector literal."""

    return Literal(
        (row, col),
        SymbolicType.VECTOR,
    )


def cell(row: int, col: int, value: int) -> Literal:
    """Construct a colored Cell literal."""

    return Literal(
        (row, col, value),
        SymbolicType.CELL,
    )