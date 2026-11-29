"""Immutable abstract syntax trees for symbolic computations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterator

from .types import (
    SymbolicType,
    SymbolicValueError,
    normalize_value,
)


LITERAL_TYPES = frozenset({
    SymbolicType.BOOLEAN,
    SymbolicType.INTEGER,
    SymbolicType.COLOR,
    SymbolicType.POSITION,
    SymbolicType.VECTOR,
    SymbolicType.CELL,
})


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
                f"Literals of type {self.symbolic_type.value} "
                "are not supported"
            )

        normalized = normalize_value(
            self.value,
            self.symbolic_type,
        )

        object.__setattr__(self, "value", normalized)


@dataclass(frozen=True, slots=True)
class Variable:
    """A reference to a named runtime value."""

    name: str
    symbolic_type: SymbolicType

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError(
                f"Invalid variable name: {self.name!r}"
            )

        if not isinstance(self.symbolic_type, SymbolicType):
            raise SymbolicValueError(
                "A variable requires a valid symbolic type"
            )


@dataclass(frozen=True, slots=True)
class Call:
    """An application of a registered primitive."""

    name: str
    arguments: tuple[Expression, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError(
                f"Invalid primitive name: {self.name!r}"
            )

        if not isinstance(self.arguments, tuple):
            raise TypeError(
                "Primitive arguments must be an immutable tuple"
            )

        if not all(
            isinstance(argument, (Literal, Variable, Call, CollectionQuery))
            for argument in self.arguments
        ):
            raise TypeError(
                "Primitive arguments must be symbolic expressions"
            )


class QueryOperation(Enum):
    """Supported scoped collection operations."""

    FILTER = "filter"
    ARGMAX = "argmax"
    ARGMIN = "argmin"
    GROUP_BY = "group_by"


@dataclass(frozen=True, slots=True)
class CollectionQuery:
    """Evaluate a scoped expression against collection members."""

    operation: QueryOperation
    collection: Expression
    variable: Variable
    body: Expression

    def __post_init__(self) -> None:
        if not isinstance(self.operation, QueryOperation):
            raise ValueError(
                "A collection query requires a valid operation"
            )

        if not isinstance(self.variable, Variable):
            raise TypeError(
                "A collection query requires a variable binder"
            )

        expression_types = (
            Literal,
            Variable,
            Call,
            CollectionQuery,
        )

        if not isinstance(self.collection, expression_types):
            raise TypeError(
                "Query collection must be a symbolic expression"
            )

        if not isinstance(self.body, expression_types):
            raise TypeError(
                "Query body must be a symbolic expression"
            )


Expression = Literal | Variable | Call | CollectionQuery


def children(expression: Expression) -> tuple[Expression, ...]:
    """Return the executable children of an expression."""
    if isinstance(expression, Call):
        return expression.arguments

    if isinstance(expression, CollectionQuery):
        return expression.collection, expression.body

    if isinstance(expression, (Literal, Variable)):
        return ()

    raise TypeError(
        f"Unsupported expression: {type(expression)}"
    )


def walk(expression: Expression) -> Iterator[Expression]:
    """Traverse an expression tree in preorder."""
    descendants = children(expression)

    yield expression

    for child in descendants:
        yield from walk(child)


def format_expression(expression: Expression) -> str:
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

    if isinstance(expression, CollectionQuery):
        collection = format_expression(expression.collection)
        variable = format_expression(expression.variable)
        body = format_expression(expression.body)

        return (
            f"{expression.operation.value}("
            f"{collection}, {variable} -> {body})"
        )

    raise TypeError(
        f"Unsupported expression: {type(expression)}"
    )


def boolean(value: bool) -> Literal:
    return Literal(value, SymbolicType.BOOLEAN)


def integer(value: int) -> Literal:
    return Literal(value, SymbolicType.INTEGER)


def color(value: int) -> Literal:
    return Literal(value, SymbolicType.COLOR)


def position(row: int, col: int) -> Literal:
    return Literal((row, col), SymbolicType.POSITION)


def vector(row: int, col: int) -> Literal:
    return Literal((row, col), SymbolicType.VECTOR)


def cell(row: int, col: int, value: int) -> Literal:
    return Literal((row, col, value), SymbolicType.CELL)


def filter_by(
    collection: Expression,
    variable: Variable,
    predicate: Expression,
) -> CollectionQuery:
    return CollectionQuery(
        QueryOperation.FILTER,
        collection,
        variable,
        predicate,
    )


def argmax(
    collection: Expression,
    variable: Variable,
    score: Expression,
) -> CollectionQuery:
    return CollectionQuery(
        QueryOperation.ARGMAX,
        collection,
        variable,
        score,
    )


def argmin(
    collection: Expression,
    variable: Variable,
    score: Expression,
) -> CollectionQuery:
    return CollectionQuery(
        QueryOperation.ARGMIN,
        collection,
        variable,
        score,
    )


def group_by(
    collection: Expression,
    variable: Variable,
    key: Expression,
) -> CollectionQuery:
    return CollectionQuery(
        QueryOperation.GROUP_BY,
        collection,
        variable,
        key,
    )