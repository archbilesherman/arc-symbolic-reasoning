"""Recursive interpretation of validated symbolic expressions."""

from typing import Any

from .context import ExecutionContext

from .expressions import (
    Expression,
    Literal,
    Variable,
    Call,
)

from .registry import (
    PrimitiveRegistry,
    PrimitiveApplicabilityError,
)

from .types import (
    SymbolicType,
    SymbolicValueError,
    normalize_value,
)

from .validation import validate_expression


# Execution Exceptions

class ExecutionError(ValueError):
    """Base exception for symbolic execution failures."""


class ApplicabilityError(ExecutionError):
    """A well-typed expression cannot execute on the current input."""


class PrimitiveResultError(ExecutionError):
    """A primitive returned a value violating its declared signature.

    This generally indicates an implementation error rather than
    an ordinary hypothesis applicability failure.
    """


# Internal Expression Evaluation

def _evaluate(
    expression: Expression,
    context: ExecutionContext,
    registry: PrimitiveRegistry,
    path: str,
) -> Any:
    """Recursively execute a previously validated expression."""

    # Literal expressions
    if isinstance(expression, Literal):
        return expression.value

    # Variable expressions
    if isinstance(expression, Variable):
        return context.resolve(
            expression.name,
            expected_type=expression.symbolic_type,
        )

    # Primitive call expressions
    if isinstance(expression, Call):
        primitive = registry.get(expression.name)

        arguments = tuple(
            _evaluate(
                argument,
                context,
                registry,
                path=f"{path}.{primitive.name}[{index}]",
            )
            for index, argument in enumerate(
                expression.arguments
            )
        )

        try:
            result = primitive.implementation(
                *arguments
            )
        except PrimitiveApplicabilityError as exc:
            raise ApplicabilityError(
                f"{path}: primitive {primitive.name!r} "
                f"is not applicable: {exc}"
            ) from exc

        try:
            return normalize_value(
                result,
                primitive.return_type,
            )
        except SymbolicValueError as exc:
            raise PrimitiveResultError(
                f"{path}: primitive {primitive.name!r} "
                f"returned an invalid "
                f"{primitive.return_type.value} value"
            ) from exc

    raise TypeError(
        f"Unsupported expression type: "
        f"{type(expression).__name__}"
    )


# Public Interpreter Interface

def evaluate(
    expression: Expression,
    context: ExecutionContext,
    registry: PrimitiveRegistry,
    *,
    expected_type: SymbolicType | None = None,
) -> Any:
    """Validate and execute a symbolic expression.

    Evaluation uses eager argument semantics. Every child expression
    is evaluated before its enclosing primitive is executed.

    Static validation occurs before any registered primitive is
    executed.

    Expected applicability failures are reported separately from
    primitive implementation errors.
    """

    if not isinstance(context, ExecutionContext):
        raise TypeError(
            "Expected an ExecutionContext"
        )

    validate_expression(
        expression,
        registry,
        context.variable_types,
        expected_type=expected_type,
    )

    return _evaluate(
        expression,
        context,
        registry,
        path="root",
    )