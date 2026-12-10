"""Recursive interpretation of validated symbolic expressions."""

from typing import Any

from .context import ExecutionContext

from .expressions import (
    Expression,
    Literal,
    Variable,
    Call,
    CollectionQuery,
    QueryOperation,
)

from .registry import (
    PrimitiveRegistry,
    PrimitiveApplicabilityError,
)

from .types import (
    SymbolicType,
    SymbolicValueError,
    normalize_value,
    COLLECTION_TYPES_BY_ELEMENT,
    GROUP_RESULT_TYPES,
)

from .validation import validate_expression


class ExecutionError(ValueError):
    """Base exception for symbolic execution failures."""


class ApplicabilityError(ExecutionError):
    """A well-typed expression cannot execute on the current input."""

    def __init__(self, message, *, path=None, primitive=None):
        super().__init__(message)

        self.path = path
        self.primitive = primitive


class PrimitiveResultError(ExecutionError):
    """A primitive returned a value violating its declared signature."""


def _evaluate_collection_query(
    expression: CollectionQuery,
    context: ExecutionContext,
    registry: PrimitiveRegistry,
    path: str,
) -> Any:
    """Evaluate a scoped expression over collection members."""

    collection = _evaluate(
        expression.collection,
        context,
        registry,
        f"{path}.collection",
    )

    operation = expression.operation

    collection_type = COLLECTION_TYPES_BY_ELEMENT[
        expression.variable.symbolic_type
    ]

    if (
        operation in (
            QueryOperation.ARGMAX,
            QueryOperation.ARGMIN,
        )
        and not collection
    ):
        raise ApplicabilityError(
            f"{path}: cannot rank an empty collection",
            path=path,
            primitive=operation.value,
        )

    evaluated = []

    for index, item in enumerate(collection):
        scoped_context = context.with_binding(
            expression.variable.name,
            item,
            expression.variable.symbolic_type,
        )

        result = _evaluate(
            expression.body,
            scoped_context,
            registry,
            f"{path}.body[{index}]",
        )

        evaluated.append((item, result))

    if operation is QueryOperation.FILTER:
        result = tuple(
            item
            for item, predicate in evaluated
            if predicate
        )

        return normalize_value(result, collection_type)

    if operation in (
        QueryOperation.ARGMAX,
        QueryOperation.ARGMIN,
    ):
        select_score = (
            max
            if operation is QueryOperation.ARGMAX
            else min
        )

        best_score = select_score(
            score for _, score in evaluated
        )

        result = tuple(
            item
            for item, score in evaluated
            if score == best_score
        )

        return normalize_value(result, collection_type)

    if operation is QueryOperation.GROUP_BY:
        groups = {}

        for item, key in evaluated:
            groups.setdefault(key, []).append(item)

        result = tuple(
            tuple(group)
            for group in groups.values()
        )

        return normalize_value(
            result,
            GROUP_RESULT_TYPES[collection_type],
        )

    raise TypeError(
        f"Unsupported query operation: {operation}"
    )


def _evaluate(
    expression: Expression,
    context: ExecutionContext,
    registry: PrimitiveRegistry,
    path: str,
) -> Any:
    """Recursively execute a previously validated expression."""

    if isinstance(expression, Literal):
        return expression.value

    if isinstance(expression, Variable):
        return context.resolve(
            expression.name,
            expected_type=expression.symbolic_type,
        )

    if isinstance(expression, CollectionQuery):
        return _evaluate_collection_query(
            expression,
            context,
            registry,
            path,
        )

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
            result = primitive.implementation(*arguments)

        except PrimitiveApplicabilityError as exc:
            raise ApplicabilityError(
                f"{path}: primitive {primitive.name!r} "
                f"is not applicable: {exc}",
                path=path,
                primitive=primitive.name,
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
        f"Unsupported expression type: {type(expression).__name__}"
    )


def evaluate(
    expression: Expression,
    context: ExecutionContext,
    registry: PrimitiveRegistry,
    *,
    expected_type: SymbolicType | None = None,
) -> Any:
    """Validate and execute a symbolic expression."""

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