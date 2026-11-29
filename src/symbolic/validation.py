"""Static type validation for symbolic expression trees."""

from collections.abc import Mapping

from .expressions import (
    Expression,
    Literal,
    Variable,
    Call,
    LITERAL_TYPES,
    CollectionQuery,
    QueryOperation,
)

from .registry import (
    PrimitiveRegistry,
    UnknownPrimitiveError,
)

from .types import (
    SymbolicType,
    is_compatible,
    is_valid_value,
    COLLECTION_ELEMENT_TYPES,
    GROUP_RESULT_TYPES,
    GROUP_KEY_TYPES,
)


# Validation Exceptions

class ValidationError(ValueError):
    """A symbolic expression is structurally invalid or ill-typed."""


# Internal Expression Validation

def _infer_query_type(
    expression: CollectionQuery,
    registry: PrimitiveRegistry,
    variable_types: Mapping[str, SymbolicType],
    path: str,
) -> SymbolicType:
    """Validate collection queries and their scoped bodies."""
    collection_type = _infer_type(
        expression.collection,
        registry,
        variable_types,
        f"{path}.collection",
    )

    if collection_type not in COLLECTION_ELEMENT_TYPES:
        raise ValidationError(
            f"{path}: {collection_type.value} is not a supported collection"
        )

    element_type = COLLECTION_ELEMENT_TYPES[collection_type]

    if not is_compatible(
        expression.variable.symbolic_type,
        element_type,
    ):
        raise ValidationError(
            f"{path}: query variable must have type "
            f"{element_type.value}; received "
            f"{expression.variable.symbolic_type.value}"
        )

    scoped_types = dict(variable_types)

    scoped_types[expression.variable.name] = element_type

    body_type = _infer_type(
        expression.body,
        registry,
        scoped_types,
        f"{path}.body",
    )

    operation = expression.operation

    if operation is QueryOperation.FILTER:
        if body_type is not SymbolicType.BOOLEAN:
            raise ValidationError(
                f"{path}: filter predicate must return boolean"
            )

        return collection_type

    if operation in (QueryOperation.ARGMAX, QueryOperation.ARGMIN):
        if body_type is not SymbolicType.INTEGER:
            raise ValidationError(
                f"{path}: ranking expression must return integer"
            )

        return collection_type

    if operation is QueryOperation.GROUP_BY:
        if collection_type not in GROUP_RESULT_TYPES:
            raise ValidationError(
                f"{path}: grouping requires an object collection"
            )

        if body_type not in GROUP_KEY_TYPES:
            raise ValidationError(
                f"{path}: unsupported grouping key type "
                f"{body_type.value}"
            )

        return GROUP_RESULT_TYPES[collection_type]

    raise ValidationError(
        f"{path}: unsupported query operation"
    )

def _infer_type(
    expression: Expression,
    registry: PrimitiveRegistry,
    variable_types: Mapping[str, SymbolicType],
    path: str,
) -> SymbolicType:
    """Recursively infer and validate an expression's return type."""

    # Literal expressions
    if isinstance(expression, Literal):
        if expression.symbolic_type not in LITERAL_TYPES:
            raise ValidationError(
                f"{path}: unsupported literal type "
                f"{expression.symbolic_type!r}"
            )

        if not is_valid_value(
            expression.value,
            expression.symbolic_type,
        ):
            raise ValidationError(
                f"{path}: invalid literal value"
            )

        return expression.symbolic_type

    # Variable expressions
    if isinstance(expression, Variable):
        if expression.name not in variable_types:
            raise ValidationError(
                f"{path}: undeclared variable "
                f"{expression.name!r}"
            )

        actual_type = variable_types[expression.name]

        if not is_compatible(
            actual_type,
            expression.symbolic_type,
        ):
            raise ValidationError(
                f"{path}: variable {expression.name!r} "
                f"has declared type {actual_type.value}; "
                f"expression expects "
                f"{expression.symbolic_type.value}"
            )

        return expression.symbolic_type

    if isinstance(expression, CollectionQuery):
        return _infer_query_type(
            expression,
            registry,
            variable_types,
            path,
        )

    # Primitive call expressions
    if isinstance(expression, Call):
        try:
            primitive = registry.get(expression.name)
        except UnknownPrimitiveError as exc:
            raise ValidationError(
                f"{path}: unknown primitive "
                f"{expression.name!r}"
            ) from exc

        if len(expression.arguments) != primitive.arity:
            raise ValidationError(
                f"{path}: primitive {primitive.name!r} "
                f"expects {primitive.arity} arguments; "
                f"received {len(expression.arguments)}"
            )

        for index, (
            argument,
            expected_type,
        ) in enumerate(
            zip(
                expression.arguments,
                primitive.input_types,
            )
        ):
            argument_path = (
                f"{path}.{primitive.name}[{index}]"
            )

            actual_type = _infer_type(
                argument,
                registry,
                variable_types,
                argument_path,
            )

            if not is_compatible(
                actual_type,
                expected_type,
            ):
                raise ValidationError(
                    f"{argument_path}: expected "
                    f"{expected_type.value}; "
                    f"received {actual_type.value}"
                )

        return primitive.return_type

    raise ValidationError(
        f"{path}: unsupported expression type "
        f"{type(expression).__name__}"
    )


# Public Validation Interface

def validate_expression(
    expression: Expression,
    registry: PrimitiveRegistry,
    variable_types: Mapping[str, SymbolicType] | None = None,
    *,
    expected_type: SymbolicType | None = None,
) -> SymbolicType:
    """Validate an expression and return its inferred symbolic type.

    This function does not execute registered primitive implementations.

    An optional expected type can constrain the expression's final
    result. ARC hypotheses will eventually require a GRID result.
    """

    if not isinstance(registry, PrimitiveRegistry):
        raise ValidationError(
            "Expected a PrimitiveRegistry"
        )

    if variable_types is None:
        variable_types = {}

    if not isinstance(variable_types, Mapping):
        raise ValidationError(
            "Variable declarations must be supplied as a mapping"
        )

    declarations = dict(variable_types)

    for name, symbolic_type in declarations.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
        ):
            raise ValidationError(
                f"Invalid variable declaration: {name!r}"
            )

        if not isinstance(symbolic_type, SymbolicType):
            raise ValidationError(
                f"Invalid symbolic type for variable {name!r}"
            )

    if (
        expected_type is not None
        and not isinstance(expected_type, SymbolicType)
    ):
        raise ValidationError(
            "Expected return type must be a SymbolicType"
        )

    actual_type = _infer_type(
        expression,
        registry,
        declarations,
        path="root",
    )

    if (
        expected_type is not None
        and not is_compatible(
            actual_type,
            expected_type,
        )
    ):
        raise ValidationError(
            f"Expression returns {actual_type.value}; "
            f"expected {expected_type.value}"
        )

    return actual_type


def is_well_typed(
    expression: Expression,
    registry: PrimitiveRegistry,
    variable_types: Mapping[str, SymbolicType] | None = None,
    *,
    expected_type: SymbolicType | None = None,
) -> bool:
    """Determine whether an expression passes static validation."""

    try:
        validate_expression(
            expression,
            registry,
            variable_types,
            expected_type=expected_type,
        )
    except ValidationError:
        return False

    return True