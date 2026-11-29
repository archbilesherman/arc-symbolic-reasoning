"""Typed, compositional symbolic language for ARC reasoning."""

from .types import (
    SymbolicType,
    SymbolicValueError,
    is_compatible,
    is_valid_value,
    normalize_value,
)

from .expressions import (
    Expression,
    Literal,
    Variable,
    Call,
    children,
    walk,
    format_expression,
    boolean,
    integer,
    color,
    position,
    vector,
    cell,
    CollectionQuery,
    QueryOperation,
    filter_by,
    argmax,
    argmin,
    group_by,
)

from .context import (
    Binding,
    ExecutionContext,
    ContextError,
    UnboundVariableError,
    BindingTypeError,
)

from .registry import (
    Primitive,
    PrimitiveRegistry,
    RegistryError,
    DuplicatePrimitiveError,
    UnknownPrimitiveError,
    PrimitiveApplicabilityError,
)

from .validation import (
    ValidationError,
    validate_expression,
    is_well_typed,
)

from .interpreter import (
    ExecutionError,
    ApplicabilityError,
    PrimitiveResultError,
    evaluate,
)


__all__ = [
    # Types
    "SymbolicType",
    "SymbolicValueError",
    "is_compatible",
    "is_valid_value",
    "normalize_value",

    # Expressions
    "Expression",
    "Literal",
    "Variable",
    "Call",
    "children",
    "walk",
    "format_expression",
    "boolean",
    "integer",
    "color",
    "position",
    "vector",
    "cell",

    # Execution context
    "Binding",
    "ExecutionContext",
    "ContextError",
    "UnboundVariableError",
    "BindingTypeError",

    # Primitive registry
    "Primitive",
    "PrimitiveRegistry",
    "RegistryError",
    "DuplicatePrimitiveError",
    "UnknownPrimitiveError",
    "PrimitiveApplicabilityError",

    # Static validation
    "ValidationError",
    "validate_expression",
    "is_well_typed",

    # Interpreter
    "ExecutionError",
    "ApplicabilityError",
    "PrimitiveResultError",
    "evaluate",

    # Scoped collection quereies
    "CollectionQuery",
    "QueryOperation",
    "filter_by",
    "argmax",
    "argmin",
    "group_by",
]