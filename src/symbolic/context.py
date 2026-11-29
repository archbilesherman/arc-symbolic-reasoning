"""Runtime variable bindings for symbolic expression evaluation."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .types import (
    SymbolicType,
    SymbolicValueError,
    is_compatible,
    normalize_value,
)


# Context Exceptions

class ContextError(ValueError):
    """Base exception for invalid execution context operations."""


class UnboundVariableError(ContextError):
    """A requested variable is not present in the execution context."""


class BindingTypeError(ContextError):
    """A variable binding has an incompatible symbolic type."""


# Runtime Bindings

@dataclass(frozen=True, slots=True, eq=False)
class Binding:
    """Associate a runtime value with its declared symbolic type."""

    value: Any
    symbolic_type: SymbolicType

    def __post_init__(self) -> None:
        if not isinstance(self.symbolic_type, SymbolicType):
            raise BindingTypeError(
                "A binding requires a valid symbolic type"
            )

        try:
            normalized = normalize_value(
                self.value,
                self.symbolic_type,
            )
        except SymbolicValueError as exc:
            raise BindingTypeError(
                f"Invalid binding for type "
                f"{self.symbolic_type.value}"
            ) from exc

        object.__setattr__(
            self,
            "value",
            normalized,
        )


# Execution Context

@dataclass(frozen=True, slots=True, eq=False)
class ExecutionContext:
    """An immutable mapping of named symbolic runtime values.

    Each context represents an isolated evaluation environment.

    Creating an extended context does not modify the bindings
    of its parent context.
    """

    bindings: Mapping[str, Binding] = field(
        default_factory=dict,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.bindings, Mapping):
            raise ContextError(
                "Context bindings must be supplied as a mapping"
            )

        normalized = {}

        for name, binding in self.bindings.items():
            self._validate_name(name)

            if not isinstance(binding, Binding):
                raise BindingTypeError(
                    f"Variable {name!r} requires a Binding instance"
                )

            normalized[name] = binding

        object.__setattr__(
            self,
            "bindings",
            MappingProxyType(normalized),
        )


    # Construction

    @classmethod
    def from_grid(
        cls,
        grid: Any,
    ) -> "ExecutionContext":
        """Construct a context containing an ARC input grid."""

        return cls(
            bindings={
                "grid": Binding(
                    value=grid,
                    symbolic_type=SymbolicType.GRID,
                ),
            },
        )


    # Name Validation

    @staticmethod
    def _validate_name(name: str) -> None:
        """Validate a symbolic variable identifier."""

        if (
            not isinstance(name, str)
            or not name.isidentifier()
        ):
            raise ContextError(
                f"Invalid variable name: {name!r}"
            )


    # Binding Inspection

    def contains(
        self,
        name: str,
    ) -> bool:
        """Determine whether a named variable is bound."""

        self._validate_name(name)

        return name in self.bindings

    def get_binding(
        self,
        name: str,
    ) -> Binding:
        """Retrieve a named runtime binding."""

        self._validate_name(name)

        try:
            return self.bindings[name]
        except KeyError as exc:
            raise UnboundVariableError(
                f"Unbound variable: {name!r}"
            ) from exc

    def type_of(
        self,
        name: str,
    ) -> SymbolicType:
        """Return the declared type of a bound variable."""

        return self.get_binding(name).symbolic_type

    @property
    def variable_types(
        self,
    ) -> Mapping[str, SymbolicType]:
        """Expose variable declarations for static validation."""

        return MappingProxyType({
            name: binding.symbolic_type
            for name, binding in self.bindings.items()
        })


    # Runtime Resolution

    def resolve(
        self,
        name: str,
        expected_type: SymbolicType | None = None,
    ) -> Any:
        """Resolve a named variable to its runtime value.

        If an expected type is provided, the binding must
        be compatible with that type.
        """

        binding = self.get_binding(name)

        if expected_type is not None:
            if not isinstance(expected_type, SymbolicType):
                raise BindingTypeError(
                    "Expected type must be a SymbolicType"
                )

            if not is_compatible(
                binding.symbolic_type,
                expected_type,
            ):
                raise BindingTypeError(
                    f"Variable {name!r} has type "
                    f"{binding.symbolic_type.value}; expected "
                    f"{expected_type.value}"
                )

        if binding.symbolic_type is SymbolicType.GRID:
            # Preserve the read-only grid data while allowing each resolution to have independent array meatdata
            return binding.value.view()

        return binding.value

    @property
    def grid(self) -> np.ndarray:
        """Resolve the canonical input grid."""

        return self.resolve(
            "grid",
            SymbolicType.GRID,
        )


    # Context Extension

    def with_binding(
        self,
        name: str,
        value: Any,
        symbolic_type: SymbolicType,
    ) -> "ExecutionContext":
        """Return a new context containing an additional binding.

        If the variable already exists, the new context replaces
        its binding without modifying the original context.
        """

        self._validate_name(name)

        updated = dict(self.bindings)

        updated[name] = Binding(
            value=value,
            symbolic_type=symbolic_type,
        )

        return ExecutionContext(
            bindings=updated,
        )

    def without_binding(
        self,
        name: str,
    ) -> "ExecutionContext":
        """Return a new context without the specified variable."""

        self.get_binding(name)

        updated = dict(self.bindings)

        del updated[name]

        return ExecutionContext(
            bindings=updated,
        )