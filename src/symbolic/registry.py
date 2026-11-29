"""Registry of typed computational primitives."""

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from .types import SymbolicType, is_compatible


# Registry Exceptions

class RegistryError(ValueError):
    """Base exception for invalid primitive registry operations."""


class DuplicatePrimitiveError(RegistryError):
    """A primitive with the requested name already exists."""


class UnknownPrimitiveError(RegistryError):
    """A requested primitive is not registered."""


class PrimitiveApplicabilityError(ValueError):
    """A well-typed primitive cannot execute on the supplied values.

    Examples include selecting from an empty object collection,
    ambiguous selections, and out-of-bounds transformations.
    """


# Primitive Definition

@dataclass(frozen=True, slots=True)
class Primitive:
    """A named computational operation with a fixed type signature."""

    name: str
    input_types: tuple[SymbolicType, ...]
    return_type: SymbolicType
    implementation: Callable[..., Any]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.isidentifier()
        ):
            raise RegistryError(
                f"Invalid primitive name: {self.name!r}"
            )

        if not isinstance(self.input_types, tuple):
            raise RegistryError(
                "Primitive input types must be an immutable tuple"
            )

        if not all(
            isinstance(symbolic_type, SymbolicType)
            for symbolic_type in self.input_types
        ):
            raise RegistryError(
                "Primitive input types must be SymbolicType values"
            )

        if not isinstance(self.return_type, SymbolicType):
            raise RegistryError(
                "Primitive return type must be a SymbolicType"
            )

        if not callable(self.implementation):
            raise RegistryError(
                "Primitive implementation must be callable"
            )

    @property
    def arity(self) -> int:
        """Return the number of arguments required by the primitive."""

        return len(self.input_types)

    def accepts(
        self,
        argument_types: tuple[SymbolicType, ...],
    ) -> bool:
        """Determine whether argument types match the signature."""

        if len(argument_types) != self.arity:
            return False

        return all(
            is_compatible(actual, expected)
            for actual, expected in zip(
                argument_types,
                self.input_types,
            )
        )


# Primitive Registry

class PrimitiveRegistry:
    """Manage the computational operations available to expressions.

    Registries are explicitly constructed rather than globally shared.
    This allows different experiments to use different primitive
    vocabularies without changing the interpreter.
    """

    def __init__(
        self,
        primitives: Iterable[Primitive] = (),
    ) -> None:
        self._primitives: dict[str, Primitive] = {}

        for primitive in primitives:
            self.register(primitive)

    def register(
        self,
        primitive: Primitive,
    ) -> None:
        """Register a primitive without replacing existing definitions."""

        if not isinstance(primitive, Primitive):
            raise RegistryError(
                "Only Primitive instances can be registered"
            )

        if primitive.name in self._primitives:
            raise DuplicatePrimitiveError(
                f"Primitive already registered: {primitive.name!r}"
            )

        self._primitives[primitive.name] = primitive

    def get(
        self,
        name: str,
    ) -> Primitive:
        """Retrieve a registered primitive by name."""

        if not isinstance(name, str):
            raise RegistryError(
                "Primitive name must be a string"
            )

        try:
            return self._primitives[name]
        except KeyError as exc:
            raise UnknownPrimitiveError(
                f"Unknown primitive: {name!r}"
            ) from exc

    def contains(
        self,
        name: str,
    ) -> bool:
        """Determine whether a primitive is registered."""

        return (
            isinstance(name, str)
            and name in self._primitives
        )

    def __len__(self) -> int:
        """Return the number of registered primitives."""

        return len(self._primitives)

    @property
    def names(self) -> tuple[str, ...]:
        """Return primitive names in deterministic order."""

        return tuple(sorted(self._primitives))

    @property
    def primitives(self) -> tuple[Primitive, ...]:
        """Return registered definitions in deterministic order."""

        return tuple(
            self._primitives[name]
            for name in self.names
        )

    def by_return_type(
        self,
        symbolic_type: SymbolicType,
    ) -> tuple[Primitive, ...]:
        """Find registered primitives producing a requested type.

        This supports future type-directed hypothesis synthesis.
        """

        if not isinstance(symbolic_type, SymbolicType):
            raise RegistryError(
                "Expected a valid SymbolicType"
            )

        return tuple(
            primitive
            for primitive in self.primitives
            if is_compatible(
                primitive.return_type,
                symbolic_type,
            )
        )