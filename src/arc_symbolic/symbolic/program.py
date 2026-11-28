"""Executable symbolic programs compatible with the legacy hypothesis interface."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .context import ExecutionContext
from .expressions import Expression, format_expression
from .interpreter import evaluate, ApplicabilityError
from .primitives import build_registry
from .types import SymbolicType
from .validation import validate_expression


@lru_cache(maxsize=1)
def _execution_registry():
    """Reuse the production registry within each process."""
    return build_registry()


@dataclass(frozen=True, slots=True)
class SymbolicProgram:
    """An immutable, grid-producing symbolic expression."""

    expression: Expression

    def __post_init__(self) -> None:
        validate_expression(
            self.expression,
            _execution_registry(),
            {"grid": SymbolicType.GRID},
            expected_type=SymbolicType.GRID,
        )

    @property
    def label(self) -> str:
        return format_expression(self.expression)

    def apply(self, grid) -> np.ndarray | None:
        context = ExecutionContext.from_grid(grid)

        try:
            return evaluate(
                self.expression,
                context,
                _execution_registry(),
                expected_type=SymbolicType.GRID,
            )
        except ApplicabilityError:
            return None