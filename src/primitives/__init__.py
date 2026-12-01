"""Reusable primitive library for symbolic ARC expressions."""

from ..symbolic.registry import PrimitiveRegistry

from .entities import ENTITY_PRIMITIVES
from .attributes import ATTRIBUTE_PRIMITIVES
from .spatial import SPATIAL_PRIMITIVES
from .arithmetic import ARITHMETIC_PRIMITIVES
from .logic import LOGIC_PRIMITIVES
from .collections import COLLECTION_PRIMITIVES
from .colors import COLOR_PRIMITIVES
from .transformations import TRANSFORMATION_PRIMITIVES
from .spatial_extensions import EXTENSION_PRIMITIVES

def build_registry() -> PrimitiveRegistry:
    """Construct an independent registry of available ARC primitives."""
    return PrimitiveRegistry((
        *ENTITY_PRIMITIVES,
        *ATTRIBUTE_PRIMITIVES,
        *SPATIAL_PRIMITIVES,
        *ARITHMETIC_PRIMITIVES,
        *LOGIC_PRIMITIVES,
        *COLLECTION_PRIMITIVES,
        *COLOR_PRIMITIVES,
        *TRANSFORMATION_PRIMITIVES,
        *EXTENSION_PRIMITIVES,
    ))


__all__ = [
    "ENTITY_PRIMITIVES",
    "ATTRIBUTE_PRIMITIVES",
    "SPATIAL_PRIMITIVES",
    "ARITHMETIC_PRIMITIVES",
    "LOGIC_PRIMITIVES",
    "COLLECTION_PRIMITIVES",
    "build_registry",
]