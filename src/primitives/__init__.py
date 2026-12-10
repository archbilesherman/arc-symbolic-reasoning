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
from .concept_extensions import CONCEPT_PRIMITIVES

def build_registry(
    *,
    enable_concepts: bool = False,
) -> PrimitiveRegistry:
    """Construct an independent registry of ARC primitives."""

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
        *(CONCEPT_PRIMITIVES if enable_concepts else ()),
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