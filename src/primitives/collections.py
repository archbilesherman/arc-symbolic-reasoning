"""Collection primitives for objects and object groups."""

from ..symbolic.registry import Primitive, PrimitiveApplicabilityError
from ..symbolic.types import SymbolicType


T = SymbolicType


def unique_member(collection: tuple):
    """Return the sole member of a collection."""
    if len(collection) != 1:
        raise PrimitiveApplicabilityError(
            f"Expected exactly one member; received {len(collection)}"
        )

    return collection[0]


def object_set_region(objects: tuple) -> frozenset:
    """Return the combined occupied positions of an object collection."""
    return frozenset(
        position
        for obj in objects
        for position in obj.cells
    )


COLLECTION_SIGNATURES = (
    (
        "objects",
        "object",
        T.OBJECT_SET,
        T.OBJECT,
    ),
    (
        "multicolor_objects",
        "multicolor_object",
        T.MULTICOLOR_OBJECT_SET,
        T.MULTICOLOR_OBJECT,
    ),
    (
        "object_groups",
        "object_group",
        T.OBJECT_GROUPS,
        T.OBJECT_SET,
    ),
    (
        "multicolor_object_groups",
        "multicolor_object_group",
        T.MULTICOLOR_OBJECT_GROUPS,
        T.MULTICOLOR_OBJECT_SET,
    ),
)


COLLECTION_PRIMITIVES = (
    *(
        Primitive(
            f"count_{plural}",
            (collection_type,),
            T.INTEGER,
            len,
        )
        for plural, _, collection_type, _
        in COLLECTION_SIGNATURES
    ),
    *(
        Primitive(
            f"unique_{singular}",
            (collection_type,),
            element_type,
            unique_member,
        )
        for _, singular, collection_type, element_type
        in COLLECTION_SIGNATURES
    ),
    Primitive(
        "object_set_region",
        (T.OBJECT_SET,),
        T.REGION,
        object_set_region,
    ),
    Primitive(
        "multicolor_object_set_region",
        (T.MULTICOLOR_OBJECT_SET,),
        T.REGION,
        object_set_region,
    ),
)