"""Integer arithmetic primitives."""

import operator

from ..symbolic.registry import Primitive, PrimitiveApplicabilityError
from ..symbolic.types import SymbolicType


T = SymbolicType


def floor_divide(a: int, b: int) -> int:
    if b == 0:
        raise PrimitiveApplicabilityError("Division by zero")

    return a // b


def modulo(a: int, b: int) -> int:
    if b == 0:
        raise PrimitiveApplicabilityError("Modulo by zero")

    return a % b


BINARY_ARITHMETIC = (
    ("add", operator.add),
    ("subtract", operator.sub),
    ("multiply", operator.mul),
    ("floor_divide", floor_divide),
    ("modulo", modulo),
    ("minimum", min),
    ("maximum", max),
)


UNARY_ARITHMETIC = (
    ("absolute", abs),
    ("negate", operator.neg),
)


ARITHMETIC_PRIMITIVES = (
    *(
        Primitive(
            name,
            (T.INTEGER, T.INTEGER),
            T.INTEGER,
            implementation,
        )
        for name, implementation in BINARY_ARITHMETIC
    ),
    *(
        Primitive(
            name,
            (T.INTEGER,),
            T.INTEGER,
            implementation,
        )
        for name, implementation in UNARY_ARITHMETIC
    ),
)