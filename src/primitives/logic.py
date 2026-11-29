"""Logical comparisons and Boolean composition primitives."""

import operator

import numpy as np

from ..symbolic.registry import Primitive
from ..symbolic.types import SymbolicType


T = SymbolicType


EQUALITY_TYPES = (
    ("boolean", T.BOOLEAN),
    ("integer", T.INTEGER),
    ("color", T.COLOR),
    ("position", T.POSITION),
    ("vector", T.VECTOR),
    ("cell", T.CELL),
    ("region", T.REGION),
)


INTEGER_COMPARISONS = (
    ("less_than", operator.lt),
    ("less_equal", operator.le),
    ("greater_than", operator.gt),
    ("greater_equal", operator.ge),
)


LOGIC_PRIMITIVES = (
    *(
        Primitive(
            f"equal_{name}",
            (symbolic_type, symbolic_type),
            T.BOOLEAN,
            operator.eq,
        )
        for name, symbolic_type in EQUALITY_TYPES
    ),
    *(
        Primitive(
            f"not_equal_{name}",
            (symbolic_type, symbolic_type),
            T.BOOLEAN,
            operator.ne,
        )
        for name, symbolic_type in EQUALITY_TYPES
    ),
    *(
        Primitive(
            name,
            (T.INTEGER, T.INTEGER),
            T.BOOLEAN,
            implementation,
        )
        for name, implementation in INTEGER_COMPARISONS
    ),
    Primitive(
        "equal_grid",
        (T.GRID, T.GRID),
        T.BOOLEAN,
        np.array_equal,
    ),
    Primitive(
        "and_bool",
        (T.BOOLEAN, T.BOOLEAN),
        T.BOOLEAN,
        operator.and_,
    ),
    Primitive(
        "or_bool",
        (T.BOOLEAN, T.BOOLEAN),
        T.BOOLEAN,
        operator.or_,
    ),
    Primitive(
        "not_bool",
        (T.BOOLEAN,),
        T.BOOLEAN,
        operator.not_,
    ),
)