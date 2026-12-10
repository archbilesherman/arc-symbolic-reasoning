"""Tests for typed structural hypothesis generalization."""

import numpy as np

from src.primitives import build_registry
from src.symbolic.context import ExecutionContext
from src.symbolic.expressions import (
    Call,
    color,
    integer,
    filter_by,
    walk,
)
from src.symbolic.generalization import (
    generalize_expression,
    replace_subexpression,
)
from src.symbolic.interpreter import evaluate
from src.symbolic.synthesis_grammar import (
    GRID,
    OBJ,
    call,
    expression_size,
    expression_depth,
)
from src.symbolic.types import SymbolicType as T
from src.symbolic.validation import validate_expression


def test_replace_individual_occurrence():
    original = call(
        "recolor_grid",
        GRID,
        color(2),
        color(2),
    )

    replacement = call(
        "most_common_foreground_color",
        GRID,
    )

    revised = replace_subexpression(
        original,
        (2,),
        replacement,
    )

    assert revised.arguments[1] == color(2)
    assert revised.arguments[2] == replacement

    assert original.arguments[2] == color(2)


def test_dynamic_color_generalization():
    registry = build_registry()

    region = call(
        "foreground_region",
        GRID,
    )

    original = call(
        "fill_region",
        GRID,
        region,
        color(2),
    )

    dynamic_color = call(
        "most_common_foreground_color",
        GRID,
    )

    expected = call(
        "fill_region",
        GRID,
        region,
        dynamic_color,
    )

    context = ExecutionContext.from_grid([
        [2, 2, 3],
    ])

    def observed_values(expression, symbolic_type):
        return (
            evaluate(
                expression,
                context,
                registry,
                expected_type=symbolic_type,
            ),
        )

    variants = tuple(generalize_expression(
        original,
        registry,
        {T.COLOR: (dynamic_color,)},
        observed_values=observed_values,
        max_variants=16,
    ))

    assert expected in variants

    held_out = ExecutionContext.from_grid([
        [4, 4, 3],
    ])

    assert np.array_equal(
        evaluate(expected, held_out, registry),
        [[4, 4, 4]],
    )

    assert not np.array_equal(
        evaluate(original, held_out, registry),
        [[4, 4, 4]],
    )


def test_integer_generalization():
    registry = build_registry()

    original = call(
        "solid_grid",
        integer(2),
        integer(2),
        color(1),
    )

    width = call("grid_width", GRID)

    variants = tuple(generalize_expression(
        original,
        registry,
        {T.INTEGER: (width,)},
        max_variants=16,
    ))

    assert call(
        "solid_grid",
        width,
        integer(2),
        color(1),
    ) in variants


def test_scoped_predicate_generalization():
    registry = build_registry()

    objects = call(
        "objects",
        GRID,
        integer(4),
    )

    predicate = call(
        "equal_color",
        call("color_of", OBJ),
        color(2),
    )

    selected = filter_by(
        objects,
        OBJ,
        predicate,
    )

    original = call(
        "keep_region",
        GRID,
        call("object_set_region", selected),
    )

    pools = {
        T.COLOR: (
            call(
                "most_common_foreground_color",
                GRID,
            ),
        ),
    }

    variants = tuple(generalize_expression(
        original,
        registry,
        pools,
        max_variants=32,
        max_trials=128,
    ))

    assert variants

    for candidate in variants:
        assert validate_expression(
            candidate,
            registry,
            {"grid": T.GRID},
        ) is T.GRID

    dynamic = pools[T.COLOR][0]

    assert any(
        dynamic in tuple(walk(candidate))
        for candidate in variants
    )


def test_generalization_bounds():
    registry = build_registry()

    original = call(
        "recolor_grid",
        GRID,
        color(1),
        color(2),
    )

    pools = {
        T.COLOR: tuple(
            color(value)
            for value in range(10)
        ),
    }

    variants = tuple(generalize_expression(
        original,
        registry,
        pools,
        max_variants=3,
        max_trials=12,
        max_nodes=12,
        max_depth=4,
    ))

    assert len(variants) <= 3
    assert len(set(variants)) == len(variants)
    assert original not in variants

    assert all(
        expression_size(candidate) <= 12
        and expression_depth(candidate) <= 4
        for candidate in variants
    )


def test_signature_preserving_replacement():
    registry = build_registry()

    original = call(
        "rotate_90",
        GRID,
    )

    variants = tuple(generalize_expression(
        original,
        registry,
        {},
        max_variants=32,
    ))

    assert variants

    assert all(
        isinstance(candidate, Call)
        and validate_expression(
            candidate,
            registry,
            {"grid": T.GRID},
        ) is T.GRID
        for candidate in variants
    )