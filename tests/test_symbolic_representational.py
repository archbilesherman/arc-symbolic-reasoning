"""Synthetic ARC tasks for validating symbolic representational capacity."""

import numpy as np
import pytest

from src.arc_symbolic.symbolic import (
    SymbolicType,
    ExecutionContext,
    Variable,
    Call,
    integer,
    color,
    position,
    vector,
    filter_by,
    argmax,
    argmin,
    group_by,
    evaluate,
    validate_expression,
    format_expression,
)
from src.arc_symbolic.symbolic.primitives import build_registry


T = SymbolicType

GRID = Variable("grid", T.GRID)
OBJ = Variable("obj", T.OBJECT)
OTHER = Variable("other", T.OBJECT)
GROUP = Variable("group", T.OBJECT_SET)
MULTI = Variable("multi", T.MULTICOLOR_OBJECT)


def call(name, *arguments):
    """Convenience constructor for nested symbolic calls."""
    return Call(name, tuple(arguments))


OBJECTS = call("objects", GRID, integer(4))
MULTICOLOR_OBJECTS = call("multicolor_objects", GRID, integer(4))


# Dynamic color-based cropping

def dynamic_color_crop():
    target_color = call(
        "least_common_foreground_color",
        GRID,
    )

    selected = call(
        "color_region",
        GRID,
        target_color,
    )

    return call(
        "crop_selected_region",
        GRID,
        selected,
    )


COLOR_CROP_EXAMPLES = [
    (
        [
            [1, 1, 0, 2],
            [1, 0, 0, 2],
        ],
        [
            [2],
            [2],
        ],
    ),
    (
        [
            [4, 4, 4, 0],
            [0, 0, 0, 7],
            [0, 0, 0, 0],
        ],
        [[7]],
    ),
    (
        [
            [3, 0, 8, 8],
            [3, 0, 8, 0],
            [0, 0, 8, 0],
        ],
        [
            [3],
            [3],
        ],
    ),
]


# Relative movement with dynamically selected objects

def relative_object_movement():
    smallest = call(
        "unique_object",
        argmin(
            OBJECTS,
            OBJ,
            call("area", OBJ),
        ),
    )

    largest = call(
        "unique_object",
        argmax(
            OBJECTS,
            OBJ,
            call("area", OBJ),
        ),
    )

    source_region = call(
        "occupied_region",
        smallest,
    )

    destination = call(
        "add_vector",
        call("position_of", largest),
        vector(0, -1),
    )

    displacement = call(
        "subtract_positions",
        destination,
        call("position_of", smallest),
    )

    return call(
        "move_region",
        GRID,
        source_region,
        displacement,
    )


RELATIVE_MOVEMENT_EXAMPLES = [
    (
        [
            [2, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
        ],
        [
            [0, 0, 2, 1, 1],
            [0, 0, 0, 1, 1],
        ],
    ),
    (
        [
            [0, 0, 3, 3],
            [0, 0, 3, 3],
            [4, 0, 0, 0],
        ],
        [
            [0, 4, 3, 3],
            [0, 0, 3, 3],
            [0, 0, 0, 0],
        ],
    ),
    (
        [
            [0, 0, 0, 6],
            [0, 0, 0, 6],
            [0, 5, 0, 6],
        ],
        [
            [0, 0, 5, 6],
            [0, 0, 0, 6],
            [0, 0, 0, 6],
        ],
    ),
]


# Shape-based grouping

def most_common_shape():
    groups = group_by(
        OBJECTS,
        OBJ,
        call("normalized_shape", OBJ),
    )

    largest_group = call(
        "unique_object_group",
        argmax(
            groups,
            GROUP,
            call("count_objects", GROUP),
        ),
    )

    selected = call(
        "object_set_region",
        largest_group,
    )

    return call(
        "keep_region",
        GRID,
        selected,
    )


SHAPE_GROUPING_EXAMPLES = [
    (
        [[1, 0, 2, 0, 3, 3]],
        [[1, 0, 2, 0, 0, 0]],
    ),
    (
        [
            [1, 1, 0, 2, 2, 0, 3],
            [1, 0, 0, 2, 0, 0, 3],
        ],
        [
            [1, 1, 0, 2, 2, 0, 0],
            [1, 0, 0, 2, 0, 0, 0],
        ],
    ),
    (
        [
            [4, 4, 0, 6, 0, 7, 7],
            [0, 0, 0, 6, 0, 0, 0],
        ],
        [
            [4, 4, 0, 0, 0, 7, 7],
            [0, 0, 0, 0, 0, 0, 0],
        ],
    ),
]


# Dynamic scaling

def scale_by_object_count():
    largest = call(
        "unique_object",
        argmax(
            OBJECTS,
            OBJ,
            call("area", OBJ),
        ),
    )

    cropped = call(
        "crop_selected_region",
        GRID,
        call("occupied_region", largest),
    )

    count = call("count_objects", OBJECTS)

    return call(
        "scale_grid",
        cropped,
        count,
        count,
    )


DYNAMIC_SCALING_EXAMPLES = [
    (
        [[1, 1, 0, 2]],
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ],
    ),
    (
        [[3, 0, 4, 4, 0, 5]],
        [
            [4, 4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4, 4],
            [4, 4, 4, 4, 4, 4],
        ],
    ),
    (
        [[6, 0, 7, 7, 7, 0, 8, 0, 9]],
        [[7] * 12 for _ in range(4)],
    ),
]


# Relational recoloring

def recolor_nonmaximal_same_color_objects():
    larger_same_color = filter_by(
        OBJECTS,
        OTHER,
        call(
            "and_bool",
            call(
                "equal_color",
                call("color_of", OBJ),
                call("color_of", OTHER),
            ),
            call(
                "greater_than",
                call("area", OTHER),
                call("area", OBJ),
            ),
        ),
    )

    selected_objects = filter_by(
        OBJECTS,
        OBJ,
        call(
            "greater_than",
            call("count_objects", larger_same_color),
            integer(0),
        ),
    )

    selected_region = call(
        "object_set_region",
        selected_objects,
    )

    return call(
        "fill_region",
        GRID,
        selected_region,
        color(5),
    )


RELATIONAL_RECOLOR_EXAMPLES = [
    (
        [[1, 0, 1, 1, 0, 2, 2, 2]],
        [[5, 0, 1, 1, 0, 2, 2, 2]],
    ),
    (
        [[3, 3, 0, 3, 0, 4, 0, 4, 4, 4]],
        [[3, 3, 0, 5, 0, 5, 0, 4, 4, 4]],
    ),
    (
        [[6, 0, 6, 6, 0, 6, 6, 6, 0, 7, 7]],
        [[5, 0, 5, 5, 0, 6, 6, 6, 0, 7, 7]],
    ),
]


# Multicolor reconstruction

def reconstruct_multicolor_object_at_origin():
    largest = call(
        "unique_multicolor_object",
        argmax(
            MULTICOLOR_OBJECTS,
            MULTI,
            call("multicolor_area", MULTI),
        ),
    )

    selected_region = call(
        "multicolor_occupied_region",
        largest,
    )

    isolated_grid = call(
        "keep_region",
        GRID,
        selected_region,
    )

    displacement = call(
        "subtract_positions",
        position(0, 0),
        call("multicolor_position_of", largest),
    )

    return call(
        "move_region",
        isolated_grid,
        selected_region,
        displacement,
    )


MULTICOLOR_RECONSTRUCTION_EXAMPLES = [
    (
        [
            [0, 0, 0, 4],
            [0, 1, 2, 0],
            [0, 1, 0, 0],
        ],
        [
            [1, 2, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
        ],
    ),
    (
        [
            [5, 0, 0, 0],
            [0, 0, 3, 4],
            [0, 0, 4, 3],
        ],
        [
            [3, 4, 0, 0],
            [4, 3, 0, 0],
            [0, 0, 0, 0],
        ],
    ),
    (
        [
            [0, 0, 0, 0, 2],
            [0, 0, 6, 7, 0],
            [0, 0, 0, 8, 0],
        ],
        [
            [6, 7, 0, 0, 0],
            [0, 8, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
    ),
]


# Representational challenge suite

CHALLENGES = [
    pytest.param(
        dynamic_color_crop,
        COLOR_CROP_EXAMPLES,
        id="dynamic-color-crop",
    ),
    pytest.param(
        relative_object_movement,
        RELATIVE_MOVEMENT_EXAMPLES,
        id="relative-object-movement",
    ),
    pytest.param(
        most_common_shape,
        SHAPE_GROUPING_EXAMPLES,
        id="shape-grouping",
    ),
    pytest.param(
        scale_by_object_count,
        DYNAMIC_SCALING_EXAMPLES,
        id="dynamic-scaling",
    ),
    pytest.param(
        recolor_nonmaximal_same_color_objects,
        RELATIONAL_RECOLOR_EXAMPLES,
        id="relational-recoloring",
    ),
    pytest.param(
        reconstruct_multicolor_object_at_origin,
        MULTICOLOR_RECONSTRUCTION_EXAMPLES,
        id="multicolor-reconstruction",
    ),
]


@pytest.fixture(scope="module")
def registry():
    return build_registry()


def assert_example(registry, expression, input_grid, expected_output):
    context = ExecutionContext.from_grid(input_grid)

    result = evaluate(
        expression,
        context,
        registry,
        expected_type=T.GRID,
    )

    assert np.array_equal(result, expected_output), (
        f"\nExpression: {format_expression(expression)}"
        f"\nInput:\n{np.asarray(input_grid)}"
        f"\nExpected:\n{np.asarray(expected_output)}"
        f"\nActual:\n{result}"
    )

    assert np.array_equal(context.grid, input_grid)
    assert result.dtype == np.int64
    assert not result.flags.writeable


@pytest.mark.parametrize("program_builder, examples", CHALLENGES)
def test_representational_capacity(
    registry,
    program_builder,
    examples,
):
    expression = program_builder()

    assert validate_expression(
        expression,
        registry,
        {"grid": T.GRID},
        expected_type=T.GRID,
    ) is T.GRID

    original_hash = hash(expression)

    for input_grid, expected_output in examples[:-1]:
        assert_example(
            registry,
            expression,
            input_grid,
            expected_output,
        )

    assert hash(expression) == original_hash


@pytest.mark.parametrize("program_builder, examples", CHALLENGES)
def test_held_out_demonstration(
    registry,
    program_builder,
    examples,
):
    expression = program_builder()

    input_grid, expected_output = examples[-1]

    assert_example(
        registry,
        expression,
        input_grid,
        expected_output,
    )