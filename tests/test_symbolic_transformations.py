import numpy as np
import pytest

from src.arc_symbolic.pixels import GEOMETRIC_OPS, PixelOperator
from src.arc_symbolic.symbolic import (
    SymbolicType,
    Binding,
    ExecutionContext,
    Variable,
    Call,
    integer,
    color,
    position,
    vector,
    argmax,
    evaluate,
    validate_expression,
    ApplicabilityError,
    ValidationError,
)
from src.arc_symbolic.symbolic.primitives import build_registry


T = SymbolicType
GRID = Variable("grid", T.GRID)
OBJ = Variable("obj", T.OBJECT)


@pytest.fixture
def registry():
    return build_registry()


def invoke(registry, name, *typed_arguments):
    bindings = {}
    arguments = []

    for index, (value, symbolic_type) in enumerate(typed_arguments):
        variable_name = f"arg{index}"
        bindings[variable_name] = Binding(value, symbolic_type)
        arguments.append(Variable(variable_name, symbolic_type))

    return evaluate(
        Call(name, tuple(arguments)),
        ExecutionContext(bindings),
        registry,
        expected_type=T.GRID,
    )


# Grid construction

def test_solid_grid(registry):
    result = invoke(
        registry,
        "solid_grid",
        (2, T.INTEGER),
        (3, T.INTEGER),
        (4, T.COLOR),
    )

    assert np.array_equal(result, [[4, 4, 4], [4, 4, 4]])
    assert result.dtype == np.int64
    assert not result.flags.writeable


@pytest.mark.parametrize(
    "height, width",
    [(0, 2), (2, 0), (-1, 2), (31, 2), (2, 31)],
)
def test_invalid_grid_dimensions(registry, height, width):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            "solid_grid",
            (height, T.INTEGER),
            (width, T.INTEGER),
            (1, T.COLOR),
        )


# Region editing

@pytest.mark.parametrize(
    "name, extra, expected",
    [
        ("fill_region", ((7, T.COLOR),), [[7, 2], [3, 7]]),
        ("erase_region", (), [[0, 2], [3, 0]]),
        ("keep_region", (), [[1, 0], [0, 4]]),
    ],
)
def test_region_editing(registry, name, extra, expected):
    grid = np.array([[1, 2], [3, 4]])
    original = grid.copy()

    result = invoke(
        registry,
        name,
        (grid, T.GRID),
        ({(0, 0), (1, 1)}, T.REGION),
        *extra,
    )

    assert np.array_equal(result, expected)
    assert np.array_equal(grid, original)


@pytest.mark.parametrize(
    "name, extra, expected",
    [
        ("fill_region", ((7, T.COLOR),), [[1, 2]]),
        ("erase_region", (), [[1, 2]]),
        ("keep_region", (), [[0, 0]]),
    ],
)
def test_empty_region_editing(registry, name, extra, expected):
    result = invoke(
        registry,
        name,
        ([[1, 2]], T.GRID),
        (set(), T.REGION),
        *extra,
    )

    assert np.array_equal(result, expected)


@pytest.mark.parametrize(
    "name, extra",
    [
        ("fill_region", ((7, T.COLOR),)),
        ("erase_region", ()),
        ("keep_region", ()),
        ("crop_region", ()),
        ("crop_selected_region", ()),
        ("move_region", (((0, 1), T.VECTOR),)),
        ("copy_region", (((0, 1), T.VECTOR),)),
        ("move_region_overwrite", (((0, 1), T.VECTOR),)),
        ("copy_region_overwrite", (((0, 1), T.VECTOR),)),
    ],
)
def test_out_of_bounds_region(registry, name, extra):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            name,
            ([[1, 2]], T.GRID),
            ({(1, 0)}, T.REGION),
            *extra,
        )


@pytest.mark.parametrize(
    "source, target, expected",
    [
        (1, 3, [[3, 0, 3, 2]]),
        (0, 4, [[1, 4, 1, 2]]),
        (9, 4, [[1, 0, 1, 2]]),
    ],
)
def test_global_recoloring(registry, source, target, expected):
    result = invoke(
        registry,
        "recolor_grid",
        ([[1, 0, 1, 2]], T.GRID),
        (source, T.COLOR),
        (target, T.COLOR),
    )

    assert np.array_equal(result, expected)


# Cropping

@pytest.mark.parametrize(
    "name, expected",
    [
        ("crop_region", [[1, 2, 1], [0, 1, 0]]),
        ("crop_selected_region", [[1, 0, 1], [0, 1, 0]]),
    ],
)
def test_cropping(registry, name, expected):
    grid = [
        [0, 0, 0, 0],
        [0, 1, 2, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 0],
    ]

    region = {(1, 1), (1, 3), (2, 2)}

    result = invoke(
        registry,
        name,
        (grid, T.GRID),
        (region, T.REGION),
    )

    assert np.array_equal(result, expected)


@pytest.mark.parametrize(
    "name",
    ["crop_region", "crop_selected_region"],
)
def test_empty_crop(registry, name):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            name,
            ([[1, 2]], T.GRID),
            (set(), T.REGION),
        )


def test_single_cell_crop(registry):
    result = invoke(
        registry,
        "crop_region",
        ([[1, 2], [3, 4]], T.GRID),
        ({(1, 0)}, T.REGION),
    )

    assert np.array_equal(result, [[3]])


# Movement and duplication

@pytest.mark.parametrize(
    "name, expected",
    [
        ("move_region", [[0, 0, 1, 2]]),
        ("copy_region", [[1, 2, 1, 2]]),
        ("move_region_overwrite", [[0, 0, 1, 2]]),
        ("copy_region_overwrite", [[1, 2, 1, 2]]),
    ],
)
def test_region_transfer_preserves_colors(registry, name, expected):
    result = invoke(
        registry,
        name,
        ([[1, 2, 0, 0]], T.GRID),
        ({(0, 0), (0, 1)}, T.REGION),
        ((0, 2), T.VECTOR),
    )

    assert np.array_equal(result, expected)


def test_movement_with_source_overlap(registry):
    result = invoke(
        registry,
        "move_region",
        ([[1, 2, 0]], T.GRID),
        ({(0, 0), (0, 1)}, T.REGION),
        ((0, 1), T.VECTOR),
    )

    assert np.array_equal(result, [[0, 1, 2]])


@pytest.mark.parametrize("name", ["move_region", "copy_region"])
def test_strict_transfer_rejects_collision(registry, name):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            name,
            ([[1, 0, 2]], T.GRID),
            ({(0, 0)}, T.REGION),
            ((0, 2), T.VECTOR),
        )


@pytest.mark.parametrize(
    "name, expected",
    [
        ("move_region_overwrite", [[0, 0, 1]]),
        ("copy_region_overwrite", [[1, 0, 1]]),
    ],
)
def test_overwrite_enabled_transfer(registry, name, expected):
    result = invoke(
        registry,
        name,
        ([[1, 0, 2]], T.GRID),
        ({(0, 0)}, T.REGION),
        ((0, 2), T.VECTOR),
    )

    assert np.array_equal(result, expected)


@pytest.mark.parametrize(
    "name",
    [
        "move_region",
        "copy_region",
        "move_region_overwrite",
        "copy_region_overwrite",
    ],
)
@pytest.mark.parametrize("displacement", [(0, -1), (0, 3), (1, 0)])
def test_transfer_destination_bounds(registry, name, displacement):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            name,
            ([[1, 0, 0]], T.GRID),
            ({(0, 0)}, T.REGION),
            (displacement, T.VECTOR),
        )


@pytest.mark.parametrize(
    "name",
    [
        "move_region",
        "copy_region",
        "move_region_overwrite",
        "copy_region_overwrite",
    ],
)
def test_empty_region_transfer(registry, name):
    result = invoke(
        registry,
        name,
        ([[1, 2]], T.GRID),
        (set(), T.REGION),
        ((0, 5), T.VECTOR),
    )

    assert np.array_equal(result, [[1, 2]])


def test_zero_displacement_move(registry):
    result = invoke(
        registry,
        "move_region",
        ([[1, 2]], T.GRID),
        ({(0, 0), (0, 1)}, T.REGION),
        ((0, 0), T.VECTOR),
    )

    assert np.array_equal(result, [[1, 2]])


# Geometry

@pytest.mark.parametrize("operation", GEOMETRIC_OPS)
def test_existing_geometry_compatibility(registry, operation):
    grid = np.array([
        [1, 2, 3],
        [4, 5, 6],
    ])

    legacy = PixelOperator(
        kind="geometry",
        operation=operation,
    ).apply(grid)

    result = invoke(
        registry,
        operation,
        (grid, T.GRID),
    )

    assert np.array_equal(result, legacy)
    assert not result.flags.writeable


# Grid composition

def test_paste_grid(registry):
    result = invoke(
        registry,
        "paste_grid",
        ([[1, 1, 1], [1, 1, 1]], T.GRID),
        ([[2, 0]], T.GRID),
        ((1, 1), T.POSITION),
    )

    assert np.array_equal(
        result,
        [[1, 1, 1], [1, 2, 0]],
    )


def test_paste_outside_grid(registry):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            "paste_grid",
            ([[0, 0]], T.GRID),
            ([[1, 2]], T.GRID),
            ((0, 1), T.POSITION),
        )


# Scaling and tiling

@pytest.mark.parametrize(
    "name, expected",
    [
        (
            "scale_grid",
            [
                [1, 1, 2, 2],
                [1, 1, 2, 2],
                [3, 3, 4, 4],
                [3, 3, 4, 4],
            ],
        ),
        (
            "tile_grid",
            [
                [1, 2, 1, 2],
                [3, 4, 3, 4],
                [1, 2, 1, 2],
                [3, 4, 3, 4],
            ],
        ),
    ],
)
def test_grid_expansion(registry, name, expected):
    result = invoke(
        registry,
        name,
        ([[1, 2], [3, 4]], T.GRID),
        (2, T.INTEGER),
        (2, T.INTEGER),
    )

    assert np.array_equal(result, expected)


@pytest.mark.parametrize("name", ["scale_grid", "tile_grid"])
@pytest.mark.parametrize(
    "factors",
    [(0, 1), (1, 0), (-1, 2), (16, 1), (1, 16)],
)
def test_invalid_grid_expansion(registry, name, factors):
    with pytest.raises(ApplicabilityError):
        invoke(
            registry,
            name,
            ([[1, 2], [3, 4]], T.GRID),
            (factors[0], T.INTEGER),
            (factors[1], T.INTEGER),
        )


def test_transformations_require_correct_semantic_types(registry):
    expression = Call(
        "solid_grid",
        (integer(2), integer(3), integer(4)),
    )

    with pytest.raises(ValidationError):
        evaluate(expression, ExecutionContext(), registry)


# Complete symbolic programs

def assert_demonstrations(registry, expression, demonstrations):
    """Verify one unchanged program against multiple examples."""
    assert validate_expression(
        expression,
        registry,
        {"grid": T.GRID},
        expected_type=T.GRID,
    ) is T.GRID

    original_hash = hash(expression)

    for input_grid, expected_output in demonstrations:
        context = ExecutionContext.from_grid(input_grid)

        result = evaluate(
            expression, context, registry,
            expected_type=T.GRID,
        )

        assert np.array_equal(result, expected_output)
        assert np.array_equal(context.grid, input_grid)
        assert not result.flags.writeable

    assert hash(expression) == original_hash


def test_dynamic_source_color_recoloring(registry):
    expression = Call(
        "recolor_grid",
        (
            GRID,
            Call("unique_foreground_color", (GRID,)),
            color(5),
        ),
    )

    assert_demonstrations(
        registry,
        expression,
        [
            ([[1, 0, 1]], [[5, 0, 5]]),
            ([[0, 3, 3]], [[0, 5, 5]]),
            ([[7, 7], [0, 7]], [[5, 5], [0, 5]]),
        ],
    )


def test_dynamic_rectangle_completion(registry):
    occupied = Call("foreground_region", (GRID,))

    missing = Call(
        "region_difference",
        (
            Call("bounding_box_region", (occupied,)),
            occupied,
        ),
    )

    expression = Call(
        "fill_region",
        (
            GRID,
            missing,
            Call("unique_foreground_color", (GRID,)),
        ),
    )

    assert_demonstrations(
        registry,
        expression,
        [
            (
                [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
                [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
            ),
            (
                [[2, 2, 0], [2, 0, 0]],
                [[2, 2, 0], [2, 2, 0]],
            ),
            (
                [[0, 3, 3], [0, 3, 0]],
                [[0, 3, 3], [0, 3, 3]],
            ),
        ],
    )


def test_dynamic_largest_object_crop(registry):
    objects = Call(
        "objects",
        (GRID, integer(4)),
    )

    largest = argmax(
        objects,
        OBJ,
        Call("area", (OBJ,)),
    )

    selected = Call(
        "object_set_region",
        (largest,),
    )

    expression = Call(
        "crop_selected_region",
        (GRID, selected),
    )

    assert_demonstrations(
        registry,
        expression,
        [
            (
                [[1, 1, 0, 2], [1, 0, 0, 0]],
                [[1, 1], [1, 0]],
            ),
            (
                [[1, 0, 3, 3], [0, 0, 3, 3]],
                [[3, 3], [3, 3]],
            ),
            (
                [[4, 0, 2], [4, 0, 0]],
                [[4], [4]],
            ),
        ],
    )


def test_dynamic_movement_relative_to_reference(registry):
    source = Call("color_region", (GRID, color(2)))
    reference = Call("color_region", (GRID, color(1)))

    destination = Call(
        "add_vector",
        (
            Call("region_top_left", (reference,)),
            vector(0, -1),
        ),
    )

    displacement = Call(
        "subtract_positions",
        (
            destination,
            Call("region_top_left", (source,)),
        ),
    )

    expression = Call(
        "move_region",
        (GRID, source, displacement),
    )

    assert_demonstrations(
        registry,
        expression,
        [
            (
                [[2, 0, 0, 1, 0]],
                [[0, 0, 2, 1, 0]],
            ),
            (
                [[0, 0, 1], [0, 0, 0], [2, 0, 0]],
                [[0, 2, 1], [0, 0, 0], [0, 0, 0]],
            ),
            (
                [[0, 1, 0], [0, 0, 2]],
                [[2, 1, 0], [0, 0, 0]],
            ),
        ],
    )


def test_dynamic_grid_dimensions_and_color(registry):
    foreground = Call("foreground_region", (GRID,))

    expression = Call(
        "solid_grid",
        (
            integer(1),
            Call("region_area", (foreground,)),
            Call("unique_foreground_color", (GRID,)),
        ),
    )

    assert_demonstrations(
        registry,
        expression,
        [
            ([[1, 1]], [[1, 1]]),
            ([[2, 2], [2, 0]], [[2, 2, 2]]),
            ([[3, 3], [3, 3]], [[3, 3, 3, 3]]),
        ],
    )


def test_composed_grid_transformations(registry):
    cropped = Call(
        "crop_region",
        (
            GRID,
            Call("foreground_region", (GRID,)),
        ),
    )

    rotated = Call("rotate_90", (cropped,))

    expression = Call(
        "recolor_grid",
        (
            rotated,
            Call("unique_foreground_color", (GRID,)),
            color(5),
        ),
    )

    assert_demonstrations(
        registry,
        expression,
        [
            (
                [[0, 0, 0], [0, 1, 1], [0, 0, 0]],
                [[5], [5]],
            ),
            (
                [[0, 2, 0], [0, 2, 0]],
                [[5, 5]],
            ),
        ],
    )