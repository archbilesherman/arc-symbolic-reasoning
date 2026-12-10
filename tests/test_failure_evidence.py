"""Tests for structured symbolic failure evidence."""

from src.primitives import build_registry

from src.symbolic.context import ExecutionContext

from src.symbolic.expressions import integer

from src.symbolic.failure_evidence import (
    FailureKind,
    ast_path,
    characterize_prediction,
    evaluate_evidence,
)

from src.symbolic.synthesis_grammar import GRID, call

import numpy as np


def test_exact_prediction():
    result = characterize_prediction(
        [[1, 2]],
        [[1, 2]],
        0,
    )

    assert result.exact
    assert result.severity == 0.0
    assert result.pixel_error == 0.0


def test_shape_mismatch():
    result = characterize_prediction(
        [[1, 2]],
        [[1], [2]],
        0,
    )

    assert result.kind is FailureKind.SHAPE
    assert result.expected_shape == (2, 1)
    assert result.actual_shape == (1, 2)
    assert result.pixel_error is None
    assert result.severity == 1.0


def test_pixel_mismatch():
    result = characterize_prediction(
        [[0, 2], [3, 4]],
        [[1, 0], [3, 5]],
        1,
    )

    assert result.kind is FailureKind.PIXEL
    assert result.example_index == 1

    assert result.mismatch_count == 3
    assert result.pixel_error == 0.75

    assert result.missing_foreground == 1
    assert result.extra_foreground == 1

    assert result.color_confusions == (
        (0, 1, 1),
        (2, 0, 1),
        (4, 5, 1),
    )

    assert result.mismatch_bounds == (0, 0, 1, 1)


def test_nested_applicability_failure():
    registry = build_registry()

    expression = call(
        "solid_grid",
        integer(1),
        integer(1),
        call(
            "most_common_foreground_color",
            GRID,
        ),
    )

    context = ExecutionContext.from_grid(
        [[2, 3]]
    )

    # The two foreground colors are tied.
    result = evaluate_evidence(
        expression,
        context,
        np.array([[2]]),
        registry,
        0,
    )

    assert result.kind is FailureKind.APPLICABILITY
    assert result.failure_path == (2,)
    assert result.message is not None


def test_scoped_execution_path():
    path = (
        "root.crop_region[1]"
        ".object_set_region[0]"
        ".body[17]"
        ".equal_color[1]"
    )

    assert ast_path(path) == (1, 0, 1, 1)


def test_root_execution_path():
    assert ast_path("root") == ()


def test_unknown_execution_path():
    assert ast_path(None) is None