"""Tests for the additional V6c symbolic concepts."""

import numpy as np
import pytest

from src.primitives import build_registry
from src.primitives.concept_extensions import (
    CONCEPT_PRIMITIVE_NAMES,
    count_distinct_colors,
    most_common_region_color,
    least_common_region_color,
    region_bottom_right,
    region_center,
)
from src.symbolic.registry import PrimitiveApplicabilityError
from src.symbolic.program import SymbolicProgram
from src.symbolic.synthesis import (
    SynthesisConfig,
    SymbolicSynthesizer,
)
from src.symbolic.synthesis_grammar import GRID, call
from src.symbolic.expressions import color


def test_concept_registry_ablation():
    baseline = build_registry()

    extended = build_registry(
        enable_concepts=True,
    )

    assert len(extended) == len(baseline) + 5

    assert (
        set(extended.names) - set(baseline.names)
        == CONCEPT_PRIMITIVE_NAMES
    )


def test_distinct_colors():
    grid = np.array([
        [0, 1, 1],
        [2, 2, 3],
    ])

    assert count_distinct_colors(grid) == 4


def test_regional_color_frequency():
    grid = np.array([
        [2, 2, 3],
        [0, 0, 0],
    ])

    region = frozenset({
        (0, 0),
        (0, 1),
        (0, 2),
    })

    assert most_common_region_color(grid, region) == 2
    assert least_common_region_color(grid, region) == 3


def test_ambiguous_regional_colors():
    grid = np.array([[1, 2]])

    region = frozenset({
        (0, 0),
        (0, 1),
    })

    with pytest.raises(PrimitiveApplicabilityError):
        most_common_region_color(grid, region)

    with pytest.raises(PrimitiveApplicabilityError):
        least_common_region_color(grid, region)


def test_invalid_color_region():
    grid = np.array([[1]])

    with pytest.raises(PrimitiveApplicabilityError):
        most_common_region_color(grid, frozenset())

    with pytest.raises(PrimitiveApplicabilityError):
        least_common_region_color(
            grid,
            frozenset({(5, 5)}),
        )


def test_region_positions():
    region = frozenset({
        (1, 2),
        (3, 4),
    })

    assert region_bottom_right(region) == (3, 4)
    assert region_center(region) == (2, 3)


def test_ambiguous_region_center():
    region = frozenset({
        (0, 0),
        (1, 1),
    })

    with pytest.raises(PrimitiveApplicabilityError):
        region_center(region)


def test_empty_region_positions():
    with pytest.raises(PrimitiveApplicabilityError):
        region_center(frozenset())

    with pytest.raises(PrimitiveApplicabilityError):
        region_bottom_right(frozenset())


def test_concept_only_synthesis_reachability():
    examples = [
        {
            "input": [
                [1, 1, 2, 2],
                [3, 3, 3, 3],
            ],
            "output": [[5] * 3 for _ in range(3)],
        },
        {
            "input": [
                [1, 2, 3, 4],
                [1, 2, 3, 4],
            ],
            "output": [[5] * 4 for _ in range(4)],
        },
    ]

    engine = SymbolicSynthesizer(
        examples,
        config=SynthesisConfig(
            enable_concepts=True,
            enable_generalization=False,
        ),
    )

    engine._build_pools()
    engine._candidate_stream()

    count = call("count_distinct_colors", GRID)

    expected = call(
        "solid_grid",
        count,
        count,
        color(5),
    )

    assert expected in tuple(
        engine._solid_grid_candidates()
    )

    program = SymbolicProgram(expected)

    prediction = program.apply([
        [1, 2, 3],
        [4, 5, 1],
    ])

    assert np.array_equal(
        prediction,
        np.full((5, 5), 5),
    )