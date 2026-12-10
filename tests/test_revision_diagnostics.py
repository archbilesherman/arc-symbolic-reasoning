"""Tests for V6 revision opportunity diagnostics."""

import numpy as np

from src.diagnostics.revision_opportunities import (
    evaluate_candidate,
    repair_distance,
    characterize_candidate,
    sample_candidates,
    diagnose_task,
    summarize,
)

from src.primitives import build_registry
from src.symbolic.context import ExecutionContext
from src.symbolic.expressions import color, integer
from src.symbolic.synthesis_grammar import GRID, call
from src.symbolic.synthesis import (
    SynthesisConfig,
    SynthesisResult,
    SymbolicSynthesizer,
)


def test_exact_candidate():
    registry = build_registry()

    status, error = evaluate_candidate(
        GRID,
        ExecutionContext.from_grid([[1, 2]]),
        np.asarray([[1, 2]]),
        registry,
    )

    assert status == "exact"
    assert error == 0.0


def test_pixel_mismatch():
    registry = build_registry()

    status, error = evaluate_candidate(
        GRID,
        ExecutionContext.from_grid([[1, 2]]),
        np.asarray([[1, 3]]),
        registry,
    )

    assert status == "pixel_mismatch"
    assert error == 0.5


def test_shape_mismatch():
    registry = build_registry()

    status, error = evaluate_candidate(
        GRID,
        ExecutionContext.from_grid([[1, 2]]),
        np.asarray([[1], [2]]),
        registry,
    )

    assert status == "shape_mismatch"
    assert error is None


def test_one_edit_parameter_substitution():
    registry = build_registry()

    source = call(
        "recolor_grid", GRID, color(1), color(2)
    )

    target = call(
        "recolor_grid", GRID, color(1), color(3)
    )

    assert repair_distance(
        source, target, registry, SynthesisConfig()
    ) == 1


def test_one_edit_operator_substitution():
    registry = build_registry()

    source = call("flip_horizontal", GRID)
    target = call("flip_vertical", GRID)

    assert repair_distance(
        source, target, registry, SynthesisConfig()
    ) == 1


def test_one_edit_composition():
    registry = build_registry()

    source = call("flip_horizontal", GRID)

    target = call(
        "recolor_grid",
        source,
        color(1),
        color(2),
    )

    assert repair_distance(
        source, target, registry, SynthesisConfig()
    ) == 1


def test_two_edit_repair():
    registry = build_registry()

    source = call(
        "flip_horizontal",
        call("recolor_grid", GRID, color(1), color(2)),
    )

    target = call(
        "flip_vertical",
        call("recolor_grid", GRID, color(3), color(2)),
    )

    assert repair_distance(
        source, target, registry, SynthesisConfig()
    ) == 2


def test_unrelated_program_replacement_is_not_repair():
    registry = build_registry()

    target = call(
        "solid_grid",
        integer(1),
        integer(1),
        color(2),
    )

    assert repair_distance(
        GRID, target, registry, SynthesisConfig()
    ) is None


def test_near_miss_classification():
    record = characterize_candidate(
        GRID,
        [
            ("exact", 0.0),
            ("pixel_mismatch", 0.05),
        ],
    )

    assert record["partially_satisfiable"]
    assert record["near_miss"]
    assert record["exact_demonstrations"] == 1


def test_shape_mismatch_excludes_near_miss():
    record = characterize_candidate(
        GRID,
        [
            ("exact", 0.0),
            ("shape_mismatch", None),
        ],
    )

    assert record["partially_satisfiable"]
    assert not record["near_miss"]


def test_candidate_sampling():
    candidates = tuple(range(100))

    sampled = sample_candidates(candidates, limit=10)

    assert len(sampled) == 10
    assert len(set(sampled)) == 10
    assert sampled == sample_candidates(candidates, limit=10)


def test_sequential_contradiction_and_recovery(monkeypatch):
    flipped = call("flip_horizontal", GRID)

    task = {
        "train": [
            {
                "input": [[1, 1]],
                "output": [[1, 1]],
            },
            {
                "input": [[1, 2]],
                "output": [[2, 1]],
            },
        ],
    }

    def mock_search(self, *, candidate_trace=None):
        if len(self.contexts) == 1:
            candidates = [(GRID, True)]
            survivors = (GRID,)
        else:
            candidates = [
                (GRID, False),
                (flipped, True),
            ]
            survivors = (flipped,)

        if candidate_trace is not None:
            candidate_trace.extend(candidates)

        return SynthesisResult(
            expressions=survivors,
            candidates_tested=len(candidates),
            example_evaluations=(
                len(candidates) * len(self.contexts)
            ),
            intermediate_evaluations=0,
            stop_reason="grammar_exhausted",
        )

    monkeypatch.setattr(
        SymbolicSynthesizer,
        "search",
        mock_search,
    )

    record = diagnose_task(
        "synthetic",
        task,
        "v6_extended_800",
    )

    assert record["initial_survivors"] == 1
    assert record["contradicted_hypotheses"] == 1
    assert record["version_space_exhaustions"] == 1
    assert record["ordinary_recoveries"] == 1
    assert record["final_survivors"] == 1
    assert record["one_edit_repairs"] == 1

    summary = summarize({"synthetic": record})

    assert summary["tasks_with_any_repair"] == 1
    assert summary["tasks_with_contradictions"] == 1
    assert summary["tasks_with_ordinary_recovery"] == 1