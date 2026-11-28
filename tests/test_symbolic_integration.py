"""Integration tests for symbolic synthesis and the ARC solver."""

import numpy as np
import pytest

from src.arc_symbolic.hypotheses import make_hypothesis
from src.arc_symbolic.solver import (
    compute_version_space,
    solve_task,
    predict_two,
    valid_arc_prediction,
)
from src.arc_symbolic.evaluate import (
    CONFIGURATIONS,
    evaluate_arc,
)
from src.arc_symbolic.symbolic import (
    SymbolicType,
    Variable,
    Call,
    integer,
    ValidationError,
)
from src.arc_symbolic.symbolic.program import SymbolicProgram
from src.arc_symbolic.symbolic.synthesis import SynthesisResult
from src.arc_symbolic.symbolic.synthesis_grammar import expression_size


T = SymbolicType
GRID = Variable("grid", T.GRID)


def call(name, *arguments):
    return Call(name, tuple(arguments))


@pytest.fixture
def completion_task():
    return {
        "train": [
            {
                "input": [
                    [1, 1, 1],
                    [1, 0, 1],
                    [1, 1, 1],
                ],
                "output": [
                    [1, 1, 1],
                    [1, 1, 1],
                    [1, 1, 1],
                ],
            },
            {
                "input": [
                    [2, 2, 0],
                    [2, 0, 0],
                ],
                "output": [
                    [2, 2, 0],
                    [2, 2, 0],
                ],
            },
        ],
        "test": [
            {
                "input": [
                    [0, 3, 3],
                    [0, 3, 0],
                ],
            },
        ],
    }


EXPECTED_COMPLETION = [
    [0, 3, 3],
    [0, 3, 3],
]


@pytest.fixture
def geometry_task():
    return {
        "train": [
            {
                "input": [[1, 2, 3]],
                "output": [[3, 2, 1]],
            },
        ],
        "test": [
            {
                "input": [[4, 5, 6]],
            },
        ],
    }


# Executable symbolic programs

def test_symbolic_program_execution():
    program = SymbolicProgram(
        call("rotate_90", GRID)
    )

    result = program.apply([
        [1, 2],
        [3, 4],
    ])

    assert np.array_equal(
        result,
        [[2, 4], [1, 3]],
    )

    assert valid_arc_prediction(result)


def test_symbolic_program_requires_grid_output():
    with pytest.raises(ValidationError):
        SymbolicProgram(integer(5))


def test_symbolic_program_rejects_free_variables():
    with pytest.raises(ValidationError):
        SymbolicProgram(
            Variable("missing", T.GRID)
        )


def test_symbolic_program_applicability_failure():
    program = SymbolicProgram(
        call(
            "solid_grid",
            integer(1),
            integer(1),
            call("unique_foreground_color", GRID),
        )
    )

    assert program.apply([[1, 2]]) is None


def test_symbolic_program_structural_identity():
    first = SymbolicProgram(
        call("rotate_90", GRID)
    )

    second = SymbolicProgram(
        call("rotate_90", GRID)
    )

    assert first == second
    assert hash(first) == hash(second)


def test_symbolic_hypothesis_construction():
    expression = call("rotate_90", GRID)
    program = SymbolicProgram(expression)

    hypothesis = make_hypothesis(program)

    assert hypothesis.program == program
    assert hypothesis.representation == "symbolic"
    assert hypothesis.complexity == expression_size(expression)
    assert hypothesis.label.startswith("symbolic:")
    assert hypothesis.parent_label is None

    assert np.array_equal(
        hypothesis.apply([[1, 2]]),
        [[2], [1]],
    )


# Experimental configurations

def test_v6_full_preserves_v5_settings():
    legacy = CONFIGURATIONS["v5_full"]
    combined = CONFIGURATIONS["v6_full"]

    assert all(
        combined[key] == value
        for key, value in legacy.items()
    )

    assert combined["enable_symbolic_synthesis"] is True


def test_symbolic_only_configuration():
    settings = CONFIGURATIONS["v6_symbolic"]

    assert settings["enable_legacy"] is False
    assert settings["enable_symbolic_synthesis"] is True


# Legacy compatibility

def test_legacy_default_behavior(geometry_task):
    default = solve_task(geometry_task)

    explicit = solve_task(
        geometry_task,
        enable_legacy=True,
        enable_symbolic_synthesis=False,
    )

    assert default == explicit


def test_existing_survivors_do_not_trigger_synthesis(
    geometry_task,
    monkeypatch,
):
    def unexpected_synthesis(*args, **kwargs):
        raise AssertionError(
            "Synthesis should not run when legacy hypotheses survive"
        )

    monkeypatch.setattr(
        "src.arc_symbolic.symbolic.synthesis.synthesize",
        unexpected_synthesis,
    )

    legacy_predictions, legacy_survivors, _ = solve_task(
        geometry_task,
        **CONFIGURATIONS["v5_full"],
    )

    predictions, survivors, history = solve_task(
        geometry_task,
        **CONFIGURATIONS["v6_full"],
    )

    assert predictions == legacy_predictions
    assert survivors == legacy_survivors
    assert survivors

    assert all(
        not stage["symbolic_synthesis_triggered"]
        for stage in history
    )


# Symbolic reasoning integration

def test_symbolic_only_skips_legacy_generation(
    completion_task,
    monkeypatch,
):
    def unexpected_generation(*args, **kwargs):
        raise AssertionError(
            "Legacy generation should be disabled"
        )

    monkeypatch.setattr(
        "src.arc_symbolic.solver.generate_hypotheses",
        unexpected_generation,
    )

    survivors, history = compute_version_space(
        completion_task,
        **CONFIGURATIONS["v6_symbolic"],
    )

    assert survivors
    assert history[0]["initial_candidates"] == 0

    assert all(
        hypothesis.representation == "symbolic"
        for hypothesis in survivors
    )


def test_symbolic_recovery_uses_all_observed_examples(
    completion_task,
    monkeypatch,
):
    from src.arc_symbolic.symbolic.synthesis import synthesize

    observations = []

    def tracked_synthesis(examples, **kwargs):
        observations.append(examples)
        return synthesize(examples, **kwargs)

    monkeypatch.setattr(
        "src.arc_symbolic.symbolic.synthesis.synthesize",
        tracked_synthesis,
    )

    survivors, history = compute_version_space(
        completion_task,
        include_objects=False,
        include_relations=False,
        include_motion=False,
        enable_symbolic_synthesis=True,
    )

    assert len(observations) == 1
    assert observations[0] == completion_task["train"]
    assert survivors

    assert not history[0]["symbolic_synthesis_triggered"]
    assert history[-1]["symbolic_synthesis_triggered"]
    assert history[-1]["version_space_recovered"]

    for hypothesis in survivors:
        for example in completion_task["train"]:
            assert np.array_equal(
                hypothesis.apply(example["input"]),
                example["output"],
            )


def test_symbolic_only_complete_task_solution(completion_task):
    predictions, survivors, history = solve_task(
        completion_task,
        **CONFIGURATIONS["v6_symbolic"],
    )

    assert survivors
    assert len(predictions) == 1

    assert any(
        predictions[0][attempt] == EXPECTED_COMPLETION
        for attempt in ("attempt_1", "attempt_2")
    )

    assert history[-1]["symbolic_survivors"] == len(survivors)


def test_symbolic_search_statistics(completion_task):
    survivors, history = compute_version_space(
        completion_task,
        **CONFIGURATIONS["v6_symbolic"],
    )

    final = history[-1]

    assert final["symbolic_synthesis_triggered"]
    assert final["symbolic_candidates_tested"] > 0
    assert final["symbolic_example_evaluations"] > 0
    assert final["symbolic_intermediate_evaluations"] > 0
    assert final["symbolic_survivors"] == len(survivors)

    assert final["evaluated"] == final[
        "symbolic_example_evaluations"
    ]

    assert final["symbolic_stop_reason"] in {
        "grammar_exhausted",
        "candidate_limit",
        "survivor_limit",
    }


def test_symbolic_search_failure_preserves_fallback(
    completion_task,
    monkeypatch,
):
    def unsuccessful_synthesis(*args, **kwargs):
        return SynthesisResult(
            expressions=(),
            candidates_tested=1,
            example_evaluations=1,
            intermediate_evaluations=1,
            stop_reason="grammar_exhausted",
        )

    monkeypatch.setattr(
        "src.arc_symbolic.symbolic.synthesis.synthesize",
        unsuccessful_synthesis,
    )

    predictions, survivors, history = solve_task(
        completion_task,
        **CONFIGURATIONS["v6_symbolic"],
    )

    assert survivors == []

    expected = completion_task["test"][0]["input"]

    assert predictions[0]["attempt_1"] == expected
    assert predictions[0]["attempt_2"] == expected

    assert history[-1]["symbolic_synthesis_triggered"]
    assert history[-1]["symbolic_survivors"] == 0


def test_symbolic_prediction_skips_inapplicable_program():
    invalid = make_hypothesis(
        SymbolicProgram(
            call(
                "solid_grid",
                integer(1),
                integer(1),
                call("unique_foreground_color", GRID),
            )
        )
    )

    valid = make_hypothesis(
        SymbolicProgram(
            call("flip_horizontal", GRID)
        )
    )

    predictions = predict_two(
        [[1, 2]],
        [invalid, valid],
    )

    assert predictions["attempt_1"] == [[2, 1]]
    assert predictions["attempt_2"] == [[2, 1]]


# Evaluation reports

def test_symbolic_evaluation_report(completion_task):
    report = evaluate_arc(
        {"completion": completion_task},
        {"completion": [EXPECTED_COMPLETION]},
        configuration="v6_symbolic",
    )

    summary = report["summary"]
    task = report["tasks"]["completion"]

    assert summary["tasks"] == 1
    assert summary["tasks_solved"] == 1
    assert summary["tasks_with_consistent_hypothesis"] == 1

    assert summary["symbolic_searches_total"] == 1
    assert summary["tasks_with_symbolic_survivors"] == 1
    assert summary["tasks_solved_with_symbolic_survivors"] == 1

    assert summary["symbolic_candidates_tested_total"] == (
        task["symbolic_candidates_tested"]
    )

    assert summary["symbolic_intermediate_evaluations_total"] == (
        task["symbolic_intermediate_evaluations"]
    )

    assert task["symbolic_survivors"] > 0


def test_legacy_evaluation_has_no_symbolic_searches(geometry_task):
    report = evaluate_arc(
        {"geometry": geometry_task},
        {"geometry": [[[6, 5, 4]]]},
        configuration="v5_full",
    )

    summary = report["summary"]

    assert summary["symbolic_searches_total"] == 0
    assert summary["symbolic_candidates_tested_total"] == 0
    assert summary["tasks_with_symbolic_survivors"] == 0


@pytest.mark.parametrize("workers", [0, -1, 1.5, True])
def test_invalid_worker_count(geometry_task, workers):
    with pytest.raises(ValueError):
        evaluate_arc(
            {"geometry": geometry_task},
            {"geometry": [[[6, 5, 4]]]},
            workers=workers,
        )


def test_parallel_evaluation_preserves_results(
    completion_task,
    geometry_task,
):
    challenges = {
        "completion": completion_task,
        "geometry": geometry_task,
    }

    solutions = {
        "completion": [EXPECTED_COMPLETION],
        "geometry": [[[6, 5, 4]]],
    }

    sequential = evaluate_arc(
        challenges,
        solutions,
        configuration="v6_symbolic",
        workers=1,
    )

    parallel = evaluate_arc(
        challenges,
        solutions,
        configuration="v6_symbolic",
        workers=2,
    )

    assert list(sequential["tasks"]) == list(parallel["tasks"])

    for task_id in challenges:
        first = sequential["tasks"][task_id]
        second = parallel["tasks"][task_id]

        for key in (
            "predictions",
            "solved",
            "surviving_hypotheses",
            "top_hypotheses",
            "version_space_history",
        ):
            assert first[key] == second[key]

    for key in (
        "tasks_solved",
        "items_solved",
        "tasks_with_symbolic_survivors",
        "symbolic_searches_total",
        "symbolic_candidates_tested_total",
        "symbolic_example_evaluations_total",
        "symbolic_intermediate_evaluations_total",
    ):
        assert sequential["summary"][key] == parallel["summary"][key]

    assert sequential["metadata"]["workers"] == 1
    assert parallel["metadata"]["workers"] == 2