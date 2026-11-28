import numpy as np
import pytest

from src.arc_symbolic.diagnostics import satisfiability

from src.arc_symbolic.diagnostics.satisfiability import (
    classify_task,
    diagnose_task,
    evaluate_independent,
    evaluate_shared_universe,
    run_diagnostic,
)

from src.arc_symbolic.hypotheses import make_hypothesis
from src.arc_symbolic.pixels import PixelOperator


@pytest.fixture
def task():
    return {
        "train": [
            {
                "input": [[1, 2]],
                "output": [[1, 2]],
            },
            {
                "input": [[3, 3]],
                "output": [[3, 3]],
            },
        ],
        "test": [
            {"input": [[4, 5]]},
        ],
    }


@pytest.fixture
def identity():
    return make_hypothesis(
        PixelOperator(
            kind="geometry",
            operation="identity",
        )
    )


@pytest.fixture
def flip():
    return make_hypothesis(
        PixelOperator(
            kind="geometry",
            operation="flip_horizontal",
        )
    )


def test_independent_evaluation(
    monkeypatch,
    task,
    identity,
):
    calls = []

    def fake_solver(isolated_task, **settings):
        calls.append(isolated_task)

        return [identity], [{
            "initial_candidates": 10,
            "evaluated": 10,
            "total_survivors": 1,
            "concept_learning_triggered": False,
            "version_space_recovered": False,
            "failure_diagnostics": {},
            "evidence_rejections": {},
        }]

    monkeypatch.setattr(
        satisfiability,
        "compute_version_space",
        fake_solver,
    )

    records, discovered = evaluate_independent(
        task,
        {},
    )

    assert len(calls) == 2
    assert len(records) == 2
    assert len(discovered) == 2

    assert all(
        len(call["train"]) == 1
        for call in calls
    )

    assert calls[0]["train"][0] == task["train"][0]
    assert calls[1]["train"][0] == task["train"][1]

    assert all(
        record["satisfiable"]
        for record in records
    )


def test_shared_intersection(task, identity, flip):
    result = evaluate_shared_universe(
        task,
        [identity, flip],
    )

    assert result["shared_universe_size"] == 2

    # Identity explains both examples.
    # Horizontal flip only explains the symmetric example.
    assert result["shared_survivors_per_demo"] == [1, 2]
    assert result["shared_intersection_size"] == 1

    assert result["shared_intersection_labels"] == [
        identity.label
    ]

    assert result["maximum_demonstration_coverage"] == 1.0
    assert result["shared_evaluations"] == 4


def test_complete_consistency_matrix(
    task,
    identity,
    flip,
):
    result = evaluate_shared_universe(
        task,
        [identity, flip],
    )

    matrix = {
        row["label"]: row["matches"]
        for row in result["consistency_matrix"]
    }

    assert matrix[identity.label] == [True, True]
    assert matrix[flip.label] == [False, True]


def test_shared_universe_deduplication(
    task,
    identity,
    flip,
):
    result = evaluate_shared_universe(
        task,
        [identity, identity, flip, flip],
    )

    assert result["shared_universe_size"] == 2
    assert result["shared_evaluations"] == 4
    assert result["shared_intersection_size"] == 1


def test_empty_shared_universe(task):
    result = evaluate_shared_universe(task, [])

    assert result["shared_universe_size"] == 0
    assert result["shared_intersection_size"] == 0
    assert result["shared_survivors_per_demo"] == [0, 0]
    assert result["maximum_demonstration_coverage"] == 0
    assert result["shared_evaluations"] == 0
    assert result["consistency_matrix"] == []


def test_partial_demonstration_coverage(task, flip):
    result = evaluate_shared_universe(task, [flip])

    assert result["shared_intersection_size"] == 0
    assert result["maximum_demonstrations_matched"] == 1
    assert result["maximum_demonstration_coverage"] == 0.5


@pytest.mark.parametrize(
    "sequential, independent, total, shared, expected",
    [
        (1, 3, 3, 1, "sequential_success"),
        (0, 3, 3, 1, "search_path_failure"),
        (0, 0, 3, 0, "no_individual_explanations"),
        (0, 2, 3, 0, "partial_satisfiability"),
        (0, 3, 3, 0, "no_shared_explanation"),
    ],
)
def test_classification(
    sequential,
    independent,
    total,
    shared,
    expected,
):
    assert classify_task(
        sequential,
        independent,
        total,
        shared,
    ) == expected


def test_classification_precedence():
    # A sequential success remains a success even when
    # independent searches fail to rediscover its hypotheses.
    assert classify_task(
        1, 0, 3, 1
    ) == "sequential_success"

    # A discovered shared solution takes precedence over
    # partial independent satisfiability.
    assert classify_task(
        0, 1, 3, 1
    ) == "search_path_failure"


def test_empty_task():
    empty = {
        "train": [],
        "test": [],
    }

    with pytest.raises(ValueError):
        diagnose_task(empty, {})


def test_invalid_configuration(task):
    with pytest.raises(ValueError):
        run_diagnostic(
            {"example": task},
            configuration="invalid",
        )


def test_unknown_task_id(task):
    with pytest.raises(ValueError):
        run_diagnostic(
            {"example": task},
            task_ids=["missing"],
        )


def test_invalid_max_tasks(task):
    with pytest.raises(ValueError):
        run_diagnostic(
            {"example": task},
            max_tasks=-1,
        )


def test_real_solver_integration(task):
    result = diagnose_task(
        task,
        {
            "include_objects": False,
            "include_relations": False,
            "include_motion": False,
        },
    )

    assert result["classification"] == "sequential_success"

    assert result["total_demonstrations"] == 2

    assert result[
        "individually_satisfiable_demonstrations"
    ] == 2

    assert result["shared"]["shared_intersection_size"] > 0

    assert result["shared"][
        "maximum_demonstration_coverage"
    ] == 1.0


def test_report_aggregation(task):
    report = run_diagnostic(
        {"example": task},
        configuration="pixel",
    )

    summary = report["summary"]

    assert summary["tasks"] == 1
    assert summary["total_demonstrations"] == 2
    assert summary["independent_satisfiability_rate"] == 1.0
    assert summary["sequential_coverage_rate"] == 1.0
    assert summary["shared_coverage_rate"] == 1.0
    assert summary["shared_coverage_gain"] == 0.0

    assert sum(
        summary["classification_counts"].values()
    ) == summary["tasks"]