import pytest

from src.arc_symbolic.evaluate import CONFIGURATIONS

from src.arc_symbolic.diagnostics.representation_ablation import (
    INCREMENTAL_CONFIGS,
    ABLATION_OVERRIDES,
    ALL_CONFIGS,
    get_settings,
    evaluate_ablation_task,
    score_record,
    compare_with_v5,
    summarize_records,
    run_diagnostic,
)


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
def truths():
    return [[[4, 5]]]


@pytest.fixture
def baseline():
    return {
        "classification": "sequential_success",
        "sequential": {
            "has_consistent_hypothesis": True,
            "surviving_hypotheses": 1,
            "hypothesis_evaluations": 100,
        },
        "individually_satisfiable_demonstrations": 2,
        "independent": [
            {"satisfiable": True},
            {"satisfiable": True},
        ],
    }


@pytest.mark.parametrize(
    "configuration",
    INCREMENTAL_CONFIGS,
)
def test_incremental_settings(configuration):
    assert get_settings(configuration) == (
        CONFIGURATIONS[configuration]
    )


@pytest.mark.parametrize(
    "configuration",
    list(ABLATION_OVERRIDES),
)
def test_ablation_settings(configuration):
    expected = dict(CONFIGURATIONS["v5_full"])

    expected.update(
        ABLATION_OVERRIDES[configuration]
    )

    assert get_settings(configuration) == expected


def test_configuration_count():
    assert len(ALL_CONFIGS) == 16
    assert len(set(ALL_CONFIGS)) == 16


def test_no_configuration_mutation():
    original = dict(CONFIGURATIONS["v5_full"])

    get_settings("no_composition")
    get_settings("no_multicolor")
    get_settings("no_learning_pipeline")

    assert CONFIGURATIONS["v5_full"] == original


def test_independent_settings_copy():
    settings = get_settings("v5_full")

    settings["include_objects"] = False

    assert CONFIGURATIONS["v5_full"]["include_objects"]


def test_invalid_configuration():
    with pytest.raises(ValueError):
        get_settings("invalid")


def test_learning_pipeline_dependency():
    settings = get_settings(
        "no_learning_pipeline"
    )

    assert not settings["enable_concept_learning"]

    assert not settings[
        "enable_counterexample_revision"
    ]


def test_memory_revision_dependency():
    settings = get_settings(
        "no_memory_revision"
    )

    assert not settings["enable_revision_memory"]

    assert not settings[
        "enable_counterexample_revision"
    ]

    assert settings["enable_concept_learning"]


def test_revision_without_disabling_memory():
    settings = get_settings(
        "no_counterexample_revision"
    )

    assert not settings[
        "enable_counterexample_revision"
    ]

    assert settings["enable_revision_memory"]


def test_real_solver_integration(task):
    result = evaluate_ablation_task(
        task,
        get_settings("pixel"),
    )

    assert result["covered"]

    assert result["satisfiable_demonstrations"] == 2

    assert result[
        "independent_satisfiability_rate"
    ] == 1.0

    assert result["shared_intersection_size"] > 0

    assert result["maximum_demonstration_coverage"] == 1.0

    # Solutions are not supplied during inference.
    assert "solved" not in result


def test_scoring(task, truths):
    result = evaluate_ablation_task(
        task,
        get_settings("pixel"),
    )

    result = score_record(result, truths)

    assert result["solved"]
    assert result["test_items"] == 1
    assert result["correct_items"] == 1


def test_scoring_wrong_prediction():
    result = {
        "predictions": [
            {
                "attempt_1": [[1]],
                "attempt_2": [[2]],
            }
        ],
    }

    result = score_record(
        result,
        [[[3]]],
    )

    assert not result["solved"]
    assert result["correct_items"] == 0


def test_scoring_second_attempt():
    result = {
        "predictions": [
            {
                "attempt_1": [[1]],
                "attempt_2": [[2]],
            }
        ],
    }

    result = score_record(
        result,
        [[[2]]],
    )

    assert result["solved"]


def test_scoring_item_mismatch():
    with pytest.raises(ValueError):
        score_record(
            {"predictions": []},
            [[[1]]],
        )


def test_baseline_agreement(task, baseline):
    result = evaluate_ablation_task(
        task,
        get_settings("pixel"),
    )

    result = compare_with_v5(
        result,
        baseline,
    )

    assert not result["coverage_gained"]
    assert not result["coverage_lost"]

    assert result["demonstrations_gained"] == 0
    assert result["demonstrations_lost"] == 0


def test_baseline_coverage_loss(task, baseline):
    result = evaluate_ablation_task(
        task,
        get_settings("pixel"),
    )

    result["covered"] = False

    result = compare_with_v5(
        result,
        baseline,
    )

    assert result["coverage_lost"]
    assert not result["coverage_gained"]


def test_summary(task, truths, baseline):
    result = evaluate_ablation_task(
        task,
        get_settings("pixel"),
    )

    result = score_record(result, truths)

    result = compare_with_v5(
        result,
        baseline,
    )

    summary = summarize_records({
        "example": result,
    })

    assert summary["tasks"] == 1
    assert summary["covered_tasks"] == 1
    assert summary["task_accuracy"] == 1.0

    assert summary[
        "independent_satisfiability_rate"
    ] == 1.0

    assert summary["coverage_change"] == 0.0

    assert summary[
        "covered_tasks_per_100k_evaluations"
    ] > 0


def test_empty_summary():
    with pytest.raises(ValueError):
        summarize_records({})


def test_end_to_end(task, truths, baseline):
    report = run_diagnostic(
        {"example": task},
        {"example": truths},
        {"tasks": {"example": baseline}},
        configuration="pixel",
        task_ids=["example"],
        workers=1,
    )

    assert report["metadata"]["configuration"] == "pixel"

    assert report["summary"]["tasks"] == 1
    assert report["summary"]["covered_tasks"] == 1
    assert report["summary"]["solved_tasks"] == 1


def test_invalid_workers():
    with pytest.raises(ValueError):
        run_diagnostic(
            {},
            {},
            {},
            workers=0,
        )