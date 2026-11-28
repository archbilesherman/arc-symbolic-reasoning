import pytest

from src.arc_symbolic.diagnostics.search_budget import (
    BASE_BUDGETS,
    BUDGET_FAMILIES,
    CONTROL_IDS,
    SAMPLE_COUNTS,
    make_budget_settings,
    select_stratified_tasks,
    evaluate_budget_task,
    compare_with_baseline,
    summarize_records,
    run_diagnostic,
)

from src.arc_symbolic.evaluate import CONFIGURATIONS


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
def d2_report():
    records = {}

    for classification, count in SAMPLE_COUNTS.items():
        for index in range(count + 5):
            task_id = f"{classification}_{index}"

            records[task_id] = {
                "classification": classification,
            }

    for task_id in CONTROL_IDS:
        records[task_id] = {
            "classification": "sequential_success",
        }

    return {"tasks": records}


@pytest.fixture
def baseline():
    return {
        "classification": "no_individual_explanations",
        "sequential": {
            "has_consistent_hypothesis": False,
            "surviving_hypotheses": 0,
            "hypothesis_evaluations": 100,
            "runtime_seconds": 1.0,
        },
        "individually_satisfiable_demonstrations": 0,
        "independent": [
            {"satisfiable": False},
            {"satisfiable": False},
        ],
    }


@pytest.mark.parametrize(
    "family",
    list(BUDGET_FAMILIES),
)
def test_baseline_budgets(family):
    settings = make_budget_settings(family, 1)

    for parameter, value in BASE_BUDGETS.items():
        assert settings[parameter] == value


@pytest.mark.parametrize(
    "family",
    list(BUDGET_FAMILIES),
)
@pytest.mark.parametrize("multiplier", [2, 4, 8])
def test_budget_scaling(family, multiplier):
    settings = make_budget_settings(family, multiplier)

    for parameter, value in BASE_BUDGETS.items():
        expected = (
            value * multiplier
            if parameter in BUDGET_FAMILIES[family]
            else value
        )

        assert settings[parameter] == expected


def test_no_configuration_mutation():
    original = dict(CONFIGURATIONS["v5_full"])

    make_budget_settings("combined", 8)

    assert CONFIGURATIONS["v5_full"] == original


def test_architecture_flags_unchanged():
    original = CONFIGURATIONS["v5_full"]
    settings = make_budget_settings("combined", 8)

    for key, value in original.items():
        if key not in BASE_BUDGETS:
            assert settings[key] == value


def test_invalid_family():
    with pytest.raises(ValueError):
        make_budget_settings("unknown", 2)


def test_invalid_multiplier():
    with pytest.raises(ValueError):
        make_budget_settings("composition", 0)


def test_stratified_sample_size(d2_report):
    selected = select_stratified_tasks(d2_report, seed=42)

    assert len(selected) == 51
    assert len(set(selected)) == 51


def test_stratified_sample_counts(d2_report):
    selected = select_stratified_tasks(d2_report, seed=42)

    for classification, count in SAMPLE_COUNTS.items():
        actual = sum(
            d2_report["tasks"][task_id]["classification"]
            == classification
            for task_id in selected
        )

        assert actual == count


def test_control_tasks_included(d2_report):
    selected = select_stratified_tasks(d2_report, seed=42)

    assert set(CONTROL_IDS).issubset(selected)


def test_sampling_reproducibility(d2_report):
    first = select_stratified_tasks(d2_report, seed=42)
    second = select_stratified_tasks(d2_report, seed=42)

    assert first == second


def test_insufficient_sampling_data():
    with pytest.raises(ValueError):
        select_stratified_tasks({"tasks": {}})


def test_real_solver_sequential(task):
    settings = make_budget_settings("combined", 1)

    record = evaluate_budget_task(
        task,
        settings,
        independent=False,
    )

    assert record["covered"]
    assert record["surviving_hypotheses"] > 0
    assert record["hypothesis_evaluations"] > 0
    assert record["independent"] is None


def test_real_solver_independent(task):
    settings = make_budget_settings("combined", 1)

    record = evaluate_budget_task(
        task,
        settings,
        independent=True,
    )

    assert record["covered"]

    assert record["independent"][
        "total_demonstrations"
    ] == 2

    assert record["independent"][
        "satisfiable_demonstrations"
    ] == 2

    assert record["independent"][
        "satisfiability_rate"
    ] == 1.0


def test_baseline_coverage_gain(task, baseline):
    settings = make_budget_settings("combined", 1)

    record = evaluate_budget_task(
        task,
        settings,
        independent=True,
    )

    result = compare_with_baseline(
        record,
        baseline,
    )

    assert result["coverage_gained"]
    assert not result["coverage_lost"]

    assert result[
        "independent_demonstrations_gained"
    ] == 2

    assert result[
        "independent_demonstrations_lost"
    ] == 0


def test_baseline_coverage_loss(task, baseline):
    settings = make_budget_settings("combined", 1)

    record = evaluate_budget_task(
        task,
        settings,
        independent=False,
    )

    record["covered"] = False
    record["surviving_hypotheses"] = 0

    baseline["sequential"][
        "has_consistent_hypothesis"
    ] = True

    baseline["sequential"][
        "surviving_hypotheses"
    ] = 1

    result = compare_with_baseline(
        record,
        baseline,
    )

    assert not result["coverage_gained"]
    assert result["coverage_lost"]


def test_summary_aggregation(task, baseline):
    settings = make_budget_settings("combined", 1)

    record = evaluate_budget_task(
        task,
        settings,
        independent=True,
    )

    record = compare_with_baseline(
        record,
        baseline,
    )

    summary = summarize_records({
        "example": record,
    })

    assert summary["tasks"] == 1
    assert summary["covered_tasks"] == 1
    assert summary["baseline_covered_tasks"] == 0
    assert summary["newly_covered_tasks"] == 1
    assert summary["coverage_rate"] == 1.0

    assert summary["independent"][
        "satisfiability_gain"
    ] == 1.0


def test_end_to_end_diagnostic(task, baseline):
    report = run_diagnostic(
        {"example": task},
        {"tasks": {"example": baseline}},
        family="composition",
        multiplier=2,
        task_ids=["example"],
        workers=1,
        independent=True,
    )

    assert report["summary"]["tasks"] == 1

    assert report["metadata"][
        "budget_multiplier"
    ] == 2

    assert report["metadata"][
        "solver_options"
    ]["max_composition_pairs"] == 512

    assert report["summary"]["covered_tasks"] == 1


def test_empty_summary():
    with pytest.raises(ValueError):
        summarize_records({})


def test_invalid_workers():
    with pytest.raises(ValueError):
        run_diagnostic(
            {},
            {},
            workers=0,
        )