"""V5 Diagnostic 4: Representation and mechanism ablation.

Measures the explanatory contribution, computational cost,
and generalization performance of existing V5 mechanisms.
"""

import argparse
import json

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from tqdm.auto import tqdm

from ..evaluate import CONFIGURATIONS, load_json
from ..solver import compute_version_space, predict_two

from .satisfiability import (
    evaluate_independent,
    evaluate_shared_universe,
    classify_task,
)

from .search_budget import (
    select_stratified_tasks,
    CONTROL_IDS,
)


INCREMENTAL_CONFIGS = (
    "pixel",
    "objects",
    "relations",
    "full",
    "v4_full",
    "v5_multicolor",
    "v5_composition",
    "v5_full",
)


ABLATION_OVERRIDES = {
    "no_relations": {
        "include_relations": False,
    },
    "no_motion": {
        "include_motion": False,
    },
    "no_learning_pipeline": {
        "enable_concept_learning": False,
        "enable_counterexample_revision": False,
    },
    "no_memory_revision": {
        "enable_revision_memory": False,
        "enable_counterexample_revision": False,
    },
    "no_counterexample_revision": {
        "enable_counterexample_revision": False,
    },
    "no_expanded_vocabulary": {
        "expanded_concept_vocabulary": False,
    },
    "no_multicolor": {
        "enable_multicolor_objects": False,
    },
    "no_composition": {
        "enable_composition": False,
    },
}


ALL_CONFIGS = (
    INCREMENTAL_CONFIGS
    + tuple(ABLATION_OVERRIDES)
)


def get_settings(configuration):
    """Return solver settings without mutating global configs."""

    if configuration in INCREMENTAL_CONFIGS:
        return dict(CONFIGURATIONS[configuration])

    if configuration in ABLATION_OVERRIDES:
        settings = dict(CONFIGURATIONS["v5_full"])

        settings.update(
            ABLATION_OVERRIDES[configuration]
        )

        return settings

    raise ValueError(
        f"Unknown configuration: {configuration}"
    )


def score_predictions(task, survivors, truths):
    """Score predictions only after hypothesis discovery."""

    if len(task["test"]) != len(truths):
        raise ValueError("Test-item count mismatch")

    results = []

    for example, truth in zip(task["test"], truths):
        prediction = predict_two(
            example["input"],
            survivors,
        )

        expected = np.asarray(truth)

        attempt_1 = bool(
            np.array_equal(
                prediction["attempt_1"],
                expected,
            )
        )

        attempt_2 = bool(
            np.array_equal(
                prediction["attempt_2"],
                expected,
            )
        )

        results.append({
            "attempt_1_correct": attempt_1,
            "attempt_2_correct": attempt_2,
            "correct": attempt_1 or attempt_2,
        })

    return {
        "solved": bool(results) and all(
            item["correct"] for item in results
        ),
        "test_items": len(results),
        "correct_items": sum(
            int(item["correct"]) for item in results
        ),
        "item_results": results,
    }


def evaluate_ablation_task(task, settings):
    """Evaluate sequential, independent, and shared coverage."""

    start = perf_counter()

    sequential_start = perf_counter()

    survivors, history = compute_version_space(
        task,
        **settings,
    )

    sequential_runtime = (
        perf_counter() - sequential_start
    )

    independent_records, discovered = (
        evaluate_independent(task, settings)
    )

    shared = evaluate_shared_universe(
        task,
        discovered + list(survivors),
    )

    total_demos = len(independent_records)

    if total_demos == 0:
        raise ValueError("Task has no demonstrations")

    satisfiable = sum(
        int(record["satisfiable"])
        for record in independent_records
    )

    sequential_evaluations = sum(
        stage["evaluated"]
        for stage in history
    )

    independent_evaluations = sum(
        record["hypothesis_evaluations"]
        for record in independent_records
    )

    failure_counts = Counter()
    evidence_counts = Counter()
    independent_representations = Counter()

    for stage in history:
        failure_counts.update(
            stage.get("failure_diagnostics", {})
        )

        evidence_counts.update(
            stage.get("evidence_rejections", {})
        )

    for record in independent_records:
        independent_representations.update(
            record["survivors_by_representation"]
        )

    result = {
        "classification": classify_task(
            len(survivors),
            satisfiable,
            total_demos,
            shared["shared_intersection_size"],
        ),
        "covered": bool(survivors),
        "surviving_hypotheses": len(survivors),
        "survivors_by_representation": dict(
            Counter(
                candidate.representation
                for candidate in survivors
            )
        ),
        "surviving_labels": [
            candidate.label
            for candidate in survivors
        ],
        "survivors_per_demo": [
            stage["total_survivors"]
            for stage in history
        ],
        "initial_candidates": (
            history[0]["initial_candidates"]
        ),
        "total_demonstrations": total_demos,
        "satisfiable_demonstrations": satisfiable,
        "independent_satisfiability_rate": (
            satisfiable / total_demos
        ),
        "independent_survivors_by_representation": (
            dict(independent_representations)
        ),
        "independent": [
            {
                key: value
                for key, value in record.items()
                if key != "surviving_labels"
            }
            for record in independent_records
        ],
        "shared_universe_size": shared[
            "shared_universe_size"
        ],
        "shared_survivors_per_demo": shared[
            "shared_survivors_per_demo"
        ],
        "shared_intersection_size": shared[
            "shared_intersection_size"
        ],
        "shared_intersection_labels": shared[
            "shared_intersection_labels"
        ],
        "maximum_demonstration_coverage": shared[
            "maximum_demonstration_coverage"
        ],
        "sequential_evaluations": sequential_evaluations,
        "independent_evaluations": independent_evaluations,
        "shared_evaluations": shared["shared_evaluations"],
        "total_hypothesis_evaluations": (
            sequential_evaluations
            + independent_evaluations
            + shared["shared_evaluations"]
        ),
        "recovery_triggers": sum(
            int(stage["concept_learning_triggered"])
            for stage in history
        ),
        "successful_recoveries": sum(
            int(stage["version_space_recovered"])
            for stage in history
        ),
        "revision_candidates_proposed": sum(
            stage.get("revision_candidates_proposed", 0)
            for stage in history
        ),
        "learned_candidates_proposed": sum(
            stage.get("learned_candidates_proposed", 0)
            for stage in history
        ),
        "multicolor_candidates_proposed": sum(
            stage.get("multicolor_candidates_proposed", 0)
            for stage in history
        ),
        "composition_pair_evaluations": sum(
            stage.get("composition_pair_evaluations", 0)
            for stage in history
        ),
        "failure_category_counts": dict(failure_counts),
        "evidence_rejection_counts": dict(evidence_counts),
        "sequential_runtime_seconds": round(
            sequential_runtime, 6
        ),
        "runtime_seconds": round(
            perf_counter() - start, 6
        ),
    }

    # Generate predictions without receiving test solutions.
    result["predictions"] = [
        predict_two(example["input"], survivors)
        for example in task["test"]
    ]

    return result


def score_record(record, truths):
    """Attach held-out accuracy after inference has completed."""

    predictions = record["predictions"]

    if len(predictions) != len(truths):
        raise ValueError("Test-item count mismatch")

    items = []

    for prediction, truth in zip(predictions, truths):
        expected = np.asarray(truth)

        a1 = bool(np.array_equal(
            prediction["attempt_1"],
            expected,
        ))

        a2 = bool(np.array_equal(
            prediction["attempt_2"],
            expected,
        ))

        items.append({
            "attempt_1_correct": a1,
            "attempt_2_correct": a2,
            "correct": a1 or a2,
        })

    record["solved"] = bool(items) and all(
        item["correct"] for item in items
    )

    record["test_items"] = len(items)

    record["correct_items"] = sum(
        int(item["correct"]) for item in items
    )

    record["item_results"] = items

    return record


def compare_with_v5(record, baseline):
    """Compare against the corresponding D2 V5 result."""

    original_covered = baseline["sequential"][
        "has_consistent_hypothesis"
    ]

    original_independent = baseline["independent"]
    current_independent = record["independent"]

    if len(original_independent) != len(current_independent):
        raise ValueError("Demonstration count mismatch")

    record["baseline_classification"] = baseline[
        "classification"
    ]

    record["baseline_covered"] = original_covered

    record["baseline_satisfiable_demonstrations"] = (
        baseline["individually_satisfiable_demonstrations"]
    )

    record["baseline_sequential_evaluations"] = (
        baseline["sequential"]["hypothesis_evaluations"]
    )

    record["baseline_surviving_hypotheses"] = (
        baseline["sequential"]["surviving_hypotheses"]
    )

    record["coverage_gained"] = (
        record["covered"] and not original_covered
    )

    record["coverage_lost"] = (
        original_covered and not record["covered"]
    )

    record["demonstrations_gained"] = sum(
        int(new["satisfiable"] and not old["satisfiable"])
        for new, old in zip(
            current_independent,
            original_independent,
        )
    )

    record["demonstrations_lost"] = sum(
        int(old["satisfiable"] and not new["satisfiable"])
        for new, old in zip(
            current_independent,
            original_independent,
        )
    )

    return record


def summarize_records(records):
    """Aggregate ablation outcomes."""

    if not records:
        raise ValueError("No records to summarize")

    n = len(records)

    def total(key):
        return sum(
            record[key] for record in records.values()
        )

    covered = total("covered")
    solved = total("solved")

    demos = total("total_demonstrations")
    satisfiable = total("satisfiable_demonstrations")

    sequential_evaluations = total(
        "sequential_evaluations"
    )

    baseline_evaluations = total(
        "baseline_sequential_evaluations"
    )

    shared_covered = sum(
        int(record["shared_intersection_size"] > 0)
        for record in records.values()
    )

    solved_with_coverage = sum(
        int(record["covered"] and record["solved"])
        for record in records.values()
    )

    representations = Counter()
    independent_representations = Counter()
    classifications = Counter()
    failure_counts = Counter()
    evidence_counts = Counter()
    groups = {}

    for record in records.values():
        representations.update(
            record["survivors_by_representation"]
        )

        independent_representations.update(
            record["independent_survivors_by_representation"]
        )

        classifications[record["classification"]] += 1

        failure_counts.update(
            record["failure_category_counts"]
        )

        evidence_counts.update(
            record["evidence_rejection_counts"]
        )

        group = groups.setdefault(
            record["baseline_classification"],
            {
                "tasks": 0,
                "covered": 0,
                "solved": 0,
                "demonstrations": 0,
                "satisfiable_demonstrations": 0,
                "coverage_gained": 0,
                "coverage_lost": 0,
                "demonstrations_gained": 0,
                "demonstrations_lost": 0,
            },
        )

        group["tasks"] += 1
        group["covered"] += int(record["covered"])
        group["solved"] += int(record["solved"])

        group["demonstrations"] += (
            record["total_demonstrations"]
        )

        group["satisfiable_demonstrations"] += (
            record["satisfiable_demonstrations"]
        )

        for key in (
            "coverage_gained",
            "coverage_lost",
            "demonstrations_gained",
            "demonstrations_lost",
        ):
            group[key] += int(record[key])

    for group in groups.values():
        group["coverage_rate"] = (
            group["covered"] / group["tasks"]
        )

        group["independent_satisfiability_rate"] = (
            group["satisfiable_demonstrations"]
            / group["demonstrations"]
        )

    baseline_covered = total("baseline_covered")

    baseline_satisfiable = total(
        "baseline_satisfiable_demonstrations"
    )

    return {
        "tasks": n,
        "covered_tasks": covered,
        "coverage_rate": covered / n,
        "baseline_covered_tasks": baseline_covered,
        "coverage_change": (
            (covered - baseline_covered) / n
        ),
        "solved_tasks": solved,
        "task_accuracy": solved / n,
        "test_items": total("test_items"),
        "correct_items": total("correct_items"),
        "item_accuracy": (
            total("correct_items") / total("test_items")
            if total("test_items") else 0.0
        ),
        "solved_with_coverage": solved_with_coverage,
        "conditional_accuracy": (
            solved_with_coverage / covered
            if covered else None
        ),
        "solved_by_fallback": solved - solved_with_coverage,
        "total_demonstrations": demos,
        "satisfiable_demonstrations": satisfiable,
        "independent_satisfiability_rate": (
            satisfiable / demos
        ),
        "baseline_satisfiable_demonstrations": (
            baseline_satisfiable
        ),
        "independent_satisfiability_change": (
            (satisfiable - baseline_satisfiable) / demos
        ),
        "shared_covered_tasks": shared_covered,
        "shared_coverage_rate": shared_covered / n,
        "newly_covered_tasks": total("coverage_gained"),
        "lost_coverage_tasks": total("coverage_lost"),
        "newly_covered_task_ids": [
            task_id
            for task_id, record in records.items()
            if record["coverage_gained"]
        ],
        "lost_coverage_task_ids": [
            task_id
            for task_id, record in records.items()
            if record["coverage_lost"]
        ],
        "demonstrations_gained": total(
            "demonstrations_gained"
        ),
        "demonstrations_lost": total(
            "demonstrations_lost"
        ),
        "surviving_hypotheses_total": total(
            "surviving_hypotheses"
        ),
        "average_survivors_per_covered_task": (
            total("surviving_hypotheses") / covered
            if covered else None
        ),
        "survivors_by_representation": dict(
            representations
        ),
        "independent_survivors_by_representation": dict(
            independent_representations
        ),
        "initial_candidates_total": total(
            "initial_candidates"
        ),
        "sequential_evaluations": sequential_evaluations,
        "independent_evaluations": total(
            "independent_evaluations"
        ),
        "shared_evaluations": total(
            "shared_evaluations"
        ),
        "total_hypothesis_evaluations": total(
            "total_hypothesis_evaluations"
        ),
        "baseline_sequential_evaluations": (
            baseline_evaluations
        ),
        "sequential_evaluation_change": (
            sequential_evaluations - baseline_evaluations
        ),
        "covered_tasks_per_100k_evaluations": (
            covered * 100000 / sequential_evaluations
            if sequential_evaluations else 0.0
        ),
        "recovery_triggers": total("recovery_triggers"),
        "successful_recoveries": total(
            "successful_recoveries"
        ),
        "revision_candidates_proposed": total(
            "revision_candidates_proposed"
        ),
        "learned_candidates_proposed": total(
            "learned_candidates_proposed"
        ),
        "multicolor_candidates_proposed": total(
            "multicolor_candidates_proposed"
        ),
        "composition_pair_evaluations": total(
            "composition_pair_evaluations"
        ),
        "classification_counts": dict(classifications),
        "baseline_classification_breakdown": groups,
        "failure_category_counts": dict(failure_counts),
        "evidence_rejection_counts": dict(evidence_counts),
        "total_task_runtime_seconds": total(
            "runtime_seconds"
        ),
        "total_sequential_runtime_seconds": total(
            "sequential_runtime_seconds"
        ),
    }


def run_diagnostic(
    challenges,
    solutions,
    d2_report,
    *,
    configuration="v5_full",
    subset="stratified",
    seed=42,
    task_ids=None,
    max_tasks=None,
    workers=1,
):
    """Run a matched representation ablation."""

    if workers < 1:
        raise ValueError("workers must be positive")

    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be positive")

    settings = get_settings(configuration)

    baseline = d2_report["tasks"]

    if task_ids is not None:
        selected_ids = list(dict.fromkeys(task_ids))
    elif subset == "controls":
        selected_ids = list(CONTROL_IDS)
    elif subset == "stratified":
        selected_ids = select_stratified_tasks(
            d2_report, seed
        )
    elif subset == "all":
        selected_ids = list(challenges)
    else:
        raise ValueError(f"Unknown subset: {subset}")

    selected_ids = selected_ids[:max_tasks]

    if not selected_ids:
        raise ValueError("No tasks selected")

    for task_id in selected_ids:
        if task_id not in challenges:
            raise ValueError(f"Unknown task: {task_id}")

        if task_id not in baseline:
            raise ValueError(
                f"Missing D2 baseline: {task_id}"
            )

        if task_id not in solutions:
            raise ValueError(
                f"Missing test solution: {task_id}"
            )

    start = perf_counter()
    records = {}

    def finalize(task_id, record):
        record = score_record(
            record,
            solutions[task_id],
        )

        return compare_with_v5(
            record,
            baseline[task_id],
        )

    description = f"D4 {configuration}"

    if workers == 1:
        for task_id in tqdm(
            selected_ids,
            desc=description,
        ):
            record = evaluate_ablation_task(
                challenges[task_id],
                settings,
            )

            records[task_id] = finalize(
                task_id, record
            )

    else:
        with ProcessPoolExecutor(
            max_workers=workers
        ) as executor:

            futures = {
                executor.submit(
                    evaluate_ablation_task,
                    challenges[task_id],
                    settings,
                ): task_id
                for task_id in selected_ids
            }

            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=description,
            ):
                task_id = futures[future]

                records[task_id] = finalize(
                    task_id,
                    future.result(),
                )

    records = {
        task_id: records[task_id]
        for task_id in selected_ids
    }

    summary = summarize_records(records)

    summary["wall_clock_runtime_seconds"] = round(
        perf_counter() - start, 3
    )

    return {
        "metadata": {
            "diagnostic": "D4",
            "version": "V5",
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(timespec="seconds"),
            "configuration": configuration,
            "solver_options": settings,
            "subset": subset,
            "seed": seed,
            "workers": workers,
            "selected_task_ids": selected_ids,
        },
        "summary": summary,
        "tasks": records,
    }


def main():
    parser = argparse.ArgumentParser(
        description="V5 Diagnostic 4: Representation ablation"
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("input/ARC-AGI-1"),
    )

    parser.add_argument(
        "--split",
        choices=("training", "evaluation"),
        default="training",
    )

    parser.add_argument(
        "--d2-report",
        type=Path,
        default=Path(
            "results/diagnostics/v5/d2_003_400.json"
        ),
    )

    parser.add_argument(
        "--configuration",
        choices=ALL_CONFIGS,
        default="v5_full",
    )

    parser.add_argument(
        "--subset",
        choices=("controls", "stratified", "all"),
        default="stratified",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--max-tasks",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--task-ids",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive")

    if args.max_tasks < 0:
        parser.error("--max-tasks must be nonnegative")

    if args.output.exists():
        parser.error(
            f"Output already exists: {args.output}"
        )

    challenges = load_json(
        args.data_dir
        / f"arc-agi_{args.split}_challenges.json"
    )

    solutions = load_json(
        args.data_dir
        / f"arc-agi_{args.split}_solutions.json"
    )

    d2_report = load_json(args.d2_report)

    metadata = d2_report["metadata"]

    if metadata.get("configuration") != "v5_full":
        parser.error("D2 baseline must use v5_full")

    if metadata.get("split") != args.split:
        parser.error("D2 baseline split does not match")

    task_ids = (
        [
            value.strip()
            for value in args.task_ids.split(",")
            if value.strip()
        ]
        if args.task_ids else None
    )

    report = run_diagnostic(
        challenges,
        solutions,
        d2_report,
        configuration=args.configuration,
        subset=args.subset,
        seed=args.seed,
        task_ids=task_ids,
        max_tasks=args.max_tasks or None,
        workers=args.workers,
    )

    report["metadata"].update({
        "split": args.split,
        "data_dir": str(args.data_dir),
        "d2_report": str(args.d2_report),
    })

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report["summary"], indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()