"""V5 Diagnostic 2: Independent and shared-universe satisfiability.

Measures whether the existing V5 architecture can explain individual
demonstrations and whether discovered hypotheses remain consistent
across all demonstrations.

No changes are made to the underlying solver or its search budgets.
"""

import argparse
import json

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from tqdm.auto import tqdm

from ..evaluate import CONFIGURATIONS, load_json
from ..solver import compute_version_space


def evaluate_independent(task, settings):
    """Evaluate every demonstration using a fresh solver state."""

    records = []
    discovered = []

    for index, example in enumerate(task["train"], start=1):
        isolated_task = {
            "train": [example],
            "test": task["test"],
        }

        start = perf_counter()

        survivors, history = compute_version_space(
            isolated_task,
            **settings,
        )

        runtime = perf_counter() - start
        stage = history[0]

        discovered.extend(survivors)

        records.append({
            "example_index": index,
            "initial_candidates": stage["initial_candidates"],
            "surviving_hypotheses": len(survivors),
            "satisfiable": bool(survivors),
            "hypothesis_evaluations": stage["evaluated"],
            "recovery_triggered": stage[
                "concept_learning_triggered"
            ],
            "recovered": stage["version_space_recovered"],
            "failure_diagnostics": stage["failure_diagnostics"],
            "evidence_rejections": stage["evidence_rejections"],
            "survivors_by_representation": dict(
                Counter(h.representation for h in survivors)
            ),
            "surviving_labels": [
                h.label for h in survivors
            ],
            "runtime_seconds": round(runtime, 6),
        })

    return records, discovered


def evaluate_shared_universe(task, hypotheses):
    """Evaluate a fixed, deduplicated pool on every demonstration."""

    start = perf_counter()

    # Deduplicate executable programs, ignoring revision ancestry.
    unique = {}

    for candidate in hypotheses:
        unique.setdefault(candidate.program, candidate)

    candidates = list(unique.values())
    examples = task["train"]
    n = len(examples)

    if n == 0:
        raise ValueError("Task must contain training demonstrations")

    shared_survivors = [0] * n
    intersection = []
    coverage_histogram = Counter()
    consistency_matrix = []
    max_matches = 0
    evaluations = 0

    truths = [
        np.asarray(example["output"], dtype=np.int64)
        for example in examples
    ]

    for candidate in candidates:
        matches = []

        for index, example in enumerate(examples):
            prediction = candidate.apply(example["input"])
            evaluations += 1

            consistent = bool(
                prediction is not None
                and np.array_equal(prediction, truths[index])
            )

            matches.append(consistent)

            if consistent:
                shared_survivors[index] += 1

        matched = sum(matches)
        max_matches = max(max_matches, matched)
        coverage_histogram[matched] += 1

        if matched == n:
            intersection.append(candidate)

        consistency_matrix.append({
            "label": candidate.label,
            "representation": candidate.representation,
            "matches": matches,
            "demonstrations_matched": matched,
        })

    return {
        "shared_universe_size": len(candidates),
        "shared_survivors_per_demo": shared_survivors,
        "shared_intersection_size": len(intersection),
        "shared_intersection_labels": [
            h.label for h in intersection
        ],
        "shared_intersection_by_representation": dict(
            Counter(h.representation for h in intersection)
        ),
        "maximum_demonstrations_matched": max_matches,
        "maximum_demonstration_coverage": max_matches / n,
        "coverage_histogram": dict(
            sorted(coverage_histogram.items())
        ),
        "shared_evaluations": evaluations,
        "consistency_matrix": consistency_matrix,
        "runtime_seconds": round(perf_counter() - start, 6),
    }


def classify_task(
    sequential_count,
    independent_count,
    total_demonstrations,
    shared_count,
):
    """Assign a mutually exclusive diagnostic classification."""

    if total_demonstrations < 1:
        raise ValueError("Expected at least one demonstration")

    if sequential_count > 0:
        return "sequential_success"

    if shared_count > 0:
        return "search_path_failure"

    if independent_count == 0:
        return "no_individual_explanations"

    if independent_count < total_demonstrations:
        return "partial_satisfiability"

    return "no_shared_explanation"


def diagnose_task(task, settings):
    """Compare sequential, independent, and shared search outcomes."""

    start = perf_counter()

    if not task["train"]:
        raise ValueError("Task must contain training demonstrations")

    sequential_start = perf_counter()

    sequential_survivors, sequential_history = (
        compute_version_space(task, **settings)
    )

    sequential_runtime = perf_counter() - sequential_start

    independent_records, independent_hypotheses = (
        evaluate_independent(task, settings)
    )

    # The shared universe contains all independently discovered
    # hypotheses plus the final sequential survivors.
    discovered = (
        independent_hypotheses + list(sequential_survivors)
    )

    shared = evaluate_shared_universe(task, discovered)

    n = len(task["train"])

    independent_count = sum(
        record["satisfiable"]
        for record in independent_records
    )

    classification = classify_task(
        sequential_count=len(sequential_survivors),
        independent_count=independent_count,
        total_demonstrations=n,
        shared_count=shared["shared_intersection_size"],
    )

    return {
        "classification": classification,
        "total_demonstrations": n,
        "individually_satisfiable_demonstrations": (
            independent_count
        ),
        "independent_satisfiability_rate": (
            independent_count / n
        ),
        "all_demos_satisfiable": independent_count == n,
        "no_demos_satisfiable": independent_count == 0,
        "sequential": {
            "surviving_hypotheses": len(sequential_survivors),
            "has_consistent_hypothesis": bool(
                sequential_survivors
            ),
            "survivors_per_demo": [
                stage["total_survivors"]
                for stage in sequential_history
            ],
            "hypothesis_evaluations": sum(
                stage["evaluated"]
                for stage in sequential_history
            ),
            "runtime_seconds": round(sequential_runtime, 6),
        },
        "independent": independent_records,
        "shared": shared,
        "runtime_seconds": round(perf_counter() - start, 6),
    }


def run_diagnostic(
    challenges,
    *,
    configuration="v5_full",
    max_tasks=None,
    task_ids=None,
):
    """Run Diagnostic 2 across the selected ARC tasks."""

    if configuration not in CONFIGURATIONS:
        raise ValueError(
            f"Unknown configuration: {configuration}"
        )

    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be positive or None")

    selected_ids = (
        list(challenges)
        if task_ids is None
        else list(dict.fromkeys(task_ids))
    )

    unknown = [
        task_id
        for task_id in selected_ids
        if task_id not in challenges
    ]

    if unknown:
        raise ValueError(f"Unknown task IDs: {unknown}")

    selected_ids = selected_ids[:max_tasks]

    if not selected_ids:
        raise ValueError("No tasks selected")

    settings = CONFIGURATIONS[configuration]
    records = {}

    classifications = Counter({
        "sequential_success": 0,
        "search_path_failure": 0,
        "no_individual_explanations": 0,
        "partial_satisfiability": 0,
        "no_shared_explanation": 0,
    })

    total_demos = 0
    satisfiable_demos = 0

    all_satisfiable = 0
    none_satisfiable = 0
    partially_satisfiable = 0

    sequential_covered = 0
    shared_covered = 0

    sequential_evaluations = 0
    independent_evaluations = 0
    shared_evaluations = 0

    max_coverage_total = 0.0
    universe_size_total = 0

    start = perf_counter()

    for task_id in tqdm(
        selected_ids,
        desc=f"D2 {configuration}",
    ):
        record = diagnose_task(
            challenges[task_id],
            settings,
        )

        records[task_id] = record
        classifications[record["classification"]] += 1

        total_demos += record["total_demonstrations"]

        satisfiable_demos += record[
            "individually_satisfiable_demonstrations"
        ]

        all_satisfiable += int(
            record["all_demos_satisfiable"]
        )

        none_satisfiable += int(
            record["no_demos_satisfiable"]
        )

        partially_satisfiable += int(
            not record["all_demos_satisfiable"]
            and not record["no_demos_satisfiable"]
        )

        sequential = record["sequential"]
        shared = record["shared"]

        sequential_covered += int(
            sequential["has_consistent_hypothesis"]
        )

        shared_covered += int(
            shared["shared_intersection_size"] > 0
        )

        sequential_evaluations += sequential[
            "hypothesis_evaluations"
        ]

        independent_evaluations += sum(
            demo["hypothesis_evaluations"]
            for demo in record["independent"]
        )

        shared_evaluations += shared["shared_evaluations"]

        max_coverage_total += shared[
            "maximum_demonstration_coverage"
        ]

        universe_size_total += shared["shared_universe_size"]

    task_count = len(selected_ids)
    runtime = perf_counter() - start

    return {
        "metadata": {
            "diagnostic": "D2",
            "version": "V5",
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(timespec="seconds"),
            "configuration": configuration,
            "solver_options": settings,
            "max_tasks": max_tasks,
            "selected_task_ids": selected_ids,
            "shared_universe_definition": (
                "Union of independent survivors and "
                "final sequential survivors"
            ),
        },
        "summary": {
            "tasks": task_count,
            "total_demonstrations": total_demos,
            "individually_satisfiable_demonstrations": (
                satisfiable_demos
            ),
            "independent_satisfiability_rate": (
                satisfiable_demos / total_demos
            ),
            "tasks_with_all_demos_satisfiable": (
                all_satisfiable
            ),
            "tasks_with_no_demos_satisfiable": (
                none_satisfiable
            ),
            "tasks_with_partial_satisfiability": (
                partially_satisfiable
            ),
            "tasks_with_sequential_survivors": (
                sequential_covered
            ),
            "sequential_coverage_rate": (
                sequential_covered / task_count
            ),
            "tasks_with_shared_intersection": (
                shared_covered
            ),
            "shared_coverage_rate": (
                shared_covered / task_count
            ),
            "shared_coverage_gain": (
                (shared_covered - sequential_covered)
                / task_count
            ),
            "classification_counts": dict(
                classifications
            ),
            "average_maximum_demonstration_coverage": (
                max_coverage_total / task_count
            ),
            "average_shared_universe_size": (
                universe_size_total / task_count
            ),
            "sequential_evaluations": (
                sequential_evaluations
            ),
            "independent_evaluations": (
                independent_evaluations
            ),
            "shared_evaluations": shared_evaluations,
            "total_hypothesis_evaluations": (
                sequential_evaluations
                + independent_evaluations
                + shared_evaluations
            ),
            "total_runtime_seconds": round(runtime, 3),
            "average_runtime_seconds": round(
                runtime / task_count, 6
            ),
        },
        "tasks": records,
    }


def main():
    parser = argparse.ArgumentParser(
        description="V5 Diagnostic 2: Satisfiability"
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
        "--configuration",
        choices=CONFIGURATIONS,
        default="v5_full",
    )

    parser.add_argument(
        "--max-tasks",
        type=int,
        default=25,
        help="0 means all tasks",
    )

    parser.add_argument(
        "--task-ids",
        type=str,
        default=None,
        help="Comma-separated ARC task IDs",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.max_tasks < 0:
        parser.error("--max-tasks must be nonnegative")

    if args.output.exists():
        parser.error(
            f"Output already exists: {args.output}. "
            "Choose another filename."
        )

    challenges = load_json(
        args.data_dir
        / f"arc-agi_{args.split}_challenges.json"
    )

    task_ids = (
        [
            value.strip()
            for value in args.task_ids.split(",")
            if value.strip()
        ]
        if args.task_ids
        else None
    )

    report = run_diagnostic(
        challenges,
        configuration=args.configuration,
        max_tasks=args.max_tasks or None,
        task_ids=task_ids,
    )

    report["metadata"].update({
        "split": args.split,
        "data_dir": str(args.data_dir),
    })

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report["summary"], indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()