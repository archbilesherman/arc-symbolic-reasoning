import argparse
import json

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import repeat
from pathlib import Path
from time import perf_counter

import numpy as np
from tqdm.auto import tqdm

from .solver import solve_task


CONFIGURATIONS = {
    "v6_symbolic": {
        "max_symbolic_candidates": 800,
        "max_symbolic_survivors": 32,
        "enable_extensions": False,
    },
    "v6_extended_800": {
        "max_symbolic_candidates": 800,
        "max_symbolic_survivors": 32,
        "enable_extensions": True,
    },
    "v6_extended": {
        "max_symbolic_candidates": 1600,
        "max_symbolic_survivors": 64,
        "enable_extensions": True,
    },
}

CONFIGURATIONS.update({
    "v6_concepts_800": {
        **CONFIGURATIONS["v6_extended_800"],
        "enable_concepts": True,
        "enable_generalization": False,
    },

    "v6_generalized_800": {
        **CONFIGURATIONS["v6_extended_800"],
        "enable_concepts": False,
        "enable_generalization": True,
    },

    "v6_combined_800": {
        **CONFIGURATIONS["v6_extended_800"],
        "enable_concepts": True,
        "enable_generalization": True,
    },
})

# V7 configurations share the V6c primitive vocabulary.
# Unguided V6c candidate expansion is disabled in each of
# these configurations to isolate explicit revision.

_V7_BASE = {
    **CONFIGURATIONS["v6_concepts_800"],
    "enable_generalization": False,
    "persistent_revision_memory": True,
}

CONFIGURATIONS.update({
    "v7_sequential_800": {
        **_V7_BASE,
        "revision_mode": "sequential",
    },

    "v7_unguided_800": {
        **_V7_BASE,
        "revision_mode": "unguided",
    },

    "v7_contradiction_800": {
        **_V7_BASE,
        "revision_mode": "contradiction",
    },

    "v7_partial_800": {
        **_V7_BASE,
        "revision_mode": "partial",
    },

    "v7_full_800": {
        **_V7_BASE,
        "revision_mode": "full",
    },

    "v7_stateless_800": {
        **_V7_BASE,
        "revision_mode": "full",
        "persistent_revision_memory": False,
    },
})

# V7b scheduling ablation
# Identical to V7a Partial except when the version space becomes exhausted
CONFIGURATIONS["v7_revision_first_800"] = {
    **CONFIGURATIONS["v7_partial_800"],
    "revision_first_on_exhaustion": True,
}

# V7c: semantics-constrained hypothesis revision.
# Isolate constraints against V7a Partial.
CONFIGURATIONS["v7_constrained_800"] = {
    **CONFIGURATIONS["v7_partial_800"],
    "constrained_revision": True,
}

REVISION_COUNTERS = (
    "newly_contradicted",
    "ordinary_candidates_tested",
    "ordinary_successes",
    "revision_attempts",
    "revision_successes",
    "revision_substitution_attempts",
    "revision_composition_attempts",
    "revision_sources_used",
    "revision_preserved_examples",
    "revision_source_exact_examples",
    "revision_successful_depth_total",
    "revision_memory_writes",
    "revision_memory_evictions",
    "memory_refresh_evaluations",
    "survivor_recheck_evaluations",
    "evaluation_cache_hits",
    "constraint_checks",
    "constraint_rejections",
    "applicability_rejections",
    "dimensional_rejections",
    "constraint_intermediate_evaluations",
)

def summarize_revision_history(history):
    """Aggregate sequential reasoning metrics for one task."""

    metrics = {
        key: sum(
            stage.get(key, 0)
            for stage in history
        )
        for key in REVISION_COUNTERS
    }

    exhausted = [
        stage
        for stage in history
        if stage.get("version_space_exhausted", False)
    ]

    recoveries = [
        stage
        for stage in exhausted
        if stage.get("version_space_recovered", False)
    ]

    metrics.update({
        "version_space_exhaustions": len(exhausted),
        "version_space_recoveries": len(recoveries),

        "ordinary_recoveries": sum(
            stage.get("recovery_source") == "ordinary"
            for stage in recoveries
        ),

        "revision_recoveries": sum(
            stage.get("recovery_source") == "revision"
            for stage in recoveries
        ),

        "recovery_candidates_total": sum(
            stage.get("recovery_candidates") or 0
            for stage in recoveries
        ),

        "peak_revision_memory": max(
            (
                stage.get("revision_memory_size", 0)
                for stage in history
            ),
            default=0,
        ),

        "final_revision_memory": (
            history[-1].get("revision_memory_size", 0)
            if history
            else 0
        ),
    })

    return metrics


def summarize_revision_records(records):
    """Aggregate revision outcomes across evaluated tasks."""

    if not records:
        return {}

    metrics = tuple(
        next(iter(records.values()))["revision_metrics"]
    )

    totals = {
        key: sum(
            record["revision_metrics"][key]
            for record in records.values()
        )
        for key in metrics
        if key not in (
            "peak_revision_memory",
            "final_revision_memory",
        )
    }

    def rate(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        **totals,

        "tasks_with_revision_success": sum(
            record["revision_metrics"]["revision_successes"] > 0
            for record in records.values()
        ),

        "tasks_with_version_space_exhaustion": sum(
            record["revision_metrics"]["version_space_exhaustions"] > 0
            for record in records.values()
        ),

        "tasks_with_revision_recovery": sum(
            record["revision_metrics"]["revision_recoveries"] > 0
            for record in records.values()
        ),

        "revision_success_rate": rate(
            totals["revision_successes"],
            totals["revision_attempts"],
        ),

        "version_space_recovery_rate": rate(
            totals["version_space_recoveries"],
            totals["version_space_exhaustions"],
        ),

        "revision_recovery_rate": rate(
            totals["revision_recoveries"],
            totals["version_space_exhaustions"],
        ),

        "evidence_preservation_rate": rate(
            totals["revision_preserved_examples"],
            totals["revision_source_exact_examples"],
        ),

        "mean_successful_revision_depth": rate(
            totals["revision_successful_depth_total"],
            totals["revision_successes"],
        ),

        "mean_candidates_to_recovery": rate(
            totals["recovery_candidates_total"],
            totals["version_space_recoveries"],
        ),

        "peak_revision_memory": max(
            record["revision_metrics"]["peak_revision_memory"]
            for record in records.values()
        ),
    }

def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _solve_evaluation_task(task_id, task, settings):
    start = perf_counter()

    predictions, survivors, history = solve_task(
        task, **settings
    )

    runtime = perf_counter() - start

    return task_id, predictions, survivors, history, runtime


def _iter_task_results(challenges, selected_ids, settings, workers):
    if workers == 1:
        for task_id in selected_ids:
            yield _solve_evaluation_task(
                task_id,
                challenges[task_id],
                settings,
            )
        return

    with ProcessPoolExecutor(max_workers=workers) as executor:
        yield from executor.map(
            _solve_evaluation_task,
            selected_ids,
            (challenges[task_id] for task_id in selected_ids),
            repeat(settings),
            chunksize=1,
        )


def evaluate_arc(
    challenges: dict,
    solutions: dict,
    *,
    configuration: str = "v6_symbolic",
    max_tasks: int | None = None,
    task_ids: list[str] | None = None,
    workers: int = 1,
) -> dict:
    """Evaluate without accessing held-out outputs during inference."""

    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Unknown configuration: {configuration}")

    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be positive or None")

    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")

    selected_ids = (
        list(challenges)
        if task_ids is None
        else list(dict.fromkeys(task_ids))
    )

    unknown = [
        task_id for task_id in selected_ids
        if task_id not in challenges
    ]

    if unknown:
        raise ValueError(f"Unknown task IDs: {', '.join(unknown)}")

    selected_ids = selected_ids[:max_tasks]

    if not selected_ids:
        raise ValueError("No tasks to evaluate")

    for task_id in selected_ids:
        if task_id not in solutions:
            raise KeyError(f"Missing solutions for task {task_id}")

    settings = CONFIGURATIONS[configuration]
    records = {}

    total_items = 0
    solved_items = 0
    attempt_1_items = 0
    attempt_2_items = 0
    total_runtime = 0.0

    evaluation_start = perf_counter()

    results = _iter_task_results(
        challenges,
        selected_ids,
        settings,
        workers,
    )

    for task_id, predictions, survivors, history, runtime in tqdm(
        results,
        total=len(selected_ids),
        desc=f"ARC {configuration}",
    ):
        total_runtime += runtime
        truths = solutions[task_id]

        if len(predictions) != len(truths):
            raise ValueError(
                f"Test-item count mismatch: {task_id}"
            )

        items = []

        for prediction, truth in zip(predictions, truths):
            a1 = np.array_equal(
                prediction["attempt_1"], truth
            )
            a2 = np.array_equal(
                prediction["attempt_2"], truth
            )

            correct = a1 or a2

            attempt_1_items += int(a1)
            attempt_2_items += int(a2)
            solved_items += int(correct)
            total_items += 1

            items.append({
                "attempt_1_correct": bool(a1),
                "attempt_2_correct": bool(a2),
                "correct": bool(correct),
            })

        records[task_id] = {
            "solved": bool(items) and all(
                item["correct"] for item in items
            ),
            "has_consistent_hypothesis": bool(survivors),
            "surviving_hypotheses": len(survivors),
            "hypothesis_evaluations": sum(
                stage["evaluated"] for stage in history
            ),
            "runtime_seconds": round(runtime, 4),
            "item_results": items,
            "top_hypotheses": [
                h.label for h in survivors[:5]
            ],
            "version_space_history": history,
            "predictions": predictions,
            "symbolic_searches": sum(
                int(stage["symbolic_synthesis_triggered"])
                for stage in history
            ),
            "symbolic_candidates_tested": sum(
                stage["symbolic_candidates_tested"]
                for stage in history
            ),
            "symbolic_example_evaluations": sum(
                stage["symbolic_example_evaluations"]
                for stage in history
            ),
            "symbolic_intermediate_evaluations": sum(
                stage["symbolic_intermediate_evaluations"]
                for stage in history
            ),
            "symbolic_survivors": len(survivors),
        }

    wall_runtime = perf_counter() - evaluation_start
    tasks_count = len(records)

    def total(key):
        return sum(record[key] for record in records.values())

    solved_tasks = total("solved")
    covered_tasks = total("has_consistent_hypothesis")
    evaluated_candidates = total("hypothesis_evaluations")

    fallback_solved_tasks = sum(
        record["solved"]
        and not record["has_consistent_hypothesis"]
        for record in records.values()
    )

    revision_summary = {}

    if settings.get("revision_mode") is not None:
        for record in records.values():
            record["revision_metrics"] = (
                summarize_revision_history(
                    record["version_space_history"]
                )
            )

        revision_summary = {
            "revision_metrics": summarize_revision_records(
                records
            ),
        }

    return {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "configuration": configuration,
            "solver_options": settings,
            "max_tasks": max_tasks,
            "selected_task_ids": (
                selected_ids if task_ids is not None else None
            ),
            "workers": workers,
        },

        "summary": {
            "tasks": tasks_count,
            "test_items": total_items,
            "tasks_solved": solved_tasks,
            "task_accuracy": solved_tasks / tasks_count,

            "items_solved": solved_items,
            "item_accuracy": (
                solved_items / total_items if total_items else 0.0
            ),

            "attempt_1_correct_items": attempt_1_items,
            "attempt_2_correct_items": attempt_2_items,

            "tasks_with_consistent_hypothesis": covered_tasks,
            "coverage_rate": covered_tasks / tasks_count,

            "tasks_with_empty_version_space": (
                tasks_count - covered_tasks
            ),

            "solved_by_fallback": fallback_solved_tasks,

            "unsolved_despite_consistent_hypothesis": (
                covered_tasks - (
                    solved_tasks - fallback_solved_tasks
                )
            ),

            "hypothesis_evaluations_total": evaluated_candidates,

            "average_hypothesis_evaluations_per_task": (
                evaluated_candidates / tasks_count
            ),

            "total_solver_runtime_seconds": round(
                total_runtime,
                3,
            ),

            "wall_runtime_seconds": round(
                wall_runtime,
                3,
            ),

            "average_solver_runtime_seconds": round(
                total_runtime / tasks_count,
                4,
            ),

            "symbolic_searches_total": total(
                "symbolic_searches"
            ),

            "symbolic_candidates_tested_total": total(
                "symbolic_candidates_tested"
            ),

            "symbolic_example_evaluations_total": total(
                "symbolic_example_evaluations"
            ),

            "symbolic_intermediate_evaluations_total": total(
                "symbolic_intermediate_evaluations"
            ),

            "tasks_with_symbolic_survivors": covered_tasks,

            "tasks_solved_with_symbolic_survivors": (
                solved_tasks - fallback_solved_tasks
            ),

            **revision_summary,
        },

        "tasks": records,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate symbolic ARC solver"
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
        default="v6_symbolic",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=25,
        help="0 means all tasks",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-ids", type=str, default=None)
    parser.add_argument("--workers", type=int, default=1)

    args = parser.parse_args()

    if args.max_tasks < 0:
        parser.error("--max-tasks must be nonnegative")

    if args.workers < 1:
        parser.error("--workers must be positive")

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    challenges = load_json(
        args.data_dir / f"arc-agi_{args.split}_challenges.json"
    )
    solutions = load_json(
        args.data_dir / f"arc-agi_{args.split}_solutions.json"
    )

    report = evaluate_arc(
        challenges,
        solutions,
        configuration=args.configuration,
        max_tasks=args.max_tasks or None,
        task_ids=[
            x.strip()
            for x in args.task_ids.split(",")
            if x.strip()
        ] if args.task_ids else None,
        workers=args.workers,
    )

    report["metadata"].update({
        "split": args.split,
        "data_dir": str(args.data_dir),
    })

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report["summary"], indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()