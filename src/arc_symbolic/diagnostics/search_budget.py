"""V5 Diagnostic 3: Search-budget sensitivity.

Tests whether increasing computational search budgets improves
hypothesis coverage without extending the hypothesis language.

Uses Diagnostic 2 classifications for reproducible stratified
task selection.
"""

import argparse
import json
import random

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from tqdm.auto import tqdm

from ..evaluate import CONFIGURATIONS, load_json
from ..solver import compute_version_space
from .satisfiability import evaluate_independent


BASE_BUDGETS = {
    "max_composition_prefixes": 20,
    "max_composition_pairs": 256,
    "max_multicolor_candidates": 128,
    "max_revision_candidates": 96,
    "max_learned_candidates": 128,
    "max_revision_memory": 24,
}


BUDGET_FAMILIES = {
    "composition": (
        "max_composition_prefixes",
        "max_composition_pairs",
    ),
    "multicolor": (
        "max_multicolor_candidates",
    ),
    "revision": (
        "max_revision_candidates",
        "max_revision_memory",
    ),
    "concept": (
        "max_learned_candidates",
    ),
    "combined": tuple(BASE_BUDGETS),
}


CONTROL_IDS = (
    "810b9b61",
    "b2862040",
    "d23f8c26",
    "7468f01a",
    "a79310a0",
)


SAMPLE_COUNTS = {
    "no_individual_explanations": 20,
    "partial_satisfiability": 10,
    "no_shared_explanation": 16,
}


def make_budget_settings(family, multiplier):
    """Scale selected search budgets without changing other settings."""

    if family not in BUDGET_FAMILIES:
        raise ValueError(f"Unknown budget family: {family}")

    if multiplier not in (1, 2, 4, 8, 16):
        raise ValueError("Unsupported budget multiplier")

    settings = dict(CONFIGURATIONS["v5_full"])
    settings.update(BASE_BUDGETS)

    for parameter in BUDGET_FAMILIES[family]:
        settings[parameter] = (
            BASE_BUDGETS[parameter] * multiplier
        )

    return settings


def select_stratified_tasks(d2_report, seed=42):
    """Select identical diagnostic tasks for every budget sweep."""

    rng = random.Random(seed)
    records = d2_report["tasks"]
    groups = {}

    for task_id, record in records.items():
        classification = record["classification"]
        groups.setdefault(classification, []).append(task_id)

    selected = []

    for classification, count in SAMPLE_COUNTS.items():
        available = sorted(groups.get(classification, []))

        if len(available) < count:
            raise ValueError(
                f"Expected at least {count} tasks in "
                f"{classification}; found {len(available)}"
            )

        selected.extend(rng.sample(available, count))

    for task_id in CONTROL_IDS:
        if task_id not in records:
            raise ValueError(f"Missing control: {task_id}")

        if records[task_id]["classification"] != "sequential_success":
            raise ValueError(
                f"Control {task_id} was not a sequential success"
            )

        selected.append(task_id)

    return list(dict.fromkeys(selected))


def evaluate_budget_task(task, settings, independent=True):
    """Evaluate one task at a particular search budget."""

    start = perf_counter()

    sequential_start = perf_counter()

    survivors, history = compute_version_space(
        task,
        **settings,
    )

    sequential_runtime = perf_counter() - sequential_start

    evaluations = sum(
        stage["evaluated"] for stage in history
    )

    failure_counts = Counter()
    evidence_counts = Counter()

    for stage in history:
        failure_counts.update(
            stage.get("failure_diagnostics", {})
        )

        evidence_counts.update(
            stage.get("evidence_rejections", {})
        )

    composition_stages = [
        stage for stage in history
        if stage.get("composition_pair_evaluations", 0) > 0
    ]

    pair_cap_hits = sum(
        stage.get("composition_pair_evaluations", 0)
        >= settings["max_composition_pairs"]
        for stage in composition_stages
    )

    prefix_cap_hits = sum(
        stage.get("composition_prefixes_selected", 0)
        >= settings["max_composition_prefixes"]
        for stage in composition_stages
    )

    record = {
        "covered": bool(survivors),
        "surviving_hypotheses": len(survivors),
        "surviving_labels": [
            candidate.label for candidate in survivors
        ],
        "survivors_by_representation": dict(
            Counter(
                candidate.representation
                for candidate in survivors
            )
        ),
        "survivors_per_demo": [
            stage["total_survivors"]
            for stage in history
        ],
        "initial_candidates": (
            history[0]["initial_candidates"]
            if history else 0
        ),
        "hypothesis_evaluations": evaluations,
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
        "composition_prefix_evaluations": sum(
            stage.get("composition_prefix_evaluations", 0)
            for stage in history
        ),
        "composition_pair_evaluations": sum(
            stage.get("composition_pair_evaluations", 0)
            for stage in history
        ),
        "composition_search_stages": len(composition_stages),
        "composition_pair_cap_hits": pair_cap_hits,
        "composition_prefix_cap_hits": prefix_cap_hits,
        "failure_category_counts": dict(failure_counts),
        "evidence_rejection_counts": dict(evidence_counts),
        "version_space_history": history,
        "sequential_runtime_seconds": round(
            sequential_runtime, 6
        ),
        "independent": None,
    }

    if independent:
        independent_records, _ = evaluate_independent(
            task,
            settings,
        )

        satisfiable = sum(
            int(demo["satisfiable"])
            for demo in independent_records
        )

        record["independent"] = {
            "total_demonstrations": len(independent_records),
            "satisfiable_demonstrations": satisfiable,
            "satisfiability_rate": (
                satisfiable / len(independent_records)
            ),
            "hypothesis_evaluations": sum(
                demo["hypothesis_evaluations"]
                for demo in independent_records
            ),
            "recovery_triggers": sum(
                int(demo["recovery_triggered"])
                for demo in independent_records
            ),
            "successful_recoveries": sum(
                int(demo["recovered"])
                for demo in independent_records
            ),
            "demonstrations": [
                {
                    key: value
                    for key, value in demo.items()
                    if key != "surviving_labels"
                }
                for demo in independent_records
            ],
        }

    record["runtime_seconds"] = round(
        perf_counter() - start, 6
    )

    return record


def compare_with_baseline(record, baseline):
    """Compare search results against the matching D2 task."""

    baseline_covered = baseline["sequential"][
        "has_consistent_hypothesis"
    ]

    record["baseline"] = {
        "classification": baseline["classification"],
        "covered": baseline_covered,
        "surviving_hypotheses": baseline["sequential"][
            "surviving_hypotheses"
        ],
        "satisfiable_demonstrations": baseline[
            "individually_satisfiable_demonstrations"
        ],
        "sequential_evaluations": baseline["sequential"][
            "hypothesis_evaluations"
        ],
        "sequential_runtime_seconds": baseline["sequential"][
            "runtime_seconds"
        ],
    }

    record["coverage_gained"] = (
        record["covered"] and not baseline_covered
    )

    record["coverage_lost"] = (
        baseline_covered and not record["covered"]
    )

    record["survivor_count_change"] = (
        record["surviving_hypotheses"]
        - record["baseline"]["surviving_hypotheses"]
    )

    record["evaluation_change"] = (
        record["hypothesis_evaluations"]
        - record["baseline"]["sequential_evaluations"]
    )

    record["independent_demonstrations_gained"] = None
    record["independent_demonstrations_lost"] = None

    if record["independent"] is not None:
        current = record["independent"]["demonstrations"]
        original = baseline["independent"]

        if len(current) != len(original):
            raise ValueError("Demonstration count mismatch")

        record["independent_demonstrations_gained"] = sum(
            int(new["satisfiable"] and not old["satisfiable"])
            for new, old in zip(current, original)
        )

        record["independent_demonstrations_lost"] = sum(
            int(old["satisfiable"] and not new["satisfiable"])
            for new, old in zip(current, original)
        )

    return record


def summarize_records(records):
    """Aggregate coverage, costs, regressions, and group outcomes."""

    n = len(records)

    if n == 0:
        raise ValueError("No diagnostic records")

    covered = sum(
        int(record["covered"])
        for record in records.values()
    )

    baseline_covered = sum(
        int(record["baseline"]["covered"])
        for record in records.values()
    )

    gained_ids = [
        task_id for task_id, record in records.items()
        if record["coverage_gained"]
    ]

    lost_ids = [
        task_id for task_id, record in records.items()
        if record["coverage_lost"]
    ]

    group_results = {}

    for record in records.values():
        classification = record["baseline"]["classification"]

        group = group_results.setdefault(
            classification,
            {
                "tasks": 0,
                "baseline_covered": 0,
                "covered": 0,
                "coverage_gained": 0,
                "coverage_lost": 0,
                "demonstrations": 0,
                "baseline_individually_satisfiable": 0,
                "individually_satisfiable": 0,
            },
        )

        group["tasks"] += 1
        group["covered"] += int(record["covered"])
        group["baseline_covered"] += int(
            record["baseline"]["covered"]
        )
        group["coverage_gained"] += int(
            record["coverage_gained"]
        )
        group["coverage_lost"] += int(
            record["coverage_lost"]
        )

        if record["independent"] is not None:
            group["demonstrations"] += record["independent"][
                "total_demonstrations"
            ]
            group["baseline_individually_satisfiable"] += (
                record["baseline"]["satisfiable_demonstrations"]
            )
            group["individually_satisfiable"] += (
                record["independent"]["satisfiable_demonstrations"]
            )

    for group in group_results.values():
        group["coverage_rate"] = (
            group["covered"] / group["tasks"]
        )

        group["baseline_coverage_rate"] = (
            group["baseline_covered"] / group["tasks"]
        )

        demos = group["demonstrations"]

        group["independent_satisfiability_rate"] = (
            group["individually_satisfiable"] / demos
            if demos else None
        )

    def total(field):
        return sum(
            record.get(field, 0)
            for record in records.values()
        )

    summary = {
        "tasks": n,
        "baseline_covered_tasks": baseline_covered,
        "covered_tasks": covered,
        "baseline_coverage_rate": baseline_covered / n,
        "coverage_rate": covered / n,
        "coverage_gain": (covered - baseline_covered) / n,
        "newly_covered_tasks": len(gained_ids),
        "newly_covered_task_ids": gained_ids,
        "lost_coverage_tasks": len(lost_ids),
        "lost_coverage_task_ids": lost_ids,
        "surviving_hypotheses_total": total(
            "surviving_hypotheses"
        ),
        "hypothesis_evaluations_total": total(
            "hypothesis_evaluations"
        ),
        "baseline_hypothesis_evaluations_total": sum(
            record["baseline"]["sequential_evaluations"]
            for record in records.values()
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
        "composition_prefix_evaluations": total(
            "composition_prefix_evaluations"
        ),
        "composition_pair_evaluations": total(
            "composition_pair_evaluations"
        ),
        "composition_search_stages": total(
            "composition_search_stages"
        ),
        "composition_pair_cap_hits": total(
            "composition_pair_cap_hits"
        ),
        "composition_prefix_cap_hits": total(
            "composition_prefix_cap_hits"
        ),
        "total_task_runtime_seconds": total(
            "runtime_seconds"
        ),
        "total_sequential_runtime_seconds": total(
            "sequential_runtime_seconds"
        ),
        "classification_breakdown": group_results,
        "slowest_tasks": [
            {
                "task_id": task_id,
                "runtime_seconds": record["runtime_seconds"],
                "covered": record["covered"],
            }
            for task_id, record in sorted(
                records.items(),
                key=lambda item: item[1]["runtime_seconds"],
                reverse=True,
            )[:10]
        ],
    }

    stages = summary["composition_search_stages"]

    summary["composition_pair_cap_hit_rate"] = (
        summary["composition_pair_cap_hits"] / stages
        if stages else 0.0
    )

    summary["composition_prefix_cap_hit_rate"] = (
        summary["composition_prefix_cap_hits"] / stages
        if stages else 0.0
    )

    summary["independent"] = None

    if all(
        record["independent"] is not None
        for record in records.values()
    ):
        total_demos = sum(
            record["independent"]["total_demonstrations"]
            for record in records.values()
        )

        satisfiable = sum(
            record["independent"]["satisfiable_demonstrations"]
            for record in records.values()
        )

        baseline_satisfiable = sum(
            record["baseline"]["satisfiable_demonstrations"]
            for record in records.values()
        )

        summary["independent"] = {
            "total_demonstrations": total_demos,
            "satisfiable_demonstrations": satisfiable,
            "baseline_satisfiable_demonstrations": (
                baseline_satisfiable
            ),
            "satisfiability_rate": (
                satisfiable / total_demos
            ),
            "baseline_satisfiability_rate": (
                baseline_satisfiable / total_demos
            ),
            "satisfiability_gain": (
                (satisfiable - baseline_satisfiable)
                / total_demos
            ),
            "newly_satisfiable_demonstrations": total(
                "independent_demonstrations_gained"
            ),
            "lost_satisfiable_demonstrations": total(
                "independent_demonstrations_lost"
            ),
            "hypothesis_evaluations": sum(
                record["independent"]["hypothesis_evaluations"]
                for record in records.values()
            ),
        }

    return summary


def run_diagnostic(
    challenges,
    d2_report,
    *,
    family="combined",
    multiplier=1,
    seed=42,
    task_ids=None,
    max_tasks=None,
    workers=1,
    independent=True,
):
    """Run the selected budget configuration."""

    if workers < 1:
        raise ValueError("workers must be at least 1")

    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be positive or None")

    settings = make_budget_settings(
        family,
        multiplier,
    )

    baseline_records = d2_report["tasks"]

    if task_ids is None:
        selected_ids = select_stratified_tasks(
            d2_report,
            seed,
        )
    else:
        selected_ids = list(dict.fromkeys(task_ids))

    selected_ids = selected_ids[:max_tasks]

    if not selected_ids:
        raise ValueError("No tasks selected")

    for task_id in selected_ids:
        if task_id not in challenges:
            raise ValueError(f"Unknown task: {task_id}")

        if task_id not in baseline_records:
            raise ValueError(f"Missing D2 baseline: {task_id}")

    records = {}
    start = perf_counter()

    description = f"D3 {family} {multiplier}x"

    if workers == 1:
        for task_id in tqdm(
            selected_ids,
            desc=description,
        ):
            record = evaluate_budget_task(
                challenges[task_id],
                settings,
                independent,
            )

            records[task_id] = compare_with_baseline(
                record,
                baseline_records[task_id],
            )

    else:
        with ProcessPoolExecutor(
            max_workers=workers
        ) as executor:

            futures = {
                executor.submit(
                    evaluate_budget_task,
                    challenges[task_id],
                    settings,
                    independent,
                ): task_id
                for task_id in selected_ids
            }

            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=description,
            ):
                task_id = futures[future]

                records[task_id] = compare_with_baseline(
                    future.result(),
                    baseline_records[task_id],
                )

    # Preserve task order even when processes complete out of order.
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
            "diagnostic": "D3",
            "version": "V5",
            "created_utc": datetime.now(
                timezone.utc
            ).isoformat(timespec="seconds"),
            "configuration": "v5_full",
            "budget_family": family,
            "budget_multiplier": multiplier,
            "base_budgets": BASE_BUDGETS,
            "solver_options": settings,
            "seed": seed,
            "workers": workers,
            "independent_evaluation": independent,
            "selected_task_ids": selected_ids,
            "sample_counts": SAMPLE_COUNTS,
            "control_ids": list(CONTROL_IDS),
        },
        "summary": summary,
        "tasks": records,
    }


def main():
    parser = argparse.ArgumentParser(
        description="V5 Diagnostic 3: Search-budget sensitivity"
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
        "--family",
        choices=BUDGET_FAMILIES,
        default="combined",
    )

    parser.add_argument(
        "--multiplier",
        type=int,
        choices=(1, 2, 4, 8, 16),
        default=1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--max-tasks",
        type=int,
        default=0,
        help="0 means use the entire selected subset",
    )

    parser.add_argument(
        "--task-ids",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--sequential-only",
        action="store_true",
        help="Skip independent demonstration evaluation",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.max_tasks < 0:
        parser.error("--max-tasks must be nonnegative")

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    if args.output.exists():
        parser.error(
            f"Output already exists: {args.output}"
        )

    challenges = load_json(
        args.data_dir
        / f"arc-agi_{args.split}_challenges.json"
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
        if args.task_ids
        else None
    )

    report = run_diagnostic(
        challenges,
        d2_report,
        family=args.family,
        multiplier=args.multiplier,
        seed=args.seed,
        task_ids=task_ids,
        max_tasks=args.max_tasks or None,
        workers=args.workers,
        independent=not args.sequential_only,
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
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report["summary"], indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()