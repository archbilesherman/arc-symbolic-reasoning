"""Diagnose revision opportunities under the existing V6 symbolic DSL."""

import argparse
import json

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from tqdm.auto import tqdm

from src.evaluate import CONFIGURATIONS, load_json
from src.primitives import build_registry
from src.symbolic.context import ExecutionContext
from src.symbolic.expressions import (
    Call,
    CollectionQuery,
    format_expression,
)
from src.symbolic.interpreter import evaluate, ApplicabilityError
from src.symbolic.synthesis import SynthesisConfig, SymbolicSynthesizer
from src.symbolic.synthesis_grammar import (
    expression_key,
    expression_size,
    expression_depth,
)
from src.symbolic.types import SymbolicType
from src.symbolic.validation import validate_expression, ValidationError


GRID = SymbolicType.GRID
MAX_LOCAL_SUBTREE = 8
NEAR_MISS_SAMPLE = 32
NEAR_MISS_THRESHOLD = 0.10


# Candidate evaluation

def evaluate_candidate(expression, context, target, registry):
    """Distinguish exact matches, shape errors and pixel errors."""
    try:
        prediction = evaluate(
            expression,
            context,
            registry,
            expected_type=GRID,
        )
    except ApplicabilityError:
        return "inapplicable", None

    if prediction.shape != target.shape:
        return "shape_mismatch", None

    error = float(np.mean(prediction != target))

    if error == 0:
        return "exact", 0.0

    return "pixel_mismatch", error


def sample_candidates(candidates, limit=NEAR_MISS_SAMPLE):
    """Deterministically sample across the candidate search order."""
    candidates = tuple(dict.fromkeys(candidates))

    if len(candidates) <= limit:
        return candidates

    return tuple(
        candidates[i * (len(candidates) - 1) // (limit - 1)]
        for i in range(limit)
    ) if limit > 1 else candidates[:1]


# Structural repairability

def same_signature(a, b, registry):
    pa = registry.get(a.name)
    pb = registry.get(b.name)

    return (
        pa.input_types == pb.input_types
        and pa.return_type == pb.return_type
    )


def one_edit_toward(source, target, registry, root=True):
    """Yield bounded local edits toward a known target expression."""

    if source == target:
        return

    # Replace a bounded local subtree, not the entire program.
    if (
        not root
        and expression_size(source) <= MAX_LOCAL_SUBTREE
        and expression_size(target) <= MAX_LOCAL_SUBTREE
    ):
        yield target

    # Add an enclosing operation.
    if (
        isinstance(target, Call)
        and source in target.arguments
        and expression_size(target) - expression_size(source)
        <= MAX_LOCAL_SUBTREE
    ):
        yield target

    # Remove an enclosing operation.
    if (
        isinstance(source, Call)
        and target in source.arguments
        and expression_size(source) - expression_size(target)
        <= MAX_LOCAL_SUBTREE
    ):
        yield target

    # Operator and argument substitutions.
    if isinstance(source, Call) and isinstance(target, Call):
        if not same_signature(source, target, registry):
            return

        if source.name != target.name:
            yield replace(source, name=target.name)

        for index, (a, b) in enumerate(
            zip(source.arguments, target.arguments)
        ):
            for revised in one_edit_toward(
                a, b, registry, root=False
            ):
                arguments = list(source.arguments)
                arguments[index] = revised

                yield replace(
                    source,
                    arguments=tuple(arguments),
                )

    # Scoped collection and object-selection expressions.
    if (
        isinstance(source, CollectionQuery)
        and isinstance(target, CollectionQuery)
        and source.variable == target.variable
    ):
        if source.operation != target.operation:
            yield replace(source, operation=target.operation)

        for field in ("collection", "body"):
            for revised in one_edit_toward(
                getattr(source, field),
                getattr(target, field),
                registry,
                root=False,
            ):
                yield replace(source, **{field: revised})


def valid_expression(expression, registry, config):
    if (
        expression_size(expression) > config.max_nodes
        or expression_depth(expression) > config.max_depth
    ):
        return False

    try:
        validate_expression(
            expression,
            registry,
            {"grid": GRID},
            expected_type=GRID,
        )
    except ValidationError:
        return False

    return True


def repair_distance(source, target, registry, config):
    """Find a witnessed repair within two restricted structural edits."""
    if source == target:
        return 0

    if not valid_expression(target, registry, config):
        return None

    intermediates = tuple(dict.fromkeys(
        one_edit_toward(source, target, registry)
    ))

    if target in intermediates:
        return 1

    for intermediate in intermediates:
        if not valid_expression(intermediate, registry, config):
            continue

        if target in one_edit_toward(
            intermediate, target, registry
        ):
            return 2

    return None


def find_repair(failed, valid, registry, config):
    """Find the best bounded repair witness."""
    best = None

    for target in valid:
        distance = repair_distance(
            failed, target, registry, config
        )

        if distance not in (1, 2):
            continue

        if best is None or distance < best[0]:
            best = distance, target

        if distance == 1:
            break

    return best


# Near-miss analysis

def characterize_candidate(expression, outcomes):
    statuses = [status for status, _ in outcomes]
    errors = [
        error for _, error in outcomes
        if error is not None
    ]

    mean_error = (
        sum(errors) / len(errors)
        if errors else None
    )

    exact = statuses.count("exact")

    return {
        "expression": format_expression(expression),
        "exact_demonstrations": exact,
        "shape_mismatches": statuses.count("shape_mismatch"),
        "applicability_failures": statuses.count("inapplicable"),
        "mean_pixel_error": mean_error,
        "partially_satisfiable": 0 < exact < len(outcomes),
        "near_miss": (
            bool(errors)
            and len(errors) == len(outcomes)
            and exact < len(outcomes)
            and mean_error <= NEAR_MISS_THRESHOLD
        ),
    }


def near_miss_key(record):
    error = record["mean_pixel_error"]

    return (
        -record["exact_demonstrations"],
        record["shape_mismatches"]
        + record["applicability_failures"],
        error if error is not None else 1.0,
        record["expression"],
    )


# Unified per-task experiment

def diagnose_task(task_id, task, configuration):
    start = perf_counter()

    settings = CONFIGURATIONS[configuration]

    config = SynthesisConfig(
        max_candidates=settings["max_symbolic_candidates"],
        max_survivors=settings["max_symbolic_survivors"],
        enable_extensions=settings["enable_extensions"],
        enable_concepts=settings.get(
            "enable_concepts",
            False,
        ),
        enable_generalization=settings.get(
            "enable_generalization",
            False,
        ),
    )

    examples = task["train"]

    registry = build_registry(
        enable_concepts=config.enable_concepts,
    )

    contexts = [
        ExecutionContext.from_grid(example["input"])
        for example in examples
    ]

    targets = [
        np.asarray(example["output"])
        for example in examples
    ]

    cache = {}

    def outcome(expression, index):
        key = expression, index

        if key not in cache:
            cache[key] = evaluate_candidate(
                expression,
                contexts[index],
                targets[index],
                registry,
            )

        return cache[key]

    active = ()
    contradicted = set()
    rejected_samples = set()
    stages = []

    total_candidates = 0
    total_search_evaluations = 0
    total_intermediate_evaluations = 0

    # Experiment 1: sequential hypothesis survival.

    for t in range(1, len(examples) + 1):
        previous = active

        retained = tuple(
            expression
            for expression in previous
            if outcome(expression, t - 1)[0] == "exact"
        )

        newly_failed = set(previous) - set(retained)
        contradicted.update(newly_failed)

        exhausted = bool(previous) and not retained

        # Only the observed demonstration prefix is supplied.
        engine = SymbolicSynthesizer(
            examples[:t],
            config=config,
        )

        trace = []
        result = engine.search(candidate_trace=trace)

        rejected = [
            expression
            for expression, consistent in trace
            if not consistent
        ]

        rejected_samples.update(sample_candidates(rejected))

        active = tuple(sorted(
            set(retained) | set(result.expressions),
            key=expression_key,
        ))[:config.max_survivors]

        total_candidates += result.candidates_tested
        total_search_evaluations += result.example_evaluations
        total_intermediate_evaluations += (
            result.intermediate_evaluations
        )

        stages.append({
            "examples_seen": t,
            "previous_survivors": len(previous),
            "retained_survivors": len(retained),
            "newly_contradicted": len(newly_failed),
            "fresh_survivors": len(result.expressions),
            "combined_survivors": len(active),
            "version_space_exhausted": exhausted,
            "ordinary_synthesis_recovery": (
                exhausted and bool(result.expressions)
            ),
            "candidates_tested": result.candidates_tested,
            "stop_reason": result.stop_reason,
        })

    final_survivors = active

    # Preserve all known final consistent expressions, even
    # those excluded by the combined survivor cap.
    valid_references = tuple(sorted(
        set(final_survivors) | set(result.expressions),
        key=expression_key,
    ))

    # Experiment 2: structural repairability.

    repairs = []

    for failed in sorted(contradicted, key=expression_key):
        repair = find_repair(
            failed,
            valid_references,
            registry,
            config,
        )

        if repair is None:
            continue

        distance, target = repair

        repairs.append({
            "failed_expression": format_expression(failed),
            "valid_expression": format_expression(target),
            "edit_distance": distance,
        })

    repairs.sort(key=lambda item: item["edit_distance"])

    # Experiment 3: near-miss analysis among uncovered tasks.

    near_misses = []

    if not valid_references:
        candidates = rejected_samples | contradicted

        for expression in sorted(candidates, key=expression_key):
            outcomes = [
                outcome(expression, i)
                for i in range(len(examples))
            ]

            near_misses.append(
                characterize_candidate(expression, outcomes)
            )

        near_misses.sort(key=near_miss_key)

    return {
        "task_id": task_id,
        "demonstrations": len(examples),
        "initial_survivors": stages[0]["combined_survivors"],
        "final_survivors": len(final_survivors),
        "ordinary_full_prefix_survivors": len(result.expressions),
        "known_valid_references": len(valid_references),
        "contradicted_hypotheses": len(contradicted),
        "version_space_exhaustions": sum(
            stage["version_space_exhausted"]
            for stage in stages
        ),
        "ordinary_recoveries": sum(
            stage["ordinary_synthesis_recovery"]
            for stage in stages
        ),
        "one_edit_repairs": sum(
            repair["edit_distance"] == 1
            for repair in repairs
        ),
        "two_edit_repairs": sum(
            repair["edit_distance"] == 2
            for repair in repairs
        ),
        "repairable_hypotheses": len(repairs),
        "repair_witnesses": repairs[:10],
        "near_miss_candidates_evaluated": len(near_misses),
        "partially_satisfiable_candidates": sum(
            item["partially_satisfiable"]
            for item in near_misses
        ),
        "near_miss_candidates": sum(
            item["near_miss"]
            for item in near_misses
        ),
        "best_rejected_candidates": near_misses[:5],
        "stages": stages,
        "synthesis_candidates_tested": total_candidates,
        "synthesis_example_evaluations": total_search_evaluations,
        "synthesis_intermediate_evaluations": (
            total_intermediate_evaluations
        ),
        "additional_diagnostic_evaluations": len(cache),
        "runtime_seconds": round(perf_counter() - start, 4),
    }


# Aggregate statistics

def summarize(records):
    tasks = [
        record for record in records.values()
        if "error" not in record
    ]

    def count(predicate):
        return sum(bool(predicate(task)) for task in tasks)

    def total(key):
        return sum(task[key] for task in tasks)

    return {
        "completed_tasks": len(tasks),
        "failed_tasks": len(records) - len(tasks),
        "tasks_with_initial_survivors": count(
            lambda t: t["initial_survivors"]
        ),
        "tasks_with_contradictions": count(
            lambda t: t["contradicted_hypotheses"]
        ),
        "tasks_with_version_space_exhaustion": count(
            lambda t: t["version_space_exhaustions"]
        ),
        "tasks_with_ordinary_recovery": count(
            lambda t: t["ordinary_recoveries"]
        ),
        "tasks_with_known_valid_reference": count(
            lambda t: t["known_valid_references"]
        ),
        "ordinary_full_prefix_coverage": count(
            lambda t: t["ordinary_full_prefix_survivors"]
        ),
        "tasks_with_contradiction_and_valid_reference": count(
            lambda t: (
                t["contradicted_hypotheses"]
                and t["known_valid_references"]
            )
        ),
        "tasks_with_one_edit_repair": count(
            lambda t: t["one_edit_repairs"]
        ),
        "tasks_with_two_edit_repair": count(
            lambda t: t["two_edit_repairs"]
        ),
        "tasks_with_any_repair": count(
            lambda t: t["repairable_hypotheses"]
        ),
        "tasks_with_no_known_valid_reference": count(
            lambda t: not t["known_valid_references"]
        ),
        "uncovered_tasks_with_partial_hypotheses": count(
            lambda t: (
                not t["known_valid_references"]
                and t["partially_satisfiable_candidates"]
            )
        ),
        "uncovered_tasks_with_near_misses": count(
            lambda t: (
                not t["known_valid_references"]
                and t["near_miss_candidates"]
            )
        ),
        "total_contradictions": total(
            "contradicted_hypotheses"
        ),
        "total_repairable_hypotheses": total(
            "repairable_hypotheses"
        ),
        "total_version_space_exhaustions": total(
            "version_space_exhaustions"
        ),
        "total_ordinary_recoveries": total(
            "ordinary_recoveries"
        ),
        "total_synthesis_candidates": total(
            "synthesis_candidates_tested"
        ),
        "total_synthesis_example_evaluations": total(
            "synthesis_example_evaluations"
        ),
        "total_intermediate_evaluations": total(
            "synthesis_intermediate_evaluations"
        ),
        "total_additional_diagnostic_evaluations": total(
            "additional_diagnostic_evaluations"
        ),
        "total_worker_runtime_seconds": round(
            total("runtime_seconds"), 3
        ),
    }


# Checkpointing and parallel execution

def save_checkpoint(path, metadata, records):
    report = {
        "metadata": metadata,
        "summary": summarize(records),
        "tasks": records,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    # Retry transient file locks on Windows.
    for attempt in range(15):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 14:
                raise

            sleep(min(0.25 * (2 ** attempt), 2.0))


def main():
    parser = argparse.ArgumentParser(
        description="V6 revision opportunity diagnostics"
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
        default="v6_extended_800",
    )
    parser.add_argument("--max-tasks", type=int, default=400)
    parser.add_argument("--task-ids", type=str, default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.max_tasks < 0 or args.workers < 1:
        parser.error("Invalid task or worker count")

    challenges = load_json(
        args.data_dir
        / f"arc-agi_{args.split}_challenges.json"
    )

    selected = (
        list(dict.fromkeys(
            item.strip()
            for item in args.task_ids.split(",")
            if item.strip()
        ))
        if args.task_ids
        else list(challenges)
    )

    selected = selected[:args.max_tasks or None]

    if not selected:
        parser.error("No selected tasks")

    unknown = set(selected) - set(challenges)

    if unknown:
        parser.error(f"Unknown task IDs: {sorted(unknown)}")

    metadata = {
        "diagnostic": "revision_opportunities",
        "configuration": args.configuration,
        "solver_options": CONFIGURATIONS[args.configuration],
        "split": args.split,
        "data_dir": str(args.data_dir.resolve()),
        "task_ids": selected,
        "near_miss_sample": NEAR_MISS_SAMPLE,
        "near_miss_threshold": NEAR_MISS_THRESHOLD,
        "max_local_subtree": MAX_LOCAL_SUBTREE,
        "max_structural_edits": 2,
        "demonstration_order": "original",
    }

    records = {}

    if args.output.exists():
        if not args.resume:
            parser.error("Output exists; use --resume")

        previous = load_json(args.output)

        if previous["metadata"] != metadata:
            parser.error("Checkpoint configuration mismatch")

        records = previous["tasks"]

    # Failed tasks are retried when resuming.
    pending = [
        task_id for task_id in selected
        if task_id not in records
        or "error" in records[task_id]
    ]

    start = perf_counter()

    with tqdm(
        total=len(selected),
        initial=len(selected) - len(pending),
        desc="V6 revision diagnostics",
    ) as progress:

        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:

            futures = {
                executor.submit(
                    diagnose_task,
                    task_id,
                    challenges[task_id],
                    args.configuration,
                ): task_id
                for task_id in pending
            }

            for future in as_completed(futures):
                task_id = futures[future]

                try:
                    record = future.result()
                except Exception as exc:
                    record = {
                        "task_id": task_id,
                        "error": repr(exc),
                    }

                    tqdm.write(f"{task_id}: {exc!r}")

                records[task_id] = record

                save_checkpoint(
                    args.output, metadata, records
                )

                progress.update(1)

    save_checkpoint(args.output, metadata, records)

    print(json.dumps(summarize(records), indent=2))
    print(f"Session runtime: {perf_counter() - start:.2f}s")
    print(f"Saved: {args.output}")

    if any("error" in record for record in records.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()