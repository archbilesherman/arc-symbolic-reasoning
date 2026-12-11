"""Matched-source experiments for symbolic hypothesis revision."""

import argparse
import hashlib
import json

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

from tqdm.auto import tqdm

from src.evaluate import CONFIGURATIONS, load_json

from src.diagnostics.revision_opportunities import find_repair

from src.symbolic.composition import build_expression_pools
from src.symbolic.expressions import format_expression
from src.symbolic.failure_evidence import evaluate_evidence
from src.symbolic.generalization import generalize_expression
from src.symbolic.revision_constraints import RevisionConstraints

from src.symbolic.revision import (
    _location_ranker,
    _replacement_ranker,
    _preserved_values,
)

from src.symbolic.sequential import (
    RevisionConfig,
    sequential_synthesize,
)

from src.symbolic.synthesis import (
    SynthesisConfig,
    SymbolicSynthesizer,
)


BASELINE = "v7_partial_800"

STRATEGIES = {
    "unguided": {
        "guided": False,
        "max_variants": 16,
        "max_trials": 64,
    },
    "guided": {
        "guided": True,
        "max_variants": 16,
        "max_trials": 64,
    },
    "expanded": {
        "guided": True,
        "max_variants": 128,
        "max_trials": 1024,
    },
}

STRATEGIES["constrained"] = {
    "guided": True,
    "constrained": True,
    "max_variants": 16,
    "max_trials": 64,
}


def make_config():
    """Reconstruct the V7a Partial synthesis configuration."""

    settings = CONFIGURATIONS[BASELINE]

    return SynthesisConfig(
        max_candidates=settings["max_symbolic_candidates"],
        max_survivors=settings["max_symbolic_survivors"],
        enable_extensions=settings["enable_extensions"],
        enable_concepts=settings["enable_concepts"],
        enable_generalization=settings["enable_generalization"],
    )


def prepare_engine(examples, config):
    """Initialize the existing synthesis engine and typed pools."""

    engine = SymbolicSynthesizer(
        examples,
        config=config,
    )

    engine.prepare_candidates()

    return engine


def evaluate_expression(engine, expression):
    """Evaluate against exactly the observed demonstration prefix."""

    return tuple(
        evaluate_evidence(
            expression,
            context,
            target,
            engine.registry,
            index,
        )
        for index, (context, target) in enumerate(
            zip(engine.contexts, engine.targets)
        )
    )


def generate_variants(
    engine,
    pools,
    record,
    *,
    guided,
    max_variants,
    max_trials,
    constrained=False,
    stats=None,
):
    """Generate bounded substitutions with optional constraints."""

    options = {}

    if guided:
        options = {
            "location_key": _location_ranker(
                record,
                engine.registry,
            ),
            "replacement_key": _replacement_ranker(record),
        }

    constraints = None

    if constrained:
        constraints = RevisionConstraints(
            engine,
            record,
        )

        options["replacement_filter"] = constraints.allows

    observed_values = (
        _preserved_values(engine, record)
        if guided
        else engine._values
    )

    yield from generalize_expression(
        record.expression,
        engine.registry,
        pools,
        observed_values=observed_values,
        max_variants=max_variants,
        max_trials=max_trials,
        max_nodes=engine.config.max_nodes,
        max_depth=engine.config.max_depth,
        **options,
    )

    if constraints is not None and stats is not None:
        stats.update(constraints.stats)


def evaluate_strategy(
    engine,
    pools,
    record,
    strategy,
):
    """Evaluate one strategy independently on one failed parent."""

    intermediate_start = engine.intermediate_evaluations

    candidates = []
    successes = []

    evaluations = 0
    preserved = 0

    best_exact = 0
    best_severity = None

    first_success = None

    preserved_indices = tuple(
        outcome.example_index
        for outcome in record.outcomes
        if outcome.exact
    )

    constraint_stats = {}

    for expression in generate_variants(
        engine,
        pools,
        record,
        stats=constraint_stats,
        **strategy,
    ):
        candidates.append(expression)

        outcomes = evaluate_expression(
            engine,
            expression,
        )

        evaluations += len(outcomes)

        exact_count = sum(
            outcome.exact
            for outcome in outcomes
        )

        severity = (
            sum(
                outcome.severity
                for outcome in outcomes
            )
            / len(outcomes)
        )

        best_exact = max(best_exact, exact_count)

        if (
            best_severity is None
            or severity < best_severity
        ):
            best_severity = severity

        preserved += sum(
            outcomes[index].exact
            for index in preserved_indices
        )

        if exact_count == len(outcomes):
            successes.append(expression)

            if first_success is None:
                first_success = len(candidates)

    attempted = len(candidates)

    result = {
        "candidates_tested": attempted,
        "successful_revisions": len(successes),

        "recovered": bool(successes),
        "first_success_rank": first_success,

        "example_evaluations": evaluations,
        "intermediate_evaluations": (
            engine.intermediate_evaluations
            - intermediate_start
        ),

        "preserved_examples": preserved,
        "source_exact_examples": (
            attempted * len(preserved_indices)
        ),

        "best_exact_demonstrations": best_exact,
        "best_mean_severity": best_severity,

        "successful_expressions": [
            format_expression(expression)
            for expression in successes
        ],
        "constraint_stats": constraint_stats,
    }

    return result, tuple(candidates)


def compare_parent(
    record,
    engines,
    pools,
):
    """Perform independent searches from an identical parent."""

    results = {}
    candidates = {}

    for name, strategy in STRATEGIES.items():
        results[name], candidates[name] = (
            evaluate_strategy(
                engines[name],
                pools,
                record,
                strategy,
            )
        )

    guided = set(candidates["guided"])
    unguided = set(candidates["unguided"])
    expanded = set(candidates["expanded"])

    union = guided | unguided

    comparison = {
        "guided_unguided_overlap": len(
            guided & unguided
        ),

        "guided_unguided_union": len(union),

        "candidate_jaccard": (
            len(guided & unguided) / len(union)
            if union else None
        ),

        "guided_only_candidates": len(
            guided - unguided
        ),

        "unguided_only_candidates": len(
            unguided - guided
        ),

        "expanded_new_candidates": len(
            expanded - guided
        ),

        "guided_subset_of_expanded": (
            guided <= expanded
        ),
    }

    return {
        "parent": format_expression(record.expression),
        "contradicted": record.contradicted,
        "revision_depth": record.depth,
        "exact_demonstrations": record.exact_count,
        "failure_evidence": [
            asdict(outcome)
            for outcome in record.outcomes
        ],
        "strategies": results,
        "comparison": comparison,
    }, candidates


def diagnose_snapshot(
    snapshot,
    config,
    max_sources,
):
    """Compare revisions at a frozen version-space exhaustion."""

    examples = snapshot["examples"]
    records = snapshot["records"]

    selected = records[:max_sources]

    engines = {
        name: prepare_engine(examples, config)
        for name in STRATEGIES
    }

    # Construct one common replacement pool. Every arm receives
    # precisely the same expressions and primitive vocabulary.
    pool_engine = prepare_engine(examples, config)

    pool_start = pool_engine.intermediate_evaluations

    pools = build_expression_pools(pool_engine)

    shared_pool_evaluations = (
        pool_engine.intermediate_evaluations
        - pool_start
    )

    # Separate engine caches across strategies.
    parents = []
    candidate_sets = []

    for record in selected:
        parent, candidates = compare_parent(
            record,
            engines,
            pools,
        )

        parents.append(parent)
        candidate_sets.append(candidates)

    # Retrospective reference search.
    #
    # References are generated AFTER all matched revision arms
    # have completed. They cannot influence candidate generation.
    #
    # Use the V6c combined grammar, with the same primitive
    # vocabulary but with ordinary generalized construction.
    reference_config = replace(
        config,
        enable_generalization=True,
    )

    reference_engine = SymbolicSynthesizer(
        examples,
        config=reference_config,
    )

    reference_result = reference_engine.search()

    references = tuple(reference_result.expressions)
    reference_set = set(references)

    for record, parent, candidates in zip(
        selected,
        parents,
        candidate_sets,
    ):
        witness = find_repair(
            record.expression,
            references,
            reference_engine.registry,
            reference_config,
        )

        parent["reference_analysis"] = {
            "known_reference": bool(references),

            "repair_distance": (
                witness[0]
                if witness is not None
                else None
            ),

            "repair_target": (
                format_expression(witness[1])
                if witness is not None
                else None
            ),

            "reference_hits": {
                name: len(
                    set(expressions) & reference_set
                )
                for name, expressions in candidates.items()
            },
        }

    return {
        "examples_seen": snapshot["stage"],
        "stage_candidate_budget": snapshot["stage_budget"],

        "eligible_sources": len(records),
        "selected_sources": len(selected),
        "omitted_sources": len(records) - len(selected),

        "pool_sizes": {
            symbolic_type.value: len(expressions)
            for symbolic_type, expressions in pools.items()
        },

        "shared_pool_intermediate_evaluations": (
            shared_pool_evaluations
        ),

        "known_valid_references": len(references),

        "reference_candidates_tested": (
            reference_result.candidates_tested
        ),

        "reference_example_evaluations": (
            reference_result.example_evaluations
        ),

        "reference_intermediate_evaluations": (
            reference_result.intermediate_evaluations
        ),

        "reference_stop_reason": (
            reference_result.stop_reason
        ),

        "reference_expressions": [
            format_expression(expression)
            for expression in references
        ],

        "parents": parents,
    }


def replay_failure_states(task, config):
    """Capture failure states without modifying the replay."""

    snapshots = []

    def observe(**snapshot):
        snapshots.append(snapshot)

    result = sequential_synthesize(
        task["train"],
        synthesis_config=config,
        revision_config=RevisionConfig(
            mode="partial",
            persistent_memory=True,
        ),
        failure_observer=observe,
    )

    return result, snapshots


def diagnose_task(
    task_id,
    task,
    baseline_history,
    max_sources,
):
    start = perf_counter()

    config = make_config()

    replay, snapshots = replay_failure_states(
        task,
        config,
    )

    # Verify that we reproduced the recorded V7a trajectory.
    # Do not silently compare different failure states.
    if list(replay.history) != baseline_history:
        differing_stages = [
            index + 1
            for index, (actual, expected) in enumerate(
                zip(replay.history, baseline_history)
            )
            if actual != expected
        ]

        raise RuntimeError(
            f"V7a replay mismatch for {task_id}; "
            f"differing stages: {differing_stages}; "
            f"stage counts: {len(replay.history)} versus "
            f"{len(baseline_history)}"
        )

    events = [
        diagnose_snapshot(
            snapshot,
            config,
            max_sources,
        )
        for snapshot in snapshots
    ]

    return {
        "task_id": task_id,
        "replay_verified": True,
        "exhaustion_events": len(events),
        "events": events,
        "runtime_seconds": round(
            perf_counter() - start,
            4,
        ),
    }


def safe_rate(numerator, denominator):
    return (
        numerator / denominator
        if denominator
        else None
    )


def summarize(records):
    completed = [
        record
        for record in records.values()
        if "error" not in record
    ]

    events = [
        event
        for record in completed
        for event in record["events"]
    ]

    parents = [
        parent
        for event in events
        for parent in event["parents"]
    ]

    strategies = {}

    for name in STRATEGIES:
        outcomes = [
            parent["strategies"][name]
            for parent in parents
        ]

        attempts = sum(
            item["candidates_tested"]
            for item in outcomes
        )

        successes = sum(
            item["successful_revisions"]
            for item in outcomes
        )

        recovered = [
            item
            for item in outcomes
            if item["recovered"]
        ]

        preserved = sum(
            item["preserved_examples"]
            for item in outcomes
        )

        source_exact = sum(
            item["source_exact_examples"]
            for item in outcomes
        )

        strategies[name] = {
            "candidates_tested": attempts,
            "successful_revisions": successes,

            "revision_success_rate": safe_rate(
                successes,
                attempts,
            ),

            "parents_repaired": len(recovered),

            "parent_repair_rate": safe_rate(
                len(recovered),
                len(parents),
            ),

            "events_with_repair": sum(
                any(
                    parent["strategies"][name]["recovered"]
                    for parent in event["parents"]
                )
                for event in events
            ),

            "tasks_with_repair": sum(
                any(
                    parent["strategies"][name]["recovered"]
                    for event in record["events"]
                    for parent in event["parents"]
                )
                for record in completed
            ),

            "mean_first_success_rank": safe_rate(
                sum(
                    item["first_success_rank"]
                    for item in recovered
                ),
                len(recovered),
            ),

            "evidence_preservation_rate": safe_rate(
                preserved,
                source_exact,
            ),

            "example_evaluations": sum(
                item["example_evaluations"]
                for item in outcomes
            ),

            "intermediate_evaluations": sum(
                item["intermediate_evaluations"]
                for item in outcomes
            ),

            "constraint_stats": {
                key: sum(
                    item.get("constraint_stats", {}).get(key, 0)
                    for item in outcomes
                )
                for key in (
                    "constraint_checks",
                    "constraint_rejections",
                    "applicability_rejections",
                    "dimensional_rejections",
                    "constraint_intermediate_evaluations",
                )
            },
        }

    def recovered(parent, strategy):
        return parent["strategies"][strategy]["recovered"]

    def distance(parent):
        return parent["reference_analysis"]["repair_distance"]

    overlaps = [
        parent["comparison"]["candidate_jaccard"]
        for parent in parents
        if parent["comparison"]["candidate_jaccard"]
        is not None
    ]

    return {
        "tasks_completed": len(completed),

        "errors": len(records) - len(completed),

        "exhaustion_events": len(events),

        "eligible_sources": sum(
            event["eligible_sources"]
            for event in events
        ),

        "parents_evaluated": len(parents),

        "omitted_sources": sum(
            event["omitted_sources"]
            for event in events
        ),

        "strategies": strategies,

        "paired_comparisons": {
            "both_repair": sum(
                recovered(parent, "guided")
                and recovered(parent, "unguided")
                for parent in parents
            ),

            "guided_only": sum(
                recovered(parent, "guided")
                and not recovered(parent, "unguided")
                for parent in parents
            ),

            "unguided_only": sum(
                recovered(parent, "unguided")
                and not recovered(parent, "guided")
                for parent in parents
            ),

            "neither_repairs": sum(
                not recovered(parent, "guided")
                and not recovered(parent, "unguided")
                for parent in parents
            ),

            "expanded_only": sum(
                recovered(parent, "expanded")
                and not recovered(parent, "guided")
                and not recovered(parent, "unguided")
                for parent in parents
            ),

            "expanded_repairs_guided_failure": sum(
                recovered(parent, "expanded")
                and not recovered(parent, "guided")
                for parent in parents
            ),

            "mean_candidate_jaccard": safe_rate(
                sum(overlaps),
                len(overlaps),
            ),
            "constrained_only_vs_guided": sum(
                recovered(parent, "constrained")
                and not recovered(parent, "guided")
                for parent in parents
            ),

            "guided_only_vs_constrained": sum(
                recovered(parent, "guided")
                and not recovered(parent, "constrained")
                for parent in parents
            ),

            "both_guided_and_constrained": sum(
                recovered(parent, "guided")
                and recovered(parent, "constrained")
                for parent in parents
            ),

            "expanded_repairs_captured_by_constraints": sum(
                recovered(parent, "expanded")
                and recovered(parent, "constrained")
                for parent in parents
            ),

            "constrained_only_vs_expanded": sum(
                recovered(parent, "constrained")
                and not recovered(parent, "expanded")
                for parent in parents
            ),
        },

        "reference_analysis": {
            "events_with_known_reference": sum(
                event["known_valid_references"] > 0
                for event in events
            ),

            "parents_with_known_reference": sum(
                parent["reference_analysis"]["known_reference"]
                for parent in parents
            ),

            "parents_with_one_edit_repair": sum(
                distance(parent) == 1
                for parent in parents
            ),

            "parents_with_two_edit_repair": sum(
                distance(parent) == 2
                for parent in parents
            ),

            "one_edit_missed_by_expanded": sum(
                distance(parent) == 1
                and not recovered(parent, "expanded")
                for parent in parents
            ),

            "two_edit_missed_by_expanded": sum(
                distance(parent) == 2
                and not recovered(parent, "expanded")
                for parent in parents
            ),
        },
    }


def save_checkpoint(output, metadata, records):
    """Write progress atomically to support interrupted runs."""

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = output.with_suffix(
        output.suffix + ".tmp"
    )

    payload = {
        "metadata": metadata,
        "summary": summarize(records),
        "tasks": dict(sorted(records.items())),
    }

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            payload,
            file,
            indent=2,
            allow_nan=False,
        )

    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(
        description="Matched-source revision diagnostics"
    )

    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("input/ARC-AGI-1"),
    )

    parser.add_argument(
        "--task-ids",
        default=None,
    )

    parser.add_argument(
        "--max-tasks",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--max-sources",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    if (
        args.max_tasks < 0
        or args.max_sources < 1
        or args.workers < 1
    ):
        parser.error("Invalid diagnostic bounds")

    baseline = load_json(args.baseline)

    if baseline["metadata"]["configuration"] != BASELINE:
        parser.error(
            f"Expected baseline configuration {BASELINE}"
        )

    if (
        baseline["metadata"]["solver_options"]
        != CONFIGURATIONS[BASELINE]
    ):
        parser.error(
            "Baseline solver options do not match "
            "the current V7a configuration"
        )

    split = baseline["metadata"]["split"]

    challenges = load_json(
        args.data_dir
        / f"arc-agi_{split}_challenges.json"
    )

    # Automatically select tasks with actual exhaustion events.
    histories = {
        task_id: record["version_space_history"]
        for task_id, record in baseline["tasks"].items()
        if any(
            stage["version_space_exhausted"]
            for stage in record["version_space_history"]
        )
    }

    if args.task_ids:
        selected = list(dict.fromkeys(
            task_id.strip()
            for task_id in args.task_ids.split(",")
            if task_id.strip()
        ))

        unknown = set(selected) - set(histories)

        if unknown:
            parser.error(
                f"Tasks without recorded exhaustion: "
                f"{sorted(unknown)}"
            )

    else:
        selected = sorted(histories)

    selected = selected[:args.max_tasks or None]

    if not selected:
        parser.error("No selected failure states")

    if set(selected) - set(challenges):
        parser.error("Selected tasks missing from dataset")

    metadata = {
        "diagnostic": "matched_revision",
        "baseline_configuration": BASELINE,

        "baseline_sha256": hashlib.sha256(
            args.baseline.read_bytes()
        ).hexdigest(),

        "split": split,
        "data_dir": str(args.data_dir.resolve()),
        "task_ids": selected,

        "max_sources": args.max_sources,
        "strategies": STRATEGIES,

        "capture_point": (
            "after_survivor_recheck_before_synthesis"
        ),

        "reference_configuration": "v6_combined_800",
    }

    records = {}

    if args.output.exists():
        if not args.resume:
            parser.error(
                "Output exists; use --resume"
            )

        checkpoint = load_json(args.output)

        if checkpoint["metadata"] != metadata:
            parser.error(
                "Checkpoint configuration mismatch"
            )

        records = checkpoint["tasks"]

    pending = [
        task_id
        for task_id in selected
        if task_id not in records
        or "error" in records[task_id]
    ]

    start = perf_counter()

    with tqdm(
        total=len(selected),
        initial=len(selected) - len(pending),
        desc="Matched-source diagnostics",
    ) as progress:

        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:

            futures = {
                executor.submit(
                    diagnose_task,
                    task_id,
                    challenges[task_id],
                    histories[task_id],
                    args.max_sources,
                ): task_id
                for task_id in pending
            }

            for future in as_completed(futures):
                task_id = futures[future]

                try:
                    records[task_id] = future.result()

                except Exception as exc:
                    records[task_id] = {
                        "task_id": task_id,
                        "error": repr(exc),
                    }

                    tqdm.write(
                        f"{task_id}: {exc!r}"
                    )

                save_checkpoint(
                    args.output,
                    metadata,
                    records,
                )

                progress.update(1)

    save_checkpoint(
        args.output,
        metadata,
        records,
    )

    print(json.dumps(
        summarize(records),
        indent=2,
    ))

    print(
        f"Session runtime: "
        f"{perf_counter() - start:.2f}s"
    )

    print(f"Saved: {args.output}")

    if any(
        "error" in record
        for record in records.values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()