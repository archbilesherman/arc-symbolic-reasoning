"""Symbolic hypothesis synthesis and ARC prediction."""

import numpy as np

from .hypotheses import make_hypothesis
from .symbolic.program import SymbolicProgram
from .symbolic.synthesis import SynthesisConfig, synthesize
from .symbolic.sequential import RevisionConfig, sequential_synthesize



def compute_version_space(
    task,
    *,
    max_symbolic_candidates=800,
    max_symbolic_survivors=32,
    enable_extensions=True,
    enable_concepts=False,
    enable_generalization=False,
    revision_mode=None,
    persistent_revision_memory=True,
    revision_first_on_exhaustion=False,
    constrained_revision=False,
):
    config = SynthesisConfig(
        max_candidates=max_symbolic_candidates,
        max_survivors=max_symbolic_survivors,
        enable_extensions=enable_extensions,
        enable_concepts=enable_concepts,
        enable_generalization=enable_generalization,
    )

    # V7: sequential reasoning and optional revision.
    if revision_mode is not None:
        result = sequential_synthesize(
            task["train"],
            synthesis_config=config,
            revision_config=RevisionConfig(
                mode=revision_mode,
                persistent_memory=persistent_revision_memory,
                revision_first_on_exhaustion=(
                    revision_first_on_exhaustion
                ),
                constrained_revision=constrained_revision,
            ),
        )

        surviving = [
            make_hypothesis(SymbolicProgram(expression))
            for expression in result.expressions
        ]

        return surviving, list(result.history)

    # V6: preserve full-demonstration synthesis.
    result = synthesize(
        task["train"],
        config=config,
    )

    surviving = [
        make_hypothesis(SymbolicProgram(expression))
        for expression in result.expressions
    ]

    history = [{
        "examples_seen": len(task["train"]),
        "evaluated": result.example_evaluations,
        "total_survivors": len(surviving),
        "symbolic_synthesis_triggered": True,
        "symbolic_candidates_tested": result.candidates_tested,
        "symbolic_example_evaluations": result.example_evaluations,
        "symbolic_intermediate_evaluations": (
            result.intermediate_evaluations
        ),
        "symbolic_stop_reason": result.stop_reason,
        "symbolic_survivors": len(surviving),
    }]

    return surviving, history


def valid_arc_prediction(grid):
    if grid is None:
        return False

    a = np.asarray(grid)

    return (
        a.ndim == 2
        and 1 <= a.shape[0] <= 30
        and 1 <= a.shape[1] <= 30
        and np.issubdtype(a.dtype, np.integer)
        and np.all((a >= 0) & (a <= 9))
    )


def predict_two(test_input, version_space):
    predictions = []

    for candidate in version_space:
        guess = candidate.apply(test_input)

        if (
            valid_arc_prediction(guess)
            and not any(
                np.array_equal(guess, p)
                for p in predictions
            )
        ):
            predictions.append(guess)

            if len(predictions) == 2:
                break

    if not predictions:
        predictions = [
            np.asarray(test_input, dtype=np.int64).copy()
        ]

    if len(predictions) == 1:
        predictions.append(predictions[0].copy())

    return {
        "attempt_1": predictions[0].tolist(),
        "attempt_2": predictions[1].tolist(),
    }


def solve_task(
    task,
    *,
    max_symbolic_candidates=800,
    max_symbolic_survivors=32,
    enable_extensions=True,
    enable_concepts=False,
    enable_generalization=False,
    revision_mode=None,
    persistent_revision_memory=True,
    revision_first_on_exhaustion=False,
    constrained_revision=False,
):
    survivors, history = compute_version_space(
        task,
        max_symbolic_candidates=max_symbolic_candidates,
        max_symbolic_survivors=max_symbolic_survivors,
        enable_extensions=enable_extensions,
        enable_concepts=enable_concepts,
        enable_generalization=enable_generalization,
        revision_mode=revision_mode,
        persistent_revision_memory=persistent_revision_memory,
        revision_first_on_exhaustion=(
            revision_first_on_exhaustion
        ),
        constrained_revision=constrained_revision,
    )

    answers = [
        predict_two(item["input"], survivors)
        for item in task["test"]
    ]

    return answers, survivors, history