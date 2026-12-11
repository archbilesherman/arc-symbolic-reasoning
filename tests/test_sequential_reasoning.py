"""Tests for sequential reasoning and experimental controls."""

import pytest

from src.primitives import build_registry

from src.evaluate import summarize_revision_history
from src.solver import solve_task

from src.symbolic import sequential

from src.symbolic.context import ExecutionContext
from src.symbolic.expressions import color

from src.symbolic.interpreter import evaluate

from src.symbolic.sequential import (
    RevisionConfig,
    sequential_synthesize,
)

from src.symbolic.synthesis import (
    SynthesisConfig,
    SymbolicSynthesizer,
)

from src.symbolic.synthesis_grammar import GRID, call
from src.symbolic.types import SymbolicType as T

import numpy as np


EXAMPLES = [
    {
        "input": [[2, 2, 3]],
        "output": [[2, 2, 2]],
    },
    {
        "input": [[4, 4, 3]],
        "output": [[4, 4, 4]],
    },
]


PARENT = call(
    "recolor_grid",
    GRID,
    color(3),
    color(2),
)


DYNAMIC_COLOR = call(
    "most_common_foreground_color",
    GRID,
)


EXPECTED = call(
    "recolor_grid",
    GRID,
    color(3),
    DYNAMIC_COLOR,
)


def install_controlled_grammar(monkeypatch):
    """Restrict ordinary synthesis without supplying a full solution."""

    monkeypatch.setattr(
        SymbolicSynthesizer,
        "prepare_candidates",
        lambda self: iter((PARENT,)),
    )

    monkeypatch.setattr(
        sequential,
        "build_expression_pools",
        lambda engine: {
            T.GRID: (GRID,),
            T.COLOR: (DYNAMIC_COLOR,),
        },
    )


def test_contradiction_driven_recovery(monkeypatch):
    install_controlled_grammar(monkeypatch)

    result = sequential_synthesize(
        EXAMPLES,
        synthesis_config=SynthesisConfig(
            max_candidates=80,
            max_survivors=8,
        ),
        revision_config=RevisionConfig(
            mode="contradiction",
        ),
    )

    assert EXPECTED in result.expressions

    first, second = result.history

    assert first["total_survivors"] == 1
    assert second["newly_contradicted"] == 1

    assert second["version_space_exhausted"]
    assert second["version_space_recovered"]

    assert second["recovery_source"] == "revision"

    assert second["revision_successes"] > 0

    assert result.candidates_tested <= 80


def test_sequential_control_cannot_repair(monkeypatch):
    install_controlled_grammar(monkeypatch)

    result = sequential_synthesize(
        EXAMPLES,
        synthesis_config=SynthesisConfig(
            max_candidates=80,
            max_survivors=8,
        ),
        revision_config=RevisionConfig(
            mode="sequential",
        ),
    )

    assert not result.expressions

    assert result.history[-1][
        "version_space_exhausted"
    ]

    assert not result.history[-1][
        "version_space_recovered"
    ]

    assert sum(
        stage["revision_attempts"]
        for stage in result.history
    ) == 0


@pytest.mark.parametrize(
    "mode",
    (
        "sequential",
        "unguided",
        "contradiction",
        "partial",
        "full",
    ),
)
def test_shared_task_budget(monkeypatch, mode):
    install_controlled_grammar(monkeypatch)

    budget = 17

    result = sequential_synthesize(
        EXAMPLES,
        synthesis_config=SynthesisConfig(
            max_candidates=budget,
            max_survivors=8,
        ),
        revision_config=RevisionConfig(
            mode=mode,
        ),
    )

    assert result.candidates_tested <= budget

    for stage in result.history:
        assert (
            stage["symbolic_candidates_tested"]
            ==
            stage["ordinary_candidates_tested"]
            + stage["revision_attempts"]
        )

        assert (
            stage["cumulative_candidates_tested"]
            <= budget
            * stage["examples_seen"]
            // len(EXAMPLES)
        )

        assert (
            stage["symbolic_survivors"]
            <= 8
        )


def test_only_observed_prefix_is_supplied(monkeypatch):
    prefixes = []

    def candidate_stream(engine):
        prefixes.append(
            len(engine.contexts)
        )

        return iter((PARENT,))

    monkeypatch.setattr(
        SymbolicSynthesizer,
        "prepare_candidates",
        candidate_stream,
    )

    sequential_synthesize(
        EXAMPLES,
        synthesis_config=SynthesisConfig(
            max_candidates=80,
        ),
        revision_config=RevisionConfig(
            mode="sequential",
        ),
    )

    assert prefixes == [1, 2]


def test_final_survivors_explain_all_examples(monkeypatch):
    install_controlled_grammar(monkeypatch)

    result = sequential_synthesize(
        EXAMPLES,
        synthesis_config=SynthesisConfig(
            max_candidates=80,
        ),
        revision_config=RevisionConfig(
            mode="full",
        ),
    )

    assert result.expressions

    registry = build_registry()

    for expression in result.expressions:
        for example in EXAMPLES:
            prediction = evaluate(
                expression,
                ExecutionContext.from_grid(
                    example["input"]
                ),
                registry,
            )

            assert np.array_equal(
                prediction,
                example["output"],
            )


def test_persistent_memory_control(monkeypatch):
    examples = [
        {
            "input": [[4] * 9 + [3]],
            "output": [[4] * 10],
        },
        {
            "input": [[5] * 9 + [3]],
            "output": [[5] * 10],
        },
    ]

    def candidate_stream(engine):
        if len(engine.contexts) == 1:
            return iter((PARENT,))

        return iter(())

    monkeypatch.setattr(
        SymbolicSynthesizer,
        "prepare_candidates",
        candidate_stream,
    )

    monkeypatch.setattr(
        sequential,
        "build_expression_pools",
        lambda engine: {},
    )

    # Isolate memory behavior from actual proposal generation.
    monkeypatch.setattr(
        sequential,
        "revision_proposals",
        lambda *args, **kwargs: iter(()),
    )

    config = SynthesisConfig(
        max_candidates=80,
    )

    persistent = sequential_synthesize(
        examples,
        synthesis_config=config,
        revision_config=RevisionConfig(
            mode="full",
            persistent_memory=True,
        ),
    )

    stateless = sequential_synthesize(
        examples,
        synthesis_config=config,
        revision_config=RevisionConfig(
            mode="full",
            persistent_memory=False,
        ),
    )

    assert persistent.history[-1][
        "revision_memory_size"
    ] == 1

    assert stateless.history[-1][
        "revision_memory_size"
    ] == 0


def test_solver_integration(monkeypatch):
    install_controlled_grammar(monkeypatch)

    task = {
        "train": EXAMPLES,
        "test": [{
            "input": [[5, 5, 3]],
        }],
    }

    predictions, survivors, history = solve_task(
        task,
        revision_mode="contradiction",
        max_symbolic_candidates=80,
        max_symbolic_survivors=8,
    )

    assert survivors
    assert len(history) == len(EXAMPLES)

    assert [[5, 5, 5]] in (
        predictions[0]["attempt_1"],
        predictions[0]["attempt_2"],
    )


def test_revision_metric_aggregation(monkeypatch):
    install_controlled_grammar(monkeypatch)

    result = sequential_synthesize(
        EXAMPLES,
        synthesis_config=SynthesisConfig(
            max_candidates=80,
        ),
        revision_config=RevisionConfig(
            mode="contradiction",
        ),
    )

    metrics = summarize_revision_history(
        result.history
    )

    assert metrics["version_space_exhaustions"] == 1
    assert metrics["version_space_recoveries"] == 1
    assert metrics["revision_recoveries"] == 1

    assert metrics["revision_successes"] > 0


def test_real_grammar_integration():
    examples = [{
        "input": [[1, 2, 3]],
        "output": [[3, 2, 1]],
    }]

    result = sequential_synthesize(
        examples,
        synthesis_config=SynthesisConfig(
            max_candidates=80,
            max_survivors=8,
            enable_concepts=True,
        ),
        revision_config=RevisionConfig(
            mode="full",
        ),
    )

    assert result.expressions
    assert result.candidates_tested <= 80

@pytest.mark.parametrize(
    "revision_first,retain_valid",
    (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ),
)
def test_revision_first_scheduling(
    monkeypatch,
    revision_first,
    retain_valid,
):
    from src.symbolic.revision import RevisionProposal

    events = []

    def candidate_stream(engine):
        if len(engine.contexts) == 1:
            yield PARENT

            if retain_valid:
                yield EXPECTED

        else:
            events.append("ordinary")
            yield EXPECTED

    def controlled_revisions(
        engine,
        pools,
        memory,
        **kwargs,
    ):
        events.append("revision")

        source = memory.get(PARENT)

        if source is not None:
            yield RevisionProposal(
                expression=EXPECTED,
                source=source,
                operator="substitution",
            )

    monkeypatch.setattr(
        SymbolicSynthesizer,
        "prepare_candidates",
        candidate_stream,
    )

    monkeypatch.setattr(
        sequential,
        "build_expression_pools",
        lambda engine: {},
    )

    monkeypatch.setattr(
        sequential,
        "revision_proposals",
        controlled_revisions,
    )

    task = {
        "train": EXAMPLES,
        "test": [{
            "input": [[5, 5, 3]],
        }],
    }

    predictions, survivors, history = solve_task(
        task,
        revision_mode="partial",
        revision_first_on_exhaustion=revision_first,
        max_symbolic_candidates=80,
        max_symbolic_survivors=8,
    )

    first, second = history

    assert first["total_survivors"] == (
        2 if retain_valid else 1
    )

    assert second["newly_contradicted"] == 1

    assert second["version_space_exhausted"] == (
        not retain_valid
    )

    if retain_valid:
        # Revision-first should not activate while at least
        # one previously consistent hypothesis survives.
        assert events[0] == "ordinary"

        assert not second["version_space_recovered"]
        assert second["recovery_source"] is None

    else:
        expected_source = (
            "revision"
            if revision_first
            else "ordinary"
        )

        assert events[0] == expected_source

        assert second["version_space_recovered"]
        assert second["recovery_source"] == expected_source

    assert survivors

    assert [[5, 5, 5]] in (
        predictions[0]["attempt_1"],
        predictions[0]["attempt_2"],
    )

    assert sum(
        stage["symbolic_candidates_tested"]
        for stage in history
    ) <= 80

    for stage in history:
        assert (
            stage["ordinary_candidates_tested"]
            + stage["revision_attempts"]
            == stage["symbolic_candidates_tested"]
        )