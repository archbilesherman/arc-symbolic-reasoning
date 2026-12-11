"""Tests for matched-source revision experiments."""

from src.diagnostics.matched_revision import (
    STRATEGIES,
    compare_parent,
    evaluate_expression,
    evaluate_strategy,
    generate_variants,
    replay_failure_states,
)

from src.symbolic import sequential
from src.symbolic.expressions import color

from src.symbolic.revision import _source_proposals

from src.symbolic.revision_memory import RememberedFailure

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


POOLS = {
    T.GRID: (GRID,),
    T.COLOR: (DYNAMIC_COLOR,),
}


def make_record(engine):
    return RememberedFailure(
        expression=PARENT,
        outcomes=evaluate_expression(
            engine,
            PARENT,
        ),
        contradicted=True,
    )


def test_observer_preserves_solver_behavior(monkeypatch):
    monkeypatch.setattr(
        SymbolicSynthesizer,
        "prepare_candidates",
        lambda self: iter((PARENT,)),
    )

    monkeypatch.setattr(
        sequential,
        "build_expression_pools",
        lambda engine: POOLS,
    )

    config = SynthesisConfig(
        max_candidates=80,
        max_survivors=8,
    )

    original = sequential_synthesize(
        EXAMPLES,
        synthesis_config=config,
        revision_config=RevisionConfig(
            mode="partial",
        ),
    )

    replay, snapshots = replay_failure_states(
        {"train": EXAMPLES},
        config,
    )

    assert original.expressions == replay.expressions
    assert original.history == replay.history

    assert len(snapshots) == 1

    snapshot = snapshots[0]

    assert snapshot["stage"] == 2

    assert snapshot["examples"] == tuple(EXAMPLES)

    assert any(
        record.expression == PARENT
        and record.contradicted
        for record in snapshot["records"]
    )


def test_snapshot_excludes_future_demonstrations(monkeypatch):
    examples = EXAMPLES + [{
        "input": [[5, 5, 3]],
        "output": [[5, 5, 5]],
    }]

    monkeypatch.setattr(
        SymbolicSynthesizer,
        "prepare_candidates",
        lambda self: iter((PARENT,)),
    )

    monkeypatch.setattr(
        sequential,
        "build_expression_pools",
        lambda engine: POOLS,
    )

    _, snapshots = replay_failure_states(
        {"train": examples},
        SynthesisConfig(max_candidates=80),
    )

    assert snapshots

    for snapshot in snapshots:
        assert (
            len(snapshot["examples"])
            == snapshot["stage"]
        )

        for record in snapshot["records"]:
            assert (
                len(record.outcomes)
                == snapshot["stage"]
            )

    assert snapshots[0]["examples"] == tuple(EXAMPLES)


def test_production_guided_equivalence():
    engine = SymbolicSynthesizer(EXAMPLES)

    record = make_record(engine)

    production = tuple(
        proposal.expression
        for proposal in _source_proposals(
            engine,
            POOLS,
            record,
            guided=True,
            allow_composition=False,
        )
    )

    diagnostic = tuple(generate_variants(
        engine,
        POOLS,
        record,
        **STRATEGIES["guided"],
    ))

    assert production == diagnostic


def test_production_unguided_equivalence():
    engine = SymbolicSynthesizer(EXAMPLES)

    record = make_record(engine)

    production = tuple(
        proposal.expression
        for proposal in _source_proposals(
            engine,
            POOLS,
            record,
            guided=False,
            allow_composition=False,
        )
    )

    diagnostic = tuple(generate_variants(
        engine,
        POOLS,
        record,
        **STRATEGIES["unguided"],
    ))

    assert production == diagnostic


def test_revision_success_is_exact():
    engine = SymbolicSynthesizer(EXAMPLES)

    record = make_record(engine)

    assert record.outcomes[0].exact
    assert not record.outcomes[1].exact

    result, candidates = evaluate_strategy(
        engine,
        POOLS,
        record,
        STRATEGIES["guided"],
    )

    assert EXPECTED in candidates
    assert result["recovered"]

    assert result["successful_revisions"] > 0

    assert result["first_success_rank"] >= 1

    assert result["example_evaluations"] == (
        result["candidates_tested"] * len(EXAMPLES)
    )


def test_matched_sources_and_budgets():
    engines = {
        name: SymbolicSynthesizer(EXAMPLES)
        for name in STRATEGIES
    }

    record = make_record(
        engines["guided"]
    )

    result, candidates = compare_parent(
        record,
        engines,
        POOLS,
    )

    assert result["contradicted"]
    assert result["exact_demonstrations"] == 1

    for name, strategy in STRATEGIES.items():
        outcome = result["strategies"][name]

        assert outcome["candidates_tested"] <= (
            strategy["max_variants"]
        )

        assert len(candidates[name]) == len(
            set(candidates[name])
        )

        assert PARENT not in candidates[name]

        assert outcome["successful_revisions"] <= (
            outcome["candidates_tested"]
        )


def test_expanded_preserves_guided_search_prefix():
    engine = SymbolicSynthesizer(EXAMPLES)

    record = make_record(engine)

    guided = tuple(generate_variants(
        engine,
        POOLS,
        record,
        **STRATEGIES["guided"],
    ))

    expanded = tuple(generate_variants(
        engine,
        POOLS,
        record,
        **STRATEGIES["expanded"],
    ))

    assert expanded[:len(guided)] == guided