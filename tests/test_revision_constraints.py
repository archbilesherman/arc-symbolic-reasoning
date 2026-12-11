"""Tests for semantics-based revision constraints."""

import pytest

from src.diagnostics.matched_revision import (
    STRATEGIES,
    evaluate_expression,
    evaluate_strategy,
    generate_variants,
)

from src.symbolic.expressions import color, integer
from src.symbolic.failure_evidence import FailureKind
from src.symbolic.revision_constraints import RevisionConstraints
from src.symbolic.revision_memory import RememberedFailure
from src.symbolic.synthesis import SymbolicSynthesizer
from src.symbolic.synthesis_grammar import GRID, call
from src.symbolic.types import SymbolicType as T


FOREGROUND = call("foreground_region", GRID)

AREA = call("region_area", FOREGROUND)

SOLID_EXAMPLES = [
    {
        "input": [[2, 2, 0, 0]],
        "output": [[2, 2]],
    },
    {
        "input": [[2, 2, 2, 2]],
        "output": [[2, 2, 2, 2]],
    },
]

SOLID_PARENT = call(
    "solid_grid",
    integer(1),
    integer(2),
    color(2),
)

SOLID_EXPECTED = call(
    "solid_grid",
    integer(1),
    AREA,
    color(2),
)

SOLID_POOLS = {
    T.GRID: (GRID,),
    T.INTEGER: (
        integer(1),
        integer(2),
        integer(4),
        AREA,
    ),
    T.COLOR: (color(2), color(3)),
}


def make_case(examples, parent):
    engine = SymbolicSynthesizer(examples)

    record = RememberedFailure(
        expression=parent,
        outcomes=evaluate_expression(
            engine,
            parent,
        ),
        contradicted=True,
    )

    return engine, record, RevisionConstraints(
        engine,
        record,
    )


def test_solid_grid_dimensions():
    _, record, constraints = make_case(
        SOLID_EXAMPLES,
        SOLID_PARENT,
    )

    assert record.outcomes[0].exact
    assert record.outcomes[1].kind is FailureKind.SHAPE

    assert not constraints.allows(
        (1,),
        integer(2),
        T.INTEGER,
        integer(4),
    )

    assert constraints.allows(
        (1,),
        integer(2),
        T.INTEGER,
        AREA,
    )


def test_unrelated_edit_cannot_fix_dimensions():
    _, _, constraints = make_case(
        SOLID_EXAMPLES,
        SOLID_PARENT,
    )

    assert not constraints.allows(
        (2,),
        color(2),
        T.COLOR,
        color(3),
    )

    assert constraints.stats[
        "dimensional_rejections"
    ] == 1


@pytest.mark.parametrize(
    "operator",
    ("crop_region", "crop_selected_region"),
)
def test_crop_dimensions(operator):
    examples = [
        {
            "input": [[2, 2, 0]],
            "output": [[2, 2]],
        },
        {
            "input": [[2, 3, 3]],
            "output": [[2, 3, 3]],
        },
    ]

    region = call(
        "color_region",
        GRID,
        color(2),
    )

    parent = call(operator, GRID, region)

    _, record, constraints = make_case(
        examples,
        parent,
    )

    assert record.outcomes[0].exact
    assert record.outcomes[1].kind is FailureKind.SHAPE

    assert constraints.allows(
        (1,),
        region,
        T.REGION,
        FOREGROUND,
    )


@pytest.mark.parametrize(
    "operator",
    ("scale_grid", "tile_grid"),
)
def test_expansion_dimensions(operator):
    examples = [
        {
            "input": [[2]],
            "output": [[2]],
        },
        {
            "input": [[2, 2]],
            "output": [[2, 2, 2, 2]],
        },
    ]

    parent = call(
        operator,
        GRID,
        integer(1),
        integer(1),
    )

    _, record, constraints = make_case(
        examples,
        parent,
    )

    assert record.outcomes[0].exact
    assert record.outcomes[1].kind is FailureKind.SHAPE

    assert not constraints.allows(
        (2,),
        integer(1),
        T.INTEGER,
        integer(2),
    )

    assert constraints.allows(
        (2,),
        integer(1),
        T.INTEGER,
        AREA,
    )


def test_localized_applicability_constraint():
    examples = [
        {
            "input": [[2, 2, 3]],
            "output": [[2]],
        },
        {
            "input": [[2, 3]],
            "output": [[2]],
        },
    ]

    selector = call(
        "most_common_foreground_color",
        GRID,
    )

    parent = call(
        "solid_grid",
        integer(1),
        integer(1),
        selector,
    )

    _, record, constraints = make_case(
        examples,
        parent,
    )

    assert record.outcomes[1].kind is (
        FailureKind.APPLICABILITY
    )

    assert record.outcomes[1].failure_path == (2,)

    # Changing width cannot repair the failed color selector.
    assert not constraints.allows(
        (1,),
        integer(1),
        T.INTEGER,
        integer(2),
    )

    # Replacing the failed selector can repair it.
    assert constraints.allows(
        (2,),
        selector,
        T.COLOR,
        color(2),
    )

    assert constraints.stats[
        "applicability_rejections"
    ] == 1


def test_root_replacement_is_not_pruned():
    _, _, constraints = make_case(
        SOLID_EXAMPLES,
        SOLID_PARENT,
    )

    assert constraints.allows(
        (),
        SOLID_PARENT,
        T.GRID,
        GRID,
    )


def test_constrained_revision_respects_budget():
    engine, record, _ = make_case(
        SOLID_EXAMPLES,
        SOLID_PARENT,
    )

    result, candidates = evaluate_strategy(
        engine,
        SOLID_POOLS,
        record,
        STRATEGIES["constrained"],
    )

    assert SOLID_EXPECTED in candidates
    assert result["recovered"]

    assert result["candidates_tested"] <= 16

    assert result["constraint_stats"][
        "constraint_rejections"
    ] > 0


def test_constraints_preserve_successful_revisions():
    engine, record, _ = make_case(
        SOLID_EXAMPLES,
        SOLID_PARENT,
    )

    options = {
        "guided": True,
        "max_variants": 512,
        "max_trials": 4096,
    }

    ordinary = tuple(generate_variants(
        engine,
        SOLID_POOLS,
        record,
        **options,
    ))

    constrained = set(generate_variants(
        engine,
        SOLID_POOLS,
        record,
        constrained=True,
        **options,
    ))

    successful = {
        expression
        for expression in ordinary
        if all(
            outcome.exact
            for outcome in evaluate_expression(
                engine,
                expression,
            )
        )
    }

    assert SOLID_EXPECTED in successful
    assert successful <= constrained

def test_production_constrained_equivalence():
    from src.symbolic.revision import _source_proposals

    engine, record, _ = make_case(
        SOLID_EXAMPLES,
        SOLID_PARENT,
    )

    stats = {}

    production = tuple(
        proposal.expression
        for proposal in _source_proposals(
            engine,
            SOLID_POOLS,
            record,
            guided=True,
            allow_composition=False,
            constrained=True,
            constraint_stats=stats,
        )
    )

    diagnostic = tuple(generate_variants(
        engine,
        SOLID_POOLS,
        record,
        **STRATEGIES["constrained"],
    ))

    assert production == diagnostic
    assert stats["constraint_rejections"] > 0


def test_constrained_solver_integration(monkeypatch):
    from src.solver import solve_task
    from src.symbolic import sequential
    from src.symbolic.expressions import format_expression

    monkeypatch.setattr(
        SymbolicSynthesizer,
        "prepare_candidates",
        lambda self: iter((SOLID_PARENT,)),
    )

    monkeypatch.setattr(
        sequential,
        "build_expression_pools",
        lambda engine: SOLID_POOLS,
    )

    task = {
        "train": SOLID_EXAMPLES,
        "test": [{
            "input": [[2, 2, 2, 0]],
        }],
    }

    predictions, survivors, history = solve_task(
        task,
        revision_mode="partial",
        constrained_revision=True,
        max_symbolic_candidates=80,
        max_symbolic_survivors=8,
    )

    second = history[-1]

    assert second["version_space_exhausted"]
    assert second["version_space_recovered"]
    assert second["recovery_source"] == "revision"

    assert second["constraint_rejections"] > 0

    assert second["constraint_rejections"] == (
        second["applicability_rejections"]
        + second["dimensional_rejections"]
    )

    assert any(
        witness["child"] == format_expression(SOLID_EXPECTED)
        for witness in second["revision_witnesses"]
    )

    assert survivors

    assert [[2, 2, 2]] in (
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


def test_constrained_revision_disabled_by_default():
    from src.evaluate import CONFIGURATIONS
    from src.symbolic.sequential import RevisionConfig

    assert not RevisionConfig().constrained_revision

    baseline = CONFIGURATIONS["v7_partial_800"]
    constrained = CONFIGURATIONS["v7_constrained_800"]

    assert constrained == {
        **baseline,
        "constrained_revision": True,
    }