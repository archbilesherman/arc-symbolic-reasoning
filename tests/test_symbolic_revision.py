"""Tests for evidence-guided symbolic revision."""

import numpy as np

from src.symbolic.expressions import color

from src.symbolic.failure_evidence import evaluate_evidence

from src.symbolic.generalization import (
    expression_locations,
)

from src.symbolic.revision import (
    _location_ranker,
    anchored_compositions,
    revision_proposals,
)

from src.symbolic.revision_memory import (
    RememberedFailure,
    RevisionMemory,
)

from src.symbolic.synthesis import (
    SymbolicSynthesizer,
)

from src.symbolic.synthesis_grammar import GRID, call

from src.symbolic.types import SymbolicType as T

from src.symbolic.validation import validate_expression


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


def original_hypothesis():
    return call(
        "recolor_grid",
        GRID,
        color(3),
        color(2),
    )


def dynamic_color():
    return call(
        "most_common_foreground_color",
        GRID,
    )


def get_outcomes(engine, expression):
    return tuple(
        evaluate_evidence(
            expression,
            context,
            target,
            engine.registry,
            index,
        )
        for index, (context, target) in enumerate(
            zip(
                engine.contexts,
                engine.targets,
            )
        )
    )


def test_revision_discovers_dynamic_color():
    engine = SymbolicSynthesizer(EXAMPLES)

    original = original_hypothesis()

    outcomes = get_outcomes(
        engine,
        original,
    )

    assert outcomes[0].exact
    assert not outcomes[1].exact

    memory = RevisionMemory()

    memory.remember(
        original,
        outcomes,
        contradicted=True,
    )

    pools = {
        T.GRID: (GRID,),
        T.COLOR: (dynamic_color(),),
    }

    proposals = tuple(revision_proposals(
        engine,
        pools,
        memory,
        mode="contradiction",
    ))

    expected = call(
        "recolor_grid",
        GRID,
        color(3),
        dynamic_color(),
    )

    assert any(
        proposal.expression == expected
        for proposal in proposals
    )

    assert all(
        outcome.exact
        for outcome in get_outcomes(
            engine,
            expected,
        )
    )


def test_revisions_are_well_typed():
    engine = SymbolicSynthesizer(EXAMPLES)

    original = original_hypothesis()

    memory = RevisionMemory()

    memory.remember(
        original,
        get_outcomes(engine, original),
        contradicted=True,
    )

    proposals = tuple(revision_proposals(
        engine,
        {
            T.GRID: (GRID,),
            T.COLOR: (dynamic_color(), color(4)),
        },
        memory,
        mode="full",
    ))

    assert proposals

    for proposal in proposals:
        assert validate_expression(
            proposal.expression,
            engine.registry,
            {"grid": T.GRID},
        ) is T.GRID

        assert proposal.source.expression == original
        assert proposal.depth == 1


def test_pixel_failure_prioritizes_color():
    engine = SymbolicSynthesizer(EXAMPLES)

    original = original_hypothesis()

    record = RememberedFailure(
        expression=original,
        outcomes=get_outcomes(
            engine,
            original,
        ),
        contradicted=True,
    )

    ranker = _location_ranker(
        record,
        engine.registry,
    )

    locations = dict(
        (
            path,
            (path, expression, scope),
        )
        for path, expression, scope
        in expression_locations(original)
    )

    assert ranker(locations[(2,)]) < ranker(
        locations[()]
    )


def test_shape_failure_prioritizes_region():
    examples = [{
        "input": [
            [1, 1],
            [2, 2],
        ],
        "output": [
            [1, 1],
            [2, 2],
        ],
    }]

    engine = SymbolicSynthesizer(examples)

    original = call(
        "crop_region",
        GRID,
        call(
            "color_region",
            GRID,
            color(1),
        ),
    )

    record = RememberedFailure(
        expression=original,
        outcomes=get_outcomes(
            engine,
            original,
        ),
    )

    ranker = _location_ranker(
        record,
        engine.registry,
    )

    locations = {
        path: (path, expression, scope)
        for path, expression, scope
        in expression_locations(original)
    }

    assert ranker(locations[(1,)]) < ranker(
        locations[()]
    )


def test_anchored_composition_preserves_parent():
    engine = SymbolicSynthesizer(EXAMPLES)

    original = original_hypothesis()

    record = RememberedFailure(
        expression=original,
        outcomes=get_outcomes(
            engine,
            original,
        ),
        contradicted=True,
    )

    candidates = tuple(anchored_compositions(
        engine,
        {
            T.GRID: (GRID,),
            T.COLOR: (color(2),),
        },
        record,
        guided=False,
        max_variants=96,
    ))

    assert candidates

    for candidate in candidates:
        assert original in candidate.arguments

        assert validate_expression(
            candidate,
            engine.registry,
            {"grid": T.GRID},
        ) is T.GRID