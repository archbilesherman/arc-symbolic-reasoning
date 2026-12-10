"""Tests for bounded persistent hypothesis memory."""

import pytest

from src.symbolic.failure_evidence import (
    characterize_prediction,
)

from src.symbolic.revision_memory import (
    RevisionMemory,
    RememberedFailure,
)

from src.symbolic.synthesis_grammar import GRID, call


def exact(index):
    return characterize_prediction(
        [[1]],
        [[1]],
        index,
    )


def incorrect(index):
    return characterize_prediction(
        [[2]],
        [[1]],
        index,
    )


def near_miss(index):
    return characterize_prediction(
        [[1] * 9 + [2]],
        [[1] * 10],
        index,
    )


def test_consistent_hypotheses_are_not_stored():
    memory = RevisionMemory()

    memory.remember(
        GRID,
        (exact(0),),
    )

    assert len(memory) == 0


def test_contradiction_is_retained():
    memory = RevisionMemory()

    memory.remember(
        GRID,
        (
            exact(0),
            incorrect(1),
        ),
        contradicted=True,
    )

    record = memory.get(GRID)

    assert record is not None
    assert record.contradicted
    assert record.partial
    assert record.exact_count == 1

    assert len(memory.eligible("contradiction")) == 1


def test_partial_hypothesis_eligibility():
    memory = RevisionMemory()

    memory.remember(
        GRID,
        (
            incorrect(0),
            exact(1),
        ),
    )

    assert not memory.eligible("contradiction")
    assert len(memory.eligible("partial")) == 1
    assert len(memory.eligible("full")) == 1


def test_near_miss_eligibility():
    memory = RevisionMemory()

    memory.remember(
        GRID,
        (near_miss(0),),
    )

    assert len(memory) == 1

    assert not memory.eligible("contradiction")
    assert not memory.eligible("partial")

    assert len(memory.eligible("full")) == 1
    assert len(memory.eligible("unguided")) == 1


def test_memory_capacity():
    memory = RevisionMemory(capacity=1)

    first = call("rotate_90", GRID)
    second = call("rotate_180", GRID)

    memory.remember(
        first,
        (
            exact(0),
            incorrect(1),
        ),
        contradicted=True,
    )

    memory.remember(
        second,
        (
            near_miss(0),
            near_miss(1),
        ),
    )

    assert len(memory) == 1
    assert memory.get(first) is not None
    assert memory.get(second) is None
    assert memory.evictions == 1


def test_memory_updates_observed_prefix():
    memory = RevisionMemory()

    memory.remember(
        GRID,
        (near_miss(0),),
    )

    memory.remember(
        GRID,
        (
            near_miss(0),
            exact(1),
        ),
    )

    record = memory.get(GRID)

    assert len(memory) == 1
    assert record.partial
    assert len(record.outcomes) == 2


def test_memory_cannot_replace_newer_evidence():
    memory = RevisionMemory()

    memory.remember(
        GRID,
        (
            exact(0),
            incorrect(1),
        ),
    )

    with pytest.raises(ValueError):
        memory.remember(
            GRID,
            (exact(0),),
        )


def test_revision_lineage():
    memory = RevisionMemory()

    parent = GRID
    child = call("rotate_90", GRID)

    memory.remember(
        child,
        (
            exact(0),
            incorrect(1),
        ),
        parent=parent,
        depth=1,
    )

    record = memory.get(child)

    assert record.parent == parent
    assert record.depth == 1

    assert not memory.eligible(
        "full",
        max_depth=1,
    )

    assert memory.eligible(
        "full",
        max_depth=2,
    )


def test_revision_attempt_deduplication():
    memory = RevisionMemory()

    parent = GRID
    child = call("rotate_90", GRID)

    memory.record_attempt(
        parent,
        child,
        1,
    )

    assert memory.attempted(
        parent,
        child,
        1,
    )

    assert not memory.attempted(
        parent,
        child,
        2,
    )


def test_stateless_reset():
    memory = RevisionMemory()

    memory.remember(
        GRID,
        (near_miss(0),),
    )

    memory.clear_records()

    assert len(memory) == 0


def test_memory_isolation():
    first = RevisionMemory()
    second = RevisionMemory()

    first.remember(
        GRID,
        (near_miss(0),),
    )

    assert len(first) == 1
    assert len(second) == 0