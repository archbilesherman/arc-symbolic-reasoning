"""Bounded type-directed symbolic expression composition."""

from collections import defaultdict, deque
from itertools import islice

from .expressions import Literal, walk
from heapq import heappop, heappush
from .synthesis_grammar import (
    GRID,
    call,
    expression_size,
    expression_depth,
)
from .types import SymbolicType as T
from .validation import (
    ValidationError,
    validate_expression,
)


def interleave_streams(*streams):
    """Fairly interleave finite expression streams."""
    active = deque(map(iter, streams))

    while active:
        stream = active.popleft()

        try:
            value = next(stream)
        except StopIteration:
            continue

        active.append(stream)
        yield value


def within_bounds(expression, config):
    return (
        expression_size(expression) <= config.max_nodes
        and expression_depth(expression) <= config.max_depth
    )


def _argument_choices(expressions, limit=8):
    """Retain both literal and computed argument expressions."""

    literals = (
        expression
        for expression in expressions
        if isinstance(expression, Literal)
    )

    computed = (
        expression
        for expression in expressions
        if not isinstance(expression, Literal)
    )

    return tuple(islice(
        interleave_streams(computed, literals),
        limit,
    ))


def _primitive_calls(primitive, pools, limit):
    """Explore compatible arguments in increasing index distance."""

    arguments = []

    for symbolic_type in primitive.input_types:
        expressions = pools.get(symbolic_type, ())

        ordered = tuple(dict.fromkeys(
            interleave_streams(
                expressions,
                reversed(expressions),
            )
        ))

        arguments.append(
            _argument_choices(ordered, limit=8)
        )

    if any(not choices for choices in arguments):
        return

    start = (0,) * len(arguments)
    pending = [(0, start)]
    seen = {start}

    for _ in range(limit):
        if not pending:
            break

        _, indices = heappop(pending)

        yield call(
            primitive.name,
            *(
                arguments[i][index]
                for i, index in enumerate(indices)
            ),
        )

        for dimension in range(len(indices)):
            neighbor = list(indices)
            neighbor[dimension] += 1

            if neighbor[dimension] >= len(arguments[dimension]):
                continue

            neighbor = tuple(neighbor)

            if neighbor not in seen:
                seen.add(neighbor)

                heappush(
                    pending,
                    (sum(neighbor), neighbor),
                )


def typed_calls(
    registry,
    pools,
    return_types,
    *,
    per_primitive=8,
):
    """Generate calls based on signatures, not primitive names."""

    return interleave_streams(*(
        _primitive_calls(
            primitive,
            pools,
            per_primitive,
        )
        for primitive in registry.primitives
        if primitive.return_type in return_types
    ))


def build_expression_pools(engine):
    """Construct bounded pools of applicable typed expressions."""

    pools = defaultdict(list)
    seen = defaultdict(set)

    seed_limit = 16
    expansion_limit = 8

    def add(expression, symbolic_type, limit):
        if (
            expression in seen[symbolic_type]
            or len(pools[symbolic_type]) >= limit
            or not within_bounds(expression, engine.config)
        ):
            return False

        values = engine._values(
            expression,
            symbolic_type,
        )

        if values is None:
            return False

        seen[symbolic_type].add(expression)
        pools[symbolic_type].append(expression)

        return True

    add(GRID, T.GRID, seed_limit)

    entries = (
        (T.GRID, engine.grid_entries),
        (T.REGION, engine.regions),
        (T.COLOR, engine.color_entries),
        (T.INTEGER, engine.integer_entries),
    )

    # Preserve alternative expressions rather than collapsing
    # expressions with equal observed values.
    for symbolic_type, family in entries:
        expressions = tuple(
            expression
            for expression, _ in family
        )

        for expression in _argument_choices(
            expressions,
            limit=seed_limit,
        ):
            add(expression, symbolic_type, seed_limit)

    # Extract reusable, closed subexpressions from existing
    # knowledge, including positions, vectors and collections.
    seeds = tuple(
        expression
        for expressions in pools.values()
        for expression in expressions
    )

    for seed in seeds:
        for expression in walk(seed):
            try:
                symbolic_type = validate_expression(
                    expression,
                    engine.registry,
                    {"grid": T.GRID},
                )
            except ValidationError:
                # A locally scoped expression is not closed.
                continue

            add(expression, symbolic_type, seed_limit)

    # Expand the intermediate vocabulary through two bounded
    # type-directed composition rounds.
    return_types = {
        primitive.return_type
        for primitive in engine.registry.primitives
        if primitive.return_type is not T.GRID
    }

    total_trials = engine.config.max_generalization_pool_trials

    for round_index in range(2):
        snapshot = {
            symbolic_type: tuple(expressions)
            for symbolic_type, expressions in pools.items()
        }

        rounds_budget = (
            total_trials // 2
            if round_index == 0
            else total_trials - total_trials // 2
        )

        candidates = typed_calls(
            engine.registry,
            snapshot,
            return_types,
            per_primitive=6,
        )

        for expression in islice(candidates, rounds_budget):
            symbolic_type = engine.registry.get(
                expression.name
            ).return_type

            add(
                expression,
                symbolic_type,
                seed_limit + expansion_limit,
            )

    return {
        symbolic_type: tuple(expressions)
        for symbolic_type, expressions in pools.items()
    }


def composition_stream(engine, pools):
    """Construct grid-producing hypotheses from typed pools."""

    candidates = typed_calls(
        engine.registry,
        pools,
        {T.GRID},
        per_primitive=12,
    )

    for expression in islice(
        candidates,
        engine.config.max_generalized_compositions,
    ):
        if within_bounds(expression, engine.config):
            yield expression