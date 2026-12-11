"""Typed structural generalization of symbolic hypotheses."""

from collections import deque
from dataclasses import replace

from .composition import (
    build_expression_pools,
    composition_stream,
    interleave_streams,
)
from .expressions import (
    Call,
    CollectionQuery,
    Literal,
    Variable,
    walk,
)
from .synthesis_grammar import (
    call,
    expression_size,
    expression_depth,
    unique_expressions,
)
from .types import SymbolicType as T
from .validation import (
    validate_expression,
    is_well_typed,
)


def expression_locations(expression, scope=None, path=()):
    """Enumerate executable subexpressions and their lexical scopes."""

    if scope is None:
        scope = {"grid": T.GRID}

    yield path, expression, scope

    if isinstance(expression, Call):
        for index, argument in enumerate(expression.arguments):
            yield from expression_locations(
                argument,
                scope,
                path + (index,),
            )

    elif isinstance(expression, CollectionQuery):
        yield from expression_locations(
            expression.collection,
            scope,
            path + (0,),
        )

        body_scope = {
            **scope,
            expression.variable.name:
                expression.variable.symbolic_type,
        }

        yield from expression_locations(
            expression.body,
            body_scope,
            path + (1,),
        )


def replace_subexpression(expression, path, replacement):
    """Replace one AST occurrence without mutating the original."""

    if not path:
        return replacement

    index, *remaining = path
    remaining = tuple(remaining)

    if isinstance(expression, Call):
        arguments = list(expression.arguments)

        arguments[index] = replace_subexpression(
            arguments[index],
            remaining,
            replacement,
        )

        return replace(
            expression,
            arguments=tuple(arguments),
        )

    if isinstance(expression, CollectionQuery):
        if index == 0:
            return replace(
                expression,
                collection=replace_subexpression(
                    expression.collection,
                    remaining,
                    replacement,
                ),
            )

        if index == 1:
            return replace(
                expression,
                body=replace_subexpression(
                    expression.body,
                    remaining,
                    replacement,
                ),
            )

    raise ValueError(
        f"Invalid expression path: {path}"
    )


def _depends_on_input(expression):
    return any(
        isinstance(node, Variable)
        for node in walk(expression)
    )


def _primitive_alternatives(expression, registry):
    """Find primitives with exactly compatible signatures."""

    if not isinstance(expression, Call):
        return

    original = registry.get(expression.name)

    for primitive in registry.by_return_type(
        original.return_type
    ):
        if (
            primitive.name != original.name
            and primitive.input_types == original.input_types
        ):
            yield call(
                primitive.name,
                *expression.arguments,
            )


def _local_alternatives(symbolic_type, scope, registry):
    """Construct expressions using locally bound variables."""

    for name, variable_type in scope.items():
        if name == "grid":
            continue

        variable = Variable(name, variable_type)

        if variable_type is symbolic_type:
            yield variable

        for primitive in registry.by_return_type(
            symbolic_type
        ):
            if primitive.input_types == (variable_type,):
                yield call(
                    primitive.name,
                    variable,
                )


def _literal_alternatives(
    original,
    alternatives,
    observed_values,
):
    """Prioritize dynamic explanations matching observed literals."""

    matched = []
    dynamic = []
    remaining = []

    for alternative in alternatives:
        if alternative == original:
            continue

        if not _depends_on_input(alternative):
            remaining.append(alternative)
            continue

        values = (
            observed_values(
                alternative,
                original.symbolic_type,
            )
            if observed_values is not None
            else None
        )

        if (
            values is not None
            and all(
                value == original.value
                for value in values
            )
        ):
            matched.append(alternative)
        else:
            dynamic.append(alternative)

    yield from matched
    yield from dynamic
    yield from remaining


def _replacement_options(
    original,
    symbolic_type,
    scope,
    registry,
    pools,
    observed_values,
    *,
    root=False,
):
    alternatives = (
        ()
        if root
        else pools.get(symbolic_type, ())
    )

    if len(scope) > 1:
        # Do not introduce new nested collection queries inside
        # existing scoped bodies during this iteration.
        alternatives = tuple(
            expression
            for expression in alternatives
            if not any(
                isinstance(node, CollectionQuery)
                for node in walk(expression)
            )
        )

    primitive_options = _primitive_alternatives(
        original,
        registry,
    )

    local_options = _local_alternatives(
        symbolic_type,
        scope,
        registry,
    )

    if isinstance(original, Literal):
        yield from interleave_streams(
            _literal_alternatives(
                original,
                alternatives,
                observed_values,
            ),
            local_options,
        )

    else:
        yield from interleave_streams(
            primitive_options,
            alternatives,
            local_options,
        )


def generalize_expression(
    expression,
    registry,
    pools,
    *,
    observed_values=None,
    max_variants=4,
    max_trials=48,
    max_nodes=64,
    max_depth=16,
    location_key=None,
    replacement_key=None,
    replacement_filter=None,
):
    """Produce bounded, type-preserving subtree revisions.

    Optional ranking functions allow evidence-guided ordering
    without changing the underlying modification operators.
    """

    locations = [
        (path, original, scope)
        for path, original, scope
        in expression_locations(expression)
        if not isinstance(original, Variable)
    ]

    if location_key is None:
        locations.sort(
            key=lambda entry: (
                not isinstance(entry[1], Literal),
                not bool(entry[0]),
                len(entry[0]),
                entry[0],
            )
        )

    else:
        locations.sort(key=location_key)

    def alternatives_at(path, original, scope):
        symbolic_type = validate_expression(
            original,
            registry,
            scope,
        )

        options = _replacement_options(
            original,
            symbolic_type,
            scope,
            registry,
            pools,
            observed_values,
            root=not path,
        )

        if replacement_key is not None:
            options = sorted(
                options,
                key=lambda alternative: replacement_key(
                    path,
                    original,
                    symbolic_type,
                    alternative,
                ),
            )
            
        for alternative in options:
            if alternative == original:
                continue

            if (
                replacement_filter is not None
                and not replacement_filter(
                    path,
                    original,
                    symbolic_type,
                    alternative,
                )
            ):
                continue

            yield replace_subexpression(
                expression,
                path,
                alternative,
            )

    candidates = interleave_streams(*(
        alternatives_at(path, original, scope)
        for path, original, scope in locations
    ))

    seen = {expression}

    trials = 0
    produced = 0

    for candidate in candidates:
        trials += 1

        if trials > max_trials:
            break

        if candidate in seen:
            continue

        seen.add(candidate)

        if (
            expression_size(candidate) > max_nodes
            or expression_depth(candidate) > max_depth
        ):
            continue

        if not is_well_typed(
            candidate,
            registry,
            {"grid": T.GRID},
            expected_type=T.GRID,
        ):
            continue

        yield candidate
        produced += 1

        if produced >= max_variants:
            break


def generalized_candidate_stream(engine, base_stream):
    """Interleave original productions with bounded generalizations."""

    pools = build_expression_pools(engine)

    compositions = iter(
        composition_stream(engine, pools)
    )

    pending = deque()

    seeds = 0
    substitutions = 0
    composition_finished = False

    config = engine.config

    def next_substitution():
        while pending:
            stream = pending.popleft()

            try:
                expression = next(stream)
            except StopIteration:
                continue

            pending.append(stream)
            return expression

        return None

    for expression in unique_expressions(base_stream):
        # Preserve access to the original synthesis grammar.
        yield expression

        if (seeds < config.max_generalization_seeds and substitutions < config.max_generalized_substitutions):
            pending.append(iter(generalize_expression(
                expression,
                engine.registry,
                pools,
                observed_values=engine._values,
                max_variants=4,
                max_trials=48,
                max_nodes=config.max_nodes,
                max_depth=config.max_depth,
            )))

            seeds += 1

        if substitutions < config.max_generalized_substitutions:
            alternative = next_substitution()

            if alternative is not None:
                substitutions += 1
                yield alternative

        if not composition_finished:
            try:
                yield next(compositions)
            except StopIteration:
                composition_finished = True

    while substitutions < config.max_generalized_substitutions:
        alternative = next_substitution()

        if alternative is None:
            break

        substitutions += 1
        yield alternative

    if not composition_finished:
        yield from compositions