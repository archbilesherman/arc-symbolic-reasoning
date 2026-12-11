"""Failure-guided structural revision and anchored composition."""

from collections import Counter
from dataclasses import dataclass
from itertools import islice

from .composition import (
    interleave_streams,
    typed_calls,
    within_bounds,
)

from .expressions import Call, Expression, Literal
from .failure_evidence import FailureKind

from .generalization import (
    expression_locations,
    generalize_expression,
)

from .revision_memory import RememberedFailure
from .synthesis_grammar import expression_key
from .types import SymbolicType as T
from .revision_constraints import RevisionConstraints

from .validation import (
    validate_expression,
    is_well_typed,
)


SPATIAL_TYPES = frozenset({
    T.REGION,
    T.POSITION,
    T.VECTOR,
    T.OBJECT,
    T.OBJECT_SET,
    T.MULTICOLOR_OBJECT,
    T.MULTICOLOR_OBJECT_SET,
    T.OBJECT_GROUPS,
    T.MULTICOLOR_OBJECT_GROUPS,
})


@dataclass(frozen=True, slots=True)
class RevisionProposal:
    expression: Expression
    source: RememberedFailure
    operator: str

    @property
    def depth(self):
        return self.source.depth + 1


def _is_prefix(prefix, path):
    return path[:len(prefix)] == prefix


def _location_ranker(record, registry):
    """Construct a soft ranking of potentially responsible AST nodes."""

    failures = record.failures

    localized = tuple(
        outcome.failure_path
        for outcome in failures
        if outcome.kind is FailureKind.APPLICABILITY
        and outcome.failure_path is not None
    )

    shape_failure = any(
        outcome.kind is FailureKind.SHAPE
        for outcome in failures
    )

    spatial_failure = any(
        outcome.missing_foreground
        or outcome.extra_foreground
        for outcome in failures
    )

    locations = {
        path: validate_expression(
            node,
            registry,
            scope,
        )
        for path, node, scope
        in expression_locations(record.expression)
    }

    def rank(entry):
        path, node, _ = entry
        symbolic_type = locations[path]

        # Prioritize the operation that could not execute,
        # followed by its arguments and surrounding computation.
        localization_score = 0

        if localized:
            distances = []

            for failed_path in localized:
                if path == failed_path:
                    distances.append(0)

                elif _is_prefix(failed_path, path):
                    distances.append(1)

                elif _is_prefix(path, failed_path):
                    distances.append(2)

                else:
                    distances.append(3)

            localization_score = min(distances)

        spatial_ancestor = any(
            locations.get(path[:length]) in SPATIAL_TYPES
            for length in range(1, len(path))
        )

        semantic_score = 1

        if shape_failure:
            if symbolic_type in SPATIAL_TYPES:
                semantic_score = 0

            elif symbolic_type is T.INTEGER:
                semantic_score = 0

            elif (
                symbolic_type is T.COLOR
                and spatial_ancestor
            ):
                # Color can determine which region is selected.
                semantic_score = 0

            elif symbolic_type is T.GRID:
                semantic_score = 1

            else:
                semantic_score = 2

        elif spatial_failure:
            if symbolic_type in SPATIAL_TYPES:
                semantic_score = 0

            elif symbolic_type is T.COLOR:
                semantic_score = 1

            else:
                semantic_score = 2

        else:
            # Equal dimensions with primarily color disagreement.
            semantic_score = (
                0 if symbolic_type is T.COLOR else 1
            )

        return (
            localization_score,
            semantic_score,
            not bool(path),
            not isinstance(node, Literal),
            len(path),
            path,
        )

    return rank


def _replacement_ranker(record):
    """Use observed discrepancies to prioritize replacement values."""

    target_colors = Counter()
    target_dimensions = Counter()

    for outcome in record.failures:
        for _, expected, frequency in outcome.color_confusions:
            target_colors[expected] += frequency

        if outcome.kind is FailureKind.SHAPE:
            target_dimensions.update(
                outcome.expected_shape
            )

    def rank(path, original, symbolic_type, alternative):
        # Preserve the default ordering for cases where
        # failure evidence supplies no useful preference.
        if not isinstance(alternative, Literal):
            return (0, 0)

        if symbolic_type is T.COLOR and target_colors:
            return (
                0,
                -target_colors[alternative.value],
            )

        if symbolic_type is T.INTEGER and target_dimensions:
            return (
                0,
                -target_dimensions[alternative.value],
            )

        return (0, 0)

    return rank


def _preserved_values(engine, record):
    """Retrieve values on demonstrations explained by the parent."""

    indices = tuple(
        outcome.example_index
        for outcome in record.outcomes
        if outcome.exact
    )

    def observed_values(expression, symbolic_type):
        values = engine._values(
            expression,
            symbolic_type,
        )

        if values is None:
            return None

        if not indices:
            return values

        return tuple(
            values[index]
            for index in indices
        )

    return observed_values


def _composition_rank(expression, record, registry):
    """Prioritize operations whose argument types match the failure."""

    primitive = registry.get(expression.name)

    types = set(primitive.input_types)

    shape_failure = any(
        outcome.kind is FailureKind.SHAPE
        for outcome in record.failures
    )

    spatial_failure = any(
        outcome.missing_foreground
        or outcome.extra_foreground
        for outcome in record.failures
    )

    if shape_failure:
        relevant = bool(
            types & (SPATIAL_TYPES | {T.INTEGER})
        )

    elif spatial_failure:
        relevant = bool(types & SPATIAL_TYPES)

    else:
        relevant = T.COLOR in types

    return (
        not relevant,
        expression_key(expression),
    )


def anchored_compositions(
    engine,
    pools,
    record,
    *,
    guided=True,
    max_variants=8,
):
    """Construct transformations around a failed grid expression.

    Unlike arbitrary composition, the existing hypothesis must
    remain an immediate argument of the new expression.
    """

    anchored_pools = {
        **pools,
        T.GRID: (record.expression,),
    }

    candidates = []

    for expression in islice(
        typed_calls(
            engine.registry,
            anchored_pools,
            {T.GRID},
            per_primitive=6,
        ),
        96,
    ):
        if not isinstance(expression, Call):
            continue

        if record.expression not in expression.arguments:
            continue

        if not within_bounds(expression, engine.config):
            continue

        if not is_well_typed(
            expression,
            engine.registry,
            {"grid": T.GRID},
            expected_type=T.GRID,
        ):
            continue

        candidates.append(expression)

    candidates = list(dict.fromkeys(candidates))

    if guided:
        candidates.sort(
            key=lambda expression: _composition_rank(
                expression,
                record,
                engine.registry,
            )
        )

    yield from candidates[:max_variants]


def _source_proposals(
    engine,
    pools,
    record,
    *,
    guided,
    allow_composition,
    constrained=False,
    constraint_stats=None,
):
    """Generate bounded modifications of one remembered hypothesis."""

    options = {}

    if guided:
        options = {
            "location_key": _location_ranker(
                record,
                engine.registry,
            ),
            "replacement_key": _replacement_ranker(record),
        }

    if constrained:
        constraints = RevisionConstraints(
            engine,
            record,
            stats=constraint_stats,
        )

        options["replacement_filter"] = constraints.allows

    observed_values = (
        _preserved_values(engine, record)
        if guided
        else engine._values
    )

    substitutions = (
        RevisionProposal(
            expression=expression,
            source=record,
            operator="substitution",
        )
        for expression in generalize_expression(
            record.expression,
            engine.registry,
            pools,
            observed_values=observed_values,
            max_variants=16,
            max_trials=64,
            max_nodes=engine.config.max_nodes,
            max_depth=engine.config.max_depth,
            **options,
        )
    )

    if not allow_composition:
        yield from substitutions
        return

    compositions = (
        RevisionProposal(
            expression=expression,
            source=record,
            operator="composition",
        )
        for expression in anchored_compositions(
            engine,
            pools,
            record,
            guided=guided,
        )
    )

    yield from interleave_streams(
        substitutions,
        compositions,
    )


def revision_proposals(
    engine,
    pools,
    memory,
    *,
    mode,
    max_sources=16,
    max_depth=2,
    constrained=False,
    constraint_stats=None,
):
    """Interleave revisions from eligible remembered hypotheses."""

    guided = mode != "unguided"

    allow_composition = mode in (
        "full",
        "unguided",
    )

    sources = memory.eligible(
        mode,
        max_depth=max_depth,
    )[:max_sources]

    yield from interleave_streams(*(
        _source_proposals(
            engine,
            pools,
            record,
            guided=guided,
            allow_composition=allow_composition,
            constrained=constrained,
            constraint_stats=constraint_stats,
        )
        for record in sources
    ))