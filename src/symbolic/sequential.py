"""Sequential symbolic reasoning under a shared search budget."""

from dataclasses import dataclass

from ..primitives import build_registry

from .composition import (
    build_expression_pools,
    within_bounds,
)

from .context import ExecutionContext
from .expressions import format_expression

from .failure_evidence import evaluate_evidence

from .revision import revision_proposals
from .revision_memory import RevisionMemory

from .synthesis import (
    SynthesisConfig,
    SymbolicSynthesizer,
)

from .synthesis_grammar import expression_key
from .types import SymbolicType as T, normalize_value


REVISION_MODES = frozenset({
    "sequential",
    "unguided",
    "contradiction",
    "partial",
    "full",
})


@dataclass(frozen=True, slots=True)
class RevisionConfig:
    """Independent bounds on revision and memory."""

    mode: str = "full"
    persistent_memory: bool = True

    memory_capacity: int = 64
    max_revision_sources: int = 16
    max_revision_depth: int = 2
    max_revision_rounds: int = 2

    near_miss_threshold: float = 0.10
    revision_fraction: float = 0.50

    revision_first_on_exhaustion: bool = False

    constrained_revision: bool = False

    def __post_init__(self):
        if self.mode not in REVISION_MODES:
            raise ValueError(
                f"Unknown revision mode: {self.mode}"
            )

        if type(self.persistent_memory) is not bool:
            raise ValueError(
                "persistent_memory must be Boolean"
            )

        if type(self.revision_first_on_exhaustion) is not bool:
            raise ValueError(
                "revision_first_on_exhaustion must be Boolean"
            )

        if type(self.constrained_revision) is not bool:
            raise ValueError(
                "constrained_revision must be Boolean"
            )

        if self.constrained_revision and self.mode != "partial":
            raise ValueError(
                "Constrained revision currently requires partial mode"
            )

        for value in (
            self.memory_capacity,
            self.max_revision_sources,
            self.max_revision_depth,
            self.max_revision_rounds,
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "Revision bounds must be positive integers"
                )

        if not 0 <= self.near_miss_threshold <= 1:
            raise ValueError("Invalid near-miss threshold")

        if not 0 < self.revision_fraction < 1:
            raise ValueError(
                "Revision fraction must be between zero and one"
            )


class _OutcomeCache:
    """Memoize actual executions, separately from revision memory.

    Every experimental configuration uses the same evaluation cache.
    Cached information is not used for proposing revisions unless
    explicitly admitted to revision memory.
    """

    def __init__(self, registry):
        self.registry = registry

        self.contexts = []
        self.targets = []

        self.cache = {}

        self.evaluations = 0
        self.hits = 0

    def append(self, example):
        self.contexts.append(
            ExecutionContext.from_grid(example["input"])
        )

        self.targets.append(
            normalize_value(example["output"], T.GRID)
        )

    def outcome(self, expression, index):
        key = (expression, index)

        if key in self.cache:
            self.hits += 1
            return self.cache[key]

        result = evaluate_evidence(
            expression,
            self.contexts[index],
            self.targets[index],
            self.registry,
            index,
        )

        self.cache[key] = result
        self.evaluations += 1

        return result

    def prefix(self, expression):
        return tuple(
            self.outcome(expression, index)
            for index in range(len(self.contexts))
        )


@dataclass(frozen=True, slots=True)
class SequentialResult:
    expressions: tuple
    history: tuple[dict, ...]

    @property
    def candidates_tested(self):
        return sum(
            stage["symbolic_candidates_tested"]
            for stage in self.history
        )


def _consistent(outcomes):
    return bool(outcomes) and all(
        outcome.exact for outcome in outcomes
    )


def sequential_synthesize(
    examples,
    *,
    synthesis_config=None,
    revision_config=None,
    failure_observer=None,
):
    """Reason over observed demonstration prefixes.

    No candidate is evaluated against an unobserved demonstration.

    Complete candidate proposals share one task-level budget.
    Survivor rechecks, cached evaluations and intermediate
    computations are accounted for separately.
    """

    examples = tuple(examples)

    if not examples:
        raise ValueError(
            "Expected at least one demonstration"
        )

    config = (
        synthesis_config
        if synthesis_config is not None
        else SynthesisConfig()
    )

    reasoning = (
        revision_config
        if revision_config is not None
        else RevisionConfig()
    )

    use_memory = reasoning.mode != "sequential"

    registry = build_registry(
        enable_concepts=config.enable_concepts,
    )

    memory = RevisionMemory(
        capacity=reasoning.memory_capacity,
        near_miss_threshold=reasoning.near_miss_threshold,
    )

    cache = _OutcomeCache(registry)

    # Maps active expressions to (parent, revision depth).
    active = {}

    history = []
    observed = []

    total_candidates = 0
    total_stages = len(examples)

    for stage, example in enumerate(examples, start=1):
        observed.append(example)
        cache.append(example)

        previous = active
        active = {}

        evaluation_start = cache.evaluations
        hit_start = cache.hits

        writes_start = memory.writes
        evictions_start = memory.evictions

        newly_contradicted = 0

        if use_memory and not reasoning.persistent_memory:
            memory.clear_records()

        # Refresh persistent knowledge using only the newly
        # available demonstration and cached earlier outcomes.
        refresh_start = cache.evaluations

        if use_memory:
            for record in memory.records():
                memory.remember(
                    record.expression,
                    cache.prefix(record.expression),
                    contradicted=record.contradicted,
                    parent=record.parent,
                    depth=record.depth,
                )

        memory_refresh_evaluations = (
            cache.evaluations - refresh_start
        )

        # Retain valid members of the previous version space.
        recheck_start = cache.evaluations

        for expression, lineage in previous.items():
            outcome = cache.outcome(expression, stage - 1)

            if outcome.exact:
                active[expression] = lineage

            else:
                newly_contradicted += 1

                if use_memory:
                    parent, depth = lineage

                    memory.remember(
                        expression,
                        cache.prefix(expression),
                        contradicted=True,
                        parent=parent,
                        depth=depth,
                    )

        survivor_recheck_evaluations = (
            cache.evaluations - recheck_start
        )

        retained_survivors = len(active)

        exhausted = bool(previous) and not active

        # Allocate a cumulative fraction of the task budget.
        # Any unused budget is carried into subsequent stages.
        cumulative_budget = (
            config.max_candidates * stage // total_stages
        )

        stage_budget = max(
            0,
            cumulative_budget - total_candidates,
        )

        if failure_observer is not None and exhausted:
            failure_observer(
                stage=stage,
                examples=tuple(observed),
                records=memory.eligible(
                    reasoning.mode,
                    max_depth=reasoning.max_revision_depth,
                ),
                stage_budget=stage_budget,
            )
        
        tested = 0
        ordinary_tested = 0
        revision_tested = 0

        ordinary_successes = 0
        revision_successes = 0

        substitution_attempts = 0
        composition_attempts = 0

        preservation_numerator = 0
        preservation_denominator = 0

        successful_depth_total = 0
        revision_witnesses = []

        first_recovery_source = None
        recovery_candidates = None

        attempted_sources = set()

        constraint_stats = {}

        engine = None
        ordinary_stream = None
        ordinary_exhausted = False

        # Retained hypotheses need not be proposed again.
        seen = set(active)

        def has_capacity():
            return (
                tested < stage_budget
                and len(active) < config.max_survivors
            )

        def consider(expression, proposal=None):
            nonlocal tested
            nonlocal ordinary_tested
            nonlocal revision_tested
            nonlocal ordinary_successes
            nonlocal revision_successes
            nonlocal substitution_attempts
            nonlocal composition_attempts
            nonlocal preservation_numerator
            nonlocal preservation_denominator
            nonlocal successful_depth_total
            nonlocal first_recovery_source
            nonlocal recovery_candidates

            if not has_capacity():
                return False

            if expression in seen:
                return False

            if not within_bounds(expression, config):
                return False

            if proposal is not None:
                source = proposal.source

                if memory.attempted(
                    source.expression,
                    expression,
                    stage,
                ):
                    return False

            seen.add(expression)
            tested += 1

            outcomes = cache.prefix(expression)

            exact = _consistent(outcomes)

            parent = None
            depth = 0

            if proposal is None:
                ordinary_tested += 1

                if exact:
                    ordinary_successes += 1

            else:
                source = proposal.source

                parent = source.expression
                depth = proposal.depth

                revision_tested += 1
                attempted_sources.add(parent)

                memory.record_attempt(
                    parent,
                    expression,
                    stage,
                )

                if proposal.operator == "substitution":
                    substitution_attempts += 1

                elif proposal.operator == "composition":
                    composition_attempts += 1

                # Check whether the revision preserves evidence
                # that was previously explained by its parent.
                preserved_indices = tuple(
                    outcome.example_index
                    for outcome in source.outcomes
                    if outcome.exact
                )

                preserved_count = sum(
                    outcomes[index].exact
                    for index in preserved_indices
                )

                preservation_denominator += len(
                    preserved_indices
                )

                preservation_numerator += preserved_count

                if exact:
                    revision_successes += 1
                    successful_depth_total += depth

                    revision_witnesses.append({
                        "parent": format_expression(parent),
                        "child": format_expression(expression),
                        "operator": proposal.operator,
                        "depth": depth,
                        "parent_contradicted": (
                            source.contradicted
                        ),
                        "parent_exact_demonstrations": (
                            source.exact_count
                        ),
                        "preserved_demonstrations": (
                            preserved_count
                        ),
                    })

            if exact:
                if exhausted and not active:
                    first_recovery_source = (
                        "ordinary"
                        if proposal is None
                        else "revision"
                    )

                    recovery_candidates = tested

                active[expression] = (parent, depth)

            if use_memory:
                memory.remember(
                    expression,
                    outcomes,
                    parent=parent,
                    depth=depth,
                )

            return True

        def consume_ordinary(limit):
            nonlocal ordinary_exhausted

            if ordinary_stream is None:
                return

            while (
                has_capacity()
                and ordinary_tested < limit
            ):
                try:
                    expression = next(ordinary_stream)

                except StopIteration:
                    ordinary_exhausted = True
                    break

                consider(expression)

        if has_capacity():
            engine = SymbolicSynthesizer(
                observed,
                config=config,
            )

            ordinary_stream = iter(
                engine.prepare_candidates()
            )

            if use_memory:
                revision_budget = int(
                    stage_budget * reasoning.revision_fraction
                )

                ordinary_budget = (
                    stage_budget - revision_budget
                )

                def eligible_sources():
                    return memory.eligible(
                        reasoning.mode,
                        max_depth=reasoning.max_revision_depth,
                    )

                def consume_revisions():
                    """Use the reserved revision budget."""

                    if not has_capacity():
                        return

                    if not eligible_sources():
                        return

                    pools = build_expression_pools(engine)

                    revision_limit = min(
                        revision_budget,
                        stage_budget - tested,
                    )

                    for round_index in range(
                        reasoning.max_revision_rounds
                    ):
                        if (
                            not has_capacity()
                            or revision_tested >= revision_limit
                        ):
                            break

                        remaining = (
                            revision_limit - revision_tested
                        )

                        rounds_remaining = (
                            reasoning.max_revision_rounds
                            - round_index
                        )

                        round_budget = (
                            remaining + rounds_remaining - 1
                        ) // rounds_remaining

                        round_start = revision_tested

                        proposals = revision_proposals(
                            engine,
                            pools,
                            memory,
                            mode=reasoning.mode,
                            max_sources=(
                                reasoning.max_revision_sources
                            ),
                            max_depth=(
                                reasoning.max_revision_depth
                            ),
                            constrained=reasoning.constrained_revision,
                            constraint_stats=constraint_stats,
                        )

                        for proposal in proposals:
                            if (
                                not has_capacity()
                                or (
                                    revision_tested - round_start
                                    >= round_budget
                                )
                            ):
                                break

                            consider(
                                proposal.expression,
                                proposal,
                            )

                        if revision_tested == round_start:
                            break

                revision_first = (
                    reasoning.revision_first_on_exhaustion
                    and exhausted
                    and bool(eligible_sources())
                )

                if revision_first:
                    # V7b: attempt to repair existing knowledge
                    # before searching for new hypotheses.
                    consume_revisions()

                else:
                    # V7a: allow ordinary synthesis to generate
                    # current-prefix evidence before revision.
                    consume_ordinary(ordinary_budget)
                    consume_revisions()

            # Return all remaining capacity to ordinary synthesis.
            # The sequential control reaches this directly.
            consume_ordinary(stage_budget)        

        total_candidates += tested

        recovered = exhausted and bool(active)

        if len(active) >= config.max_survivors:
            stop_reason = "survivor_limit"

        elif tested >= stage_budget:
            stop_reason = "stage_candidate_limit"

        elif ordinary_exhausted:
            stop_reason = "grammar_exhausted"

        else:
            stop_reason = "search_complete"

        evaluations = cache.evaluations - evaluation_start

        intermediate_evaluations = (
            engine.intermediate_evaluations
            if engine is not None
            else 0
        )

        history.append({
            # Existing evaluation interface.
            "examples_seen": stage,
            "evaluated": evaluations,
            "total_survivors": len(active),
            "symbolic_synthesis_triggered": engine is not None,
            "symbolic_candidates_tested": tested,
            "symbolic_example_evaluations": evaluations,
            "symbolic_intermediate_evaluations": (
                intermediate_evaluations
            ),
            "symbolic_stop_reason": stop_reason,
            "symbolic_survivors": len(active),

            # Sequential reasoning.
            "stage_candidate_budget": stage_budget,
            "cumulative_candidates_tested": total_candidates,

            "previous_survivors": len(previous),
            "retained_survivors": retained_survivors,
            "newly_contradicted": newly_contradicted,

            "version_space_exhausted": exhausted,
            "version_space_recovered": recovered,

            "recovery_source": first_recovery_source,
            "recovery_candidates": recovery_candidates,

            "ordinary_candidates_tested": ordinary_tested,
            "ordinary_successes": ordinary_successes,

            # Revision.
            "revision_attempts": revision_tested,
            "revision_successes": revision_successes,

            "revision_substitution_attempts": (
                substitution_attempts
            ),
            "revision_composition_attempts": (
                composition_attempts
            ),

            "revision_sources_used": len(attempted_sources),

            "revision_preserved_examples": (
                preservation_numerator
            ),
            "revision_source_exact_examples": (
                preservation_denominator
            ),

            "revision_successful_depth_total": (
                successful_depth_total
            ),

            "revision_witnesses": revision_witnesses,

            # Memory and computational accounting.
            "revision_memory_size": len(memory),

            "revision_memory_writes": (
                memory.writes - writes_start
            ),
            "revision_memory_evictions": (
                memory.evictions - evictions_start
            ),

            "memory_refresh_evaluations": (
                memory_refresh_evaluations
            ),
            "survivor_recheck_evaluations": (
                survivor_recheck_evaluations
            ),
            "evaluation_cache_hits": (
                cache.hits - hit_start
            ),
            # V7c constraint accounting.
            **constraint_stats,
        })

    return SequentialResult(
        expressions=tuple(sorted(
            active,
            key=expression_key,
        )),
        history=tuple(history),
    )