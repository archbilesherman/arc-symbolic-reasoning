"""Bounded, task-local knowledge acquired from failed hypotheses."""

from dataclasses import dataclass

from .expressions import Expression
from .failure_evidence import FailureEvidence, FailureKind
from .synthesis_grammar import expression_key


@dataclass(frozen=True, slots=True)
class RememberedFailure:
    """A failed hypothesis and its accumulated evidence."""

    expression: Expression
    outcomes: tuple[FailureEvidence, ...]

    contradicted: bool = False
    parent: Expression | None = None
    depth: int = 0

    @property
    def exact_count(self):
        return sum(outcome.exact for outcome in self.outcomes)

    @property
    def consistent(self):
        return bool(self.outcomes) and (
            self.exact_count == len(self.outcomes)
        )

    @property
    def partial(self):
        return 0 < self.exact_count < len(self.outcomes)

    @property
    def exact_fraction(self):
        return self.exact_count / max(1, len(self.outcomes))

    @property
    def mean_severity(self):
        return sum(
            outcome.severity
            for outcome in self.outcomes
        ) / max(1, len(self.outcomes))

    @property
    def failures(self):
        return tuple(
            outcome
            for outcome in self.outcomes
            if not outcome.exact
        )

    def near_miss(self, threshold=0.10):
        return (
            bool(self.outcomes)
            and not self.consistent
            and all(
                outcome.kind in (
                    FailureKind.EXACT,
                    FailureKind.PIXEL,
                )
                for outcome in self.outcomes
            )
            and self.mean_severity <= threshold
        )


def memory_key(record):
    """Prefer historically useful, structurally simple hypotheses."""

    return (
        not record.contradicted,
        not record.partial,
        -record.exact_fraction,
        record.mean_severity,
        record.depth,
        expression_key(record.expression),
    )


class RevisionMemory:
    """Maintain bounded failure knowledge within one ARC task."""

    def __init__(
        self,
        capacity=64,
        near_miss_threshold=0.10,
    ):
        if capacity < 1:
            raise ValueError("Memory capacity must be positive")

        if not 0 <= near_miss_threshold <= 1:
            raise ValueError("Invalid near-miss threshold")

        self.capacity = capacity
        self.near_miss_threshold = near_miss_threshold

        self._records = {}

        # Only actual revision attempts are recorded here.
        self._attempts = set()

        self.evictions = 0
        self.writes = 0

    def __len__(self):
        return len(self._records)

    def records(self):
        return tuple(sorted(
            self._records.values(),
            key=memory_key,
        ))

    def get(self, expression):
        return self._records.get(expression)

    def clear_records(self):
        """Discard failure knowledge for the stateless control."""

        self._records.clear()
        self._attempts.clear()

    def remember(
        self,
        expression,
        outcomes,
        *,
        contradicted=False,
        parent=None,
        depth=0,
    ):
        outcomes = tuple(outcomes)

        if not outcomes:
            raise ValueError("Expected observed outcomes")

        if tuple(
            outcome.example_index
            for outcome in outcomes
        ) != tuple(range(len(outcomes))):
            raise ValueError("Expected a complete observed prefix")

        previous = self._records.get(expression)

        if previous is not None:
            if len(outcomes) < len(previous.outcomes):
                raise ValueError("Cannot replace newer evidence")

            contradicted = (
                contradicted or previous.contradicted
            )

            if previous.depth <= depth:
                depth = previous.depth
                parent = previous.parent

        record = RememberedFailure(
            expression=expression,
            outcomes=outcomes,
            contradicted=contradicted,
            parent=parent,
            depth=depth,
        )

        useful = (
            not record.consistent
            and (
                record.contradicted
                or record.partial
                or record.near_miss(
                    self.near_miss_threshold
                )
            )
        )

        if not useful:
            self._records.pop(expression, None)
            return

        self._records[expression] = record
        self.writes += 1

        if len(self._records) > self.capacity:
            worst = max(
                self._records.values(),
                key=memory_key,
            )

            del self._records[worst.expression]
            self.evictions += 1

    def eligible(
        self,
        mode,
        *,
        max_depth=2,
    ):
        """Select failure sources for an experimental configuration."""

        selected = []

        for record in self.records():
            if record.depth >= max_depth:
                continue

            if mode == "contradiction":
                allowed = record.contradicted

            elif mode == "partial":
                allowed = (
                    record.contradicted or record.partial
                )

            elif mode in ("full", "unguided"):
                allowed = (
                    record.contradicted
                    or record.partial
                    or record.near_miss(
                        self.near_miss_threshold
                    )
                )

            else:
                allowed = False

            if allowed:
                selected.append(record)

        return tuple(selected)

    def attempted(self, parent, child, stage):
        return (parent, child, stage) in self._attempts

    def record_attempt(self, parent, child, stage):
        self._attempts.add((parent, child, stage))