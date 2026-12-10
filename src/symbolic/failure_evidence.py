"""Structured evidence obtained from unsuccessful hypotheses."""

from collections import Counter
from dataclasses import dataclass
from enum import Enum
import re

import numpy as np

from .interpreter import evaluate, ApplicabilityError
from .types import SymbolicType as T


class FailureKind(str, Enum):
    EXACT = "exact"
    SHAPE = "shape_mismatch"
    PIXEL = "pixel_mismatch"
    APPLICABILITY = "applicability_failure"


@dataclass(frozen=True, slots=True)
class FailureEvidence:
    """Outcome of one hypothesis on one observed demonstration."""

    example_index: int
    kind: FailureKind

    expected_shape: tuple[int, int]
    actual_shape: tuple[int, int] | None = None

    pixel_error: float | None = None
    mismatch_count: int = 0

    missing_foreground: int = 0
    extra_foreground: int = 0

    # Entries contain:
    # (predicted color, expected color, frequency).
    color_confusions: tuple[tuple[int, int, int], ...] = ()

    # Inclusive bounding rectangle of incorrect cells.
    mismatch_bounds: tuple[int, int, int, int] | None = None

    # AST path of an inapplicable operation, when available.
    failure_path: tuple[int, ...] | None = None
    message: str | None = None

    @property
    def exact(self):
        return self.kind is FailureKind.EXACT

    @property
    def severity(self):
        if self.exact:
            return 0.0

        if self.kind is FailureKind.PIXEL:
            return float(self.pixel_error)

        # Shape and applicability failures cannot be compared
        # meaningfully using ordinary pixel disagreement.
        return 1.0


def ast_path(execution_path):
    """Convert interpreter paths to executable AST child indices."""

    if execution_path is None:
        return None

    parts = []

    for component in execution_path.split(".")[1:]:
        if component == "collection":
            parts.append(0)

        elif component.startswith("body["):
            # Runtime collection-member indices are not AST indices.
            parts.append(1)

        else:
            match = re.search(r"\[(\d+)\]$", component)

            if match is None:
                return None

            parts.append(int(match.group(1)))

    return tuple(parts)


def characterize_prediction(
    prediction,
    target,
    example_index,
):
    """Compare an executed hypothesis against observed output."""

    prediction = np.asarray(prediction)
    target = np.asarray(target)

    expected_shape = tuple(map(int, target.shape))
    actual_shape = tuple(map(int, prediction.shape))

    if actual_shape != expected_shape:
        return FailureEvidence(
            example_index=example_index,
            kind=FailureKind.SHAPE,
            expected_shape=expected_shape,
            actual_shape=actual_shape,
        )

    mismatch = prediction != target
    count = int(np.count_nonzero(mismatch))

    if count == 0:
        return FailureEvidence(
            example_index=example_index,
            kind=FailureKind.EXACT,
            expected_shape=expected_shape,
            actual_shape=actual_shape,
            pixel_error=0.0,
        )

    positions = np.argwhere(mismatch)

    top, left = map(int, positions.min(axis=0))
    bottom, right = map(int, positions.max(axis=0))

    confusions = Counter(
        (int(predicted), int(expected))
        for predicted, expected in zip(
            prediction[mismatch],
            target[mismatch],
        )
    )

    return FailureEvidence(
        example_index=example_index,
        kind=FailureKind.PIXEL,
        expected_shape=expected_shape,
        actual_shape=actual_shape,
        pixel_error=count / target.size,
        mismatch_count=count,
        missing_foreground=int(np.count_nonzero(
            (prediction == 0) & (target != 0)
        )),
        extra_foreground=int(np.count_nonzero(
            (prediction != 0) & (target == 0)
        )),
        color_confusions=tuple(
            (predicted, expected, frequency)
            for (predicted, expected), frequency
            in sorted(confusions.items())
        ),
        mismatch_bounds=(top, left, bottom, right),
    )


def evaluate_evidence(
    expression,
    context,
    target,
    registry,
    example_index,
):
    """Execute a hypothesis and preserve its evaluation outcome."""

    try:
        prediction = evaluate(
            expression,
            context,
            registry,
            expected_type=T.GRID,
        )

    except ApplicabilityError as exc:
        return FailureEvidence(
            example_index=example_index,
            kind=FailureKind.APPLICABILITY,
            expected_shape=tuple(map(int, target.shape)),
            failure_path=ast_path(
                getattr(exc, "path", None)
            ),
            message=str(exc),
        )

    return characterize_prediction(
        prediction,
        target,
        example_index,
    )