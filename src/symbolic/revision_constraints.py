"""Sound local constraints for failure-guided substitution."""

from .expressions import Call
from .failure_evidence import FailureKind
from .generalization import (
    expression_locations,
    replace_subexpression,
)
from .types import SymbolicType as T
from .validation import validate_expression


DIMENSIONAL_OPERATORS = {
    "solid_grid",
    "crop_region",
    "crop_selected_region",
    "scale_grid",
    "tile_grid",
}


def is_prefix(prefix, path):
    return path[:len(prefix)] == prefix


def region_dimensions(region):
    if not region:
        return None

    rows, cols = zip(*region)

    return (
        max(rows) - min(rows) + 1,
        max(cols) - min(cols) + 1,
    )


class RevisionConstraints:
    """Necessary conditions for a successful single substitution."""

    def __init__(self, engine, record, *, stats=None):
        self.engine = engine
        self.record = record
        self.parent = record.expression

        self.locations = {
            path: (node, scope)
            for path, node, scope
            in expression_locations(self.parent)
        }

        self.expected_shapes = tuple(
            outcome.expected_shape
            for outcome in record.outcomes
        )

        self.localized_failures = tuple(
            outcome.failure_path
            for outcome in record.failures
            if (
                outcome.kind is FailureKind.APPLICABILITY
                and outcome.failure_path
                and self.eager_closed_path(outcome.failure_path)
            )
        )

        self.check_dimensions = (
            isinstance(self.parent, Call)
            and self.parent.name in DIMENSIONAL_OPERATORS
            and any(
                outcome.kind in (
                    FailureKind.SHAPE,
                    FailureKind.APPLICABILITY,
                )
                for outcome in record.failures
            )
        )

        self.stats = stats if stats is not None else {}

        for key in (
            "constraint_checks",
            "constraint_rejections",
            "applicability_rejections",
            "dimensional_rejections",
            "constraint_intermediate_evaluations",
        ):
            self.stats.setdefault(key, 0)

    def eager_closed_path(self, path):
        """Exclude paths inside conditionally executed query bodies."""

        if path not in self.locations:
            return False

        return all(
            isinstance(
                self.locations[path[:length]][0],
                Call,
            )
            for length in range(len(path))
        )

    def values(self, expression, symbolic_type):
        """Reuse the existing intermediate evaluation cache."""

        before = self.engine.intermediate_evaluations

        result = self.engine._values(
            expression,
            symbolic_type,
        )

        self.stats["constraint_intermediate_evaluations"] += (
            self.engine.intermediate_evaluations - before
        )

        return result

    def applicable(self, path, replacement):
        """Reject edits that leave a mandatory failure unresolved."""

        for failure_path in self.localized_failures:

            if is_prefix(path, failure_path):
                # Replacing the failed subtree or an ancestor
                # can remove the original failure entirely.
                check_expression = replacement

            elif is_prefix(failure_path, path):
                failed_node = self.locations[failure_path][0]

                check_expression = replace_subexpression(
                    failed_node,
                    path[len(failure_path):],
                    replacement,
                )

            else:
                # An unrelated edit cannot change this eagerly
                # executed, closed subtree.
                return False

            symbolic_type = validate_expression(
                check_expression,
                self.engine.registry,
                {"grid": T.GRID},
            )

            if self.values(
                check_expression,
                symbolic_type,
            ) is None:
                return False

        return True

    def dimensions_compatible(self, path, replacement):
        """Check output dimensions without executing the root."""

        name = self.parent.name

        arguments = list(self.parent.arguments)

        index = path[0]

        arguments[index] = replace_subexpression(
            arguments[index],
            path[1:],
            replacement,
        )

        if name == "solid_grid":
            heights = self.values(arguments[0], T.INTEGER)
            widths = self.values(arguments[1], T.INTEGER)

            if heights is None or widths is None:
                return False

            return (
                tuple(zip(heights, widths))
                == self.expected_shapes
            )

        if name in ("crop_region", "crop_selected_region"):
            regions = self.values(arguments[1], T.REGION)

            if regions is None:
                return False

            return (
                tuple(
                    region_dimensions(region)
                    for region in regions
                )
                == self.expected_shapes
            )

        if name in ("scale_grid", "tile_grid"):
            grids = self.values(arguments[0], T.GRID)
            rows = self.values(arguments[1], T.INTEGER)
            cols = self.values(arguments[2], T.INTEGER)

            if grids is None or rows is None or cols is None:
                return False

            if any(
                row < 1 or col < 1
                for row, col in zip(rows, cols)
            ):
                return False

            shapes = tuple(
                (
                    grid.shape[0] * row,
                    grid.shape[1] * col,
                )
                for grid, row, col
                in zip(grids, rows, cols)
            )

            return shapes == self.expected_shapes

        return True

    def allows(
        self,
        path,
        original,
        symbolic_type,
        replacement,
    ):
        """Determine whether a substitution satisfies known constraints."""

        # Root substitutions can change the operation itself.
        # Do not impose the old operation's semantics on them.
        if not path:
            return True

        self.stats["constraint_checks"] += 1

        if not self.applicable(path, replacement):
            self.stats["constraint_rejections"] += 1
            self.stats["applicability_rejections"] += 1
            return False

        if (
            self.check_dimensions
            and not self.dimensions_compatible(
                path,
                replacement,
            )
        ):
            self.stats["constraint_rejections"] += 1
            self.stats["dimensional_rejections"] += 1
            return False

        return True