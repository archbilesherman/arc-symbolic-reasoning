"""Evidence-guided symbolic synthesis over observed ARC demonstrations."""

from collections import Counter, deque
from dataclasses import dataclass, fields
from itertools import chain, product
from typing import Any

import numpy as np

from ..pixels import GEOMETRIC_OPS

from .types import SymbolicType, normalize_value
from .expressions import Expression, Call, position, vector
from .context import ExecutionContext
from .interpreter import evaluate, ApplicabilityError
from ..primitives import build_registry
from .extended_grammar import (
    extended_regions,
    composition_candidates,
    extend_concept_pools,
    concept_position_candidates,
)

from .generalization import generalized_candidate_stream

from .synthesis_grammar import (
    GRID,
    call,
    expression_size,
    expression_depth,
    expression_key,
    bounded_expressions,
    unique_expressions,
    base_region_expressions,
    region_expressions,
    color_expressions,
    integer_expressions,
    grid_expressions,
)


T = SymbolicType

Entry = tuple[Expression, tuple[Any, ...]]


@dataclass(frozen=True, slots=True)
class SynthesisConfig:
    """Explicit bounds on the initial synthesis search."""

    max_candidates: int = 800
    max_survivors: int = 32
    max_nodes: int = 64
    max_depth: int = 16

    max_regions: int = 112
    max_colors: int = 40
    max_integers: int = 64
    max_grids: int = 48

    max_motion_sources: int = 20
    max_motion_anchors: int = 20
    max_equivalent_motion_regions: int = 2

    enable_extensions: bool = True
    max_extended_regions: int = 64
    max_relational_objects: int = 16
    max_composition_prefix_trials: int = 48
    max_composition_prefixes: int = 10
    max_composition_trials: int = 320

    # V6c primitive vocabulary.
    enable_concepts: bool = False

    # Generalized symbolic construction.
    enable_generalization: bool = False

    max_generalization_pool_trials: int = 256
    max_generalized_compositions: int = 128
    max_generalized_substitutions: int = 128
    max_generalization_seeds: int = 64

    def __post_init__(self):
        boolean_fields = {
            "enable_extensions",
            "enable_concepts",
            "enable_generalization",
        }

        for field in fields(self):
            value = getattr(self, field.name)

            if field.name in boolean_fields:
                if type(value) is not bool:
                    raise ValueError(
                        f"{field.name} must be Boolean"
                    )

                continue

            if type(value) is not int or value < 1:
                raise ValueError(
                    f"{field.name} must be a positive integer"
                )


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    """Exactly consistent expressions and bounded search statistics."""

    expressions: tuple[Expression, ...]
    candidates_tested: int
    example_evaluations: int
    intermediate_evaluations: int
    stop_reason: str


@dataclass(frozen=True, slots=True)
class ExampleEvidence:
    """Output evidence available from one observed demonstration."""

    input_grid: np.ndarray
    output_grid: np.ndarray
    same_shape: bool
    changed: frozenset
    removed: frozenset
    added: frozenset

    @classmethod
    def from_grids(cls, input_grid, output_grid):
        same_shape = input_grid.shape == output_grid.shape

        changed = frozenset()
        removed = frozenset()
        added = frozenset()

        if same_shape:
            changed = frozenset(
                (int(row), int(col))
                for row, col in np.argwhere(
                    input_grid != output_grid
                )
            )

            removed = frozenset(
                p for p in changed
                if output_grid[p] == 0
            )

            added = frozenset(
                p for p in changed
                if output_grid[p] != 0
            )

        return cls(
            input_grid=input_grid,
            output_grid=output_grid,
            same_shape=same_shape,
            changed=changed,
            removed=removed,
            added=added,
        )


def _top_left(region):
    rows, cols = zip(*region)
    return min(rows), min(cols)


def _region_dimensions(region):
    rows, cols = zip(*region)

    return (
        max(rows) - min(rows) + 1,
        max(cols) - min(cols) + 1,
    )


def _region_in_shape(region, shape):
    height, width = shape

    return all(
        0 <= row < height and 0 <= col < width
        for row, col in region
    )


def _round_robin(*streams):
    """Interleave candidate families to avoid starving later families."""
    active = deque(iter(stream) for stream in streams)

    while active:
        stream = active.popleft()

        try:
            expression = next(stream)
        except StopIteration:
            continue

        active.append(stream)
        yield expression


class SymbolicSynthesizer:
    """Task-local bounded synthesis engine."""

    def __init__(
        self,
        examples,
        config: SynthesisConfig | None = None,
    ):
        examples = tuple(examples)

        if not examples:
            raise ValueError(
                "Synthesis requires at least one observed demonstration"
            )

        self.config = config if config is not None else SynthesisConfig()
        self.registry = build_registry()

        self.contexts = tuple(
            ExecutionContext.from_grid(example["input"])
            for example in examples
        )

        self.targets = tuple(
            normalize_value(example["output"], T.GRID)
            for example in examples
        )

        self.evidence = tuple(
            ExampleEvidence.from_grids(context.grid, target)
            for context, target in zip(self.contexts, self.targets)
        )

        self.same_shape = all(
            evidence.same_shape
            for evidence in self.evidence
        )

        self.input_colors = tuple(sorted({
            int(value)
            for context in self.contexts
            for value in np.unique(context.grid)
        }))

        self.output_colors = tuple(sorted({
            int(value)
            for target in self.targets
            for value in np.unique(target)
        }))

        self.colors = tuple(sorted(
            set(self.input_colors) | set(self.output_colors)
        ))

        self.intermediate_cache = {}
        self.intermediate_evaluations = 0
        self.example_evaluations = 0

    def _bounded(self, expressions, limit):
        return bounded_expressions(
            expressions,
            limit=limit,
            max_nodes=self.config.max_nodes,
            max_depth=self.config.max_depth,
        )

    def _values(
        self,
        expression: Expression,
        symbolic_type: SymbolicType,
    ):
        """Evaluate a closed expression against all observed inputs."""
        key = (expression, symbolic_type)

        if key in self.intermediate_cache:
            return self.intermediate_cache[key]

        values = []

        for context in self.contexts:
            self.intermediate_evaluations += 1

            try:
                value = evaluate(
                    expression,
                    context,
                    self.registry,
                    expected_type=symbolic_type,
                )
            except ApplicabilityError:
                self.intermediate_cache[key] = None
                return None

            values.append(value)

        result = tuple(values)
        self.intermediate_cache[key] = result

        return result

    def _entries(self, expressions, symbolic_type) -> tuple[Entry, ...]:
        result = []

        for expression in expressions:
            values = self._values(expression, symbolic_type)

            if values is not None:
                result.append((expression, values))

        return tuple(result)

    def _build_pools(self):
        base_regions = self._bounded(
            base_region_expressions(self.input_colors),
            self.config.max_regions,
        )

        regions = self._bounded(
            region_expressions(self.input_colors),
            self.config.max_regions,
        )

        self.regions = self._entries(regions, T.REGION)

        new_regions = (
            extended_regions(self)
            if self.config.enable_extensions
            else ()
        )

        region_colors = (
            call("unique_region_color", GRID, region)
            for region in base_regions[:20]
        )

        colors = self._bounded(
            chain(
                color_expressions(self.colors),
                region_colors,
            ),
            self.config.max_colors,
        )

        self.color_entries = self._entries(colors, T.COLOR)

        observed_integers = tuple(sorted({
            0, 3, 4, 5,
            *(
                dimension
                for evidence in self.evidence
                for grid in (
                    evidence.input_grid,
                    evidence.output_grid,
                )
                for dimension in grid.shape
            ),
        }))

        integers = self._bounded(
            integer_expressions(observed_integers, base_regions),
            self.config.max_integers,
        )

        self.integer_entries = self._entries(
            integers,
            T.INTEGER,
        )

        # Only applicable regions participate in intermediate crops.
        applicable_regions = tuple(
            expression
            for expression, values in self.regions
            if all(values)
        )

        grids = self._bounded(
            grid_expressions(
                applicable_regions,
                GEOMETRIC_OPS,
            ),
            self.config.max_grids,
        )

        self.grid_entries = self._entries(grids, T.GRID)

        if self.config.enable_extensions:
            self.regions += new_regions
            extra_grids = self._bounded(
                (
                    call(op, GRID, region)
                    for region, values in new_regions
                    if all(values)
                    for op in ("crop_selected_region", "crop_region")
                    if call(op, GRID, region) not in grids
                ),
                12,
            )
            self.grid_entries += self._entries(extra_grids, T.GRID)

    def _valid_region(self, values):
        return all(
            _region_in_shape(region, evidence.input_grid.shape)
            for region, evidence in zip(values, self.evidence)
        )

    def _matching_shape(self, grids):
        return all(
            grid.shape == target.shape
            for grid, target in zip(grids, self.targets)
        )

    def _integer_matches(self, required):
        required = tuple(required)

        return tuple(
            expression
            for expression, values in self.integer_entries
            if values == required
        )

    def _color_matches(self, required):
        required = tuple(required)

        return tuple(
            expression
            for expression, values in self.color_entries
            if values == required
        )

    # Geometry and cropping

    def _geometry_candidates(self):
        for expression, values in self.grid_entries:
            if self._matching_shape(values):
                yield expression

        for expression, values in self.grid_entries:
            if expression == GRID:
                continue

            for operation in GEOMETRIC_OPS:
                if operation == "identity":
                    continue

                swaps_axes = operation in (
                    "rotate_90",
                    "rotate_270",
                    "transpose",
                    "anti_transpose",
                )

                shapes = tuple(
                    grid.shape[::-1] if swaps_axes else grid.shape
                    for grid in values
                )

                if all(
                    shape == target.shape
                    for shape, target in zip(shapes, self.targets)
                ):
                    yield call(operation, expression)

    def _crop_candidates(self):
        for expression, values in self.regions:
            if not all(values) or not self._valid_region(values):
                continue

            if not all(
                _region_dimensions(region) == target.shape
                for region, target in zip(values, self.targets)
            ):
                continue

            yield call("crop_selected_region", GRID, expression)
            yield call("crop_region", GRID, expression)

    # Region editing

    def _region_edit_candidates(self):
        if not self.same_shape:
            return

        for expression, values in self.regions:
            if not self._valid_region(values):
                continue

            # Erasing cannot introduce nonzero output cells.
            if all(
                evidence.changed <= region
                and not evidence.added
                for region, evidence in zip(values, self.evidence)
            ):
                yield call("erase_region", GRID, expression)

            # Keeping a region cannot modify cells inside that region.
            if all(
                not (evidence.changed & region)
                and not evidence.added
                for region, evidence in zip(values, self.evidence)
            ):
                yield call("keep_region", GRID, expression)

            # A fill operation must cover every changed position.
            if not all(
                evidence.changed <= region
                for region, evidence in zip(values, self.evidence)
            ):
                continue

            for color_expression, color_values in self.color_entries:
                if all(
                    all(
                        int(evidence.output_grid[p]) == target_color
                        for p in region
                    )
                    for region, target_color, evidence in zip(
                        values,
                        color_values,
                        self.evidence,
                    )
                ):
                    yield call(
                        "fill_region",
                        GRID,
                        expression,
                        color_expression,
                    )

    # Global recoloring

    def _recolor_candidates(self):
        if not self.same_shape:
            return

        for (
            source_expression,
            source_values,
        ), (
            target_expression,
            target_values,
        ) in product(self.color_entries, repeat=2):
            if source_values == target_values:
                continue

            # Every changed cell must have the proposed source and target.
            if all(
                all(
                    evidence.input_grid[p] == source
                    and evidence.output_grid[p] == target
                    for p in evidence.changed
                )
                for source, target, evidence in zip(
                    source_values,
                    target_values,
                    self.evidence,
                )
            ):
                yield call(
                    "recolor_grid",
                    GRID,
                    source_expression,
                    target_expression,
                )

    # Grid construction and expansion

    def _solid_grid_candidates(self):
        if not all(
            np.all(target == target[0, 0])
            for target in self.targets
        ):
            return

        heights = self._integer_matches(
            target.shape[0]
            for target in self.targets
        )

        widths = self._integer_matches(
            target.shape[1]
            for target in self.targets
        )

        colors = self._color_matches(
            int(target[0, 0])
            for target in self.targets
        )

        for height, width, color in product(
            heights, widths, colors
        ):
            yield call("solid_grid", height, width, color)

    def _expansion_candidates(self):
        for expression, values in self.grid_entries:
            row_factors = []
            col_factors = []

            for grid, target in zip(values, self.targets):
                height, width = grid.shape
                target_height, target_width = target.shape

                if (
                    target_height % height
                    or target_width % width
                ):
                    break

                row_factors.append(target_height // height)
                col_factors.append(target_width // width)
            else:
                if all(
                    row == col == 1
                    for row, col in zip(row_factors, col_factors)
                ):
                    continue

                row_expressions = self._integer_matches(row_factors)
                col_expressions = self._integer_matches(col_factors)
                if not row_expressions or not col_expressions:
                    continue

                # Check expansion content before combining parameter expressions.
                scaling_matches = all(
                    np.array_equal(
                        np.repeat(
                            np.repeat(grid, row, axis=0),
                            col,
                            axis=1,
                        ),
                        target,
                    )
                    for grid, target, row, col in zip(
                        values,
                        self.targets,
                        row_factors,
                        col_factors,
                    )
                )

                tiling_matches = all(
                    np.array_equal(
                        np.tile(grid, (row, col)),
                        target,
                    )
                    for grid, target, row, col in zip(
                        values,
                        self.targets,
                        row_factors,
                        col_factors,
                    )
                )

                if not scaling_matches and not tiling_matches:
                    continue
                
                for row, col in product(
                    row_expressions,
                    col_expressions,
                ):
                    yield call("scale_grid", expression, row, col)
                    yield call("tile_grid", expression, row, col)

    # Dynamic movement

    def _distinct_motion_entries(self, entries, limit):
        """Limit repeated motion seeds with identical observed regions."""
        counts = Counter()
        selected = []

        for entry in entries:
            _, values = entry

            if (
                counts[values]
                >= self.config.max_equivalent_motion_regions
            ):
                continue

            counts[values] += 1
            selected.append(entry)

            if len(selected) >= limit:
                break

        return tuple(selected)

    def _motion_source_key(self, entry):
        _, values = entry

        uncovered_removed = sum(
            len(evidence.removed - region)
            for region, evidence in zip(values, self.evidence)
        )

        size_difference = sum(
            abs(
                len(region)
                - max(
                    len(evidence.removed),
                    len(evidence.added),
                )
            )
            for region, evidence in zip(values, self.evidence)
        )

        return uncovered_removed, size_difference

    def _motion_vectors(self, source, source_values, anchors):
        source_positions = tuple(
            _top_left(region)
            for region in source_values
        )

        source_anchor = call("region_top_left", source)

        # Derive constant displacement candidates from changed cells.
        offsets = {
            (0, 1), (0, -1),
            (1, 0), (-1, 0),
        }

        for origin, evidence in zip(
            source_positions,
            self.evidence,
        ):
            if evidence.added:
                target = _top_left(evidence.added)

                offsets.add((
                    target[0] - origin[0],
                    target[1] - origin[1],
                ))

        for offset in sorted(
            offsets,
            key=lambda v: (
                abs(v[0]) + abs(v[1]),
                v,
            ),
        ):
            if offset != (0, 0):
                yield (
                    vector(*offset),
                    (offset,) * len(self.contexts),
                )

        # Relocate a region to the origin.
        origin_displacements = tuple(
            (-row, -col)
            for row, col in source_positions
        )

        yield (
            call(
                "subtract_positions",
                position(0, 0),
                source_anchor,
            ),
            origin_displacements,
        )

        # Derive displacement from another region's position.
        for reference, reference_values in anchors:
            reference_positions = tuple(
                _top_left(region)
                for region in reference_values
            )

            reference_anchor = call(
                "region_top_left",
                reference,
            )

            for dr, dc in (
                (0, 0),
                (0, -1),
                (0, 1),
                (-1, 0),
                (1, 0),
            ):
                destinations = tuple(
                    (row + dr, col + dc)
                    for row, col in reference_positions
                )

                if any(
                    row < 0 or col < 0
                    for row, col in destinations
                ):
                    continue

                displacements = tuple(
                    (
                        target[0] - origin[0],
                        target[1] - origin[1],
                    )
                    for target, origin in zip(
                        destinations,
                        source_positions,
                    )
                )

                if not any(
                    displacement != (0, 0)
                    for displacement in displacements
                ):
                    continue

                destination_expression = reference_anchor

                if (dr, dc) != (0, 0):
                    destination_expression = call(
                        "add_vector",
                        reference_anchor,
                        vector(dr, dc),
                    )

                yield (
                    call(
                        "subtract_positions",
                        destination_expression,
                        source_anchor,
                    ),
                    displacements,
                )

    def _motion_candidates(self):
        if (
            not self.same_shape
            or not any(e.changed for e in self.evidence)
        ):
            return

        applicable = tuple(
            entry
            for entry in self.regions
            if all(entry[1]) and self._valid_region(entry[1])
        )

        sources = self._distinct_motion_entries(
            sorted(applicable, key=self._motion_source_key),
            self.config.max_motion_sources,
        )

        anchors = self._distinct_motion_entries(
            applicable,
            self.config.max_motion_anchors,
        )

        for source, source_values in sources:
            for displacement, displacement_values in self._motion_vectors(
                source,
                source_values,
                anchors,
            ):
                destinations = tuple(
                    frozenset(
                        (row + dr, col + dc)
                        for row, col in region
                    )
                    for region, (dr, dc) in zip(
                        source_values,
                        displacement_values,
                    )
                )

                if not all(
                    _region_in_shape(
                        region,
                        evidence.input_grid.shape,
                    )
                    for region, evidence in zip(
                        destinations,
                        self.evidence,
                    )
                ):
                    continue

                # Moving only affects source and destination positions.
                if all(
                    evidence.changed <= (region | destination)
                    for evidence, region, destination in zip(
                        self.evidence,
                        source_values,
                        destinations,
                    )
                ):
                    yield call(
                        "move_region",
                        GRID,
                        source,
                        displacement,
                    )

                    yield call(
                        "move_region_overwrite",
                        GRID,
                        source,
                        displacement,
                    )

                # Copying only affects destination positions.
                if all(
                    evidence.changed <= destination
                    for evidence, destination in zip(
                        self.evidence,
                        destinations,
                    )
                ):
                    yield call(
                        "copy_region",
                        GRID,
                        source,
                        displacement,
                    )

                    yield call(
                        "copy_region_overwrite",
                        GRID,
                        source,
                        displacement,
                    )

    # Exact hypothesis verification

    def _candidate_stream(self):
        if self.config.enable_concepts:
            self.registry = build_registry(
                enable_concepts=True,
            )

            extend_concept_pools(self)

        streams = (
            self._geometry_candidates(),
            self._crop_candidates(),
            self._region_edit_candidates(),
            self._recolor_candidates(),
            self._solid_grid_candidates(),
            self._expansion_candidates(),
            self._motion_candidates(),
        )

        if self.config.enable_extensions:
            streams += (
                composition_candidates(self),
            )

        if self.config.enable_concepts:
            streams += (
                concept_position_candidates(self),
            )

        base_stream = _round_robin(*streams)

        if self.config.enable_generalization:
            return generalized_candidate_stream(
                self,
                base_stream,
            )

        return base_stream

    def prepare_candidates(self):
        """Initialize task-local pools and expose candidate generation."""

        self.intermediate_cache.clear()
        self.intermediate_evaluations = 0
        self.example_evaluations = 0

        self._build_pools()

        return self._candidate_stream()

    def _consistent(self, expression):
        for context, target in zip(self.contexts, self.targets):
            self.example_evaluations += 1

            try:
                prediction = evaluate(
                    expression,
                    context,
                    self.registry,
                    expected_type=T.GRID,
                )
            except ApplicabilityError:
                return False

            if not np.array_equal(prediction, target):
                return False

        return True

    def search(
        self,
        *,
        candidate_trace: list[tuple[Expression, bool]] | None = None,
    ) -> SynthesisResult:
        """Generate and verify bounded symbolic hypotheses."""
        candidate_stream = self.prepare_candidates()

        survivors = []
        candidates_tested = 0
        stop_reason = "grammar_exhausted"

        for expression in unique_expressions(candidate_stream):
            if (
                expression_size(expression) > self.config.max_nodes
                or expression_depth(expression) > self.config.max_depth
            ):
                continue

            candidates_tested += 1

            consistent = self._consistent(expression)

            if candidate_trace is not None:
                candidate_trace.append((expression, consistent))

            if consistent:
                survivors.append(expression)

            if len(survivors) >= self.config.max_survivors:
                stop_reason = "survivor_limit"
                break

            if candidates_tested >= self.config.max_candidates:
                stop_reason = "candidate_limit"
                break

        return SynthesisResult(
            expressions=tuple(
                sorted(survivors, key=expression_key)
            ),
            candidates_tested=candidates_tested,
            example_evaluations=self.example_evaluations,
            intermediate_evaluations=self.intermediate_evaluations,
            stop_reason=stop_reason,
        )


def synthesize(
    examples,
    *,
    config: SynthesisConfig | None = None,
) -> SynthesisResult:
    """Discover symbolic expressions consistent with observed examples."""
    return SymbolicSynthesizer(
        examples,
        config=config,
    ).search()