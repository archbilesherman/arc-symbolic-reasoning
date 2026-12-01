"""Separately verify expressibility, production reachability and search bounds."""
import numpy as np
import pytest

from src.primitives import build_registry
from src.primitives.spatial_extensions import (
    horizontally_aligned, vertically_aligned, bbox_contains, bbox_overlaps,
    adjacent, above, left_of, same_shape, region_distance, region_boundary,
    enclosed_region, line_region, between_positions, reflect_region_horizontal,
    reflect_region_vertical, concat_horizontal, concat_vertical, overlay_grid,
    pad_grid,
)
from src.symbolic import ExecutionContext, evaluate, validate_expression, integer, color
from src.symbolic.registry import PrimitiveApplicabilityError
from src.symbolic.types import SymbolicType as T
from src.symbolic.synthesis import SynthesisConfig, SymbolicSynthesizer
from src.symbolic.synthesis_grammar import GRID, call, expression_size, expression_depth
from src.symbolic.extended_grammar import (
    relational_regions, ranked_relative_regions, multicolor_ranked_regions,
    constructive_regions, connecting_regions, composition_candidates,
)


def region(*positions):
    return frozenset(positions)


def example(a,b):
    return {"input": a, "output": b}


def test_spatial_predicates():
    a, b = region((0,0),(0,1)), region((0,3),(0,4))
    assert horizontally_aligned(a,b) and not vertically_aligned(a,b)
    assert left_of(a,b) and not above(a,b)
    assert same_shape(a,b) and region_distance(a,b) == 2
    assert adjacent(a,region((1,1)))
    assert not bbox_overlaps(a,b)
    assert bbox_contains(region((0,0),(2,2)),region((1,1)))
    assert bbox_overlaps(region((0,0),(2,2)),region((1,1)))
    with pytest.raises(PrimitiveApplicabilityError):
        region_distance(a, frozenset())


def test_region_construction():
    ring = frozenset((r,c) for r in range(3) for c in range(3) if (r,c) != (1,1))
    assert enclosed_region(ring) == region((1,1))
    assert enclosed_region(ring - {(0,1)}) == frozenset()
    filled = ring | {(1,1)}
    assert region_boundary(filled) == ring
    assert line_region((0,0),(2,2)) == region((0,0),(1,1),(2,2))
    assert between_positions((1,3),(1,0)) == region((1,1),(1,2))
    assert reflect_region_horizontal(region((0,0),(0,1),(1,0))) == region((0,0),(0,1),(1,1))
    assert reflect_region_vertical(region((0,0),(0,1),(1,0))) == region((0,0),(1,0),(1,1))
    with pytest.raises(PrimitiveApplicabilityError):
        line_region((0,0),(1,2))


def test_grid_construction():
    a,b = np.array([[1,0]]),np.array([[0,2]])
    assert np.array_equal(concat_horizontal(a,b), [[1,0,0,2]])
    assert np.array_equal(concat_vertical(a,b), [[1,0],[0,2]])
    assert np.array_equal(overlay_grid(a,b), [[1,2]])
    assert np.array_equal(pad_grid(a,1,0,1,0,3), [[3,3,3],[3,1,0]])
    assert np.array_equal(a, [[1,0]])
    with pytest.raises(PrimitiveApplicabilityError):
        pad_grid(a,30,0,0,0,0)


def test_extended_region_grammar_is_well_typed():
    registry = build_registry()
    anchors = (call("color_region",GRID,color(1)),call("color_region",GRID,color(2)))
    expressions = [*relational_regions((4,8)), *ranked_relative_regions((4,8)),
                   *multicolor_ranked_regions((4,8)), *constructive_regions(anchors),
                   *connecting_regions(anchors)]
    assert expressions
    for expr in expressions:
        assert validate_expression(expr,registry,{"grid":T.GRID}) is T.REGION


def test_nested_program_on_held_out_input():
    registry = build_registry()
    selected = call("enclosed_region",call("foreground_region",GRID))
    program = call("flip_horizontal",call("fill_region",GRID,selected,color(5)))
    for n in (3,4,5):
        grid = np.ones((n,n),dtype=np.int64)
        grid[1:-1,1:-1] = 0
        target = grid.copy()
        target[1:-1,1:-1] = 5
        result = evaluate(program,ExecutionContext.from_grid(grid),registry,expected_type=T.GRID)
        assert np.array_equal(result,target)


def test_composition_family_reaches_mirror_concatenation():
    engine = SymbolicSynthesizer([
        example([[1,2]], [[1,2,2,1]]),
        example([[3,0,4]], [[3,0,4,4,0,3]]),
    ])
    engine._build_pools()
    expressions = tuple(composition_candidates(engine))
    assert len(expressions) <= engine.config.max_composition_trials
    expected = call("concat_horizontal",GRID,call("flip_horizontal",GRID))
    assert expected in expressions
    assert np.array_equal(evaluate(expected,ExecutionContext.from_grid([[6,7,8]]),engine.registry,
                                   expected_type=T.GRID),[[6,7,8,8,7,6]])
    assert all(expression_size(e) <= engine.config.max_nodes and expression_depth(e) <= engine.config.max_depth
               for e in expressions)


def test_synthesis_discovers_generalizing_construction():
    engine = SymbolicSynthesizer([
        example([[1,2]], [[1,2,2,1]]),
        example([[3,0,4]], [[3,0,4,4,0,3]]),
    ])
    result = engine.search()
    assert result.candidates_tested <= engine.config.max_candidates
    from src.symbolic import ApplicabilityError
    context = ExecutionContext.from_grid([[6,7,8]])
    for expression in result.expressions:
        try:
            if np.array_equal(evaluate(expression,context,engine.registry,expected_type=T.GRID),[[6,7,8,8,7,6]]):
                break
        except ApplicabilityError:
            continue
    else:
        pytest.fail("No consistent construction generalized to the held-out grid")


def test_dense_relational_guard():
    # An object-rich grid must not enable the new nested relational productions.
    from src.symbolic.extended_grammar import extended_regions
    grid = (np.indices((10,10)).sum(axis=0) % 2 + 1).tolist()
    engine = SymbolicSynthesizer([example(grid,grid)],config=SynthesisConfig(max_relational_objects=1))
    engine.regions = ()
    # The monochrome 4/8 connectivity counts are >1; the multicolor grid is one object,
    # but ranking a single object against itself is inapplicable.
    assert extended_regions(engine) == ()