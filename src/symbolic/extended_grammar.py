"""Bounded relational, constructive and compositional production families."""
from collections import deque
from itertools import islice, product
import numpy as np

from ..pixels import GEOMETRIC_OPS
from .expressions import integer, color, argmin, argmax, filter_by
from .synthesis_grammar import (
    GRID, OBJ, OTHER, MULTI, call, unique_expressions, expression_key,
    expression_size, expression_depth,
)
from .types import SymbolicType as T


def interleave(*streams):
    active = deque(map(iter, streams))
    while active:
        stream = active.popleft()
        try:
            value = next(stream)
        except StopIteration:
            continue
        active.append(stream)
        yield value


def relational_regions(connectivities):
    """Keep relations as explicit, replaceable AST subtrees."""
    relations = ("horizontally_aligned", "vertically_aligned", "bbox_contains",
                 "bbox_overlaps", "adjacent", "above", "left_of", "same_shape")
    for negate, name, connectivity in product((False, True), relations, connectivities):
        objects = call("objects", GRID, integer(connectivity))
        a, b = call("occupied_region", OBJ), call("occupied_region", OTHER)
        distinct = call("not_equal_region", a, b)
        predicate = call("and_bool", distinct, call(name, a, b))
        others = filter_by(objects, OTHER, predicate)
        exists = call("greater_than", call("count_objects", others), integer(0))
        if negate:
            exists = call("not_bool", exists)
        yield call("object_set_region", filter_by(objects, OBJ, exists))


def ranked_relative_regions(connectivities):
    for connectivity in connectivities:
        objects = call("objects", GRID, integer(connectivity))
        for select in (argmax, argmin):
            anchor = call("occupied_region", call("unique_object", select(objects, OBJ, call("area", OBJ))))
            region = call("occupied_region", OTHER)
            candidates = filter_by(objects, OTHER, call("not_equal_region", region, anchor))
            score = call("region_distance", region, anchor)
            for rank in (argmin, argmax):
                yield call("object_set_region", rank(candidates, OTHER, score))


def multicolor_ranked_regions(connectivities):
    for connectivity in connectivities:
        objects = call("multicolor_objects", GRID, integer(connectivity))
        for select in (argmax, argmin):
            anchor = call("multicolor_occupied_region", call("unique_multicolor_object", select(objects, MULTI, call("multicolor_area", MULTI))))
            region = call("multicolor_occupied_region", MULTI)
            candidates = filter_by(objects, MULTI, call("not_equal_region", region, anchor))
            score = call("region_distance", region, anchor)
            for rank in (argmin, argmax):
                yield call("multicolor_object_set_region", rank(candidates, MULTI, score))


def constructive_regions(anchors):
    unary = (call(name, region) for region in anchors for name in (
        "enclosed_region", "region_boundary", "reflect_region_horizontal", "reflect_region_vertical"))
    binary = (call(name, a, b) for a, b in product(anchors, repeat=2) if a != b
              for name in ("region_union", "region_intersection", "region_difference"))
    yield from interleave(unary, binary)


def connecting_regions(anchors):
    for i, a in enumerate(anchors):
        for b in anchors[i+1:]:
            p, q = call("region_top_left", a), call("region_top_left", b)
            yield call("line_region", p, q)
            yield call("between_positions", p, q)


def extended_regions(engine):
    """Separate quota; do not displace original grammar productions."""
    anchors = []
    seen_values = set()
    for expr, vals in engine.regions:
        if all(vals) and vals not in seen_values:
            anchors.append(expr)
            seen_values.add(vals)
        if len(anchors) == 8:
            break
    anchors = tuple(anchors)
    # Guard nested pair queries before entering interpreter's quadratic loops.
    eligible = []
    for connectivity in (4, 8):
        collections = engine._values(call("objects", GRID, integer(connectivity)), T.OBJECT_SET)
        if collections and all(1 < len(c) <= engine.config.max_relational_objects for c in collections):
            eligible.append(connectivity)
    multi_eligible = []
    for connectivity in (4, 8):
        collections = engine._values(call("multicolor_objects", GRID, integer(connectivity)), T.MULTICOLOR_OBJECT_SET)
        if collections and all(1 < len(c) <= engine.config.max_relational_objects for c in collections):
            multi_eligible.append(connectivity)
    stream = interleave(relational_regions(eligible), ranked_relative_regions(eligible),
                        multicolor_ranked_regions(multi_eligible), constructive_regions(anchors),
                        connecting_regions(anchors))
    seen = {expr for expr, _ in engine.regions}
    # Cap *attempted* expressions, not just successful expressions.
    candidates = engine._bounded((x for x in stream if x not in seen), engine.config.max_extended_regions)
    return engine._entries(candidates, T.REGION)


def _grid_key(values):
    return tuple((v.shape, v.tobytes()) for v in values)


def _prefix_score(values, targets):
    shape_error = sum(abs(v.shape[0]-t.shape[0])+abs(v.shape[1]-t.shape[1]) for v,t in zip(values, targets))
    cell_error = 0.0
    for v,t in zip(values, targets):
        h, w = min(v.shape[0], t.shape[0]), min(v.shape[1], t.shape[1])
        cell_error += float(np.mean(v[:h,:w] != t[:h,:w]))
    return shape_error, cell_error


def _prefix_edits(engine):
    applicable = [(expr, vals) for expr, vals in engine.regions if all(vals)]
    applicable.sort(key=lambda e: (sum(len(v ^ obs.changed) for v, obs in zip(e[1], engine.evidence)), expression_key(e[0])))
    regions = []
    seen = set()
    for expr, vals in applicable:
        if vals not in seen:
            seen.add(vals)
            regions.append(expr)
        if len(regions) == 10:
            break
    colors = tuple(unique_expressions((*(color(c) for c in engine.colors),
                                       *(expr for expr, _ in engine.color_entries[:4]))))
    yield from interleave(
        (call(op, GRID, region) for region in regions for op in ("keep_region", "erase_region")),
        (call("fill_region", GRID, region, c) for c in colors for region in regions),
        (call("recolor_grid", GRID, a, b) for a,b in product(colors, repeat=2) if a != b),
    )


def _prefixes(engine):
    """Use cached grids and a limited pool of target-independent edits."""
    entries = list(engine.grid_entries)
    for expr in engine._bounded(_prefix_edits(engine), engine.config.max_composition_prefix_trials):
        values = engine._values(expr, T.GRID)
        if values is not None:
            entries.append((expr, values))
    originals = _grid_key(tuple(context.grid for context in engine.contexts))
    entries.sort(key=lambda e: (_prefix_score(e[1], engine.targets), expression_key(e[0])))
    unique = []
    seen = {originals}
    for expr, values in entries:
        key = _grid_key(values)
        if key not in seen:
            seen.add(key)
            unique.append((expr, values))
    # Keep at least one prefix per observed outer operation before filling by score.
    diverse = []
    families = set()
    for entry in unique:
        name = getattr(entry[0], "name", "grid")
        if name not in families:
            families.add(name)
            diverse.append(entry)
    limit = engine.config.max_composition_prefixes
    selected = diverse[:max(1, limit//2)]
    chosen = {expr for expr,_ in selected}
    selected.extend(entry for entry in unique if entry[0] not in chosen)
    return tuple(selected[:limit])


def _matching_shapes(values, targets):
    return all(a.shape == b.shape for a,b in zip(values, targets))


def _geometry_suffixes(prefix, values, targets):
    for op in GEOMETRIC_OPS:
        if op == "identity":
            continue
        swaps = op in ("rotate_90", "rotate_270", "transpose", "anti_transpose")
        if all((v.shape[::-1] if swaps else v.shape) == t.shape for v,t in zip(values, targets)):
            yield call(op, prefix)


def _recolor_suffixes(engine, prefix, values):
    if not _matching_shapes(values, engine.targets):
        return
    # Infer only from observed intermediate -> demonstration differences.
    pairs = []
    for grid, target in zip(values, engine.targets):
        diff = grid != target
        if not np.any(diff):
            pairs.append(None)
            continue
        a,b = np.unique(grid[diff]), np.unique(target[diff])
        if len(a) != 1 or len(b) != 1:
            return
        pairs.append((int(a[0]), int(b[0])))
    observed = [p for p in pairs if p is not None]
    if not observed:
        return
    # Candidate parameters may be fixed or depend on the intermediate/input grid.
    colors = tuple(unique_expressions((
        *(color(c) for c in engine.colors),
        *(call(name, prefix) for name in ("unique_foreground_color", "most_common_foreground_color", "least_common_foreground_color")),
        *(expr for expr,_ in engine.color_entries[:8]),
    )))
    sources, destinations = [], []
    for expr in colors:
        vals = engine._values(expr, T.COLOR)
        if vals is None:
            continue
        if all(p is None or v == p[0] for p,v in zip(pairs, vals)):
            sources.append(expr)
        if all(p is None or v == p[1] for p,v in zip(pairs, vals)):
            destinations.append(expr)
    for a,b in product(sources[:4], destinations[:4]):
        if a != b:
            yield call("recolor_grid", prefix, a, b)


def _region_suffixes(engine, prefix, values):
    # Recompute geometric regions on the intermediate, never reuse stale coordinates.
    regions = [call("foreground_region", prefix)]
    regions += [call("color_region", prefix, color(c)) for c in engine.colors if c != 0]
    regions += [call("enclosed_region", regions[0]), call("region_boundary", regions[0])]
    same_shape = _matching_shapes(values, engine.targets)
    for region in regions[:12]:
        selected = engine._values(region, T.REGION)
        if not selected or not all(selected):
            continue
        if not all(all(0 <= r < v.shape[0] and 0 <= c < v.shape[1] for r,c in reg)
                   for v,reg in zip(values,selected)):
            continue
        if not same_shape:
            if all((max(r for r,c in reg)-min(r for r,c in reg)+1,
                    max(c for r,c in reg)-min(c for r,c in reg)+1) == t.shape
                   for reg,t in zip(selected,engine.targets)):
                yield call("crop_region", prefix, region)
                yield call("crop_selected_region", prefix, region)
            continue
        changes = tuple(frozenset(map(tuple,np.argwhere(v != t))) for v,t in zip(values,engine.targets))
        if all(diff <= reg and all(t[p] == 0 for p in diff)
               for diff,reg,t in zip(changes,selected,engine.targets)):
            yield call("erase_region", prefix, region)
        if all(not (diff & reg) and all(t[p] == 0 for p in diff)
               for diff,reg,t in zip(changes,selected,engine.targets)):
            yield call("keep_region", prefix, region)
        if all(diff <= reg for diff,reg in zip(changes,selected)):
            for c in engine.output_colors:
                if all(all(t[p] == c for p in reg) for reg,t in zip(selected,engine.targets)):
                    yield call("fill_region", prefix, region, color(c))


def _expand_suffixes(engine, prefix, values):
    factors = []
    for v,t in zip(values, engine.targets):
        if t.shape[0] % v.shape[0] or t.shape[1] % v.shape[1]:
            return
        factors.append((t.shape[0]//v.shape[0], t.shape[1]//v.shape[1]))
    if all(pair == (1,1) for pair in factors):
        return
    rows = engine._integer_matches(r for r,_ in factors)
    cols = engine._integer_matches(c for _,c in factors)
    for r,c in product(rows[:3], cols[:3]):
        yield call("scale_grid", prefix, r, c)
        yield call("tile_grid", prefix, r, c)


def _construct_suffixes(engine, prefix, values):
    # Shape constraints before constructing candidates. Partners include original,
    # prefix itself, and mirrored intermediate grids.
    partners = [(GRID, tuple(ctx.grid for ctx in engine.contexts)), (prefix, values)]
    for name, axis in (("flip_horizontal", 1), ("flip_vertical", 0)):
        partners.append((call(name, prefix), tuple(np.flip(v, axis) for v in values)))
    for partner, other in partners:
        if all(a.shape[0] == b.shape[0] == t.shape[0] and a.shape[1]+b.shape[1] == t.shape[1] for a,b,t in zip(values, other, engine.targets)):
            yield call("concat_horizontal", prefix, partner)
            yield call("concat_horizontal", partner, prefix)
        if all(a.shape[1] == b.shape[1] == t.shape[1] and a.shape[0]+b.shape[0] == t.shape[0] for a,b,t in zip(values, other, engine.targets)):
            yield call("concat_vertical", prefix, partner)
            yield call("concat_vertical", partner, prefix)
        if all(a.shape == b.shape == t.shape for a,b,t in zip(values, other, engine.targets)) and partner != prefix:
            yield call("overlay_grid", prefix, partner)
            yield call("overlay_grid", partner, prefix)
    # Fixed padding splits are admitted only when all demonstrations agree on margins.
    gaps = {(t.shape[0]-v.shape[0], t.shape[1]-v.shape[1]) for v,t in zip(values, engine.targets)}
    if len(gaps) != 1:
        return
    dh,dw = next(iter(gaps))
    if min(dh,dw) < 0 or (dh,dw) == (0,0):
        return
    for top,left in product(dict.fromkeys((dh//2,0,dh)), dict.fromkeys((dw//2,0,dw))):
        for c in engine.output_colors:
            yield call("pad_grid", prefix, integer(top), integer(dh-top), integer(left), integer(dw-left), color(c))


def composition_candidates(engine):
    """Two-stage composition, with explicit limits on prefix and final proposals."""
    inputs = tuple(ctx.grid for ctx in engine.contexts)
    prefixes = ((GRID, inputs), *_prefixes(engine))
    streams = []
    for prefix, values in prefixes:
        construction = _construct_suffixes(engine, prefix, values)
        if prefix == GRID:
            streams.append(construction)
        else:
            streams.append(interleave(_geometry_suffixes(prefix, values, engine.targets),
                                      _recolor_suffixes(engine, prefix, values),
                                      _expand_suffixes(engine, prefix, values),
                                      construction, _region_suffixes(engine, prefix, values)))
    # No unbounded Cartesian product of intermediate grids or recursive re-synthesis
    # Count raw proposals before deduplication, which also bounds generator work
    for expr in unique_expressions(islice(interleave(*streams), engine.config.max_composition_trials)):
        if expression_size(expr) <= engine.config.max_nodes and expression_depth(expr) <= engine.config.max_depth:
            yield expr

def extend_concept_pools(engine):
    """Expose V6c concepts without displacing V6b expressions."""

    anchors = tuple(
        expression
        for expression, values in engine.regions
        if all(values) and engine._valid_region(values)
    )[:12]

    colors = engine._bounded(
        (
            call(name, GRID, region)
            for region in anchors
            for name in (
                "most_common_region_color",
                "least_common_region_color",
            )
        ),
        24,
    )

    engine.color_entries += engine._entries(
        colors,
        T.COLOR,
    )

    engine.integer_entries += engine._entries(
        (call("count_distinct_colors", GRID),),
        T.INTEGER,
    )


def concept_position_candidates(engine):
    """Expose transformations using newly represented positions."""

    if not engine.same_shape:
        return

    applicable = tuple(
        entry
        for entry in engine.regions
        if all(entry[1])
        and engine._valid_region(entry[1])
    )

    sources = sorted(
        applicable,
        key=engine._motion_source_key,
    )[:6]

    references = applicable[:8]

    def movements():
        for (source, _), (reference, _) in product(
            sources,
            references,
        ):
            for anchor in (
                "region_center",
                "region_bottom_right",
            ):
                displacement = call(
                    "subtract_positions",
                    call(anchor, reference),
                    call("region_top_left", source),
                )

                for operation in (
                    "move_region",
                    "copy_region",
                    "move_region_overwrite",
                    "copy_region_overwrite",
                ):
                    yield call(
                        operation,
                        GRID,
                        source,
                        displacement,
                    )

    def point_edits():
        for reference, _ in references:
            for anchor in (
                "region_center",
                "region_bottom_right",
            ):
                region = call(
                    "singleton_region",
                    call(anchor, reference),
                )

                for color_expression, _ in engine.color_entries[:8]:
                    yield call(
                        "fill_region",
                        GRID,
                        region,
                        color_expression,
                    )

    yield from engine._bounded(
        interleave(movements(), point_edits()),
        64,
    )