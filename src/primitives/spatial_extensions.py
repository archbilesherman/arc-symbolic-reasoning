"""Reusable spatial predicates and constructive grid operations."""
from collections import deque
import numpy as np

from ..symbolic.registry import Primitive, PrimitiveApplicabilityError
from ..symbolic.types import SymbolicType as T
from .spatial import _region_bounds, normalize_region
from .transformations import _require_dimensions


def _bounds(a, b):
    return _region_bounds(a), _region_bounds(b)


def horizontally_aligned(a, b):
    (t, _, d, _), (u, _, e, _) = _bounds(a, b)
    return max(t, u) <= min(d, e)


def vertically_aligned(a, b):
    (_, l, _, r), (_, m, _, s) = _bounds(a, b)
    return max(l, m) <= min(r, s)


def bbox_contains(a, b):
    (t, l, d, r), (u, m, e, s) = _bounds(a, b)
    return t <= u <= e <= d and l <= m <= s <= r


def bbox_overlaps(a, b):
    return horizontally_aligned(a, b) and vertically_aligned(a, b)


def region_distance(a, b):
    if not a or not b:
        raise PrimitiveApplicabilityError("Distance requires nonempty regions")
    if a & b:
        return 0
    # Iterate the smaller side; no unbounded Cartesian array allocation.
    if len(a) > len(b):
        a, b = b, a
    q = np.asarray(tuple(b), dtype=np.int64)
    best = float("inf")
    for p in a:
        best = min(best, int(np.abs(q - p).sum(axis=1).min()))
        if best == 1:
            break
    return best


def adjacent(a, b):
    return region_distance(a, b) == 1


def above(a, b):
    (_, _, d, _), (u, _, _, _) = _bounds(a, b)
    return d < u


def left_of(a, b):
    (_, _, _, r), (_, m, _, _) = _bounds(a, b)
    return r < m


def same_shape(a, b):
    return bool(a and b) and normalize_region(a) == normalize_region(b)


_NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def region_boundary(region):
    return frozenset((r, c) for r, c in region if any(
        (r + dr, c + dc) not in region for dr, dc in _NEIGHBORS))


def enclosed_region(region):
    """Four-connected holes inside the bounding rectangle (not all empty cells)."""
    if not region:
        return frozenset()
    t, l, d, r = _region_bounds(region)
    _require_dimensions(d - t + 1, r - l + 1)
    empty = {(y, x) for y in range(t, d + 1)
             for x in range(l, r + 1) if (y, x) not in region}
    outside = {p for p in empty if p[0] in (t, d) or p[1] in (l, r)}
    queue = deque(outside)
    while queue:
        y, x = queue.popleft()
        for dy, dx in _NEIGHBORS:
            p = (y + dy, x + dx)
            if p in empty and p not in outside:
                outside.add(p)
                queue.append(p)
    return frozenset(empty - outside)


def line_region(a, b):
    """Inclusive horizontal, vertical or 45-degree diagonal segment."""
    dr, dc = b[0] - a[0], b[1] - a[1]
    if dr and dc and abs(dr) != abs(dc):
        raise PrimitiveApplicabilityError("Line must be axial or 45-degree diagonal")
    n = max(abs(dr), abs(dc))
    if n >= 30:
        raise PrimitiveApplicabilityError("Line exceeds ARC dimensions")
    sr, sc = (dr > 0) - (dr < 0), (dc > 0) - (dc < 0)
    return frozenset((a[0] + i * sr, a[1] + i * sc) for i in range(n + 1))


def between_positions(a, b):
    return line_region(a, b) - {a, b}


def reflect_region_horizontal(region):
    if not region:
        return region
    _, l, _, r = _region_bounds(region)
    return frozenset((y, l + r - x) for y, x in region)


def reflect_region_vertical(region):
    if not region:
        return region
    t, _, d, _ = _region_bounds(region)
    return frozenset((t + d - y, x) for y, x in region)


def concat_horizontal(a, b):
    if a.shape[0] != b.shape[0]:
        raise PrimitiveApplicabilityError("Horizontal concatenation requires equal heights")
    _require_dimensions(a.shape[0], a.shape[1] + b.shape[1])
    return np.concatenate((a, b), axis=1)


def concat_vertical(a, b):
    if a.shape[1] != b.shape[1]:
        raise PrimitiveApplicabilityError("Vertical concatenation requires equal widths")
    _require_dimensions(a.shape[0] + b.shape[0], a.shape[1])
    return np.concatenate((a, b), axis=0)


def overlay_grid(base, top):
    """Nonzero cells from top overwrite base; zero is transparent."""
    if base.shape != top.shape:
        raise PrimitiveApplicabilityError("Overlay requires equal shapes")
    return np.where(top != 0, top, base)


def pad_grid(grid, top, bottom, left, right, color):
    if min(top, bottom, left, right) < 0:
        raise PrimitiveApplicabilityError("Padding must be nonnegative")
    _require_dimensions(grid.shape[0] + top + bottom, grid.shape[1] + left + right)
    return np.pad(grid, ((top, bottom), (left, right)), constant_values=color)


EXTENSION_PRIMITIVES = (
    *(Primitive(fn.__name__, (T.REGION, T.REGION), T.BOOLEAN, fn) for fn in (
        horizontally_aligned, vertically_aligned, bbox_contains, bbox_overlaps,
        adjacent, above, left_of, same_shape)),
    Primitive("region_distance", (T.REGION, T.REGION), T.INTEGER, region_distance),
    *(Primitive(fn.__name__, (T.REGION,), T.REGION, fn) for fn in (
        region_boundary, enclosed_region, reflect_region_horizontal, reflect_region_vertical)),
    *(Primitive(fn.__name__, (T.POSITION, T.POSITION), T.REGION, fn) for fn in (
        line_region, between_positions)),
    *(Primitive(fn.__name__, (T.GRID, T.GRID), T.GRID, fn) for fn in (
        concat_horizontal, concat_vertical, overlay_grid)),
    Primitive("pad_grid", (T.GRID, T.INTEGER, T.INTEGER, T.INTEGER, T.INTEGER, T.COLOR), T.GRID, pad_grid),
)