"""Alternative connected-object extraction and color-preserving operations."""
import pytest

from src.multicolor import extract_multicolor_objects
from src.objects import extract_objects


def test_multicolor_connectivity_and_color_histogram():
    grid = [[1, 0, 0], [0, 2, 0], [0, 0, 3]]
    assert len(extract_objects(grid, connectivity=4)) == 3
    assert len(extract_multicolor_objects(grid, connectivity=4)) == 3
    connected = extract_multicolor_objects(grid, connectivity=8)
    assert len(connected) == 1
    obj = connected[0]
    assert obj.area == 3
    assert obj.color_set == frozenset({1, 2, 3})
    assert obj.color_histogram == ((1, 1), (2, 1), (3, 1))
    assert obj.normalized_pattern == ((0, 0, 1), (1, 1, 2), (2, 2, 3))


def test_multicolor_validation():
    with pytest.raises(ValueError):
        extract_multicolor_objects([[10]])
    with pytest.raises(ValueError):
        extract_multicolor_objects([[1]], connectivity=6)