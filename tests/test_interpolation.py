"""Tests for the Step 3 interpolation code. Run from the repo root with:  python -m pytest -v"""

import numpy as np
import pytest

from src.analysis.interpolation import (T_STEPS, cross_knn, interpolate, parse_pairs, path_stats,
                                        to_cosine_space, typical_gap)

NAMES = ["hammerhead", "leafhopper", "bolo tie"]


def test_interpolate_ends_and_midpoint():
    a, b = np.array([0.0, 2.0]), np.array([4.0, -2.0])
    path = interpolate(a, b)
    assert path.shape == (len(T_STEPS), 2)
    assert np.allclose(path[0], a) and np.allclose(path[-1], b)
    assert np.allclose(path[len(T_STEPS) // 2], (a + b) / 2)


def test_interpolate_works_on_images():
    a, b = np.zeros((4, 4, 3)), np.ones((4, 4, 3))
    path = interpolate(a, b, ts=(0.0, 0.25, 1.0))
    assert path.shape == (3, 4, 4, 3) and np.allclose(path[1], 0.25)


def test_parse_pairs():
    assert parse_pairs("hammerhead:leafhopper, bolo tie:hammerhead", NAMES) == [(0, 1), (2, 0)]
    with pytest.raises(ValueError):
        parse_pairs("hammerhead:shark", NAMES)
    with pytest.raises(ValueError):
        parse_pairs("hammerhead:hammerhead", NAMES)


def test_cosine_space_is_unit_length():
    z = np.random.default_rng(0).normal(size=(20, 5))
    v = to_cosine_space(z, z.mean(axis=0))
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)


def test_cross_knn_and_typical_gap():
    ref = np.array([[0.0], [1.0], [3.0]])
    idx, dist = cross_knn(np.array([[0.9]]), ref, 2)
    assert idx.tolist() == [[1, 0]] and np.allclose(dist, [[0.1, 0.9]])
    assert typical_gap(ref) == pytest.approx(1.0)   # nearest-other distances 1, 1, 2 -> median 1


def test_path_between_two_clusters_switches_class_and_crosses_a_gap():
    """Two tight clusters far apart: the midpoint is far from every real code (gap ratio >> 1),
    and the share of class-B neighbours goes from 0 at A to 1 at B."""
    rng = np.random.default_rng(0)
    d = 8
    ca, cb = np.zeros(d), np.zeros(d)
    ca[0], cb[1] = 5.0, 5.0
    z = np.vstack([ca + rng.normal(0, 0.3, (40, d)), cb + rng.normal(0, 0.3, (40, d)),
                   rng.normal(0, 0.3, (40, d)) - 3.0])       # a third class elsewhere
    y = np.repeat([0, 1, 2], 40)
    a, b = 0, 40
    s = path_stats(interpolate(z[a], z[b]), z, y, b_class=1, k=10, exclude=(a, b))
    assert s["share_b"][0] == 0.0 and s["share_b"][-1] == 1.0
    assert s["nearest_class"][0] == 0 and s["nearest_class"][-1] == 1
    mid = len(T_STEPS) // 2
    assert s["gap_ratio"][mid] > 2 * max(s["gap_ratio"][0], s["gap_ratio"][-1])
