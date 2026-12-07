"""Tests for the Step 3 latent-map code. Run from the repo root with:  python -m pytest -v"""

import numpy as np
import pytest

from src.analysis.latent_map import (class_names, example_direction, hubness, knn_indices, knn_mixing,
                                     overlap_examples, prepare, ranked_pairs)


def _toy():
    """Three classes on a line: class 0 near 0, class 1 near 10, class 2 near 10.5 (overlaps class 1)."""
    z = np.array([[0.0], [0.1], [0.2], [10.0], [10.1], [10.2], [10.05], [10.15], [10.25]])
    y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    return z, y


def test_knn_excludes_self_and_sorts_by_distance():
    z, _ = _toy()
    nn = knn_indices(z, 2)
    assert nn.shape == (9, 2)
    assert all(i not in nn[i] for i in range(9))
    assert nn[0, 0] == 1  # 0.1 is nearer to 0.0 than 0.2


def test_mixing_rows_sum_to_one():
    z, y = _toy()
    mix = knn_mixing(y, knn_indices(z, 2), 3)
    assert np.allclose(mix.sum(axis=1), 1.0)
    assert mix[0, 0] == 1.0  # class 0 is far from everything else


def test_overlapping_pair_ranks_first():
    z, y = _toy()
    pairs = ranked_pairs(knn_mixing(y, knn_indices(z, 2), 3))
    a, b, score = pairs[0]
    assert (a, b) == (1, 2) and score > 0
    assert all(s == 0 for _, _, s in pairs[1:])


def test_overlap_examples_pairs_a_with_nearest_b():
    z, y = _toy()
    nn = knn_indices(z, 3)
    ex = overlap_examples(y, nn, 1, 2, n=2)
    assert len(ex) == 2
    for i, j in ex:
        assert y[i] == 1 and y[j] == 2


def test_prepare_cosine_centres_and_normalises():
    z = np.array([[1.0, 2.0], [3.0, 2.0], [2.0, 5.0]])
    v = prepare(z, "cosine")
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert np.allclose(prepare(z, "euclidean"), z)


def test_cosine_removes_a_centre_hub():
    """Hubness is a high-dimensional effect: in 50-D, a class packed near the centre is
    closer to everyone than the outer points are to each other, so with Euclidean
    distance it is everyone's neighbour (our prairie chicken case). Centred cosine fixes it."""
    rng = np.random.default_rng(0)
    d = 50
    mu1, mu2 = np.zeros(d), np.zeros(d)
    mu1[0], mu2[1] = 4.0, 4.0
    centre = rng.normal(0, 0.3, (30, d))
    c1 = mu1 + rng.normal(0, 1, (30, d))
    c2 = mu2 + rng.normal(0, 1, (30, d))
    z, y = np.vstack([centre, c1, c2]), np.repeat([0, 1, 2], 30)
    hub_e = hubness(knn_mixing(y, knn_indices(prepare(z, "euclidean"), 5), 3))
    hub_c = hubness(knn_mixing(y, knn_indices(prepare(z, "cosine"), 5), 3))
    assert hub_e[0] > 2.0               # centre class is a strong hub
    assert np.all(hub_c < 1.3)          # no hub with centred cosine


def test_example_direction_follows_larger_share():
    mix = np.array([[0.9, 0.0], [0.4, 0.6]])
    assert example_direction(mix, 0, 1) == (1, 0)
    assert example_direction(mix, 1, 0) == (1, 0)


def test_class_names_match_table_1_1():
    names = class_names()
    assert len(names) == 10
    assert names[0] == "hammerhead" and names[9] == "espresso"


def test_encode_roundtrip_matches_model():
    torch = pytest.importorskip("torch")
    from src.analysis.encode_val import encode_and_check
    from src.models.autoencoder import ConvAutoencoder

    torch.manual_seed(0)
    model = ConvAutoencoder(256).eval()
    x = torch.rand(10, 3, 64, 64)
    out = encode_and_check(model, x, torch.device("cpu"), batch_size=4)  # batches of 4, 4, 2
    assert out["z"].shape == (10, 256)
    with torch.no_grad():
        assert np.allclose(out["z"], model.encode(x).numpy(), atol=1e-5)
        expected = torch.mean((model(x) - x) ** 2).item()
    assert abs(out["val_mse"] - expected) < 1e-6
