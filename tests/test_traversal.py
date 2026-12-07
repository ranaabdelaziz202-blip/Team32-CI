"""Tests for the Step 3 traversal code. Run from the repo root with:  python -m pytest -v"""

import numpy as np
import pytest

from src.analysis.traversal import (STEPS, axis_labels, class_position, image_change, traversal_axes,
                                    traversal_codes, typical_index)


def _latents(seed=0):
    rng = np.random.default_rng(seed)
    scale = np.array([0.5, 3.0, 1.0, 2.0, 0.1])        # dim 1 varies most, then dim 3, then dim 2
    return rng.normal(0, 1, (400, 5)) * scale + np.array([1.0, -2.0, 0.0, 5.0, 0.0])


def test_dims_mode_picks_highest_variance_dimensions():
    z = _latents()
    dirs, centre, std = traversal_axes(z, 3, "dims")
    assert axis_labels(z, dirs, "dims") == ["dim 1", "dim 3", "dim 2"]
    assert np.allclose(centre, z.mean(axis=0)[[1, 3, 2]])
    assert np.allclose(std, z.std(axis=0)[[1, 3, 2]])


def test_pca_mode_gives_orthonormal_reproducible_directions():
    z = _latents()
    dirs, _, std = traversal_axes(z, 3, "pca")
    assert np.allclose(dirs @ dirs.T, np.eye(3), atol=1e-8)
    assert std[0] >= std[1] >= std[2]
    assert np.allclose(dirs, traversal_axes(z, 3, "pca")[0])  # same signs every time
    assert axis_labels(z, dirs, "pca") == ["PC1", "PC2", "PC3"]


@pytest.mark.parametrize("mode", ["dims", "pca"])
def test_traversal_changes_only_the_chosen_coordinate(mode):
    z = _latents()
    dirs, centre, std = traversal_axes(z, 2, mode)
    codes = traversal_codes(z[0], dirs[0], centre[0], std[0])
    assert codes.shape == (len(STEPS), z.shape[1])
    # coordinate along the direction is mean + s * sd
    assert np.allclose(codes @ dirs[0], centre[0] + np.array(STEPS) * std[0])
    # everything orthogonal to the direction is unchanged
    resid = codes - np.outer(codes @ dirs[0], dirs[0])
    base_resid = z[0] - (z[0] @ dirs[0]) * dirs[0]
    assert np.allclose(resid, base_resid)


def test_typical_index_returns_a_member_of_the_class():
    z = _latents()
    y = np.repeat(np.arange(4), 100)
    for c in range(4):
        assert y[typical_index(z, y, c)] == c


def test_class_position_finds_the_shifted_class():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1, (300, 4))
    y = np.repeat([0, 1, 2], 100)
    z[y == 2, 0] += 3.0                                  # class 2 sits high on dim 0
    pos = class_position(z, y, np.eye(4)[0], 3)
    assert np.argmax(pos) == 2 and pos[2] > 0.5


def test_image_change_signs():
    lo = np.zeros((4, 3, 8, 8))
    hi = np.zeros((4, 3, 8, 8))
    hi[:, 2] = 0.5                                       # only blue increases
    e = image_change(lo, hi)
    assert e["d_blue"] == pytest.approx(0.5) and e["d_red"] == 0 and e["d_green"] == 0
    assert e["change_map"].shape == (8, 8) and e["mean_hi"].shape == (8, 8, 3)


def test_decoding_a_traversal_gives_images():
    torch = pytest.importorskip("torch")
    from src.analysis.traversal import decode
    from src.models.autoencoder import ConvAutoencoder

    torch.manual_seed(0)
    model = ConvAutoencoder(16).eval()
    z = _latents()
    z = np.hstack([z, np.zeros((len(z), 11))])           # 16-D
    dirs, centre, std = traversal_axes(z, 2, "dims")
    out = decode(model, traversal_codes(z[0], dirs[0], centre[0], std[0]), torch.device("cpu"))
    assert out.shape == (len(STEPS), 3, 64, 64)
    assert out.min() >= 0 and out.max() <= 1
