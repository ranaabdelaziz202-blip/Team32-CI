"""Tests for src/data/dataset.py, using a tiny fake .npz (no real data needed)."""

import numpy as np
import pytest
import torch

from src.data.dataset import load_split, make_loaders


@pytest.fixture
def fake_npz(tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "fake.npz"
    np.savez(
        path,
        X_train=rng.integers(0, 256, (20, 64, 64, 3), dtype=np.uint8),
        y_train=np.arange(20) % 10,
        X_val=rng.integers(0, 256, (10, 64, 64, 3), dtype=np.uint8),
        y_val=np.arange(10) % 10,
        X_test=rng.integers(0, 256, (10, 64, 64, 3), dtype=np.uint8),
        y_test=np.arange(10) % 10,
    )
    return str(path)


def test_shape_dtype_and_range(fake_npz):
    x, y = load_split(fake_npz, "train")
    assert x.shape == (20, 3, 64, 64)
    assert x.dtype == torch.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert y.dtype == torch.int64


def test_pixel_values_are_kept(fake_npz):
    raw = np.load(fake_npz)["X_train"]
    x, _ = load_split(fake_npz, "train")
    # pixel (row 5, col 7, green) of image 3 must survive the axis move and the /255
    assert torch.isclose(x[3, 1, 5, 7], torch.tensor(raw[3, 5, 7, 1] / 255.0, dtype=torch.float32))


def test_test_split_is_locked(fake_npz):
    with pytest.raises(PermissionError):
        load_split(fake_npz, "test")
    x, _ = load_split(fake_npz, "test", allow_test=True)
    assert x.shape[0] == 10


def test_loaders(fake_npz):
    train_loader, val_loader = make_loaders(fake_npz, batch_size=8, num_workers=0)
    xb, yb = next(iter(train_loader))
    assert xb.shape == (8, 3, 64, 64)
    assert len(val_loader.dataset) == 10