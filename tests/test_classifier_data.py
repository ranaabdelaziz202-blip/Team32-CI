"""Tests for the Stage 4/5 data plumbing (CPU, small synthetic tensors)."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.classifier_data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    infinite_batches,
    load_features,
    load_index_column,
    load_images,
    sequential_batches,
    subset,
    to_pretrained_input,
)


def make_npz(path: Path, n_train=12, n_val=6) -> Path:
    rng = np.random.default_rng(0)
    np.savez(
        path,
        X_train=rng.integers(0, 256, (n_train, 64, 64, 3), dtype=np.uint8),
        y_train=np.arange(n_train) % 10,
        X_val=rng.integers(0, 256, (n_val, 64, 64, 3), dtype=np.uint8),
        y_val=np.arange(n_val) % 10,
        X_test=rng.integers(0, 256, (4, 64, 64, 3), dtype=np.uint8),
        y_test=np.arange(4) % 10,
    )
    return path


def test_load_index_column(tmp_path):
    path = tmp_path / "index.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train_split_idx"])
        w.writerows([[3], [1], [7]])
    assert load_index_column(str(path)).tolist() == [3, 1, 7]


def test_load_index_column_missing_file_and_column(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_index_column(str(tmp_path / "nope.csv"))
    path = tmp_path / "other.csv"
    path.write_text("something_else\n1\n")
    with pytest.raises(KeyError):
        load_index_column(str(path))


def test_subset_selects_rows_and_checks_bounds():
    x = torch.arange(20).reshape(10, 2)
    y = torch.arange(10)
    xs, ys = subset(x, y, torch.tensor([0, 3, 9]))
    assert xs.tolist() == [[0, 1], [6, 7], [18, 19]]
    assert ys.tolist() == [0, 3, 9]
    assert subset(x, y, None) is not None
    with pytest.raises(IndexError):
        subset(x, y, torch.tensor([10]))


def test_load_images_keeps_range_and_shape(tmp_path):
    npz = make_npz(tmp_path / "fake.npz")
    x, y = load_images(str(npz), "train", torch.tensor([2, 5]))
    assert x.shape == (2, 3, 64, 64) and x.dtype == torch.float32
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    assert y.tolist() == [2, 5]


def test_load_images_refuses_test_without_permission(tmp_path):
    npz = make_npz(tmp_path / "fake.npz")
    with pytest.raises(PermissionError):
        load_images(str(npz), "test")
    x, _ = load_images(str(npz), "test", allow_test=True)
    assert x.shape[0] == 4


def test_load_features_checks_run_id_and_subset(tmp_path):
    z = np.arange(20, dtype=np.float32).reshape(10, 2)
    y = np.arange(10)
    path = tmp_path / "train_latents_x.npz"
    np.savez(path, z=z, y=y, run_id="x")
    zs, ys = load_features(str(path), torch.tensor([1, 4]), "x")
    assert zs.tolist() == [[2, 3], [8, 9]]
    assert ys.tolist() == [1, 4]
    with pytest.raises(ValueError):
        load_features(str(path), None, "y")


def test_infinite_batches_are_deterministic_and_full_size():
    x, y = torch.arange(50).float().unsqueeze(1), torch.arange(50)
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    b1 = infinite_batches(x, y, 8, g1)
    b2 = infinite_batches(x, y, 8, g2)
    for _ in range(3):
        xa, ya = next(b1)
        xb, yb = next(b2)
        assert xa.shape == (8, 1)
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_infinite_batches_rejects_empty_split():
    with pytest.raises(ValueError):
        next(infinite_batches(torch.empty(0, 3), torch.empty(0), 4, torch.Generator()))


def test_sequential_batches_cover_every_row_once():
    x, y = torch.arange(10).float().unsqueeze(1), torch.arange(10)
    seen = [int(v) for xb, _ in sequential_batches(x, y, 4) for v in xb[:, 0]]
    assert seen == list(range(10))


def test_pretrained_input_resizes_and_normalises():
    x = torch.ones(2, 3, 64, 64)
    out = to_pretrained_input(x, size=32)
    assert out.shape == (2, 3, 32, 32)
    for c in range(3):
        expected = (1.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
        assert abs(float(out[0, c].mean()) - expected) < 1e-5
