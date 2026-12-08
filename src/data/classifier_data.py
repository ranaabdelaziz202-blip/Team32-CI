"""Data plumbing for the Stage 4/5 classifiers.

Two kinds of input are supported by the unified trainer:

* ``images``    - the 64x64 splits from ``t32_imagenet64.npz`` in [0, 1],
                  augmented with :class:`src.data.augment.FixedAugmentation`;
* ``features``  - the frozen encoder's un-augmented latents cached once by
                  ``src.analysis.encode_features``.

The labelled 10% TRAIN subset is the fixed, class-stratified index file produced by
Member 1 (``results/splits/train_10pct_index.csv``, 1,137 images).  It is reused
unchanged for every 10% run, as the brief requires.
"""

import csv
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np
import torch

from src.data.dataset import load_split

# ImageNet channel statistics: needed only by the pretrained ResNet-18 reference.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_index_column(csv_path: str, column: str = "train_split_idx") -> torch.LongTensor:
    """Read an integer index column from one of Member 1's split index CSV files."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"index file not found: {path}")
    values = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if column not in (reader.fieldnames or []):
            raise KeyError(f"{path} has no column {column!r}; columns are {reader.fieldnames}")
        for row in reader:
            values.append(int(row[column]))
    if not values:
        raise ValueError(f"{path} is empty")
    return torch.tensor(values, dtype=torch.long)


def subset(x: torch.Tensor, y: torch.Tensor, index: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select rows ``index`` from a split (returns the split unchanged when index is None)."""
    if index is None:
        return x, y
    index = index.to(torch.long)
    if int(index.min()) < 0 or int(index.max()) >= len(x):
        raise IndexError(f"subset index out of range for a split of {len(x)} images")
    return x[index], y[index]


def load_images(npz_path: str, split: str, subset_index: Optional[torch.Tensor] = None,
                allow_test: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Images in [0, 1] (N, 3, 64, 64) and labels, optionally restricted to a subset."""
    x, y = load_split(npz_path, split, allow_test=allow_test)
    return subset(x, y, subset_index)


def load_features(path: str, subset_index: Optional[torch.Tensor] = None,
                  expected_run_id: Optional[str] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read one cached feature table written by ``src.analysis.encode_features``."""
    with np.load(path) as data:
        z = torch.from_numpy(data["z"]).float()
        y = torch.from_numpy(data["y"]).long()
        run_id = str(data["run_id"]) if "run_id" in data else None
    if expected_run_id is not None and run_id is not None and run_id != expected_run_id:
        raise ValueError(f"{path} holds features of {run_id}, expected {expected_run_id}")
    return subset(z, y, subset_index)


def infinite_batches(x: torch.Tensor, y: torch.Tensor, batch_size: int,
                     generator: torch.Generator) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Sample ``batch_size`` rows with replacement forever (step-based training).

    Sampling with replacement makes the number of optimiser steps independent of the
    training-set size, which is exactly what the brief's "maximum number of training
    steps, not epochs" rule needs: 100% and 10% runs take the same 2,000 steps.
    """
    n = len(x)
    if n == 0:
        raise ValueError("cannot sample from an empty training split")
    while True:
        idx = torch.randint(0, n, (batch_size,), generator=generator)
        yield x[idx], y[idx]


def sequential_batches(x: torch.Tensor, y: torch.Tensor,
                       batch_size: int) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Batches in fixed order (used for VAL/TEST evaluation, never shuffled)."""
    for start in range(0, len(x), batch_size):
        yield x[start:start + batch_size], y[start:start + batch_size]


def to_pretrained_input(x: torch.Tensor, size: int = 224) -> torch.Tensor:
    """Upsample 64x64 images to the pretrained network's input size and normalise.

    The augmentation (crop + flip) is applied *before* this function, at 64x64, so
    the pretrained reference sees the same geometric augmentation as the models
    trained at 64x64.  Only the channel normalisation differs, because ImageNet-1k
    weights expect it.
    """
    x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std
