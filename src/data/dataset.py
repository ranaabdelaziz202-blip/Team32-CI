"""Load Team T32's 64x64 dataset from t32_imagenet64.npz into PyTorch.

The .npz (built by src/data/build_subset.py) stores images as uint8 arrays of
shape (N, 64, 64, 3), values 0-255. PyTorch wants float tensors of shape
(N, 3, 64, 64). Here we:
  1. load one split into memory (the brief says: load the array, do not read
     thousands of single image files from Drive),
  2. move the channel axis to the front  (N, 64, 64, 3) -> (N, 3, 64, 64),
  3. divide by 255 so every pixel is in [0, 1] (same range as the decoder's
     Sigmoid output). Dividing by 255 fits nothing on any split, so nothing
     can leak from VAL or TEST.

TEST is never loaded unless you ask for it explicitly with allow_test=True,
so it cannot be used by accident during training or model selection.
"""

from typing import Tuple

import numpy as np # to open .npz file 
import torch 
from torch.utils.data import DataLoader, TensorDataset # split data into batches 

SPLITS = ("train", "val", "test")


def load_split(npz_path: str, split: str, allow_test: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (images, labels) for one split.

    images: float32 tensor, shape (N, 3, 64, 64), values in [0, 1]
    labels: int64 tensor, shape (N,), values 0-9
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "test" and not allow_test: # doesnot allow using test data 
        raise PermissionError("TEST is for the single final evaluation only; pass allow_test=True.")

    with np.load(npz_path) as data: 
        x = data[f"X_{split}"]  # uint8, (N, 64, 64, 3)
        y = data[f"y_{split}"]  # int64, (N,)
# the first order was (n,height 64 , width 64 , color 3 channels)     
# permute means move color first so it changes order from height width color to color height width 
#so this permute changes the ordering the cell is treated like a list like indexing dividig here by 255 is to make its range from 0 to 1 so sigmoid is applied later 
    images = torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0)  # -> (N, 3, 64, 64) in [0, 1]
    labels = torch.from_numpy(y).long()
    return images.contiguous(), labels
#contugous lay the data neatly in memory to be faster 

def make_loaders( # make batches into 128 image in one batch we cannot take all at once 
    npz_path: str,
    batch_size: int = 128,
    seed: int = 42,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """DataLoaders for TRAIN (shuffled) and VAL (fixed order)."""
    x_train, y_train = load_split(npz_path, "train")
    x_val, y_val = load_split(npz_path, "val")

    # A seeded generator makes the shuffle order the same every time we use the same seed.
    g = torch.Generator()
    g.manual_seed(seed)

    pin = torch.cuda.is_available()  # faster copies to the GPU
    train_loader = DataLoader(
        TensorDataset(x_train, y_train), # pair picture with label x picture features y labeling
        batch_size=batch_size, shuffle=True, generator=g,
        num_workers=num_workers, pin_memory=pin,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )
    return train_loader, val_loader


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/CSE473_T32/dataset/t32_imagenet64.npz"
    train_loader, val_loader = make_loaders(path, num_workers=0)
    xb, yb = next(iter(train_loader))
    print("TRAIN images:", len(train_loader.dataset), "| VAL images:", len(val_loader.dataset))
    print("one batch:", tuple(xb.shape), xb.dtype, f"min={xb.min():.3f} max={xb.max():.3f}")
    print("steps per epoch:", len(train_loader))