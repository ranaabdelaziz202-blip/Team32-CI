"""Tests for the fixed Stage 4 augmentation (CPU, no dataset needed)."""

import torch

from src.data.augment import FixedAugmentation, random_crop, random_flip


def test_crop_shape_range_and_determinism():
    x = torch.rand(4, 3, 64, 64)
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    a = random_crop(x, pad=4, generator=g1)
    b = random_crop(x, pad=4, generator=g2)
    assert a.shape == (4, 3, 64, 64)
    assert a.min() >= 0.0 and a.max() <= 1.0
    assert torch.equal(a, b), "same generator state must give the same crop"


def test_crop_actually_crops_at_least_some_pixels():
    x = torch.rand(8, 3, 64, 64)
    g = torch.Generator().manual_seed(0)
    out = random_crop(x, pad=4, generator=g)
    # reflect padding can repeat pixels, but with 8 independent random crops the
    # result must differ from the input as a whole (probability of a bug is tiny).
    assert not torch.equal(out, x)


def test_flip_probabilities():
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    assert torch.equal(random_flip(x, p=0.0, generator=torch.Generator().manual_seed(0)), x)
    flipped = random_flip(x, p=1.0, generator=torch.Generator().manual_seed(0))
    assert torch.equal(flipped, x.flip(-1))


def test_fixed_augmentation_pipeline():
    aug = FixedAugmentation(pad=4, flip_p=0.5)
    x = torch.rand(5, 3, 64, 64)
    out = aug(x, torch.Generator().manual_seed(42))
    assert out.shape == x.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert aug.to_dict() == {"pad": 4, "flip_p": 0.5}
