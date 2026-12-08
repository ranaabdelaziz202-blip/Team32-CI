"""The one fixed augmentation used by every image-trained classifier (Milestone 1, Stage 4).

The brief requires *the same augmentation for every classifier trained on images*
(fine-tuned encoder, supervised baseline, pretrained reference).  We therefore keep
one tiny, explicit transform instead of a random pipeline that could differ between
runs:

    random crop 64x64 from a reflect-padded 72x72 image (pad = 4)
    random horizontal flip with probability 0.5

Nothing else is applied: no colour jitter, no rotation, no cutout.  Colour jitter
would change the very cue (background colour) that Stage 3 showed the autoencoder
relies on, and rotation is not meaningful for these ten classes at 64x64.  Cropping
and flipping are the two standard augmentations that do not invent new colours.

The transform works on a whole batch and uses an explicit ``torch.Generator``, so a
run that is interrupted and resumed reproduces the same augmentation for the same
steps.  Probing models are *not* trained on images: the brief says to encode the
un-augmented images once, so this module is never used for the linear/MLP probes.
"""

from typing import Optional

import torch
import torch.nn.functional as F

DEFAULT_PAD = 4
DEFAULT_FLIP_P = 0.5


def random_crop(x: torch.Tensor, pad: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Crop a random ``H x W`` window from each image after reflect-padding by ``pad``.

    x: (B, C, H, W) float tensor.  Returns (B, C, H, W).
    The crop offsets are drawn per image, so two images in a batch get different crops.
    """
    if pad <= 0:
        return x
    b, c, h, w = x.shape
    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")

    # Draw on CPU: a CPU generator can be saved in a checkpoint and restored exactly,
    # and it works whether the batch lives on CPU or CUDA.
    dy = torch.randint(0, 2 * pad + 1, (b,), generator=generator)
    dx = torch.randint(0, 2 * pad + 1, (b,), generator=generator)
    rows = dy[:, None] + torch.arange(h)[None, :]              # (B, H)
    cols = dx[:, None] + torch.arange(w)[None, :]              # (B, W)

    rows = rows.to(x.device)[:, None, :, None].expand(b, c, h, padded.shape[-1])
    cols = cols.to(x.device)[:, None, None, :].expand(b, c, h, w)
    cropped = torch.gather(padded, 2, rows)                    # (B, C, H, padded W)
    return torch.gather(cropped, 3, cols)                      # (B, C, H, W)


def random_flip(x: torch.Tensor, p: float, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Flip each image horizontally with probability ``p`` (independent per image)."""
    if p <= 0:
        return x
    b = x.shape[0]
    mask = (torch.rand(b, generator=generator) < p).to(x.device)
    out = x.clone()
    out[mask] = out[mask].flip(-1)
    return out


class FixedAugmentation:
    """Callable batch transform: reflect-pad + random crop, then random horizontal flip."""

    def __init__(self, pad: int = DEFAULT_PAD, flip_p: float = DEFAULT_FLIP_P) -> None:
        self.pad = int(pad)
        self.flip_p = float(flip_p)

    def __call__(self, x: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        return random_flip(random_crop(x, self.pad, generator), self.flip_p, generator)

    def to_dict(self) -> dict:
        return {"pad": self.pad, "flip_p": self.flip_p}
