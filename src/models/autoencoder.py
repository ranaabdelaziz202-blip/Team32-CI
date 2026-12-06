"""Convolutional autoencoder for Team T32 (CSE473, Milestone 1, Step 2).

Built from scratch with standard PyTorch layers; no pretrained weights.

Shapes (batch dimension B omitted):
    Encoder: 3x64x64 -> 32x32x32 -> 64x16x16 -> 128x8x8 -> flatten 8192 -> latent_dim
    Decoder: latent_dim -> 8192 -> 128x8x8 -> 64x16x16 -> 32x32x32 -> 3x64x64

With latent_dim = 64 the model has 1,243,203 trainable parameters
(the same design as slide 15 of the TA's Milestone 1 slides).
"""

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Squeezes a 3x64x64 image (values in [0, 1]) into a latent vector."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            # stride 2 halves height and width; padding 1 keeps the sizes exact
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),    # -> 32x32x32
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),   # -> 64x16x16
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # -> 128x8x8
            nn.ReLU(),
        )
        self.flatten = nn.Flatten()                  # 128*8*8 = 8192 numbers
        self.fc = nn.Linear(128 * 8 * 8, latent_dim)  # no activation: latent can be any real number

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(self.conv(x)))


class Decoder(nn.Module):
    """Rebuilds a 3x64x64 image from a latent vector (mirror of the encoder)."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 8 * 8)
        self.deconv = nn.Sequential(
            # transposed conv with stride 2 doubles height and width;
            # output_padding=1 makes 8 -> 16 exactly (instead of 15)
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),  # -> 64x16x16
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),   # -> 32x32x32
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),    # -> 3x64x64
            nn.Sigmoid(),  # squashes outputs into [0, 1], the same range as the input pixels
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(-1, 128, 8, 8)  # "reshape": no weights
        return self.deconv(x)


class ConvAutoencoder(nn.Module):
    """Encoder + decoder. forward() returns the rebuilt image."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Latent vector only (used in Step 3 and by the classifiers in Step 4)."""
        return self.encoder(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for d in (32, 64, 256):
        m = ConvAutoencoder(d)
        print(f"latent {d:>3}: {count_parameters(m):,} trainable parameters")