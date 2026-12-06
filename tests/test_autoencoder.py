"""Shape and sanity tests for the T32 autoencoder. Run from the repo root with:  python -m pytest -v"""

import torch

from src.models.autoencoder import ConvAutoencoder, count_parameters


def test_output_shape_matches_input():
    model = ConvAutoencoder(latent_dim=64)
    x = torch.rand(4, 3, 64, 64)
    assert model(x).shape == x.shape


def test_latent_shape():
    for d in (32, 64, 256):
        model = ConvAutoencoder(latent_dim=d)
        z = model.encode(torch.rand(2, 3, 64, 64))
        assert z.shape == (2, d)


def test_output_range_is_0_to_1():
    model = ConvAutoencoder(latent_dim=64)
    y = model(torch.rand(2, 3, 64, 64))
    assert y.min() >= 0.0 and y.max() <= 1.0


def test_parameter_count_default():
    assert count_parameters(ConvAutoencoder(64)) == 1_243_203