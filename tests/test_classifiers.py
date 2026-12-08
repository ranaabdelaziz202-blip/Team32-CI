"""Shape and parameter-count tests for the Stage 4/5 classifiers (CPU)."""

import pytest
import torch

from src.models.autoencoder import Encoder, count_parameters
from src.models.classifiers import (
    MLPProbe,
    EncoderClassifier,
    LinearProbe,
    build_classifier,
    build_pretrained_resnet18,
    encoder_parameters,
    head_parameters,
)


def test_linear_probe_shape_and_size():
    model = LinearProbe(256, 10)
    assert model(torch.randn(6, 256)).shape == (6, 10)
    assert count_parameters(model) == 256 * 10 + 10


def test_mlp_probe_shape_and_size():
    model = MLPProbe(256, 128, 10)
    assert model(torch.randn(6, 256)).shape == (6, 10)
    assert count_parameters(model) == 256 * 128 + 128 + 128 * 10 + 10


def test_encoder_classifier_shapes_and_head_identity():
    model = EncoderClassifier(Encoder(256), 256, 10)
    x = torch.rand(3, 3, 64, 64)
    assert model(x).shape == (3, 10)
    assert model.features(x).shape == (3, 256)
    assert encoder_parameters(model) == 2_190_656
    assert head_parameters(model) == 256 * 10 + 10


def test_finetune_and_supervised_have_the_same_architecture():
    finetune = build_classifier("finetune", feature_dim=256, latent_dim=256, encoder=Encoder(256))
    supervised = build_classifier("supervised", feature_dim=256, latent_dim=256)
    assert count_parameters(finetune) == count_parameters(supervised) == 2_193_226


def test_build_classifier_rejects_unknown_kind():
    with pytest.raises(ValueError):
        build_classifier("not_a_model")


def test_finetune_requires_an_encoder():
    with pytest.raises(ValueError):
        build_classifier("finetune")


def test_resnet18_has_the_expected_output_and_parameter_count():
    model = build_pretrained_resnet18(10, pretrained=False)  # no download in tests
    assert model(torch.rand(2, 3, 64, 64)).shape == (2, 10)
    # torchvision ResNet-18 with a 10-class head instead of the 1,000-class head
    assert count_parameters(model) == 11_181_642
