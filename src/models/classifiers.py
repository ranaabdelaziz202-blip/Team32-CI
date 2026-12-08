"""Classifiers for Milestone 1, Stage 4/5 (AE-based classifiers and baselines).

Five models are compared, exactly as the sequential work division asks:

    linear_probe          frozen AE encoder -> one Linear(256, 10)
    mlp_probe             frozen AE encoder -> Linear(256, hidden) + ReLU + Linear(hidden, 10)
    finetune              AE encoder + Linear(256, 10), all weights trained end to end
    supervised            Encoder(256) from random init + the *same* Linear(256, 10) head
    pretrained_resnet18   ImageNet-1k ResNet-18 (torchvision) with a new Linear(512, 10) head

Design choice that makes the comparison clean: ``finetune`` and ``supervised`` use
exactly the same encoder architecture and the same one-layer head.  The only
difference is the starting point of the encoder (AE weights vs random numbers), so a
difference in their scores is attributable to unsupervised pretraining, not to a
different head.  The linear and MLP probes consume the frozen encoder's cached
un-augmented features, so no encoder is instantiated for them at training time.

The autoencoder in this project is the deterministic variant approved by the TA, so
the encoder output is the latent mean itself; there is no sampled latent to explain
(as there would be for a VAE).

No pretrained weights are used for the four non-pretrained models.  The ResNet-18
reference is the one explicitly allowed pretrained network, used only as an upper
reference and compared with the others on TEST only.
"""

from typing import Optional

import torch
import torch.nn as nn

from src.models.autoencoder import Encoder, count_parameters

N_CLASSES = 10
DEFAULT_FEATURE_DIM = 256
DEFAULT_HIDDEN_DIM = 256
PRETRAINED_INPUT_SIZE = 224


class LinearProbe(nn.Module):
    """A single linear layer on top of the frozen encoder features."""

    def __init__(self, feature_dim: int = DEFAULT_FEATURE_DIM, n_classes: int = N_CLASSES) -> None:
        super().__init__()
        self.fc = nn.Linear(feature_dim, n_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z)


class MLPProbe(nn.Module):
    """One hidden layer with ReLU, then the 10-class output."""

    def __init__(self, feature_dim: int = DEFAULT_FEATURE_DIM, hidden_dim: int = DEFAULT_HIDDEN_DIM,
                 n_classes: int = N_CLASSES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class EncoderClassifier(nn.Module):
    """An encoder followed by a one-layer classification head.

    Used for the fine-tuned encoder (encoder starts from the AE) and for the
    supervised baseline (encoder starts from random numbers).
    """

    def __init__(self, encoder: nn.Module, feature_dim: int = DEFAULT_FEATURE_DIM,
                 n_classes: int = N_CLASSES) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(feature_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


def build_pretrained_resnet18(n_classes: int = N_CLASSES, pretrained: bool = True) -> nn.Module:
    """ResNet-18 with a fresh 10-class head.  ``pretrained=False`` is for unit tests only."""
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def build_classifier(
    kind: str,
    feature_dim: int = DEFAULT_FEATURE_DIM,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    encoder: Optional[nn.Module] = None,
    latent_dim: int = DEFAULT_FEATURE_DIM,
    n_classes: int = N_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """Build one classifier by name.

    kind:
        linear_probe / mlp_probe     probes on cached features (no encoder)
        finetune                     EncoderClassifier; ``encoder`` must be supplied
        supervised                   EncoderClassifier with a fresh Encoder(latent_dim)
        pretrained_resnet18          torchvision ResNet-18 with a 10-class head

    ``pretrained`` is passed only to the ResNet builder; unit tests set it to False.
    """
    if kind == "linear_probe":
        return LinearProbe(feature_dim, n_classes)
    if kind == "mlp_probe":
        return MLPProbe(feature_dim, hidden_dim, n_classes)
    if kind == "finetune":
        if encoder is None:
            raise ValueError("finetune needs the autoencoder's encoder (pass encoder=...)")
        return EncoderClassifier(encoder, feature_dim, n_classes)
    if kind == "supervised":
        return EncoderClassifier(Encoder(latent_dim), feature_dim, n_classes)
    if kind == "pretrained_resnet18":
        return build_pretrained_resnet18(n_classes, pretrained=pretrained)
    raise ValueError(f"unknown classifier kind {kind!r}")


def encoder_parameters(model: nn.Module) -> int:
    """Trainable parameters inside ``model.encoder`` (0 for probes and ResNet-18)."""
    encoder = getattr(model, "encoder", None)
    return count_parameters(encoder) if encoder is not None else 0


def head_parameters(model: nn.Module) -> int:
    """Trainable parameters outside the encoder."""
    return count_parameters(model) - encoder_parameters(model)


if __name__ == "__main__":
    for kind in ("linear_probe", "mlp_probe", "finetune", "supervised"):
        model = build_classifier(kind, latent_dim=256,
                                 encoder=Encoder(256) if kind == "finetune" else None)
        print(f"{kind:>14}: {count_parameters(model):>10,} trainable parameters "
              f"(encoder {encoder_parameters(model):,}, head {head_parameters(model):,})")
    model = build_pretrained_resnet18(pretrained=False)
    print(f"{'resnet18':>14}: {count_parameters(model):>10,} trainable parameters")
