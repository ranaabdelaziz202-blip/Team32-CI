"""Evaluate one listed classifier checkpoint on VAL or TEST (brief: "one script that evaluates a listed checkpoint").

    python -m src.evaluation.evaluate_checkpoint --run-json <run record .json> --npz <t32_imagenet64.npz> --split val
    python -m src.evaluation.evaluate_checkpoint --run-json ... --split test --allow-test     # final evaluation only

The run record (Stage 4 / Stage 5 format) gives the model type, its config, the checkpoint path and its SHA-256.
The checkpoint hash is verified against the record (and results/checkpoints.csv when the run is listed there)
before anything is evaluated. TEST is refused unless --allow-test is given.
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.data.dataset import load_split
from src.models.autoencoder import ConvAutoencoder
from src.utils.checkpoint import compute_sha256

AE_MODELS = ("linear_probe", "mlp_probe", "fine_tuned", "supervised_baseline")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class AEClassifier(nn.Module):
    """Same parameter names as Member 4's ClassifierModel: encoder.* and head.* (head.0/head.2 for the MLP)."""

    def __init__(self, mlp_hidden: Optional[int] = None, latent_dim: int = 256, num_classes: int = 10):
        super().__init__()
        self.encoder = ConvAutoencoder(latent_dim).encoder
        if mlp_hidden is None:
            self.head = nn.Linear(latent_dim, num_classes)
        else:
            self.head = nn.Sequential(nn.Linear(latent_dim, mlp_hidden), nn.ReLU(inplace=True),
                                      nn.Linear(mlp_hidden, num_classes))

    def forward(self, x):
        return self.head(self.encoder(x))


class ResNet18Classifier(nn.Module):
    """Pretrained reference: images in [0,1] at 64x64 -> resized to input_size, ImageNet-normalised -> ResNet-18."""

    def __init__(self, input_size: int = 112, pretrained: bool = True, num_classes: int = 10):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        self.input_size = input_size
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        if x.shape[-1] != self.input_size:
            x = nn.functional.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear",
                                          align_corners=False)
        return self.net((x - self.mean) / self.std)


def build_model(record: dict) -> nn.Module:
    kind = record["model_type"]
    if kind in AE_MODELS:
        hidden = record["config"].get("hidden_dim") if kind == "mlp_probe" else None
        return AEClassifier(mlp_hidden=hidden)
    if kind == "pretrained_resnet18":
        return ResNet18Classifier(input_size=record["config"]["input_size"], pretrained=False)
    raise ValueError(f"unknown model_type {kind!r}")


def registered_sha(run_id: str, csv_path: str = "results/checkpoints.csv") -> Optional[str]:
    if not Path(csv_path).exists():
        return None
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == run_id:
                return row["sha256"]
    return None


def load_checked(record: dict, device: torch.device, csv_path: str = "results/checkpoints.csv") -> nn.Module:
    path = record["ckpt_path"]
    sha = compute_sha256(path)
    if sha != record["ckpt_sha256"]:
        raise ValueError(f"{record['run_id']}: checkpoint hash {sha} != run record {record['ckpt_sha256']}")
    listed = registered_sha(record["run_id"], csv_path)
    if listed is not None and listed != sha:
        raise ValueError(f"{record['run_id']}: checkpoint hash {sha} != results/checkpoints.csv {listed}")
    model = build_model(record)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device, bs: int = 256) -> Dict:
    model.eval()
    t0 = time.time()
    preds = torch.cat([model(x[i:i + bs].to(device)).argmax(1).cpu() for i in range(0, len(x), bs)]).numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = 1000.0 * (time.time() - t0) / len(x)
    y_np = y.numpy()
    return {
        "acc": float(accuracy_score(y_np, preds)),
        "macro_f1": float(f1_score(y_np, preds, average="macro", zero_division=0)),
        "confusion": confusion_matrix(y_np, preds, labels=list(range(10))).tolist(),
        "preds": preds.tolist(),
        "inference_ms_per_image": round(ms, 4),
    }


def evaluate_record(record: dict, npz: str, split: str, allow_test: bool = False,
                    device: Optional[torch.device] = None, csv_path: str = "results/checkpoints.csv") -> Dict:
    if split == "test" and not allow_test:
        raise PermissionError("TEST is evaluated once, at the very end: pass allow_test=True / --allow-test")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = load_split(npz, split, allow_test=(split == "test"))
    model = load_checked(record, device, csv_path)
    out = evaluate(model, x, y, device)
    out.update({"run_id": record["run_id"], "model_type": record["model_type"], "split": split,
                "ckpt_sha256": record["ckpt_sha256"], "n_images": int(len(y))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate one listed checkpoint on VAL or TEST.")
    ap.add_argument("--run-json", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--out", default=None, help="optional JSON file for the result")
    a = ap.parse_args()
    record = json.loads(Path(a.run_json).read_text(encoding="utf-8"))
    res = evaluate_record(record, a.npz, a.split, a.allow_test)
    print(f"{res['run_id']} on {a.split.upper()} ({res['n_images']} images): acc {res['acc']:.4f}  "
          f"macro-F1 {res['macro_f1']:.4f}  ({res['inference_ms_per_image']} ms/image)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
