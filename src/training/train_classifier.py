"""One unified, step-based classifier trainer for Milestone 1, Stages 4 and 5.

Every classifier follows exactly the same protocol, as the brief requires:

  * a fixed maximum number of optimiser STEPS (not epochs), so the 10% runs take
    the same budget as the 100% runs;
  * the same batch size, the same fixed augmentation for every image-trained model,
    the same VAL early-stopping rule, and the same selection metric;
  * at most 8 hyper-parameter trials per model, all at 100% of the labels; the chosen
    settings are reused unchanged at 10%;
  * one JSON run record per run (including interrupted runs) via the team RunLogger,
    with the member, commit, GPU, time, peak memory and per-eval history;
  * every run is resumable from a Drive checkpoint, including the random-number
    generator state, so a dropped Colab session continues the same batch stream.

Models (``model_kind``):
    linear_probe          cached frozen features -> Linear
    mlp_probe             cached frozen features -> Linear + ReLU + Linear
    finetune              AE encoder + Linear head, trained end to end (images)
    supervised            Encoder(256) from random init + same head (images)
    pretrained_resnet18   ImageNet-1k ResNet-18, new 10-class head (images)

Usage (one run, from the repo root on Colab):
    python -m src.training.train_classifier \
        --config configs/generated/clf_linear_100_trial1.json \
        --npz /content/t32_imagenet64.npz \
        --features-dir /content/drive/MyDrive/CSE473_T32/features \
        --ckpt-dir /content/drive/MyDrive/CSE473_T32/checkpoints \
        --member "Member 4"

Usually you do not call this directly: ``src.training.run_classifier_study`` builds
the trial/final configs from ``configs/clf_shared.json`` and ``configs/clf_trials.json``
and calls :func:`train` for each run.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.augment import FixedAugmentation
from src.data.classifier_data import (
    infinite_batches,
    load_features,
    load_images,
    load_index_column,
    sequential_batches,
    to_pretrained_input,
)
from src.models.autoencoder import ConvAutoencoder, count_parameters
from src.models.classifiers import build_classifier
from src.utils.checkpoint import compute_sha256, load_checkpoint, save_checkpoint
from src.utils.run_logger import RunLogger
from src.utils.seed import set_seed

DEFAULT_CONFIG = {
    "n_classes": 10,
    "feature_dim": 256,
    "latent_dim": 256,
    "hidden_dim": 256,
    "eval_every": 100,
    "patience_evals": 4,
    "weight_decay": 0.0,
    "eval_batch_size": 256,
    "pretrained_input_size": 224,
    "features_run_id": "ae_run3_latent256",
    "augment": {"pad": 4, "flip_p": 0.5},
    "subset_index": "results/splits/train_10pct_index.csv",
    "role": "trial",
    "study": "stage4",
    "description": "",
}

REQUIRED_KEYS = ("run_id", "model_kind", "label_fraction", "max_steps", "batch_size", "lr", "seed", "input_kind")


# --------------------------------------------------------------------------------------
# Metrics (pure functions, tested without a GPU)
# --------------------------------------------------------------------------------------

def confusion_matrix(logits: torch.Tensor, labels: torch.Tensor, n_classes: int = 10) -> torch.Tensor:
    """Rows = true class, columns = predicted class (counts on CPU)."""
    pred = logits.argmax(dim=1).detach().cpu()
    labels = labels.detach().cpu()
    cm = torch.zeros(n_classes, n_classes, dtype=torch.int64)
    for t, p in zip(labels, pred):
        cm[int(t), int(p)] += 1
    return cm


def macro_f1_from_confusion(cm: torch.Tensor) -> float:
    """Unweighted mean of the per-class F1 scores.

    A class with no true and no predicted images is skipped (its F1 is undefined).
    Classes that appear but are never predicted contribute F1 = 0, which is the
    conservative convention for macro-F1 on a fixed ten-class problem.
    """
    cm = cm.double()
    tp = torch.diag(cm)
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp
    denom = 2 * tp + fp + fn
    present = (cm.sum(dim=1) + cm.sum(dim=0)) > 0
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp_min(1e-12), torch.zeros_like(tp))
    return float(f1[present].mean()) if bool(present.any()) else 0.0


def top1_from_confusion(cm: torch.Tensor) -> float:
    total = int(cm.sum())
    return float(torch.diag(cm).sum()) / total if total else 0.0


def metrics_from_confusion(cm: torch.Tensor) -> Dict[str, Any]:
    """Top-1, macro-F1 and per-class precision/recall/F1 from a confusion matrix."""
    cm_d = cm.double()
    tp = torch.diag(cm_d)
    support = cm_d.sum(dim=1)
    predicted = cm_d.sum(dim=0)
    precision = torch.where(predicted > 0, tp / predicted.clamp_min(1e-12), torch.zeros_like(tp))
    recall = torch.where(support > 0, tp / support.clamp_min(1e-12), torch.zeros_like(tp))
    denom = precision + recall
    f1 = torch.where(denom > 0, 2 * precision * recall / denom.clamp_min(1e-12), torch.zeros_like(tp))
    return {
        "top1": top1_from_confusion(cm),
        "macro_f1": macro_f1_from_confusion(cm),
        "per_class": {
            str(c): {
                "precision": round(float(precision[c]), 4),
                "recall": round(float(recall[c]), 4),
                "f1": round(float(f1[c]), 4),
                "support": int(support[c]),
            }
            for c in range(cm.shape[0])
        },
        "confusion": cm.tolist(),
    }


# --------------------------------------------------------------------------------------
# Model construction (also used by the post-hoc checkpoint evaluator)
# --------------------------------------------------------------------------------------

def _load_ae_encoder(config: Dict[str, Any], device: torch.device) -> nn.Module:
    """Load the chosen autoencoder and return its encoder half, with a hash check."""
    ckpt = config.get("ae_checkpoint")
    if not ckpt:
        raise ValueError("finetune needs 'ae_checkpoint' in the config")
    if not Path(ckpt).exists():
        raise FileNotFoundError(f"autoencoder checkpoint not found: {ckpt}")
    expected = config.get("ae_sha256")
    if expected:
        actual = compute_sha256(ckpt)
        if actual != expected:
            raise ValueError(f"autoencoder SHA-256 mismatch: config says {expected}, file is {actual}")
    model = ConvAutoencoder(latent_dim=int(config["latent_dim"]))
    state = torch.load(ckpt, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    return model.encoder


def build_model_from_config(config: Dict[str, Any], device: torch.device,
                            pretrained: bool = True) -> nn.Module:
    """Build the model named in a run config and move it to ``device``."""
    kind = config["model_kind"]
    encoder = _load_ae_encoder(config, device) if kind == "finetune" else None
    model = build_classifier(
        kind,
        feature_dim=int(config["feature_dim"]),
        hidden_dim=int(config["hidden_dim"]),
        encoder=encoder,
        latent_dim=int(config["latent_dim"]),
        n_classes=int(config["n_classes"]),
        pretrained=pretrained,
    )
    return model.to(device)


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

def prepare_eval_batch(x: torch.Tensor, config: Dict[str, Any], device: torch.device) -> torch.Tensor:
    """Move a batch to the device and, for ResNet-18, resize/normalise to 224x224."""
    x = x.to(device, non_blocking=True)
    if config["model_kind"] == "pretrained_resnet18" and config["input_kind"] == "images":
        x = to_pretrained_input(x, int(config["pretrained_input_size"]))
    return x


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, config: Dict[str, Any],
             device: torch.device, batch_size: Optional[int] = None) -> Dict[str, Any]:
    """Loss, top-1, macro-F1, per-class metrics and confusion matrix on one split."""
    model.eval()
    batch_size = int(batch_size or config["eval_batch_size"])
    total_loss, total_n = 0.0, 0
    all_logits, all_labels = [], []
    for xb, yb in sequential_batches(x, y, batch_size):
        xb = prepare_eval_batch(xb, config, device)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        total_loss += float(F.cross_entropy(logits, yb, reduction="sum"))
        total_n += len(yb)
        all_logits.append(logits.cpu())
        all_labels.append(yb.cpu())
    cm = confusion_matrix(torch.cat(all_logits), torch.cat(all_labels), int(config["n_classes"]))
    out = metrics_from_confusion(cm)
    out["loss"] = total_loss / max(total_n, 1)
    return out


@torch.no_grad()
def inference_ms_per_image(model: nn.Module, x: torch.Tensor, config: Dict[str, Any],
                           device: torch.device, max_images: int = 512) -> float:
    """Mean forward-pass time per image on VAL, after a warm-up (CUDA synchronised)."""
    model.eval()
    n = min(len(x), max_images)
    x = x[:n]
    bs = int(config["eval_batch_size"])
    # warm-up: the first CUDA kernels are always slower
    xb = prepare_eval_batch(x[:min(n, bs)], config, device)
    _ = model(xb)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(0, n, bs):
        xb = prepare_eval_batch(x[i:i + bs], config, device)
        _ = model(xb)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - start) / max(n, 1)


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------

def load_training_data(config: Dict[str, Any], npz_path: str, features_dir: str
                       ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """TRAIN (optionally the fixed 10% subset) and VAL tensors for one run."""
    subset_index = None
    if int(config["label_fraction"]) == 10:
        subset_index = load_index_column(config["subset_index"])
    elif int(config["label_fraction"]) != 100:
        raise ValueError("label_fraction must be 100 or 10")

    if config["input_kind"] == "features":
        base = Path(features_dir)
        rid = config["features_run_id"]
        x_train, y_train = load_features(str(base / f"train_latents_{rid}.npz"), subset_index, rid)
        x_val, y_val = load_features(str(base / f"val_latents_{rid}.npz"), None, rid)
    elif config["input_kind"] == "images":
        x_train, y_train = load_images(npz_path, "train", subset_index)
        x_val, y_val = load_images(npz_path, "val")
    else:
        raise ValueError(f"unknown input_kind {config['input_kind']!r}")
    return x_train, y_train, x_val, y_val


# --------------------------------------------------------------------------------------
# Selection and early stopping
# --------------------------------------------------------------------------------------

def selection_key(metrics: Dict[str, Any]) -> Tuple[float, float, float]:
    """Higher is better: VAL macro-F1, then top-1, then lower loss."""
    return (float(metrics["val_macro_f1"]), float(metrics["val_top1"]), -float(metrics["val_loss"]))


def best_history_entry(history: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return max(history, key=selection_key) if history else None


def evals_since_best(history: List[Dict[str, Any]]) -> int:
    """How many evaluations have passed since the best one (for early stopping on resume)."""
    if not history:
        return 0
    best_i = max(range(len(history)), key=lambda i: selection_key(history[i]))
    return len(history) - 1 - best_i


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def train(
    config: Dict[str, Any],
    npz_path: str,
    features_dir: str,
    ckpt_dir: str,
    member: str,
    runs_dir: str = "results/runs",
) -> Dict[str, Any]:
    """Train one classifier run and return its RunLogger record."""
    cfg = {**DEFAULT_CONFIG, **config}
    missing = [k for k in REQUIRED_KEYS if k not in config]
    if missing:
        raise KeyError(f"config is missing {missing}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(int(cfg["seed"]))

    x_train, y_train, x_val, y_val = load_training_data(cfg, npz_path, features_dir)
    model = build_model_from_config(cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]),
                                  weight_decay=float(cfg["weight_decay"]))

    run_id = cfg["run_id"]
    run_dir = Path(ckpt_dir) / run_id
    last_path = run_dir / "last.pt"
    best_path = run_dir / "model_best.pt"
    final_path = run_dir / "model_final.pt"

    logger = RunLogger(run_id, member, cfg, seed=int(cfg["seed"]), runs_dir=runs_dir)
    state = load_checkpoint(str(last_path), model, optimizer, None, device=str(device))
    start_step = int(state["step"])
    history = [h for h in logger.record["metrics"].get("history", []) if h["step"] <= start_step]
    best = best_history_entry(history)
    best_key = selection_key(best) if best else (-1.0, -1.0, -1e9)

    generator = torch.Generator()
    generator.manual_seed(int(cfg["seed"]))
    if state["resumed"] and isinstance(state.get("extra"), dict) and "rng_state" in state["extra"]:
        generator.set_state(state["extra"]["rng_state"])
    if state["resumed"]:
        print(f"Resuming {run_id} from step {start_step}")

    augment = FixedAugmentation(**cfg["augment"]) if cfg["input_kind"] == "images" else None
    batches = infinite_batches(x_train, y_train, int(cfg["batch_size"]), generator)
    eval_every = int(cfg["eval_every"])
    patience = int(cfg["patience_evals"])
    max_steps = int(cfg["max_steps"])
    interval_loss, interval_n = 0.0, 0
    early_stopped = False

    # A run may be resumed after the early-stopping rule has already fired in a
    # previous session (for example the session died while writing the final weights).
    # Do not train further in that case.
    if history and evals_since_best(history) >= patience:
        print(f"Resuming {run_id}: early stopping was already triggered at step {history[-1]['step']}")
        start_step = max_steps
        early_stopped = True

    try:
        for step in range(start_step, max_steps):
            xb, yb = next(batches)
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            if cfg["input_kind"] == "images":
                xb = augment(xb, generator)
                if cfg["model_kind"] == "pretrained_resnet18":
                    xb = to_pretrained_input(xb, int(cfg["pretrained_input_size"]))

            model.train()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            interval_loss += float(loss.item())
            interval_n += 1

            if (step + 1) % eval_every == 0 or (step + 1) == max_steps:
                val = evaluate(model, x_val, y_val, cfg, device)
                entry = {
                    "step": step + 1,
                    "train_loss": interval_loss / max(interval_n, 1),
                    "val_loss": round(val["loss"], 6),
                    "val_top1": round(val["top1"], 4),
                    "val_macro_f1": round(val["macro_f1"], 4),
                }
                history.append(entry)
                interval_loss, interval_n = 0.0, 0

                if selection_key(entry) > best_key:
                    best, best_key = entry, selection_key(entry)
                    best_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), best_path)

                save_checkpoint(
                    str(last_path), model, optimizer, None,
                    epoch=0, step=step + 1, best_val_metric=best_key[0],
                    extra={"rng_state": generator.get_state(),
                           "best_step": best["step"] if best else None,
                           "evals_since_best": evals_since_best(history)},
                )
                logger.update({
                    "history": history,
                    "best_step": best["step"] if best else None,
                    "val_macro_f1_best": best["val_macro_f1"] if best else None,
                    "val_top1_best": best["val_top1"] if best else None,
                    "val_loss_best": best["val_loss"] if best else None,
                    "steps_done": step + 1,
                }, status="running")

                print(f"[{run_id}] step {step + 1:>4}/{max_steps}  train_loss={entry['train_loss']:.4f}  "
                      f"val_loss={entry['val_loss']:.4f}  val_top1={entry['val_top1']:.4f}  "
                      f"val_macroF1={entry['val_macro_f1']:.4f}")

                if evals_since_best(history) >= patience:
                    early_stopped = True
                    print(f"[{run_id}] early stop: no VAL macro-F1 improvement in {patience} evaluations")
                    break

    except BaseException:
        logger.update({"history": history}, status="interrupted")
        raise

    torch.save(model.state_dict(), final_path)
    inference_ms = inference_ms_per_image(model, x_val, cfg, device)
    encoder = getattr(model, "encoder", None)
    final = {
        "history": history,
        "best_step": best["step"] if best else None,
        "val_macro_f1_best": best["val_macro_f1"] if best else None,
        "val_top1_best": best["val_top1"] if best else None,
        "val_loss_best": best["val_loss"] if best else None,
        "val_macro_f1_final": history[-1]["val_macro_f1"] if history else None,
        "val_top1_final": history[-1]["val_top1"] if history else None,
        "steps_done": history[-1]["step"] if history else 0,
        "early_stopped": early_stopped,
        "num_params": count_parameters(model),
        "encoder_params": count_parameters(encoder) if encoder is not None else 0,
        "inference_ms_per_image": round(inference_ms, 3),
        "train_subset_size": int(len(x_train)),
        "val_size": int(len(x_val)),
        "best_weights": str(best_path),
        "final_weights": str(final_path),
    }
    logger.update(final, status="completed")
    print(f"[{run_id}] done: best VAL macro-F1 {final['val_macro_f1_best']} at step {final['best_step']} "
          f"(early_stopped={early_stopped}), {logger.record['training_time_sec']:.0f}s, "
          f"peak GPU {logger.record['peak_gpu_memory_mb']} MB")
    return logger.record


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train one T32 classifier run.")
    parser.add_argument("--config", required=True, help="JSON run config")
    parser.add_argument("--npz", required=True, help="t32_imagenet64.npz")
    parser.add_argument("--features-dir", default="features",
                        help="folder with the cached encoder features (probes only)")
    parser.add_argument("--ckpt-dir", required=True, help="checkpoint folder (Google Drive)")
    parser.add_argument("--member", required=True)
    parser.add_argument("--runs-dir", default="results/runs")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    train(config, args.npz, args.features_dir, args.ckpt_dir, args.member, args.runs_dir)


if __name__ == "__main__":
    main()
