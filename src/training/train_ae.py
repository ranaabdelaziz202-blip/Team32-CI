"""Train one autoencoder run (Milestone 1, Step 2).

Usage (from the repo root, e.g. on Colab):
    python -m src.training.train_ae --config configs/ae_run1_default.json \
        --npz /content/drive/MyDrive/CSE473_T32/dataset/t32_imagenet64.npz \
        --ckpt-dir /content/drive/MyDrive/CSE473_T32/checkpoints \
        --member "Reem"

What one run does:
  * trains the autoencoder on TRAIN for a fixed number of epochs,
  * after every epoch measures the reconstruction error (MSE per pixel) on VAL,
  * keeps the weights of the epoch with the LOWEST VAL error (model_best.pt):
    every run trains for the same number of epochs, and the epoch is chosen on VAL,
  * after every epoch saves a checkpoint to Drive, so a dropped Colab session
    can resume from where it stopped (just run the same command again),
  * writes results/runs/<run_id>.json (time, peak GPU memory, metrics) with
    the team's RunLogger, including failed or interrupted runs.

Denoising (Run 4): noise is added to the INPUT only; the loss is computed
against the CLEAN image. VAL is always measured on clean inputs, so all four
runs are compared with the same metric.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F

from src.data.dataset import make_loaders
from src.models.autoencoder import ConvAutoencoder, count_parameters
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.run_logger import RunLogger
from src.utils.seed import set_seed

REQUIRED_KEYS = ("run_id", "latent_dim", "epochs", "batch_size", "lr", "seed", "noise_std")


def add_noise(x: torch.Tensor, noise_std: float) -> torch.Tensor:
    """Gaussian noise on the input, clipped back to the valid pixel range [0, 1]."""
    if noise_std <= 0:
        return x
    return (x + noise_std * torch.randn_like(x)).clamp(0.0, 1.0)


@torch.no_grad()
def evaluate_mse(model: torch.nn.Module, loader, device: torch.device) -> float:
    """Mean squared error per pixel over a whole split (clean input, clean target)."""
    model.eval()
    total_sq_err, total_count = 0.0, 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        recon = model(x)
        total_sq_err += F.mse_loss(recon, x, reduction="sum").item()
        total_count += x.numel()
    return total_sq_err / total_count


def train(
    config: Dict[str, Any],
    npz_path: str,
    ckpt_dir: str,
    member: str,
    runs_dir: str = "results/runs",
    num_workers: int = 2,
) -> Dict[str, Any]:
    missing = [k for k in REQUIRED_KEYS if k not in config]
    if missing:
        raise KeyError(f"config is missing {missing}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(config["seed"])

    train_loader, val_loader = make_loaders(
        npz_path, batch_size=config["batch_size"], seed=config["seed"], num_workers=num_workers
    )
    model = ConvAutoencoder(latent_dim=config["latent_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    run_id = config["run_id"]
    ckpt_path = Path(ckpt_dir) / run_id / "last.pt"
    logger = RunLogger(run_id, member, config, seed=config["seed"], runs_dir=runs_dir)

    # Resume if a checkpoint exists (returns epoch 0 if this is a fresh run).
    state = load_checkpoint(str(ckpt_path), model, optimizer, None, device=str(device))
    start_epoch, step = state["epoch"], state["step"]
    history = list(logger.record["metrics"].get("history", []))[:start_epoch]
    best_path = Path(ckpt_dir) / run_id / "model_best.pt"
    best = min(history, key=lambda h: h["val_mse"]) if history else None
    best_val = best["val_mse"] if best else float("inf")
    best_epoch = best["epoch"] if best else 0
    if state["resumed"]:
        print(f"Resuming {run_id} from epoch {start_epoch} (step {step})")

    try:
        for epoch in range(start_epoch, config["epochs"]):
            model.train()
            running_loss, n_batches = 0.0, 0
            for x, _ in train_loader:  # labels are ignored: the autoencoder learns without them
                x = x.to(device, non_blocking=True)
                recon = model(add_noise(x, config["noise_std"]))
                loss = F.mse_loss(recon, x)  # always compared with the CLEAN image
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                n_batches += 1
                step += 1

            train_mse = running_loss / n_batches
            val_mse = evaluate_mse(model, val_loader, device)
            history.append({"epoch": epoch + 1, "step": step, "train_mse": train_mse, "val_mse": val_mse})
            print(f"[{run_id}] epoch {epoch + 1}/{config['epochs']}  train_mse={train_mse:.5f}  val_mse={val_mse:.5f}")

            if val_mse < best_val:  # new lowest VAL error: keep these weights
                best_val, best_epoch = val_mse, epoch + 1
                best_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), best_path)

            save_checkpoint(str(ckpt_path), model, optimizer, None, epoch=epoch + 1, step=step, best_val_metric=best_val)
            logger.update({"history": history, "best_epoch": best_epoch, "val_recon_mse_best": best_val},
                          status="running")

    except BaseException:
        # Covers crashes and Ctrl+C / stopped cells: the run is still recorded.
        logger.update({"history": history}, status="interrupted")
        raise

    # Last-epoch weights, kept for comparison; the model used later is model_best.pt.
    final_path = Path(ckpt_dir) / run_id / "model_final.pt"
    torch.save(model.state_dict(), final_path)

    final = {
        "val_recon_mse_best": best_val,           # the number used to compare runs (Table 1.2)
        "best_epoch": best_epoch,
        "val_recon_mse_final": history[-1]["val_mse"] if history else None,
        "train_recon_mse_final": history[-1]["train_mse"] if history else None,
        "epochs_done": len(history),
        "steps_done": step,
        "num_params": count_parameters(model),
        "best_weights": str(best_path),
        "final_weights": str(final_path),
        "history": history,
    }
    logger.update(final, status="completed")
    print(f"[{run_id}] done: best VAL MSE {best_val:.5f} at epoch {best_epoch} "
          f"(last epoch {final['val_recon_mse_final']:.5f}), "
          f"time {logger.record['training_time_sec']:.0f}s, peak GPU {logger.record['peak_gpu_memory_mb']} MB")
    return logger.record


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one T32 autoencoder run.")
    parser.add_argument("--config", required=True, help="path to a JSON config in configs/")
    parser.add_argument("--npz", required=True, help="path to t32_imagenet64.npz")
    parser.add_argument("--ckpt-dir", required=True, help="checkpoint folder (on Google Drive)")
    parser.add_argument("--member", required=True, help="who ran it, recorded in the run JSON")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    train(config, args.npz, args.ckpt_dir, args.member, args.runs_dir, args.num_workers)


if __name__ == "__main__":
    main()