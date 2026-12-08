"""Encode every VAL image once with the chosen autoencoder (Milestone 1, Step 3).

Usage (from the repo root, on Colab):
    python -m src.analysis.encode_val \
        --npz  /content/drive/MyDrive/CSE473_T32/dataset/t32_imagenet64.npz \
        --ckpt /content/drive/MyDrive/CSE473_T32/checkpoints/ae_run3_latent256/model_best.pt \
        --out  /content/drive/MyDrive/CSE473_T32/latents/val_latents_ae_run3.npz

What it does:
  1. checks the checkpoint's SHA-256 against results/checkpoints.csv, so we
     know we are analysing exactly the autoencoder Member 2 registered,
  2. loads ConvAutoencoder(latent_dim) and puts it in eval mode,
  3. encodes the VAL images once, with no augmentation and no gradients,
  4. as a check that the right weights were loaded, rebuilds VAL and
     recomputes the reconstruction MSE per pixel; it must match the
     val_recon_mse_best Member 2 logged for the same run,
  5. saves the latent table (one row per VAL image) to a .npz cache that
     the latent map, traversal and interpolation scripts read.

Only VAL is used. TEST is never loaded.
The cache is data, so it lives on Drive, not in Git (*.npz is git-ignored).
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from src.data.dataset import load_split
from src.models.autoencoder import ConvAutoencoder
from src.utils.checkpoint import compute_sha256

DEFAULT_RUN_ID = "ae_run3_latent256"


def registered_sha256(run_id: str, csv_path: str = "results/checkpoints.csv") -> Optional[str]:
    """SHA-256 that results/checkpoints.csv lists for this run, or None if the run is not listed."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == run_id:
                return row["sha256"]
    return None


def logged_val_mse(run_id: str, runs_dir: str = "results/runs") -> Optional[float]:
    """val_recon_mse_best that Member 2's run record logged for this run."""
    path = Path(runs_dir) / f"{run_id}.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("metrics", {}).get("val_recon_mse_best")


def load_autoencoder(ckpt_path: str, latent_dim: int, device: torch.device) -> ConvAutoencoder:
    """Build the model and load model_best.pt (a plain state_dict saved by train_ae.py)."""
    model = ConvAutoencoder(latent_dim)
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:  # also accept a last.pt-style checkpoint
        state = state["model_state_dict"]
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def encode_and_check(model: ConvAutoencoder, images: torch.Tensor, device: torch.device,
                     batch_size: int = 256) -> Dict[str, np.ndarray]:
    """Latent vector of every image, plus the reconstruction MSE per pixel over all of them."""
    latents, sq_err, count = [], 0.0, 0
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size].to(device)
        z = model.encode(x)
        recon = model.decoder(z)
        latents.append(z.cpu())
        sq_err += torch.sum((recon - x) ** 2).item()
        count += x.numel()
    return {"z": torch.cat(latents).numpy().astype(np.float32), "val_mse": sq_err / count}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", required=True, help="t32_imagenet64.npz")
    p.add_argument("--ckpt", required=True, help="model_best.pt of the chosen autoencoder")
    p.add_argument("--out", required=True, help="where to write the VAL latent cache (.npz, on Drive)")
    p.add_argument("--run-id", default=DEFAULT_RUN_ID, help="run_id of the chosen autoencoder")
    p.add_argument("--latent-dim", type=int, default=256)
    p.add_argument("--skip-sha-check", action="store_true", help="only for testing with other weights")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Same weights as the ones registered in Table 1.2?
    sha = compute_sha256(args.ckpt)
    expected = registered_sha256(args.run_id)
    print(f"checkpoint SHA-256: {sha}")
    if not args.skip_sha_check:
        if expected is None:
            raise SystemExit(f"{args.run_id} is not listed in results/checkpoints.csv")
        if sha != expected:
            raise SystemExit(f"SHA-256 mismatch: results/checkpoints.csv lists {expected}")
        print("SHA-256 matches results/checkpoints.csv")

    # 2-4. Encode VAL once and recompute the VAL reconstruction error.
    model = load_autoencoder(args.ckpt, args.latent_dim, device)
    images, labels = load_split(args.npz, "val")
    out = encode_and_check(model, images, device)
    logged = logged_val_mse(args.run_id)
    print(f"VAL images encoded: {out['z'].shape[0]}  latent size: {out['z'].shape[1]}")
    print(f"VAL recon MSE now: {out['val_mse']:.6f}  logged by Member 2: {logged}")
    if logged is not None and not args.skip_sha_check and abs(out["val_mse"] - logged) > 1e-4:
        raise SystemExit("VAL MSE does not match the run record: wrong checkpoint or wrong data")

    # 5. Save the cache. Row i is VAL image i, the same order as results/splits/val_index.csv.
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        z=out["z"],
        y=labels.numpy(),
        split_idx=np.arange(len(labels)),
        run_id=args.run_id,
        ckpt_sha256=sha,
        val_mse=out["val_mse"],
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
