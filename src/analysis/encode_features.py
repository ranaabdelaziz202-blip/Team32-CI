"""Encode TRAIN / VAL / TEST images once with the frozen autoencoder (Stages 4-5).

The brief says: "encode the un-augmented images once with the frozen encoder, then
train a linear probe and an MLP with one hidden layer on their latent means."  This
script produces those cached feature tables.

Usage (from the repo root on Colab, after Stage 3):
    python -m src.analysis.encode_features \
        --npz /content/t32_imagenet64.npz \
        --ckpt /content/drive/MyDrive/CSE473_T32/checkpoints/ae_run3_latent256/model_best.pt \
        --out-dir /content/drive/MyDrive/CSE473_T32/features \
        --splits train,val

TEST features are never produced by default.  They are needed only for the single
final evaluation, so you must ask for them explicitly:
    ... --splits test --allow-test

Before writing anything, the script checks the checkpoint SHA-256 against
results/checkpoints.csv and recomputes VAL reconstruction MSE, exactly as Stage 3
did.  The autoencoder is the deterministic one approved by the TA, so ``z`` *is* the
latent mean; there is no sampling step.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from src.data.dataset import load_split
from src.models.autoencoder import ConvAutoencoder
from src.utils.checkpoint import compute_sha256

DEFAULT_RUN_ID = "ae_run3_latent256"


def registered_sha256(run_id: str, csv_path: str = "results/checkpoints.csv") -> Optional[str]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["run_id"] == run_id:
                return row["sha256"]
    return None


def logged_val_mse(run_id: str, runs_dir: str = "results/runs") -> Optional[float]:
    path = Path(runs_dir) / f"{run_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("metrics", {}).get("val_recon_mse_best")


def load_autoencoder(ckpt_path: str, latent_dim: int, device: torch.device) -> ConvAutoencoder:
    """Build the deterministic AE and load its registered weights (plain state_dict)."""
    model = ConvAutoencoder(latent_dim)
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def encode_split(model: ConvAutoencoder, images: torch.Tensor, device: torch.device,
                 batch_size: int = 256) -> Dict[str, object]:
    """Latent vectors of every image plus the reconstruction MSE per pixel value."""
    latents, sq_err, count = [], 0.0, 0
    for start in range(0, len(images), batch_size):
        x = images[start:start + batch_size].to(device)
        z = model.encode(x)
        recon = model.decoder(z)
        latents.append(z.cpu())
        sq_err += float(torch.sum((recon - x) ** 2))
        count += x.numel()
    return {"z": torch.cat(latents).numpy().astype(np.float32), "mse": sq_err / count}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--npz", required=True, help="t32_imagenet64.npz")
    p.add_argument("--ckpt", required=True, help="model_best.pt of the chosen autoencoder")
    p.add_argument("--out-dir", required=True, help="folder for the cached features (on Google Drive)")
    p.add_argument("--run-id", default=DEFAULT_RUN_ID)
    p.add_argument("--latent-dim", type=int, default=256)
    p.add_argument("--splits", default="train,val", help="comma-separated: train,val,test")
    p.add_argument("--allow-test", action="store_true",
                   help="required if 'test' is listed; only for the single final evaluation")
    p.add_argument("--skip-sha-check", action="store_true", help="only for testing with other weights")
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits: List[str] = [s.strip() for s in args.splits.split(",") if s.strip()]
    if "test" in splits and not args.allow_test:
        raise SystemExit("TEST features are for the single final evaluation: add --allow-test.")
    for split in splits:
        if split not in ("train", "val", "test"):
            raise SystemExit(f"unknown split {split!r}")

    sha = compute_sha256(args.ckpt)
    expected = registered_sha256(args.run_id)
    print(f"checkpoint SHA-256: {sha}")
    if not args.skip_sha_check:
        if expected is None:
            raise SystemExit(f"{args.run_id} is not listed in results/checkpoints.csv")
        if sha != expected:
            raise SystemExit(f"SHA-256 mismatch: results/checkpoints.csv lists {expected}")
        print("SHA-256 matches results/checkpoints.csv")

    model = load_autoencoder(args.ckpt, args.latent_dim, device)
    logged = logged_val_mse(args.run_id)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_id": args.run_id,
        "ckpt_sha256": sha,
        "latent_dim": args.latent_dim,
        "logged_val_recon_mse": logged,
        "splits": {},
        "note": "Deterministic AE: z is the latent mean (no sampling). Images in [0,1], "
                "channels first, no mean/std normalisation, no augmentation.",
    }
    for split in splits:
        x, y = load_split(args.npz, split, allow_test=(split == "test"))
        out = encode_split(model, x, device, args.batch_size)
        path = out_dir / f"{split}_latents_{args.run_id}.npz"
        np.savez_compressed(
            path,
            z=out["z"],
            y=y.numpy(),
            split_idx=np.arange(len(y)),
            run_id=args.run_id,
            ckpt_sha256=sha,
            split=np.array(split),
            recon_mse=out["mse"],
        )
        meta["splits"][split] = {
            "n": int(len(y)),
            "latent_dim": int(out["z"].shape[1]),
            "recon_mse": round(float(out["mse"]), 8),
            "file": path.name,
        }
        print(f"{split:>5}: {len(y):>5} images -> z {out['z'].shape}  recon MSE {out['mse']:.8f}  saved {path}")

    val_mse = meta["splits"].get("val", {}).get("recon_mse")
    if val_mse is not None and logged is not None and not args.skip_sha_check:
        if abs(val_mse - logged) > 1e-4:
            raise SystemExit(f"VAL MSE {val_mse} does not match the run record {logged}: wrong checkpoint or data")
        print(f"VAL MSE matches the run record ({logged:.8f})")

    (out_dir / f"features_meta_{args.run_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / f'features_meta_{args.run_id}.json'}")


if __name__ == "__main__":
    main()
