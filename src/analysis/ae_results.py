"""Table 1.2, Fig. 2 and Fig. 3 for the autoencoder study (Milestone 1, Step 2).

Usage on Colab, from the repo root:
    python -m src.analysis.ae_results \
        --npz /content/drive/MyDrive/.../t32_imagenet64.npz \
        --ckpt-dir /content/drive/MyDrive/T32_checkpoints

Everything is computed from saved files, so the TA can regenerate it:
  * Table 1.2 <- results/runs/<run_id>.json (written during training)
  * Fig. 2    <- the per-epoch history inside the same JSON files
  * Fig. 3    <- each run's model_best.pt applied to VAL images (never TEST)
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # draw to files, no screen needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import torch  # noqa: E402

from src.data.dataset import load_split  # noqa: E402
from src.models.autoencoder import ConvAutoencoder  # noqa: E402

# The four controlled runs, in the order they are discussed in the report.
RUNS = [
    ("ae_run1_default", "Run 1: default (latent 64)"),
    ("ae_run2_latent32", "Run 2: latent 32"),
    ("ae_run3_latent256", "Run 3: latent 256"),
    ("ae_run4_denoising", "Run 4: denoising (latent 64, noise 0.1)"),
]
DENOISING_RUN = "ae_run4_denoising"


def load_runs(runs_dir: str, run_ids: List[str]) -> Dict[str, dict]:
    """Read the JSON record of each run; stop with a clear message if one is missing or unfinished."""
    records = {}
    for run_id in run_ids:
        path = Path(runs_dir) / f"{run_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing run record: {path}")
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("status") != "completed":
            raise ValueError(f"{run_id} is not completed (status: {rec.get('status')})")
        records[run_id] = rec
    return records


def choose_run(records: Dict[str, dict]) -> str:
    """The selection rule stated before training: lowest best-epoch VAL reconstruction MSE."""
    return min(records, key=lambda r: records[r]["metrics"]["val_recon_mse_best"])


def write_table(records: Dict[str, dict], chosen: str, out_csv: str) -> List[dict]:
    """Table 1.2: one row per run."""
    rows = []
    for run_id, label in RUNS:
        if run_id not in records:
            continue
        rec, m = records[run_id], records[run_id]["metrics"]
        rows.append({
            "Run": label,
            "Run_ID": run_id,
            "Latent_dim": rec["config"]["latent_dim"],
            "Noise_std": rec["config"]["noise_std"],
            "Params": m["num_params"],
            "VAL_recon_MSE_best": round(m["val_recon_mse_best"], 5),
            "Best_epoch": m["best_epoch"],
            "VAL_recon_MSE_last_epoch": round(m["val_recon_mse_final"], 5),
            "Epochs": m["epochs_done"],
            "Train_time_s": round(rec["training_time_sec"]),
            "Peak_GPU_MB": rec["peak_gpu_memory_mb"],
            "Sessions": rec.get("sessions", 1),
            "Chosen": "yes" if run_id == chosen else "",
        })
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_curves(records: Dict[str, dict], chosen: str, out_png: str) -> None:
    """Fig. 2: TRAIN and VAL error per epoch, one panel per run, best epoch marked."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    # Epochs 1-2 are far higher than the rest; scale the y-axis to epoch 3 onwards so the
    # region around the best epoch is readable (those first points are cut off at the top).
    values = [h[k] for r in records.values() for h in r["metrics"]["history"]
              for k in ("train_mse", "val_mse")]
    later = [h[k] for r in records.values() for h in r["metrics"]["history"] if h["epoch"] >= 3
             for k in ("train_mse", "val_mse")]
    y_top = 1.15 * max(later or values)
    for ax, (run_id, label) in zip(axes.flat, RUNS):
        if run_id not in records:
            ax.set_visible(False)
            continue
        m = records[run_id]["metrics"]
        epochs = [h["epoch"] for h in m["history"]]
        train_label = "TRAIN (noisy input)" if run_id == DENOISING_RUN else "TRAIN"
        ax.plot(epochs, [h["train_mse"] for h in m["history"]], label=train_label, color="#4C72B0")
        ax.plot(epochs, [h["val_mse"] for h in m["history"]], label="VAL", color="#DD8452")
        ax.axvline(m["best_epoch"], color="grey", linestyle="--", linewidth=1)
        ax.annotate(f"best VAL {m['val_recon_mse_best']:.5f}\n(epoch {m['best_epoch']})",
                    xy=(m["best_epoch"], m["val_recon_mse_best"]), xytext=(8, 18),
                    textcoords="offset points", fontsize=8)
        title = label + ("  [chosen]" if run_id == chosen else "")
        ax.set_title(title, fontsize=10, fontweight="bold" if run_id == chosen else "normal")
        ax.set_ylim(0, y_top)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("reconstruction MSE per pixel value")
    fig.suptitle("Fig. 2: Autoencoder training curves (dashed line = epoch kept, lowest VAL error)")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def first_val_index_per_class(labels: torch.Tensor, n_classes: int = 10) -> List[int]:
    """The first VAL image of each class: a fixed, reproducible choice (not cherry-picked)."""
    return [int((labels == c).nonzero()[0]) for c in range(n_classes)]


@torch.no_grad()
def reconstruct(weights_path: str, latent_dim: int, images: torch.Tensor) -> torch.Tensor:
    model = ConvAutoencoder(latent_dim=latent_dim)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()
    return model(images)


def plot_reconstructions(npz_path: str, ckpt_dir: str, records: Dict[str, dict], chosen: str,
                         class_names: List[str], out_png: str) -> None:
    """Fig. 3: one VAL image per class (top row) and its rebuild by each run's best weights."""
    x_val, y_val = load_split(npz_path, "val")
    idx = first_val_index_per_class(y_val, len(class_names))
    originals = x_val[idx]

    # chosen run first, then the others in run order
    order = [chosen] + [r for r, _ in RUNS if r != chosen and r in records]
    labels = dict(RUNS)
    rows = [("Original (VAL)", originals)]
    for run_id in order:
        weights = Path(ckpt_dir) / run_id / "model_best.pt"
        recon = reconstruct(str(weights), records[run_id]["config"]["latent_dim"], originals)
        mse = records[run_id]["metrics"]["val_recon_mse_best"]
        name = labels[run_id].split(":")[0] + (" (chosen)" if run_id == chosen else "")
        rows.append((f"{name}\nlatent {records[run_id]['config']['latent_dim']}\nVAL MSE {mse:.4f}", recon))

    n_rows, n_cols = len(rows), len(class_names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.45 * n_cols + 1.6, 1.5 * n_rows + 0.6))
    for r, (row_label, imgs) in enumerate(rows):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(imgs[c].permute(1, 2, 0).clamp(0, 1).numpy())  # (3,64,64) -> (64,64,3) for display
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(class_names[c], fontsize=8)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle("Fig. 3: VAL originals and their rebuilds (best-VAL-epoch weights of each run)")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def read_class_names(table_1_1: str = "results/tables/table_1_1_dataset.csv") -> List[str]:
    with open(table_1_1, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["Label"].isdigit()]
    return [r["Class"] for r in sorted(rows, key=lambda r: int(r["Label"]))]


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Make Table 1.2, Fig. 2 and Fig. 3.")
    parser.add_argument("--npz", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args(argv)

    records = load_runs(args.runs_dir, [r for r, _ in RUNS])
    chosen = choose_run(records)
    rows = write_table(records, chosen, f"{args.out_dir}/tables/table_1_2_ae_runs.csv")
    plot_curves(records, chosen, f"{args.out_dir}/figures/fig2_ae_training_curves.png")
    plot_reconstructions(args.npz, args.ckpt_dir, records, chosen, read_class_names(),
                         f"{args.out_dir}/figures/fig3_ae_reconstructions.png")

    print(f"Chosen run: {chosen}")
    for row in rows:
        print(f"  {row['Run_ID']:<20} best VAL {row['VAL_recon_MSE_best']:.5f} @ epoch {row['Best_epoch']:<3} "
              f"last {row['VAL_recon_MSE_last_epoch']:.5f}  {row['Train_time_s']} s  {row['Peak_GPU_MB']} MB"
              f"{'  <- chosen' if row['Chosen'] else ''}")
    print(f"Wrote {args.out_dir}/tables/table_1_2_ae_runs.csv and Figs. 2-3 in {args.out_dir}/figures/")


if __name__ == "__main__":
    main()