"""1D latent traversals (Milestone 1, Step 3, Fig. 4b).

Usage (from the repo root, on Colab, after src.analysis.encode_val):
    python -m src.analysis.traversal \
        --latents /content/drive/MyDrive/CSE473_T32/latents/val_latents_ae_run3.npz \
        --npz     /content/drive/MyDrive/CSE473_T32/dataset/t32_imagenet64.npz \
        --ckpt    /content/ckpt/ae_run3_latent256/model_best.pt
    add  --mode pca  for traversals along the top principal directions instead of single dimensions.

What a traversal is:
    Take one VAL image's latent vector, change ONE coordinate step by step and keep all the
    others fixed, decode every step, and show the pictures in a row.

Which coordinates (mode "dims", the one the brief asks for):
    the k latent dimensions with the largest variance over the VAL latents.
    Mode "pca" uses the k top principal directions of the VAL latents instead. A plain
    autoencoder has no reason to put one factor in one dimension, so single dimensions are
    often mixtures; principal directions are the axes along which the codes vary most.

What -3 ... +3 means:
    The latents of a plain autoencoder are not standardised (unlike a VAE prior), so the
    coordinate is set to  mean + s * std  of that coordinate over VAL, for s = -3 ... +3.
    s = 0 is the VAL average; s = +-3 is at the edge of what the encoder produces.

Which images:
    by default one "typical" image of a few classes: the VAL image whose latent vector is
    nearest (cosine, centred) to the mean latent vector of its class. Deterministic.

What each coordinate changes (measured, not just eyeballed):
    for 64 VAL images (fixed seed) we decode the code at s = -3 and s = +3 and record, per
    coordinate, the mean change in brightness and in red, green and blue, and a map of where
    in the 64 x 64 picture the pixels change most. Also saved: which classes sit high or
    low on the coordinate (class mean in VAL standard deviations).

Outputs (mode "dims"; "pca" writes the same with "pca" in the name):
    results/figures/fig4b_traversals_dims.png        traversal grid, one panel per base image
    results/figures/fig4b_traversal_effects_dims.png decoded -3 / +3 averages and where pixels change
    results/tables/latent_traversal_dims.csv         per coordinate: variance, colour/brightness change, classes high/low
    results/tables/latent_traversal_meta.json        settings and the checkpoint used

Only VAL is used. Nothing is trained and no choice is made from these results.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

STEPS = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
DEFAULT_BASE_CLASSES = ("hammerhead", "leafhopper", "Weimaraner")


# ---------- pure numpy: which coordinates, which images, which codes ----------

def traversal_axes(z: np.ndarray, k: int, mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (directions, centre, std):
    directions (k, D) unit vectors, centre (k,) mean coordinate along each, std (k,) its spread.
    dims: the k highest-variance latent dimensions (one-hot directions).
    pca:  the k top principal directions of the latents."""
    z = z.astype(np.float64)
    mean = z.mean(axis=0)
    if mode == "dims":
        var = z.var(axis=0)
        idx = np.argsort(-var, kind="stable")[:k]
        dirs = np.eye(z.shape[1])[idx]
    elif mode == "pca":
        evals, evecs = np.linalg.eigh(np.cov(z - mean, rowvar=False))
        order = np.argsort(-evals)[:k]
        dirs = evecs[:, order].T
        # fix the sign so the direction is reproducible: largest-magnitude entry positive
        flip = np.sign(dirs[np.arange(k), np.argmax(np.abs(dirs), axis=1)])
        dirs = dirs * flip[:, None]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    proj = z @ dirs.T                      # (N, k) coordinate of every image along each axis
    return dirs, proj.mean(axis=0), proj.std(axis=0)


def axis_labels(z: np.ndarray, dirs: np.ndarray, mode: str) -> List[str]:
    """'dim 219' for mode dims, 'PC1' ... for mode pca."""
    if mode == "dims":
        return [f"dim {int(np.argmax(d))}" for d in dirs]
    return [f"PC{i + 1}" for i in range(len(dirs))]


def traversal_codes(base: np.ndarray, direction: np.ndarray, centre: float, std: float,
                    steps=STEPS) -> np.ndarray:
    """Codes that equal `base` except that the coordinate along `direction` is set to
    centre + s * std for every s in steps. Shape (len(steps), D)."""
    base = base.astype(np.float64)
    current = base @ direction
    return np.stack([base + (centre + s * std - current) * direction for s in steps])


def typical_index(z: np.ndarray, y: np.ndarray, c: int) -> int:
    """Index of the class-c image nearest (centred cosine) to the class-c mean latent."""
    zc = z.astype(np.float64) - z.mean(axis=0)
    members = np.where(y == c)[0]
    m = zc[members].mean(axis=0)
    cos = (zc[members] @ m) / (np.linalg.norm(zc[members], axis=1) * np.linalg.norm(m) + 1e-12)
    return int(members[np.argmax(cos)])


def class_position(z: np.ndarray, y: np.ndarray, direction: np.ndarray, n_classes: int) -> np.ndarray:
    """Mean coordinate of each class along `direction`, in VAL standard deviations."""
    p = z.astype(np.float64) @ direction
    p = (p - p.mean()) / (p.std() + 1e-12)
    return np.array([p[y == c].mean() for c in range(n_classes)])


def image_change(lo: np.ndarray, hi: np.ndarray) -> Dict[str, object]:
    """lo, hi: decoded images (B, 3, H, W) in [0, 1] at s = -3 and s = +3 for B base images.
    Mean change (+3 minus -3) in brightness and per channel, and where pixels change."""
    diff = hi - lo
    return {
        "d_brightness": float(diff.mean()),
        "d_red": float(diff[:, 0].mean()),
        "d_green": float(diff[:, 1].mean()),
        "d_blue": float(diff[:, 2].mean()),
        "mean_abs_change": float(np.abs(diff).mean()),
        "change_map": np.abs(diff).mean(axis=(0, 1)),        # (H, W)
        "mean_lo": lo.mean(axis=0).transpose(1, 2, 0),        # (H, W, 3)
        "mean_hi": hi.mean(axis=0).transpose(1, 2, 0),
    }


# ---------- torch + matplotlib parts (Colab) ----------

def decode(model, codes: np.ndarray, device) -> np.ndarray:
    import torch

    with torch.no_grad():
        out = model.decoder(torch.as_tensor(codes, dtype=torch.float32, device=device))
    return out.cpu().numpy()                                  # (n, 3, 64, 64) in [0, 1]


def plot_grid(panels, labels: List[str], names: List[str], y, images, title: str, path: str) -> None:
    """panels: list of (base_index, recon (3,H,W), rows (k, n_steps, 3, H, W))."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k, n = len(labels), len(STEPS)
    fig = plt.figure(figsize=(1.25 * (n + 2) + 0.8, 1.3 * k * len(panels) + 0.9), layout="constrained")
    fig.suptitle(title, fontsize=10)
    subs = np.atleast_1d(fig.subfigures(len(panels), 1))
    for sub, (bi, recon, rows) in zip(subs, panels):
        sub.suptitle(f"base: VAL #{bi} ({names[y[bi]]})", fontsize=9, weight="bold")
        axes = sub.subplots(k, n + 2, squeeze=False)
        for r in range(k):
            for c in range(n + 2):
                ax = axes[r, c]
                ax.set_xticks([]), ax.set_yticks([])
                if c == 0:
                    if r == 0:
                        ax.imshow(images[bi]); ax.set_title("original", fontsize=7)
                    elif r == 1:
                        ax.imshow(recon.transpose(1, 2, 0)); ax.set_title("rebuilt", fontsize=7)
                    else:
                        ax.axis("off")
                elif c == 1:
                    ax.axis("off")
                    ax.text(0.95, 0.5, labels[r], ha="right", va="center", fontsize=8, weight="bold",
                            transform=ax.transAxes)
                else:
                    ax.imshow(rows[r, c - 2].transpose(1, 2, 0))
                    if r == 0:
                        ax.set_title(f"{STEPS[c - 2]:+g} sd", fontsize=7)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_effects(effects, labels: List[str], title: str, path: str) -> None:
    """Per coordinate: average decoded picture at -3 and +3 (over the 64 images), and where pixels change."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = len(labels)
    vmax = max(float(e["change_map"].max()) for e in effects)
    fig, axes = plt.subplots(k, 3, figsize=(5.2, 1.7 * k + 0.6), squeeze=False, layout="constrained")
    fig.suptitle(title, fontsize=9)
    for r, (lab, e) in enumerate(zip(labels, effects)):
        for c, (img, t) in enumerate(((e["mean_lo"], "mean at -3 sd"), (e["mean_hi"], "mean at +3 sd"),
                                      (e["change_map"], "where it changes"))):
            ax = axes[r, c]
            ax.set_xticks([]), ax.set_yticks([])
            if c < 2:
                ax.imshow(np.clip(img, 0, 1))
            else:
                ax.imshow(img, cmap="magma", vmin=0, vmax=vmax)
            if r == 0:
                ax.set_title(t, fontsize=7)
        axes[r, 0].set_ylabel(lab, fontsize=8, weight="bold")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", required=True, help="VAL latent cache written by src.analysis.encode_val")
    p.add_argument("--npz", required=True, help="t32_imagenet64.npz (VAL images for the 'original' column)")
    p.add_argument("--ckpt", required=True, help="model_best.pt of the chosen autoencoder (for the decoder)")
    p.add_argument("--mode", choices=("dims", "pca"), default="dims")
    p.add_argument("--k", type=int, default=5, help="how many coordinates to traverse")
    p.add_argument("--base-classes", default=",".join(DEFAULT_BASE_CLASSES),
                   help="comma-separated class names; one typical VAL image of each is traversed")
    p.add_argument("--n-effect", type=int, default=64, help="VAL images used to measure each coordinate's effect")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fig-dir", default="results/figures")
    p.add_argument("--table-dir", default="results/tables")
    args = p.parse_args()

    import torch
    from src.analysis.encode_val import load_autoencoder
    from src.analysis.latent_map import class_names
    from src.utils.checkpoint import compute_sha256

    cache = np.load(args.latents)
    z, y = cache["z"], cache["y"]
    sha = compute_sha256(args.ckpt)
    if sha != str(cache["ckpt_sha256"]):
        raise SystemExit("the checkpoint is not the one the latent cache was made with")
    names = class_names()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_autoencoder(args.ckpt, z.shape[1], device)
    with np.load(args.npz) as data:
        images = data["X_val"]                                  # uint8 (N, 64, 64, 3), same order as z

    dirs, centre, std = traversal_axes(z, args.k, args.mode)
    labels = axis_labels(z, dirs, args.mode)
    total_var = float(z.astype(np.float64).var(axis=0).sum())
    print(f"mode {args.mode}: {', '.join(labels)}")

    # Traversal grid for a few typical images
    panels = []
    for cname in [s.strip() for s in args.base_classes.split(",") if s.strip()]:
        bi = typical_index(z, y, names.index(cname))
        recon = decode(model, z[bi:bi + 1], device)[0]
        rows = np.stack([decode(model, traversal_codes(z[bi], dirs[r], centre[r], std[r]), device)
                         for r in range(args.k)])
        panels.append((bi, recon, rows))
    what = "Top-variance latent dimensions" if args.mode == "dims" else "Top principal directions"
    title = (f"{what} of the VAL latents ({cache['run_id']}): "
             f"one coordinate set to mean + s x sd, all others fixed")
    plot_grid(panels, labels, names, y, images, title, f"{args.fig_dir}/fig4b_traversals_{args.mode}.png")

    # What each coordinate changes, averaged over many VAL images
    rng = np.random.default_rng(args.seed)
    sample = np.sort(rng.choice(len(z), size=min(args.n_effect, len(z)), replace=False))
    effects, rows_out = [], []
    for r in range(args.k):
        lo = decode(model, np.stack([traversal_codes(z[i], dirs[r], centre[r], std[r], steps=(-3.0,))[0]
                                     for i in sample]), device)
        hi = decode(model, np.stack([traversal_codes(z[i], dirs[r], centre[r], std[r], steps=(3.0,))[0]
                                     for i in sample]), device)
        e = image_change(lo, hi)
        effects.append(e)
        pos = class_position(z, y, dirs[r], len(names))
        order = np.argsort(-pos)
        rows_out.append({
            "coordinate": labels[r],
            "variance": round(float(std[r] ** 2), 4),
            "share_of_total_variance": round(float(std[r] ** 2) / total_var, 4),
            "d_brightness": round(e["d_brightness"], 4),
            "d_red": round(e["d_red"], 4), "d_green": round(e["d_green"], 4), "d_blue": round(e["d_blue"], 4),
            "mean_abs_pixel_change": round(e["mean_abs_change"], 4),
            "classes_high": "; ".join(f"{names[c]} {pos[c]:+.2f}" for c in order[:2]),
            "classes_low": "; ".join(f"{names[c]} {pos[c]:+.2f}" for c in order[::-1][:2]),
        })
        print(f"  {labels[r]:>7}: {rows_out[-1]['share_of_total_variance']:.1%} of variance | "
              f"brightness {e['d_brightness']:+.3f}  R {e['d_red']:+.3f} G {e['d_green']:+.3f} B {e['d_blue']:+.3f} | "
              f"high: {rows_out[-1]['classes_high']} | low: {rows_out[-1]['classes_low']}")
    plot_effects(effects, labels, f"{args.mode}: average of {len(sample)} VAL images decoded at -3 / +3 sd",
                 f"{args.fig_dir}/fig4b_traversal_effects_{args.mode}.png")

    td = Path(args.table_dir)
    td.mkdir(parents=True, exist_ok=True)
    with open(td / f"latent_traversal_{args.mode}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    meta_path = td / "latent_traversal_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta[args.mode] = {
        "source_run_id": str(cache["run_id"]), "ckpt_sha256": sha,
        "coordinates": labels, "steps_sd": list(STEPS),
        "value_rule": "coordinate set to VAL mean + s * VAL std of that coordinate; all other coordinates unchanged",
        "base_images": {names[y[bi]]: int(bi) for bi, _, _ in panels},
        "base_image_rule": "VAL image nearest (centred cosine) to its class mean latent",
        "effect_images": len(sample), "seed": args.seed,
        "top_k_share_of_variance": round(float((std ** 2).sum()) / total_var, 4),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print("done")


if __name__ == "__main__":
    main()
