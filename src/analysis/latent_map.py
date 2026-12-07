"""2D map of the VAL latent vectors, coloured by class (Milestone 1, Step 3, Fig. 4a).

Usage (from the repo root, on Colab, after src.analysis.encode_val):
    python -m src.analysis.latent_map \
        --latents /content/drive/MyDrive/CSE473_T32/latents/val_latents_ae_run3.npz \
        --npz     /content/drive/MyDrive/CSE473_T32/dataset/t32_imagenet64.npz

Outputs:
    results/figures/fig4a_latent_tsne.png        the map: one dot per VAL image, colour = class
    results/figures/fig4a_overlap_examples.png   example images of the most overlapping class pairs
    results/tables/latent_tsne_coords.csv        the 2D coordinates (to redraw the map without rerunning t-SNE)
    results/tables/latent_knn_mixing.csv         10 x 10 neighbour-mixing matrix (see below)
    results/tables/latent_overlap_pairs.csv      class pairs ranked by overlap
    results/tables/latent_map_meta.json          settings and the checkpoint the latents came from

How overlap is measured:
    t-SNE keeps neighbours together but distorts distances between clusters, so the
    overlap numbers are NOT read off the 2D map. They come from the full latent space:
    for every VAL image we take its k nearest VAL neighbours (Euclidean distance on the
    latent vectors, the image itself excluded) and count which classes they belong to.
    Row a of the mixing matrix is the average share of class-a images' neighbours that
    belong to each class. The overlap of a pair (a, b) is mixing[a, b] + mixing[b, a].

Labels are used only to colour the map and to count neighbours. Nothing is trained here
and no choice is made from these numbers, so the split rules are respected. TEST is never used.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

CLASS_TABLE = "results/tables/table_1_1_dataset.csv"


def class_names(table_path: str = CLASS_TABLE) -> List[str]:
    """Class names in label order 0-9, read from Member 1's Table 1.1."""
    names = {}
    with open(table_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["Label"].isdigit():
                names[int(row["Label"])] = row["Class"]
    return [names[i] for i in range(len(names))]


def knn_indices(z: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k nearest other points of every row (Euclidean). Shape (N, k)."""
    sq = np.sum(z.astype(np.float64) ** 2, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * z.astype(np.float64) @ z.astype(np.float64).T
    np.fill_diagonal(d2, np.inf)  # a point is not its own neighbour
    nn = np.argpartition(d2, k, axis=1)[:, :k]
    # sort the k neighbours by distance so nn[:, 0] is the nearest one
    order = np.argsort(np.take_along_axis(d2, nn, axis=1), axis=1)
    return np.take_along_axis(nn, order, axis=1)


def knn_mixing(y: np.ndarray, nn: np.ndarray, n_classes: int) -> np.ndarray:
    """mixing[a, b] = average share of a class-a image's neighbours that are class b. Rows sum to 1."""
    mix = np.zeros((n_classes, n_classes))
    neigh_labels = y[nn]  # (N, k)
    for a in range(n_classes):
        rows = neigh_labels[y == a]
        for b in range(n_classes):
            mix[a, b] = np.mean(rows == b)
    return mix


def ranked_pairs(mix: np.ndarray) -> List[Tuple[int, int, float]]:
    """All class pairs (a < b) sorted by overlap mix[a, b] + mix[b, a], largest first."""
    n = mix.shape[0]
    pairs = [(a, b, float(mix[a, b] + mix[b, a])) for a in range(n) for b in range(a + 1, n)]
    return sorted(pairs, key=lambda t: t[2], reverse=True)


def overlap_examples(y: np.ndarray, nn: np.ndarray, a: int, b: int, n: int) -> List[Tuple[int, int]]:
    """n (class-a image, its nearest class-b neighbour) pairs, taking the class-a images
    with the most class-b neighbours first. Ties are broken by VAL order, so it is deterministic."""
    candidates = np.where(y == a)[0]
    share_b = np.mean(y[nn[candidates]] == b, axis=1)
    order = candidates[np.argsort(-share_b, kind="stable")]
    out = []
    for i in order:
        b_neigh = [j for j in nn[i] if y[j] == b]
        if b_neigh:
            out.append((int(i), int(b_neigh[0])))
        if len(out) == n:
            break
    return out


def run_tsne(z: np.ndarray, perplexity: float, seed: int) -> np.ndarray:
    from sklearn.manifold import TSNE

    tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=seed)
    return tsne.fit_transform(z)


def plot_map(xy: np.ndarray, y: np.ndarray, names: List[str], title: str, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for c, name in enumerate(names):
        m = y == c
        ax.scatter(xy[m, 0], xy[m, 1], s=9, color=colors[c], alpha=0.8, linewidths=0,
                   label=f"{c} {name} (n={int(m.sum())})")
    # class name at the median of its dots, so the map can be read without the legend
    for c, name in enumerate(names):
        mx, my = np.median(xy[y == c], axis=0)
        ax.text(mx, my, name, fontsize=8, weight="bold", ha="center", va="center", color="black",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=colors[c], alpha=0.85))
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel("t-SNE 1 (no units)"), ax.set_ylabel("t-SNE 2 (no units)")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, markerscale=2, frameon=False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_examples(images: np.ndarray, y: np.ndarray, nn: np.ndarray, pairs, names: List[str],
                  n_per_pair: int, path: str) -> None:
    """For each pair: top row = class-a images with many class-b neighbours,
    bottom row = the nearest class-b image of each (in latent space)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = 2 * len(pairs)
    fig, axes = plt.subplots(rows, n_per_pair, figsize=(1.6 * n_per_pair + 1.8, 1.75 * rows), squeeze=False)
    for p, (a, b, score) in enumerate(pairs):
        ex = overlap_examples(y, nn, a, b, n_per_pair)
        for col in range(n_per_pair):
            for r, idx in ((2 * p, ex[col][0] if col < len(ex) else None),
                           (2 * p + 1, ex[col][1] if col < len(ex) else None)):
                ax = axes[r, col]
                ax.set_xticks([]), ax.set_yticks([])
                if idx is not None:
                    ax.imshow(images[idx])
                    ax.set_title(f"VAL #{idx}", fontsize=6)
                else:
                    ax.axis("off")
        axes[2 * p, 0].set_ylabel(names[a], fontsize=8)
        axes[2 * p + 1, 0].set_ylabel(f"nearest\n{names[b]}", fontsize=8)
        axes[2 * p, 0].annotate(f"{names[a]} / {names[b]}   overlap = {score:.3f}", xy=(0, 1.35),
                                xycoords="axes fraction", fontsize=9, weight="bold")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", required=True, help="VAL latent cache written by src.analysis.encode_val")
    p.add_argument("--npz", help="t32_imagenet64.npz, needed only for the example-image figure")
    p.add_argument("--perplexity", type=float, default=30.0)
    p.add_argument("--k", type=int, default=10, help="neighbours used to measure overlap")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top-pairs", type=int, default=3)
    p.add_argument("--examples-per-pair", type=int, default=6)
    p.add_argument("--fig-dir", default="results/figures")
    p.add_argument("--table-dir", default="results/tables")
    args = p.parse_args()

    cache = np.load(args.latents)
    z, y = cache["z"], cache["y"]
    names = class_names()
    run_id = str(cache["run_id"])
    print(f"{len(z)} VAL latents of size {z.shape[1]} from {run_id}")

    # Overlap in the full latent space
    nn = knn_indices(z, args.k)
    mix = knn_mixing(y, nn, len(names))
    pairs = ranked_pairs(mix)
    same_class = float(np.mean(y[nn] == y[:, None]))
    print(f"share of {args.k} nearest neighbours with the same class: {same_class:.3f} (chance about 0.10)")
    for a, b, s in pairs[:5]:
        print(f"  overlap {s:.3f}  {names[a]} / {names[b]}")

    # 2D map
    xy = run_tsne(z, args.perplexity, args.seed)
    title = (f"VAL latent vectors ({len(z)} images, {z.shape[1]}-D, {run_id}) - t-SNE, "
             f"perplexity {args.perplexity:g}, seed {args.seed}")
    plot_map(xy, y, names, title, f"{args.fig_dir}/fig4a_latent_tsne.png")

    # Tables
    td = Path(args.table_dir)
    td.mkdir(parents=True, exist_ok=True)
    with open(td / "latent_tsne_coords.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split_idx", "label", "class", "tsne_1", "tsne_2"])
        for i in range(len(y)):
            w.writerow([i, int(y[i]), names[y[i]], f"{xy[i, 0]:.4f}", f"{xy[i, 1]:.4f}"])
    with open(td / "latent_knn_mixing.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true_class"] + names)
        for a in range(len(names)):
            w.writerow([names[a]] + [f"{v:.4f}" for v in mix[a]])
    with open(td / "latent_overlap_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "class_a", "class_b", "a_to_b", "b_to_a", "overlap"])
        for r, (a, b, s) in enumerate(pairs, 1):
            w.writerow([r, names[a], names[b], f"{mix[a, b]:.4f}", f"{mix[b, a]:.4f}", f"{s:.4f}"])
    with open(td / "latent_map_meta.json", "w") as f:
        json.dump({
            "source_run_id": run_id,
            "ckpt_sha256": str(cache["ckpt_sha256"]),
            "val_recon_mse": float(cache["val_mse"]),
            "n_val": int(len(z)), "latent_dim": int(z.shape[1]),
            "projection": "t-SNE (sklearn), init=pca, learning_rate=auto",
            "perplexity": args.perplexity, "seed": args.seed,
            "overlap_metric": f"{args.k}-NN class mixing, Euclidean, full latent space",
            "same_class_neighbour_share": round(same_class, 4),
        }, f, indent=2)

    # Example images of the most overlapping pairs
    if args.npz:
        with np.load(args.npz) as data:
            images = data["X_val"]
        plot_examples(images, y, nn, pairs[:args.top_pairs], names, args.examples_per_pair,
                      f"{args.fig_dir}/fig4a_overlap_examples.png")
    else:
        print("no --npz given: skipped fig4a_overlap_examples.png")
    print("done")


if __name__ == "__main__":
    main()
