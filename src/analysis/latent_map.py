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
    for every VAL image we take its k nearest VAL neighbours (the image itself excluded)
    and count which classes they belong to. Row a of the mixing matrix is the average
    share of class-a images' neighbours that belong to each class. The overlap of a
    pair (a, b) is mixing[a, b] + mixing[b, a].

Distance (default: cosine on centred latents):
    With plain Euclidean distance one class can become a "hub": images whose latent
    vectors sit near the centre of the cloud are close to everything, so they turn up as
    everyone's neighbour and every pair containing that class looks like an overlap.
    That happened with our first run (prairie chicken appeared as a neighbour 3.8x more
    often than its fair share). Subtracting the mean latent vector and comparing
    directions (cosine) removes this. The hubness of each class (column sum of the
    mixing matrix, 1.0 = fair share) is saved so the effect can be checked.
    The mean is taken over the VAL latents being described; nothing is fitted for later use.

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


def prepare(z: np.ndarray, metric: str) -> np.ndarray:
    """Vectors whose Euclidean distance gives the chosen metric.
    cosine: centre on the mean latent vector, then scale every row to length 1."""
    z = z.astype(np.float64)
    if metric == "euclidean":
        return z
    if metric == "cosine":
        c = z - z.mean(axis=0)
        return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    raise ValueError(f"unknown metric {metric!r}")


def hubness(mix: np.ndarray) -> np.ndarray:
    """How often each class appears as a neighbour relative to its fair share (1.0 = fair).
    Column sums of the mixing matrix; assumes roughly equal class sizes, as in our VAL."""
    return mix.sum(axis=0)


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


def example_direction(mix: np.ndarray, a: int, b: int) -> Tuple[int, int]:
    """Overlap is often one-sided (many a-images have b-neighbours but not the reverse).
    Return (src, dst) so the examples start from the side with more cross-class neighbours."""
    return (a, b) if mix[a, b] >= mix[b, a] else (b, a)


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
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel("t-SNE 1 (no units)"), ax.set_ylabel("t-SNE 2 (no units)")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, markerscale=2, frameon=False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_examples(images: np.ndarray, y: np.ndarray, nn: np.ndarray, mix: np.ndarray, pairs,
                  names: List[str], n_per_pair: int, path: str) -> None:
    """One panel per pair. Top row: images of the class with more cross-class neighbours,
    those with the most first. Bottom row: the nearest image of the other class to each one."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(1.7 * n_per_pair + 1.2, 4.0 * len(pairs)), layout="constrained")
    panels = np.atleast_1d(fig.subfigures(len(pairs), 1))
    for panel, (a, b, score) in zip(panels, pairs):
        src, dst = example_direction(mix, a, b)
        ex = overlap_examples(y, nn, src, dst, n_per_pair)
        panel.suptitle(f"{names[src]} / {names[dst]}:  {mix[src, dst]:.0%} of {names[src]} neighbours are "
                       f"{names[dst]},  {mix[dst, src]:.0%} the other way  (overlap {score:.3f})",
                       fontsize=9, weight="bold")
        axes = panel.subplots(2, n_per_pair, squeeze=False)
        for col in range(n_per_pair):
            for row in (0, 1):
                ax = axes[row, col]
                ax.set_xticks([]), ax.set_yticks([])
                if col < len(ex):
                    idx = ex[col][row]
                    ax.imshow(images[idx])
                    ax.set_title(f"VAL #{idx}", fontsize=6)
                else:
                    ax.axis("off")
        axes[0, 0].set_ylabel(names[src], fontsize=8)
        axes[1, 0].set_ylabel(f"nearest\n{names[dst]}", fontsize=8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", required=True, help="VAL latent cache written by src.analysis.encode_val")
    p.add_argument("--npz", help="t32_imagenet64.npz, needed only for the example-image figure")
    p.add_argument("--perplexity", type=float, default=30.0)
    p.add_argument("--k", type=int, default=10, help="neighbours used to measure overlap")
    p.add_argument("--metric", choices=("cosine", "euclidean"), default="cosine",
                   help="cosine = centred cosine (default, avoids hubs); euclidean = raw latents")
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

    # Overlap in the full latent space (t-SNE below uses the same vectors, so map and numbers agree)
    v = prepare(z, args.metric)
    nn = knn_indices(v, args.k)
    mix = knn_mixing(y, nn, len(names))
    hub = hubness(mix)
    pairs = ranked_pairs(mix)
    same_class = float(np.mean(y[nn] == y[:, None]))
    print(f"distance: {args.metric}")
    print(f"share of {args.k} nearest neighbours with the same class: {same_class:.3f} (chance about 0.10)")
    print("same-class share per class (diagonal):")
    for c in np.argsort(-np.diag(mix)):
        print(f"  {names[c]:>18}  {mix[c, c]:.3f}   hubness {hub[c]:.2f}")
    print("most overlapping pairs:")
    for a, b, s in pairs[:5]:
        print(f"  overlap {s:.3f}  {names[a]} / {names[b]}   ({mix[a, b]:.2f} / {mix[b, a]:.2f})")

    # 2D map
    xy = run_tsne(v, args.perplexity, args.seed)
    dist = "centred cosine" if args.metric == "cosine" else "Euclidean"
    title = (f"VAL latent vectors ({len(z)} images, {z.shape[1]}-D, {run_id})\n"
             f"t-SNE on {dist} distance, perplexity {args.perplexity:g}, seed {args.seed}")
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
            w.writerow([names[a]] + [f"{m:.4f}" for m in mix[a]])
        w.writerow(["hubness (column sum)"] + [f"{h:.4f}" for h in hub])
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
            "projection": "t-SNE (sklearn), init=pca, learning_rate=auto, on the same vectors as the k-NN",
            "distance": "cosine on latents centred on the VAL mean" if args.metric == "cosine" else "Euclidean on raw latents",
            "perplexity": args.perplexity, "seed": args.seed,
            "overlap_metric": f"{args.k}-NN class mixing in the full latent space",
            "same_class_neighbour_share": round(same_class, 4),
            "hubness_max": {"class": names[int(hub.argmax())], "value": round(float(hub.max()), 3)},
        }, f, indent=2)

    # Example images of the most overlapping pairs
    if args.npz:
        with np.load(args.npz) as data:
            images = data["X_val"]
        plot_examples(images, y, nn, mix, pairs[:args.top_pairs], names, args.examples_per_pair,
                      f"{args.fig_dir}/fig4a_overlap_examples.png")
    else:
        print("no --npz given: skipped fig4a_overlap_examples.png")
    print("done")


if __name__ == "__main__":
    main()
