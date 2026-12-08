"""Linear interpolations in latent space between images of two classes (Milestone 1, Step 3, Fig. 4c).

Usage (from the repo root, on Colab, after src.analysis.encode_val):
    python -m src.analysis.interpolation \
        --latents /content/drive/MyDrive/CSE473_T32/latents/val_latents_ae_run3.npz \
        --npz     /content/drive/MyDrive/CSE473_T32/dataset/t32_imagenet64.npz \
        --ckpt    /content/ckpt/ae_run3_latent256/model_best.pt

What an interpolation is:
    Take the latent vectors A and B of two VAL images from different classes, decode
    (1 - t) * A + t * B for t = 0, 1/8, ..., 1, and show the pictures in a row from A to B.

Which pairs (default, chosen from the latent map, Fig. 4a):
    space shuttle -> hammerhead    classes that overlap (blue sky / blue water)
    hammerhead    -> leafhopper    two well separated classes (blue water / green leaf)
    overskirt     -> bolo tie      the most overlapping pair
    For each class the "typical" image is used: the VAL image nearest (centred cosine) to its
    class mean latent, the same rule as the traversals. Deterministic.

For comparison each latent row has a pixel cross-fade row under it: (1 - t) * imageA + t * imageB.
If the decoded latent mix looks like the cross-fade, the autoencoder only blends the two
pictures; if it differs, the decoder is doing something of its own.

Two numbers along every path (saved in latent_interpolation_paths.csv, plotted in fig4c_..._paths):
    gap ratio        distance from the mix to the nearest real VAL latent, divided by the median
                     distance between a VAL latent and its nearest other VAL latent. Near 1: the mix
                     looks like a real code. Well above 1: the path crosses empty latent space.
    share of B       share of the mix's 10 nearest VAL latents that belong to class B: where along
                     the path the codes stop looking like A and start looking like B.
    Distances are centred cosine, the same as the latent map.

Outputs:
    results/figures/fig4c_interpolations.png        rows: latent interpolation + pixel cross-fade, per pair
    results/figures/fig4c_interpolation_paths.png   gap ratio and share of B against t
    results/tables/latent_interpolation_paths.csv   every pair x step: t, gap ratio, share of B, nearest class,
                                                    pixel difference to the cross-fade
    results/tables/latent_interpolation_meta.json   settings, image indices, checkpoint

Only VAL is used. Nothing is trained and no choice is made from these results.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np

T_STEPS = tuple(np.linspace(0.0, 1.0, 9).round(4))
DEFAULT_PAIRS = "space shuttle:hammerhead,hammerhead:leafhopper,overskirt:bolo tie"


# ---------- pure numpy ----------

def parse_pairs(text: str, names: List[str]) -> List[Tuple[int, int]]:
    """'space shuttle:hammerhead,hammerhead:leafhopper' -> [(8, 0), (0, 4)]"""
    pairs = []
    for item in text.split(","):
        a, b = (s.strip() for s in item.split(":"))
        if a not in names or b not in names:
            raise ValueError(f"unknown class in pair {item!r}; classes are {names}")
        if a == b:
            raise ValueError(f"pair {item!r} must join two different classes")
        pairs.append((names.index(a), names.index(b)))
    return pairs


def interpolate(a: np.ndarray, b: np.ndarray, ts=T_STEPS) -> np.ndarray:
    """(1 - t) * a + t * b for every t. Works for latent vectors and for images alike."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.stack([(1.0 - t) * a + t * b for t in ts])


def to_cosine_space(codes: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Centre on the VAL mean latent and scale to length 1 (Euclidean = centred cosine)."""
    c = np.asarray(codes, dtype=np.float64) - mean
    return c / np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-12)


def cross_knn(q: np.ndarray, ref: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """For every row of q: indices and distances of its k nearest rows of ref (Euclidean), nearest first."""
    d2 = np.sum(q ** 2, 1)[:, None] + np.sum(ref ** 2, 1)[None, :] - 2.0 * q @ ref.T
    d = np.sqrt(np.maximum(d2, 0.0))
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(d, idx, axis=1)


def typical_gap(ref: np.ndarray) -> float:
    """Median distance from a reference point to its nearest OTHER reference point."""
    d2 = np.sum(ref ** 2, 1)[:, None] + np.sum(ref ** 2, 1)[None, :] - 2.0 * ref @ ref.T
    np.fill_diagonal(d2, np.inf)
    return float(np.median(np.sqrt(np.maximum(d2.min(axis=1), 0.0))))


def path_stats(path_codes: np.ndarray, z: np.ndarray, y: np.ndarray, b_class: int, k: int = 10,
               exclude: Tuple[int, ...] = ()) -> dict:
    """Gap ratio, share of class-b neighbours and nearest class along an interpolation path.
    The two end images are excluded from the reference set, so t = 0 and t = 1 are not trivially gap 0."""
    mean = z.astype(np.float64).mean(axis=0)
    ref_all = to_cosine_space(z, mean)
    keep = np.setdiff1d(np.arange(len(z)), np.asarray(exclude, dtype=int))
    ref, y_ref = ref_all[keep], y[keep]
    idx, dist = cross_knn(to_cosine_space(path_codes, mean), ref, k)
    gap = typical_gap(ref_all)
    neigh = y_ref[idx]
    return {
        "gap_ratio": dist[:, 0] / gap,
        "share_b": np.mean(neigh == b_class, axis=1),
        "nearest_class": neigh[:, 0],
        "typical_gap": gap,
    }


# ---------- torch + matplotlib (Colab) ----------

def plot_rows(rows, names: List[str], title: str, path: str) -> None:
    """rows: list of dicts with keys a, b (VAL indices), ca, cb (classes), img_a, img_b (H,W,3),
    latent (n,H,W,3), fade (n,H,W,3), nearest (n,) class of the nearest VAL code per step."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(T_STEPS)
    fig = plt.figure(figsize=(1.25 * (n + 2) + 0.6, 3.1 * len(rows) + 0.5), layout="constrained")
    fig.suptitle(title, fontsize=10)
    subs = np.atleast_1d(fig.subfigures(len(rows), 1))
    for sub, r in zip(subs, rows):
        sub.suptitle(f"{names[r['ca']]} (VAL #{r['a']})  ->  {names[r['cb']]} (VAL #{r['b']})",
                     fontsize=9, weight="bold")
        axes = sub.subplots(2, n + 2, squeeze=False)
        for row, (kind, imgs) in enumerate((("latent mix\n(decoded)", r["latent"]), ("pixel\ncross-fade", r["fade"]))):
            for c in range(n + 2):
                ax = axes[row, c]
                ax.set_xticks([]), ax.set_yticks([])
                if c == 0:
                    ax.imshow(r["img_a"])
                    if row == 0:
                        ax.set_title("A original", fontsize=7)
                    ax.set_ylabel(kind, fontsize=7)
                elif c == n + 1:
                    ax.imshow(r["img_b"])
                    if row == 0:
                        ax.set_title("B original", fontsize=7)
                else:
                    ax.imshow(np.clip(imgs[c - 1], 0, 1))
                    if row == 0:
                        ax.set_title(f"t={T_STEPS[c - 1]:.3g}", fontsize=7)
                        ax.set_xlabel(f"NN: {names[r['nearest'][c - 1]]}", fontsize=5.5)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_paths(rows, names: List[str], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for r in rows:
        lab = f"{names[r['ca']]} -> {names[r['cb']]}"
        ax1.plot(T_STEPS, r["gap_ratio"], marker="o", label=lab)
        ax2.plot(T_STEPS, r["share_b"], marker="o", label=lab)
    ax1.axhline(1.0, color="grey", lw=1, ls="--")
    ax1.set_xlabel("t"), ax1.set_ylabel("distance to nearest real VAL code\n/ typical VAL neighbour distance")
    ax1.set_title("Does the path cross empty latent space?", fontsize=9)
    ax2.set_xlabel("t"), ax2.set_ylabel("share of 10 nearest VAL codes in class B")
    ax2.set_ylim(-0.03, 1.03)
    ax2.set_title("Where do the codes switch from A to B?", fontsize=9)
    ax2.legend(fontsize=7, loc="upper left")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latents", required=True, help="VAL latent cache written by src.analysis.encode_val")
    p.add_argument("--npz", required=True, help="t32_imagenet64.npz (VAL images)")
    p.add_argument("--ckpt", required=True, help="model_best.pt of the chosen autoencoder (for the decoder)")
    p.add_argument("--pairs", default=DEFAULT_PAIRS, help="comma-separated 'classA:classB' pairs")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--fig-dir", default="results/figures")
    p.add_argument("--table-dir", default="results/tables")
    args = p.parse_args()

    import torch
    from src.analysis.encode_val import load_autoencoder
    from src.analysis.latent_map import class_names
    from src.analysis.traversal import decode, typical_index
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
        images = data["X_val"].astype(np.float32) / 255.0      # (N, 64, 64, 3) in [0, 1], same order as z

    rows, table = [], []
    for ca, cb in parse_pairs(args.pairs, names):
        a, b = typical_index(z, y, ca), typical_index(z, y, cb)
        codes = interpolate(z[a], z[b])
        latent = decode(model, codes, device).transpose(0, 2, 3, 1)  # (n, H, W, 3)
        fade = interpolate(images[a], images[b])
        stats = path_stats(codes, z, y, cb, args.k, exclude=(a, b))
        diff = np.abs(latent - fade).mean(axis=(1, 2, 3))
        rows.append({"a": a, "b": b, "ca": ca, "cb": cb, "img_a": images[a], "img_b": images[b],
                     "latent": latent, "fade": fade, "nearest": stats["nearest_class"],
                     "gap_ratio": stats["gap_ratio"], "share_b": stats["share_b"]})
        print(f"{names[ca]} (VAL #{a}) -> {names[cb]} (VAL #{b})")
        for i, t in enumerate(T_STEPS):
            table.append({
                "pair": f"{names[ca]} -> {names[cb]}", "t": t,
                "gap_ratio": round(float(stats["gap_ratio"][i]), 3),
                "share_of_B_in_10NN": round(float(stats["share_b"][i]), 2),
                "nearest_val_class": names[stats["nearest_class"][i]],
                "mean_abs_diff_to_crossfade": round(float(diff[i]), 4),
            })
            print(f"   t={t:.3f}  gap {stats['gap_ratio'][i]:.2f}  share B {stats['share_b'][i]:.1f}  "
                  f"nearest {names[stats['nearest_class'][i]]:>18}  |latent - crossfade| {diff[i]:.3f}")

    plot_rows(rows, names, f"Linear interpolation (1 - t) A + t B in latent space ({cache['run_id']}), "
                           f"with a pixel cross-fade for comparison. NN = class of the nearest real VAL code",
              f"{args.fig_dir}/fig4c_interpolations.png")
    plot_paths(rows, names, f"{args.fig_dir}/fig4c_interpolation_paths.png")

    td = Path(args.table_dir)
    td.mkdir(parents=True, exist_ok=True)
    with open(td / "latent_interpolation_paths.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (td / "latent_interpolation_meta.json").write_text(json.dumps({
        "source_run_id": str(cache["run_id"]), "ckpt_sha256": sha,
        "t_steps": list(T_STEPS),
        "pairs": [{"from": names[r["ca"]], "to": names[r["cb"]], "val_index_a": r["a"], "val_index_b": r["b"]}
                  for r in rows],
        "image_rule": "VAL image nearest (centred cosine) to its class mean latent",
        "distance": "centred cosine (VAL mean), as in the latent map",
        "gap_ratio": "distance to nearest real VAL latent (end images excluded) / median VAL 1-NN distance",
        "typical_gap": round(float(path_stats(z[:1], z, y, 0)["typical_gap"]), 4),
        "k": args.k,
    }, indent=2))
    print("done")


if __name__ == "__main__":
    main()
