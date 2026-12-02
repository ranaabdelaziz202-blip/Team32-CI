import csv
from collections import Counter
from pathlib import Path
from sklearn.model_selection import train_test_split


def create_10pct_train_split(
    train_index_csv: Path = Path("results/splits/train_index.csv"),
    out_csv: Path = Path("results/splits/train_10pct_index.csv"),
    seed: int = 42,
) -> None:
    with open(train_index_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    indices = list(range(len(rows)))
    labels = [int(r["label"]) for r in rows]

    selected_idx, _ = train_test_split(
        indices,
        train_size=0.10,
        random_state=seed,
        stratify=labels,
    )
    selected_idx = sorted(selected_idx)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["subset_idx", "train_split_idx", "filename", "wnid", "label", "orig_mode"],
        )
        writer.writeheader()
        for sub_i, idx in enumerate(selected_idx):
            r = rows[idx]
            writer.writerow(
                {
                    "subset_idx": sub_i,
                    "train_split_idx": r["split_idx"],
                    "filename": r["filename"],
                    "wnid": r["wnid"],
                    "label": r["label"],
                    "orig_mode": r["orig_mode"],
                }
            )

    counts = Counter(int(rows[i]["label"]) for i in selected_idx)
    print(f"Saved {len(selected_idx)} rows to {out_csv} (seed={seed})")
    print("Per-class counts in 10% TRAIN subset:", dict(sorted(counts.items())))


if __name__ == "__main__":
    create_10pct_train_split()
