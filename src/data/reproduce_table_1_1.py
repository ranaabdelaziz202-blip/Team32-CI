import csv
from collections import Counter, defaultdict
from pathlib import Path

T32_CLASSES = [
    (0, "n01494475", "hammerhead"),
    (1, "n01798484", "prairie chicken"),
    (2, "n02092002", "Scottish deerhound"),
    (3, "n02092339", "Weimaraner"),
    (4, "n02259212", "leafhopper"),
    (5, "n02865351", "bolo tie"),
    (6, "n03794056", "mousetrap"),
    (7, "n03866082", "overskirt"),
    (8, "n04266014", "space shuttle"),
    (9, "n07920052", "espresso"),
]


def reproduce_table_1_1(
    splits_dir: Path = Path("results/splits"),
    out_csv: Path = Path("results/tables/table_1_1_dataset.csv"),
) -> None:
    counts = {s: Counter() for s in ("train", "val", "test")}
    converted = defaultdict(Counter)

    for split in ("train", "val", "test"):
        with open(splits_dir / f"{split}_index.csv", "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                lbl = int(row["label"])
                counts[split][lbl] += 1
                if row["orig_mode"] != "RGB":
                    converted[lbl][row["orig_mode"]] += 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["Label", "WordNet_ID", "Class", "TRAIN", "VAL", "TEST", "Converted_to_RGB", "Rejected_and_Reason"]
        )
        for label, wnid, name in T32_CLASSES:
            conv_str = ", ".join(f"{k}:{v}" for k, v in sorted(converted[label].items())) or "None"
            writer.writerow(
                [label, wnid, name, counts["train"][label], counts["val"][label], counts["test"][label], conv_str, "None"]
            )
        writer.writerow(
            ["-", "TOTAL", "All 10 Classes", sum(counts["train"].values()), sum(counts["val"].values()), sum(counts["test"].values()), "-", "-"]
        )
    print(f"Reproduced {out_csv} successfully.")


if __name__ == "__main__":
    reproduce_table_1_1()
