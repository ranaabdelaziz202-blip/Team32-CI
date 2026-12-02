import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split

ImageFile.LOAD_TRUNCATED_IMAGES = False
BICUBIC = getattr(Image, "Resampling", Image).BICUBIC

T32_CLASSES: List[Tuple[int, str, str]] = [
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

WNID_TO_INFO: Dict[str, Tuple[int, str]] = {
    wnid: (label, name) for label, wnid, name in T32_CLASSES
}
REJECTED_BLOCKLIST: Dict[str, str] = {}


def find_kaggle_imagenet_paths() -> Tuple[Path, Path, Path]:
    input_root = Path("/kaggle/input")
    candidates = [
        input_root / "imagenet-object-localization-challenge" / "LOC_val_solution.csv",
        *input_root.glob("*/LOC_val_solution.csv"),
        *input_root.glob("*/*/LOC_val_solution.csv"),
    ]
    val_csv = next((p for p in candidates if p.exists()), None)
    if val_csv is None:
        raise FileNotFoundError("Could not find LOC_val_solution.csv under /kaggle/input.")
    base_dir = val_csv.parent / "ILSVRC" / "Data" / "CLS-LOC"
    return base_dir / "train", base_dir / "val", val_csv


def preprocess_image(img_path: Path, size: int = 64) -> Tuple[np.ndarray, str]:
    with Image.open(img_path) as img:
        img.load()
        orig_mode = img.mode
        if orig_mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        if w <= 0 or h <= 0:
            raise ValueError("Invalid zero image dimension")
        if w < h:
            new_w, new_h = size, max(size, int(round(h * (size / w))))
        else:
            new_h, new_w = size, max(size, int(round(w * (size / h))))
        img = img.resize((new_w, new_h), resample=BICUBIC)
        left, top = (new_w - size) // 2, (new_h - size) // 2
        img = img.crop((left, top, left + size, top + size))
        return np.asarray(img, dtype=np.uint8), orig_mode


def parse_val_ground_truth(val_csv_path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with open(val_csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tokens = (row.get("PredictionString") or row.get("wnid") or "").strip().split()
            if tokens and tokens[0] in WNID_TO_INFO:
                mapping[row["ImageId"].strip()] = tokens[0]
    return mapping


def main(seed: int = 42, out_dir: Path = Path("/kaggle/working/t32_dataset_outputs")) -> None:
    train_root, val_root, val_csv = find_kaggle_imagenet_paths()
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        label: {
            "label": label, "wnid": wnid, "class_name": name,
            "train_count": 0, "val_count": 0, "test_count": 0,
            "converted_modes": {}, "rejected_files": [],
        }
        for label, wnid, name in T32_CLASSES
    }

    raw_imgs, raw_labels, raw_records = [], [], []
    for label, wnid, name in T32_CLASSES:
        files = sorted([p for p in (train_root / wnid).iterdir() if p.is_file()], key=lambda p: p.name)
        for p in files:
            if p.name in REJECTED_BLOCKLIST:
                stats[label]["rejected_files"].append(f"{p.name} ({REJECTED_BLOCKLIST[p.name]})")
                continue
            try:
                arr, orig_mode = preprocess_image(p, size=64)
            except Exception as exc:
                stats[label]["rejected_files"].append(f"{p.name} (corrupt: {type(exc).__name__})")
                continue
            if orig_mode != "RGB":
                stats[label]["converted_modes"][orig_mode] = stats[label]["converted_modes"].get(orig_mode, 0) + 1
            raw_imgs.append(arr)
            raw_labels.append(label)
            raw_records.append({"filename": f"{wnid}/{p.name}", "wnid": wnid, "label": str(label), "orig_mode": orig_mode})

    indices = np.arange(len(raw_labels))
    train_idx, val_idx = train_test_split(indices, test_size=0.10, random_state=seed, stratify=raw_labels)
    train_idx, val_idx = np.sort(train_idx), np.sort(val_idx)

    X_train = np.stack([raw_imgs[i] for i in train_idx], axis=0)
    y_train = np.array([raw_labels[i] for i in train_idx], dtype=np.int64)
    X_val = np.stack([raw_imgs[i] for i in val_idx], axis=0)
    y_val = np.array([raw_labels[i] for i in val_idx], dtype=np.int64)
    for lbl in y_train:
        stats[int(lbl)]["train_count"] += 1
    for lbl in y_val:
        stats[int(lbl)]["val_count"] += 1

    val_gt = parse_val_ground_truth(val_csv)
    X_test_list, y_test_list, test_records = [], [], []
    val_index_fallback = None
    for img_stem in sorted(val_gt.keys()):
        wnid = val_gt[img_stem]
        label, _ = WNID_TO_INFO[wnid]
        p = val_root / f"{img_stem}.JPEG"
        if not p.exists():
            if val_index_fallback is None:
                val_index_fallback = {f.stem: f for f in val_root.iterdir() if f.is_file()}
            p = val_index_fallback[img_stem]
        arr, orig_mode = preprocess_image(p, size=64)
        if orig_mode != "RGB":
            stats[label]["converted_modes"][orig_mode] = stats[label]["converted_modes"].get(orig_mode, 0) + 1
        X_test_list.append(arr)
        y_test_list.append(label)
        test_records.append({"filename": p.name, "wnid": wnid, "label": str(label), "orig_mode": orig_mode})
        stats[label]["test_count"] += 1

    X_test = np.stack(X_test_list, axis=0)
    y_test = np.array(y_test_list, dtype=np.int64)

    train_float = X_train.astype(np.float32) / 255.0
    channel_mean = train_float.mean(axis=(0, 1, 2))
    channel_std = train_float.std(axis=(0, 1, 2))

    npz_path = out_dir / "t32_imagenet64.npz"
    np.savez(
        npz_path, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test, channel_mean=channel_mean, channel_std=channel_std,
    )


if __name__ == "__main__":
    main()
