# CSE473 Fall 2026 — Team T32: Learning ImageNet Representations

**Course:** CSE473 Computational Intelligence — Ain Shams University, Faculty of Engineering (Mechatronics Engineering Department)  
**Team:** T32 (Autoencoder Track for Milestone 1, TA-approved)

---

## Assigned Ten ImageNet-1k (ILSVRC-2012) Classes

| Label | WordNet ID | Class Name |
| :---: | :--- | :--- |
| 0 | `n01494475` | hammerhead |
| 1 | `n01798484` | prairie chicken |
| 2 | `n02092002` | Scottish deerhound |
| 3 | `n02092339` | Weimaraner |
| 4 | `n02259212` | leafhopper |
| 5 | `n02865351` | bolo tie |
| 6 | `n03794056` | mousetrap |
| 7 | `n03866082` | overskirt |
| 8 | `n04266014` | space shuttle |
| 9 | `n07920052` | espresso |

---

## Repository Structure

```text
├── configs/        # Dataset normalization stats and experiment configurations
├── notebooks/      # Google Colab driver notebooks
├── report/         # Milestone report drafts and final PDF submissions
├── results/
│   ├── figures/    # Saved figures (Fig. 1 to Fig. 5)
│   ├── runs/       # Per-run JSON logs (including failed/interrupted runs)
│   ├── splits/     # Deterministic TRAIN, VAL, TEST, and 10% TRAIN index CSVs
│   ├── tables/     # Generated CSV tables (Table 1.1 to Table 1.4)
│   ├── checkpoints.csv  # Cloud storage URLs and SHA-256 hashes of final weights
│   └── predictions.md   # Pre-experiment hypotheses signed by team members
├── src/
│   ├── data/       # Subset builder, 10% split generator, and Table 1.1 script
│   ├── models/     # Convolutional AE and classifier architectures
│   ├── training/   # Resumable training and evaluation scripts
│   ├── analysis/   # Latent space analysis and Git contribution scripts
│   └── utils/      # Seeding, RunLogger, atomic checkpointing, SHA-256 registry
└── tests/          # Pytest unit tests for utilities and split hygiene
```

---

## How to Rebuild Team T32's Subset from Raw ImageNet Files

1. Accept the non-commercial ImageNet terms of access on Kaggle (`imagenet-object-localization-challenge`).
2. Open a Kaggle Notebook with the **ImageNet Object Localization Challenge** dataset attached under `/kaggle/input/`.
3. Run the deterministic subset builder:
```bash
python src/data/build_subset.py
```
   - Extracts only Team T32's 10 WordNet folders from `ILSVRC/Data/CLS-LOC/train/` and the 500 matching official validation images from `ILSVRC/Data/CLS-LOC/val/` via `LOC_val_solution.csv`.
   - Converts all non-RGB images (grayscale, CMYK, RGBA, palette) to 3-channel `RGB`, resizes the shortest edge to 64 px using bicubic interpolation, and center-crops to `64x64`.
   - Splits raw training images into stratified **90% TRAIN** (`11,378` images) and **10% VAL** (`1,265` images) using `seed=42`, and keeps the **500 official validation images** (50 per class) as **TEST**.
   - Fits RGB channel normalization statistics strictly on `TRAIN` (`mean=[0.359993, 0.359993, 0.359993]`, `std=[0.276462, 0.256324, 0.256833]`).
   - Packs the dataset into `t32_imagenet64.npz` (`154.12 MB`, SHA-256: `1af2d6a210a2f0bb8f1011a4606f7a333133d1d929e2afd58f9cacbe4e1792fc`). Store this file in Google Drive (`/MyDrive/CSE473_T32/dataset/t32_imagenet64.npz`) and never commit it to Git.
4. Generate the fixed-seed 10% stratified `TRAIN` labeled subset (`1,137` images, `seed=42`):
```bash
python src/data/make_10pct_split.py
```

---

## How to Reproduce Table 1.1 & Verify Split Integrity

From the repository root, run:

```bash
python src/data/reproduce_table_1_1.py
python -m pytest -v
```

This regenerates `results/tables/table_1_1_dataset.csv` from the committed split index files (`results/splits/*.csv`) and verifies zero leakage between `TRAIN` and `VAL`, strict subset containment for `train_10pct_index.csv`, and unit tests for `RunLogger` and `checkpoints.csv` SHA-256 registration.
