# Data and Splits (Milestone 1 Report Draft — Member 1: Rana Abdelaziz)

## Dataset Source and Class Assignment
Our team (Team T32) constructed a dedicated 10-class subset from the **ILSVRC-2012 (ImageNet-1k)** dataset accessed via the official Kaggle mirror (`imagenet-object-localization-challenge`) after accepting the ImageNet non-commercial research and education terms of access. To avoid downloading the full ~150 GB archive, extraction was performed directly inside a Kaggle environment using `src/data/build_subset.py`, retaining only Team T32's assigned WordNet IDs mapped deterministically to integer labels `0` through `9`.

## Preprocessing and Determinism
Every image was converted to 3-channel **RGB** (explicitly converting any grayscale `L`, `CMYK`, `RGBA`, or palette `P` files while logging every conversion per class). To preserve object aspect ratios without distortion, each image was resized so its shortest edge measured **64 pixels** using **bicubic interpolation**, followed by a **$64 \times 64$ center crop**. Files are iterated in sorted filename order with fixed random seed `42`, ensuring byte-identical dataset reproduction (`t32_imagenet64.npz`, `154.12 MB`, SHA-256: `1af2d6a210a2f0bb8f1011a4606f7a333133d1d929e2afd58f9cacbe4e1792fc`). All channel normalization statistics were computed strictly on the `TRAIN` split scaled to `[0, 1]`:
- **TRAIN RGB Mean:** `[0.359993, 0.359993, 0.359993]`
- **TRAIN RGB Std:** `[0.276462, 0.256324, 0.256833]`

## Split Protocol and Index Files
- **TRAIN (`11,378` images):** 90% of each class's raw ILSVRC-2012 training images (note that `overskirt` has 1,005 raw training images and `space shuttle` has 1,238; all other eight classes contain 1,300). Indexed in `results/splits/train_index.csv`.
- **VAL (`1,265` images):** 10% class-stratified holdout drawn from the raw training folders (`seed=42`), used exclusively for hyperparameter tuning, early stopping, and model selection. Indexed in `results/splits/val_index.csv`.
- **TEST (`500` images):** All 50 official ILSVRC-2012 validation images per class, matched via `LOC_val_solution.csv` and held out strictly for a single final evaluation per model. Indexed in `results/splits/test_index.csv`.
- **10% Labeled TRAIN Subset (`1137` images):** Class-stratified 10% subset drawn once from `TRAIN` (`seed=42`) via `src/data/make_10pct_split.py` and frozen in `results/splits/train_10pct_index.csv` for Milestone 1 label-efficiency experiments and Milestone 2 augmentation studies.

## Table 1.1: Team T32 Dataset Summary

| Label | WordNet_ID | Class | TRAIN | VAL | TEST | Converted_to_RGB | Rejected_and_Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | n01494475 | hammerhead | 1170 | 130 | 50 | L:23 | None |
| 1 | n01798484 | prairie chicken | 1170 | 130 | 50 | L:1 | None |
| 2 | n02092002 | Scottish deerhound | 1170 | 130 | 50 | L:24 | None |
| 3 | n02092339 | Weimaraner | 1170 | 130 | 50 | L:87 | None |
| 4 | n02259212 | leafhopper | 1170 | 130 | 50 | None | None |
| 5 | n02865351 | bolo tie | 1170 | 130 | 50 | L:9 | None |
| 6 | n03794056 | mousetrap | 1170 | 130 | 50 | L:31 | None |
| 7 | n03866082 | overskirt | 904 | 101 | 50 | L:1 | None |
| 8 | n04266014 | space shuttle | 1114 | 124 | 50 | L:4 | None |
| 9 | n07920052 | espresso | 1170 | 130 | 50 | L:12 | None |
| - | TOTAL | All 10 Classes | 11378 | 1265 | 500 | - | - |

*Interpretation:* Team T32's subset contains `11,378` training, `1,265` validation, and `500` test images across ten visually diverse classes spanning animals (`hammerhead`, `prairie chicken`, `Scottish deerhound`, `Weimaraner`, `leafhopper`), clothing/objects (`bolo tie`, `mousetrap`, `overskirt`), vehicles (`space shuttle`), and food/drink (`espresso`). Eight classes are perfectly balanced at 1,170 TRAIN / 130 VAL images, while `overskirt` (904 TRAIN / 101 VAL) and `space shuttle` (1,114 TRAIN / 124 VAL) reflect smaller raw ILSVRC-2012 counts—motivating our use of **macro-F1** alongside Top-1 accuracy so smaller classes carry equal weight. Across all three splits, 192 grayscale (`L`) images (led by `Weimaraner` with 87 and `mousetrap` with 31) were converted to 3-channel RGB, and zero files were rejected.

## Figure 1: Preprocessed Examples
See `results/figures/fig1_preprocessed_examples.png` for five preprocessed $64 \times 64$ RGB examples from each of Team T32's ten classes.
