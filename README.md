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

---

## Stage 4: AE-Based Classifiers (`feat/m4-classifiers`)

Stage 4 trains three classifiers on the autoencoder chosen in Stage 2:

| Model | Input | Label fractions |
| :--- | :--- | :--- |
| Linear probe | frozen encoder latents, encoded once without augmentation | 100% + 10% × 3 seeds |
| MLP probe | same cached latents, one hidden layer + ReLU | 100% only |
| Fine-tuned encoder | images, fixed crop + flip | 100% + 10% × 3 seeds |

All models share one pre-registered protocol (`configs/clf_shared.json`): 2,000 AdamW
steps (not epochs), batch 128, VAL every 100 steps, early stopping after 400 steps
without a new best VAL macro-F1, at most 8 trials per model at 100% labels, and the
fixed `results/splits/train_10pct_index.csv` subset for the 10% runs. Predictions were
committed to `results/predictions.md` before training.

### Code

| Path | Purpose |
| :--- | :--- |
| `src/models/classifiers.py` | linear probe, MLP probe, encoder classifier, ResNet-18 builder |
| `src/data/augment.py` | the one fixed augmentation (reflect-pad 4, random 64×64 crop, horizontal flip 0.5) |
| `src/data/classifier_data.py` | index-driven splits, cached-feature loading, step-based batching, 224×224 ImageNet input |
| `src/analysis/encode_features.py` | encodes TRAIN/VAL (and, once at the end, TEST) with hash + VAL-MSE checks |
| `src/training/train_classifier.py` | unified step-based trainer, resume with RNG state, VAL early stopping, metrics, confusion matrix |
| `src/training/run_classifier_study.py` | trials, pre-registered selection rule, three-seed 10% repeats |
| `src/analysis/register_classifier_checkpoints.py` | SHA-256 registry rows for Tables 1.3/1.4 checkpoints |
| `src/analysis/classifier_results.py` | Tables 1.3/1.4, Fig. 5, training curves |
| `configs/clf_shared.json`, `configs/clf_trials.json` | protocol and trial grids |

### Commands (Colab, from the repo root)

```bash
# 1. cache frozen features (verifies the AE checkpoint hash and VAL MSE)
python -m src.analysis.encode_features --npz $NPZ --ckpt $AE_CKPT --out-dir $FEAT_DIR --splits train,val

# 2. trials at 100% labels (print them first with --dry-run)
python -m src.training.run_classifier_study --phase trials --models linear_probe,mlp_probe,finetune ...

# 3. apply the selection rule and run the 10% seeds
python -m src.training.run_classifier_study --phase final --models linear_probe,mlp_probe,finetune ...

# 4. register final checkpoints, then build the partial tables
python -m src.analysis.register_classifier_checkpoints --ckpt-dir $CKPT_DIR --drive-folder-url <DRIVE_FOLDER_URL>
python -m src.analysis.classifier_results
```

The driver `notebooks/step4_classifiers.ipynb` runs all of this in order.

## Stage 5: Baselines, Single TEST Pass and Hand-In

Stage 5 adds:

* **Supervised baseline** — `Encoder(256)` from random init plus the *same* one-layer
  head as the fine-tuned encoder (100% + 10% × 3 seeds, max 8 trials).
* **Pretrained reference** — ImageNet-1k ResNet-18 with a 10-class head, 224×224
  inputs, 100% TRAIN, one fixed setting (VAL is contaminated by ImageNet pretraining,
  so it is compared on TEST only and labelled as an upper reference).
* **One TEST pass** over the five 100% models and the nine 10% seed runs.
* **Tables 1.3/1.4, Fig. 5, report sections and the tagged repository.**

```bash
# trials for the two Stage 5 models, then the supervised 10% seeds
python -m src.training.run_classifier_study --phase trials --models supervised,pretrained_resnet18 ...
python -m src.training.run_classifier_study --phase final  --models supervised,pretrained_resnet18 ...

# register all final checkpoints (all 14 runs) BEFORE touching TEST
python -m src.analysis.register_classifier_checkpoints --ckpt-dir $CKPT_DIR --drive-folder-url <DRIVE_FOLDER_URL>

# cache TEST features once (explicit --allow-test)
python -m src.analysis.encode_features --npz $NPZ --ckpt $AE_CKPT --out-dir $FEAT_DIR --splits test --allow-test

# the single final TEST pass, then the final tables / Fig. 5 / report
python -m src.evaluation.evaluate_final_models --npz $NPZ --features-dir $FEAT_DIR --ckpt-dir $CKPT_DIR --allow-test
python -m src.analysis.classifier_results --require-test
python -m src.analysis.report_results
python -m src.analysis.contribution_report

# build the PDF (reportlab, no pandoc/LaTeX needed)
pip install reportlab
python report/build_report_pdf.py
```

`evaluate_final_models` refuses to run if any checkpoint is missing from
`results/checkpoints.csv`, never overwrites an existing TEST result without
`--force`, and prints the command that regenerates the tables. The driver is
`notebooks/step5_final_eval.ipynb`.

### Deliverables produced

| File | Contents |
| :--- | :--- |
| `results/runs/clf_*.json` | every run, including trials and interrupted sessions |
| `results/tables/table_1_3_classifiers.csv` | the five 100% models, VAL + TEST, cost |
| `results/tables/table_1_3_trials.csv` | every trial with the chosen one marked |
| `results/tables/table_1_4_label_efficiency.csv` | 100% vs 10% mean ± std over seeds |
| `results/figures/fig5_test_confusion.png` | Fig. 5, TEST confusion matrix of the best non-pretrained model |
| `results/figures/fig5_classifier_training_curves.png` | VAL curves of the five 100% runs |
| `results/tables/classifier_final_selection.json` | the pre-registered selection outcome |
| `report/section_methods_classifiers.md`, `section_protocol.md`, `section_summary.md`, `section_discussion.md`, `section_contribution.md`, `section_ai_disclosure.md` | report sections |
| `report/section_results_classifiers.md` | generated from the committed tables and run records |
| `report/milestone_1_report.pdf` | final PDF, built by `report/build_report_pdf.py` |
| `report/contribution_table.csv`, `contribution_summary.md`, `fig_contribution_weekly.png` | generated Git contribution report |

### Tests

```bash
python -m pytest -v
```

The Stage 4/5 tests use synthetic tensors and a tiny fake dataset on CPU: they cover
the augmentation, classifier shapes and parameter counts, data subsetting, cached
features, the step-based trainer and its resume path, metric calculations, table and
figure generation, the results-section generator, the contribution parser and the TEST
preflight checks. No test reads the real dataset and no test touches TEST results.

## Final submission

After the PR is merged:

```bash
git checkout main
git pull origin main
python -m pytest -v
git tag -a m1-final -m "Team T32 Milestone 1 final submission"
git push origin m1-final
```

The tag must point at the commit that contains the run records, tables, figures,
checkpoint registry, report sections and the compiled PDF.

