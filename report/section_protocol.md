# Protocol (Milestone 1, Stage 4/5)

## One protocol for every classifier

The comparison is only meaningful if the training budget is identical, so all five
models were trained under one pre-registered protocol. The common settings are stored
in `configs/clf_shared.json` and copied into every run record.

| Setting | Value |
| :--- | :--- |
| Optimiser | AdamW, constant learning rate, no schedule |
| Maximum training steps | 2,000 optimiser steps (**not** epochs) |
| Batch size | 128 |
| VAL evaluation | every 100 steps |
| Early stopping | stop after 4 consecutive evaluations (400 steps) without a new best VAL macro-F1 |
| Selection metric | VAL macro-F1; ties by VAL top-1, then lower VAL loss |
| Kept weights | the best-VAL checkpoint, `model_best.pt` |
| Hyper-parameter trials | at most 8 per model, all at 100% of the labels; every trial reported |
| Label fractions | 100% and, for the linear probe, fine-tuned encoder and supervised baseline, the fixed 10% subset |
| 10% repeats | three seeds (42, 43, 44) on `results/splits/train_10pct_index.csv` (1,137 images) |
| TEST | never loaded during training or selection; evaluated once at the end |

Because training is step-based and samples batches with replacement, the 100% and 10%
runs take exactly the same number of optimiser steps. The 10% runs therefore measure
label efficiency, not a shorter optimisation budget. The early-stopping counter is
also expressed in steps (400), not epochs, for the same reason.

## Trial grids

Each model changes one factor at a time around a justified default. The numbers of
trials stay below the limit of eight.

| Model | Trials | Values |
| :--- | ---: | :--- |
| Linear probe | 4 | lr ∈ {1e-2, 1e-3} × weight decay ∈ {0, 1e-4} |
| MLP probe | 4 | lr ∈ {1e-3, 1e-2} × hidden width ∈ {128, 256}; weight decay 1e-4 |
| Fine-tuned encoder | 6 | lr ∈ {1e-4, 3e-4, 1e-3} × weight decay ∈ {0, 1e-4} |
| Supervised baseline | 6 | lr ∈ {1e-4, 3e-4, 1e-3} × weight decay ∈ {0, 1e-4} |
| Pretrained ResNet-18 | 1 | lr 1e-4, weight decay 1e-4 (fixed reference; no VAL tuning) |

The learning-rate ranges reflect the two regimes: a linear probe on fixed features
can tolerate a large rate, while moving 2.2 M pretrained convolutional weights needs
a small one. Weight decay is varied because it costs almost nothing at this step
budget. Every trial is written to `results/tables/table_1_3_trials.csv`, including
the ones that lose.

## Predictions before training

The label-efficiency predictions (Study 2 in `results/predictions.md`) were committed
to Git before any classifier was trained. They name the expected ordering of the
probes, the expected gain from fine-tuning, the expected 10% advantage of AE
pretraining and the expected hard class pairs. The predictions are not edited after
seeing results; the report compares them with the outcomes.

## Logging, resuming and failure handling

Every run — including an interrupted session — writes `results/runs/<run_id>.json`
through the team `RunLogger`. The record contains the member, Git commit, GPU name,
session count, cumulative training time, peak GPU memory, the complete config, and the
per-evaluation history (train loss, VAL loss, VAL top-1, VAL macro-F1). Each session
also saves `last.pt` with the model, optimiser and random-number-generator state, so a
disconnected Colab session resumes the *same* batch and augmentation stream rather
than restarting or silently changing the data order. `model_best.pt` stores the
best-VAL weights; `model_final.pt` stores the last step for completeness.

All reported checkpoints are copied to the shared Google Drive folder and registered
in `results/checkpoints.csv` with their SHA-256. The evaluation scripts refuse to run
when a hash differs from the registry, so a reported number cannot come from an
unregistered file.

## Metrics and cost

Accuracy is reported as top-1 and, because the classes are not perfectly balanced,
macro-F1 is the primary metric: it is the unweighted mean of the ten per-class F1
scores, so `overskirt` and `space shuttle` (fewer raw images) count as much as the
other classes. The evaluation also stores per-class precision, recall, F1 and support,
and the full 10 × 10 confusion matrix.

Cost is reported for every final model: trainable parameters, training wall time from
the run record, peak GPU memory, and inference milliseconds per image measured on VAL
after a warm-up, with CUDA synchronisation. This makes the accuracy/cost trade-off
explicit rather than hiding the price of the pretrained reference.

## Deviations from the default plan

1. **Deterministic autoencoder.** The approved TA variant has no sampling step, so
   "latent mean" in the brief is simply the encoder output `z`; no Monte-Carlo
   averaging is needed for the probes.
2. **No channel normalisation for AE-based models.** The AE was trained on `[0, 1]`
   images; changing the input statistics at classification time would break the
   frozen features. Only the pretrained ResNet-18 receives ImageNet normalisation,
   because its weights expect it.
3. **Pretrained reference is not tuned on VAL.** ImageNet-1k pretraining includes
   images from our TRAIN and VAL splits, so VAL is contaminated for this model. It
   keeps one fixed setting and is compared on TEST only.
4. **ResNet input size.** The reference upsamples 64 × 64 images to 224 × 224; this is
   stated wherever its cost or accuracy is compared with the 64 × 64 models.
