# Methods: Classifiers (Milestone 1, Stage 4)

## Shared encoder

All four non-pretrained classifiers are built on the encoder half of the autoencoder
chosen in Stage 2, `ae_run3_latent256`. The encoder is the convolutional stack
`Conv(3→32, stride 2) → ReLU → Conv(32→64, stride 2) → ReLU → Conv(64→128, stride 2)
→ ReLU → flatten → Linear(8192→256)`, with 2,190,656 parameters. Inputs are RGB images
in `[0, 1]` at `64 × 64`, exactly as the autoencoder was trained; no channel
mean/std normalisation is applied to any AE-based classifier. The autoencoder in this
project is the deterministic variant approved by the TA, so the encoder output is the
latent vector itself (there is no VAE mean/sampling step).

## The five classifiers

**Linear probe.** The encoder is frozen. TRAIN and VAL images are encoded once,
without augmentation, and a single `Linear(256 → 10)` layer (2,570 parameters) is
trained on those cached latents. The probe therefore measures how linearly separable
the classes already are in the AE latent space.

**MLP probe.** The same frozen latents feed `Linear(256 → 256) → ReLU →
Linear(256 → 10)` (68,362 parameters when the hidden width is 256; a width of 128 is
also tried, giving 34,186). It measures whether a small non-linear combination of the
same directions helps.

**Fine-tuned encoder.** The AE encoder and a fresh `Linear(256 → 10)` head
(2,193,226 parameters in total) are trained end to end on images with cross-entropy.
The convolutional filters are free to move away from reconstruction towards class
shape.

**Supervised baseline.** An `Encoder(256)` with exactly the same architecture and the
same one-layer head as the fine-tuned model (2,193,226 parameters), but initialised
from random numbers instead of AE weights. Because architecture and head are
identical, the difference between this model and the fine-tuned encoder isolates the
effect of unsupervised pretraining. It is trained with the same augmentation, step
budget and early-stopping rule.

**Pretrained reference.** ImageNet-1k ResNet-18 from `torchvision`
(`ResNet18_Weights.IMAGENET1K_V1`) with its 1,000-class layer replaced by
`Linear(512 → 10)` (11,181,642 parameters). The 64 × 64 images are bilinearly resized
to 224 × 224 and normalised with the ImageNet channel statistics
(`mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`). The crop/flip
augmentation is applied at 64 × 64, before this resize, so every image-trained model
sees the same geometric augmentation. This model is an upper reference, not a
competitor: its pretraining corpus overlaps our TRAIN and VAL splits, so it is
compared on TEST only and is not tuned on VAL (one fixed setting).

| Model | Trainable input | Encoder weights | Head | Trainable parameters |
| :--- | :--- | :--- | :--- | ---: |
| Linear probe | cached latents (256-D) | frozen AE | `Linear(256→10)` | 2,570 |
| MLP probe (hidden 256) | cached latents (256-D) | frozen AE | 2-layer MLP (256→256→10) | 68,362 |
| Fine-tuned encoder | images (64×64) | AE, trained | `Linear(256→10)` | 2,193,226 |
| Supervised baseline | images (64×64) | random init, trained | `Linear(256→10)` | 2,193,226 |
| Pretrained reference | images (224×224) | ImageNet-1k ResNet-18 | `Linear(512→10)` | 11,181,642 |

## Fixed augmentation

Every image-trained model uses one explicit augmentation, applied identically:
reflect-pad the `64 × 64` image by 4 pixels on each side to `72 × 72`, take a random
`64 × 64` crop, then flip horizontally with probability 0.5. There is no colour
jitter, rotation or cutout. Colour jitter was deliberately excluded because Stage 3
showed that colour is the dominant cue in this latent space, and changing it would
alter the very feature being evaluated; rotation is not meaningful for these ten
classes at 64 × 64. The two probes are not trained on images, so the brief's
"encode the un-augmented images once" rule applies to them and no augmentation is
used.

## Implementation and reproducibility

The classifier code is in `src/models/classifiers.py`; the fixed augmentation and the
index-driven data pipeline are in `src/data/augment.py` and
`src/data/classifier_data.py`. The frozen features are produced by
`src/analysis/encode_features.py`, which verifies the autoencoder checkpoint SHA-256
against `results/checkpoints.csv` and recomputes the VAL reconstruction MSE before
writing anything. All models share the trainer in
`src/training/train_classifier.py`; the study driver is
`src/training/run_classifier_study.py`, and its settings are committed in
`configs/clf_shared.json` and `configs/clf_trials.json`.

Model selection is deterministic: among a model's trials at 100% labels, the one with
the highest VAL macro-F1 wins, ties broken by higher VAL top-1 and then lower VAL loss.
The selected settings are reused unchanged for the 10% runs. TEST is loaded only by
`src/evaluation/evaluate_final_models.py`, after every model is frozen and registered.
