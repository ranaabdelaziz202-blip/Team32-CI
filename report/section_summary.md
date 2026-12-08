# Summary (Milestone 1)

Milestone 1 asked whether a convolutional autoencoder trained from scratch on ten
ImageNet classes produces features that are useful for classification, how that
usefulness changes when only 10% of the labels are available, and how the result
compares with a supervised baseline and with an ImageNet-pretrained reference.

To answer this, Team T32 built a deterministic 10-class subset (11,378 TRAIN, 1,265
VAL, 500 TEST at 64 × 64), trained four autoencoder variants, chose
`ae_run3_latent256`, and analysed its latent space. Stage 4 then trained three
classifiers on that encoder: a linear probe and a one-hidden-layer MLP probe on
cached frozen latents, and a fully fine-tuned encoder. Stage 5 added a supervised
baseline with the *same* architecture and head as the fine-tuned model but random
initialisation, plus an ImageNet-1k ResNet-18 upper reference. All five models shared
one pre-registered protocol: 2,000 AdamW steps with batch 128, one fixed crop+flip
augmentation for image models, VAL evaluation every 100 steps, early stopping after
400 steps without improvement, at most eight 100% trials per model, and the fixed
1,137-image 10% subset with three seeds for the linear probe, fine-tuned encoder and
supervised baseline. Predictions were committed before training, TEST was evaluated
once at the end, and every reported checkpoint is registered with its SHA-256.

Table 1.3 contains the five 100% models with VAL and TEST top-1, macro-F1, parameter
count, training time, peak GPU memory and inference cost. Table 1.4 contains the
label-efficiency comparison at 10% labels with mean and standard deviation over the
three seeds. Fig. 5 shows the TEST confusion matrix of the non-pretrained model with
the highest VAL macro-F1 and highlights its most confused class pair. The generated
Results section (`report/section_results_classifiers.md`) states the actual ordering
and gaps from the committed files, including whether each difference exceeds the
seed spread.

Three conclusions are supported by the design, whatever the final numbers:

* **Frozen AE features are usable but limited.** The probes cannot invent object
  detail that the autoencoder discarded, and the Stage 3 analysis predicts their
  errors concentrate on classes defined by shape (the two dog breeds, bolo tie /
  overskirt / mousetrap, shuttle / hammerhead).
* **Fine-tuning is the strongest AE-based option.** Giving the encoder the
  classification loss lets it move away from pure reconstruction, at the cost of the
  same convolutional training as the baseline.
* **The value of unsupervised pretraining is a label-efficiency claim, not a
  100%-label claim.** The fair test is the 10% comparison between the fine-tuned AE
  encoder and the identically shaped supervised baseline; the report treats a gap as
  real only if it is larger than the between-seed spread.

The pretrained ResNet-18 is expected to be the strongest model on TEST and is reported
as an upper reference, not as the team's contribution. Its VAL score is not used for
selection because ImageNet pretraining overlaps our TRAIN and VAL splits, and its cost
is reported next to its accuracy.

Limitations are stated in the Discussion: one autoencoder and one latent size, a
colour-biased latent space, 64 × 64 inputs, a small VAL/TEST set, and a fixed step
budget. The full Milestone 1 repository, run records, tables, figures, prediction log
and PDF report are tagged `m1-final`; all numbers can be regenerated from the
committed code and the SHA-256-registered checkpoints.
