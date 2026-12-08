# Discussion: Cost and Limits (Milestone 1, Stage 5)

## Cost

Table 1.3 reports the measured cost of every final model: trainable parameters,
training wall time, peak GPU memory and inference milliseconds per image. Three
things follow from the architecture, independent of the exact numbers:

1. **The probes are almost free.** They train on 256-D vectors that were encoded once
   with the frozen autoencoder, so they never run a convolution during training. Their
   parameter counts are 2,570 (linear) and 68,362 (MLP at width 256) against 2.19 M for
   the convolutional classifiers. Their inference cost is a single small matrix
   multiply per image, but it excludes the encoder forward pass that produced the
   cached features; the honest end-to-end probe cost is the encoder cost plus the
   linear cost.
2. **Fine-tuning and the supervised baseline cost the same.** They deliberately share
   the encoder architecture and the one-layer head, so their step time, memory and
   parameter count match. Any difference in Table 1.3 comes from session duration or
   early stopping, not from a larger network. This is what makes their accuracy
   comparison clean.
3. **The pretrained reference is the expensive option.** ResNet-18 at 224 × 224 has
   11.18 M parameters and roughly five times the encoder's parameter count, and each
   image is upsampled from 64 × 64. Its accuracy therefore has to be read next to its
   cost, which is why it is reported as an upper reference rather than as the team's
   model.

Reporting cost also exposes a limitation of the probes: their apparent cheapness
borrows the autoencoder's earlier training. The full pipeline cost of a probe includes
the AE training from Stage 2, which the fine-tuned encoder amortises differently.

## Limits of the study

**One autoencoder, one latent size.** Everything here rests on
`ae_run3_latent256` (VAL reconstruction MSE 0.00633). Stage 2 compared four AE
settings, but only one was carried forward, and no classifier was trained on the
latent-32, latent-64 or denoising variants. The conclusions are therefore about *this*
encoder, not about autoencoder pretraining in general. The deterministic variant also
has no sampling step, so the study says nothing about VAE-style latent means.

**The latent space is colour-biased.** Stage 3 found that the latent space organises
images mainly by background colour and coarse layout: same-class nearest-neighbour
rates were 29.8% overall, 72% for hammerhead and 64% for leafhopper, but at or below
chance for the two dog breeds. The probes can only read the directions that are there.
A weak probe result is evidence about this AE's features, not proof that linear probes
cannot classify images in general.

**Small, fixed image size.** All AE-based models see 64 × 64 images. Fine object
detail is already lost before the classifier starts, and the pretrained reference sees
an upsampled version of the same low-resolution image. The 224 × 224 result therefore
does not show what ResNet-18 would do on native-resolution images.

**VAL is small and noisy.** VAL has 1,265 images (about 130 per class). Macro-F1 on
that split moves by a few points between seeds, which is why the brief requires three
seeds at 10% and why differences smaller than the seed spread are not called real.
Early stopping on the same VAL split also makes the selected checkpoint slightly
optimistic for that split. TEST is untouched by these choices.

**TEST has 500 images.** At roughly 50 images per class, the standard error of an
accuracy near 0.6 is about 2.2 percentage points; a 95% interval is about ±4–5 points.
Differences of one or two TEST points between models should not be over-interpreted,
especially when the VAL ordering disagrees.

**The pretrained reference is contaminated on VAL.** ImageNet-1k pretraining
includes images from our TRAIN and VAL splits. This is why its VAL number is never
used for selection and why it is compared on TEST only. Even on TEST, the comparison
flatters the reference relative to models trained from scratch on 11k images; the
report presents it as a ceiling, not as a fair competitor.

**A fixed step budget is not convergence.** The 2,000-step budget is the same for
every model so that label fractions are comparable. It may under-train the
convolutional models and over-train the probes, or vice versa, depending on the
learning rate. Every trial's curve is kept in `results/runs/`, so this can be checked,
but the study does not tune the budget per model.

**Only ten classes.** The assigned subset is visually diverse but small, and three
classes are defined by object shape while others correlate with background. Results
should not be extrapolated to ImageNet-1k as a whole.

## What would change the conclusions

A second autoencoder with a different latent size, a reconstruction loss that weighs
object regions more, or native-resolution inputs could all move the comparison. So
would a larger VAL split and more seeds. These are natural Milestone 2 extensions; the
current report states the limits rather than hiding them.
