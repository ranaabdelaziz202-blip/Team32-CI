# Predictions


Each prediction is committed **before** the study it describes is run.

## Study 1: Autoencoder settings (Milestone 1, Step 2)

**Written by:** Reem, 2026-12-07

**Setup:** four runs of the same convolutional autoencoder (3 conv layers, same optimiser,
learning rate, batch size, MSE loss and epoch budget). One change per run:

| Run | Change from Run 1 |
|-----|-------------------|
| 1   | default: latent size 64, no denoising |
| 2   | latent size 32 |
| 3   | latent size 256 |
| 4   | denoising: noise added to the input only, loss against the clean image |

### Predictions

**P1. Latent size and VAL error.**
I predict Run 3 (latent 256) will have the lowest VAL reconstruction error and Run 2
(latent 32) the highest, because a larger latent vector can keep more information from
the image, so the decoder has more to rebuild from.

**P2. Size of the improvement.**
I predict the first latent numbers capture the large features (overall colours and layout),
which cause most of the pixel error, while the extra numbers in the larger latent capture
smaller details, which reduce the error only a little. So going from 64 to 256 will help
less than its four-times-larger size suggests.

**P3. Denoising.**
I predict Run 4 will have a lower VAL error than Run 1, because learning to remove noise
forces the network to focus on the important structure of the image instead of memorising
details, so it generalises better to new VAL images.

**P4. Training time and GPU memory.**
I predict training time and peak GPU memory will be almost the same for all four runs,
because they share the same convolutional layers and only the number of latent neurons
changes. Run 3 will need slightly more time and memory, because its larger latent layer
has more weights.

**P5. Chosen run.**
I predict Run 3 will be chosen by the rule "lowest VAL reconstruction error", with the
expected order Run 3 < Run 4 < Run 1 < Run 2.

## Study 2: AE-based classifiers and label efficiency (Milestone 1, Stage 4)

**Written by:** Rana Abdelaziz (AE-based classifiers), 2026-12-08

**Setup:** the frozen encoder of `ae_run3_latent256` for the linear and MLP probes;
the same encoder fine-tuned end to end for the fine-tuned model. One shared step-based
protocol for every model: 2,000 AdamW steps, batch 128, crop+flip augmentation for
image models, VAL macro-F1 early stopping (patience 400 steps), at most eight 100%-label
trials per model. The 10% runs use `results/splits/train_10pct_index.csv` and three
seeds (42, 43, 44).

### Predictions

**P1. Linear probe is above chance but limited.**
I predict VAL macro-F1 between 0.25 and 0.35 (chance is 0.10). Stage 3 showed that the
latent space is organised by background colour and layout, not object identity: 29.8%
same-class neighbours overall, 72% for hammerhead and 64% for leafhopper, but at or
below chance for the two dog breeds. A linear probe can only read those directions, so
it should recognise hammerhead and leafhopper best and confuse Scottish deerhound with
Weimaraner, and bolo tie / overskirt / mousetrap with each other.

**P2. The MLP probe gains only a little.**
I predict an MLP with one hidden layer will beat the linear probe by 0.02-0.06 macro-F1,
not more. It can combine colour and layout cues non-linearly, but it cannot recover the
object detail the autoencoder discarded (Stage 3: the hammerhead reconstruction has no
visible shark). The same hard pairs should remain.

**P3. Fine-tuning gains the most at 100% labels.**
I predict the fine-tuned encoder will reach 0.45-0.60 VAL macro-F1, clearly above both
probes, because cross-entropy can push the convolutional filters towards object shape
instead of background colour. The gain should be largest for the classes whose shape is
distinctive (espresso cup, mousetrap, space shuttle) and smallest for the two dog breeds,
whose photos vary in background and pose.

**P4. Unsupervised pretraining helps at 10% labels.**
I predict the 10% fine-tuned encoder will beat the 10% linear probe, and will also beat
a 10% supervised baseline trained from random init (Stage 5), because the AE has already
seen all 11,378 unlabelled TRAIN images. At 100% labels the advantage of the AE starting
point should shrink, because the supervised baseline has enough labels to learn its own
features.

**P5. Cost follows the convolutions, not the head.**
I predict the two probes will be the cheapest by far (milliseconds per step on cached
features), while the fine-tuned encoder will cost about the same as the supervised
baseline: they share the same convolutional encoder and one-layer head. Peak GPU memory
should be similar for both, and the probes should need almost none.

**P6. Trials.**
I expect the linear probe to prefer the larger learning rate (1e-2) and the fine-tuned
encoder to prefer the smaller one (1e-4 to 3e-4), because updating 2.2M pretrained
encoder weights at a high rate destroys the features. Weight decay should matter little
at this step budget. I will report every trial, including the ones that do worse.

## Study 3: Supervised baseline, pretrained reference and final TEST (Milestone 1, Stage 5)

**Written by:** Rana Abdelaziz (baselines, TEST and hand-in), 2026-12-08

**Setup:** the same trainer, augmentation, 2,000-step budget and VAL early-stopping rule
as Stage 4. The supervised baseline is `Encoder(256)` from random init plus the same
one-layer head as the fine-tuned model, at 100% and 10% x 3 seeds. The pretrained
reference is ImageNet-1k ResNet-18 with a new 10-class head, fed 224x224 inputs, at 100%
TRAIN. TEST is evaluated exactly once, after every model is frozen.

### Predictions

**P7. At 100% labels the supervised baseline beats the fine-tuned AE encoder.**
I predict supervised 100% macro-F1 will be 0.05-0.15 above fine-tuned 100%. Eleven
thousand labels are enough to learn object shape from scratch, while the AE initialisation
starts in a colour-biased region and fine-tuning may only partly escape it. This is the
main reason the brief asks for the baseline: it measures how far the labels alone get.

**P8. At 10% labels the ordering reverses.**
I predict the fine-tuned AE encoder will beat the supervised baseline at 10% labels,
because 1,137 labelled images are too few to learn good filters from random init, while
the AE already encodes brightness, colour and layout. The gap should be larger than the
spread between the three seeds, which is the test I will use to call it real.

**P9. The pretrained reference is the strongest on TEST, but not a competitor.**
I predict ResNet-18 will reach TEST top-1 above 0.80 and beat every model trained from
scratch. Its VAL score is not comparable because it was pretrained on ILSVRC-2012
training images that include our TRAIN and VAL images; I will compare it on TEST only
and label it as an upper reference.

**P10. Confusion.**
I predict the most confused TEST pair will be Scottish deerhound / Weimaraner, followed
by bolo tie / overskirt and space shuttle / hammerhead, matching Stage 3's overlap
table. The best non-pretrained model by VAL macro-F1 will be the supervised baseline at
100% labels; its TEST confusion matrix is Fig. 5.

**P11. Cost.**
I predict the pretrained reference will be the most expensive model (224x224 inputs,
11.2M parameters, about 30x the fine-tuned encoder's forward cost per image), and the
linear probe the cheapest. This cost difference will be reported, not hidden.

