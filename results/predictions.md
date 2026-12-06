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
