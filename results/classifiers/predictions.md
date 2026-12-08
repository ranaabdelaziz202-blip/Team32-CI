# Stage 4: AE-Based Classifiers — Label-Efficiency Predictions

- **Author:** <John_Sameh>
- **Encoder Source:** `ae_run3_latent256` (`model_best.pt`, latent_dim=256, VAL MSE=0.00633)

## Predictions & Rationale
1. **Linear Probe (Frozen Encoder, 100% vs. 10% labels):**
   - Expected to perform above random chance (10%) on 100% labels, with a noticeable drop at 10% labels.
   - Since the autoencoder predominantly encodes global appearance (background color, brightness, and coarse layout) rather than fine object geometry, classes with distinct background colors (e.g., `hammerhead`, `leafhopper`) should be easier to separate than visually overlapping classes or dog breeds (`Weimaraner`, `Scottish deerhound`).
2. **MLP Probe (Frozen Encoder, 1 hidden layer + ReLU, 100% labels):**
   - Expected to offer modest gains over the Linear Probe by modeling non-linear interactions across the 256-D latent vector, though still limited by object details lost during reconstruction.
3. **Fine-Tuned Encoder (End-to-End, 100% vs. 10% labels):**
   - Expected to achieve the best accuracy and macro-F1 among the AE-initialized classifiers at 100% labels because label gradients can update the convolutional encoder toward object-discriminative features.
   - At 10% labels (under the same step budget), starting from `ae_run3_latent256` is expected to provide a useful initialization prior, with seed-to-seed variation reported across the 3 seeds.
