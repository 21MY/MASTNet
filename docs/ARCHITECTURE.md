# Network architecture

## ACSRNet

[ACSRNet](../configs/models/ACSRNet.yaml) reconstructs RGB images at ×2, ×3 and ×4. A two-layer MLP encodes the relative ground sampling distance (GSD) as a 64-dimensional vector. Eight GSD-conditioned residual blocks share this vector.

![ACSRNet with the ×4 upsampling head](figures/acsrnet.jpeg)

Each block combines a spatial branch and a detail branch. The spatial branch uses a dilated 3 × 3 convolution, SiLU and a second 3 × 3 convolution. The detail branch applies group normalization, a binomial high-pass filter and depthwise separable convolution. A 1 × 1 convolution fuses the two outputs. FiLM modulates the fused features using the GSD vector.

![GSD-conditioned residual block](figures/gcd_rb.jpeg)

The ×2 and ×3 heads each use a convolution followed by PixelShuffle. The ×4 head stacks two ×2 stages. The generator adds the predicted RGB residual to a bicubic reconstruction. A U-Net discriminator produces a full-resolution map of logits.

## MASTNet

[MASTNet](../configs/models/MASTNet.yaml) uses a dual-branch backbone, a bidirectional feature pyramid and four detection heads. For a 600 × 800 input, the detector has approximately **4.03M parameters** and **16.58 GFLOPs**.

![MASTNet spatial and wavelet branches](figures/dcsw_backbone.png)

| Backbone output | Channels | Height × width | Pyramid level | Stride |
|---|---:|---:|---|---:|
| C2 | 32 | 150 × 200 | P2 | 4 |
| C3 | 64 | 75 × 100 | P3 | 8 |
| C4 | 128 | 38 × 50 | P4 | 16 |
| C5 | 256 | 19 × 25 | P5 | 32 |

### Spatial and wavelet features

The spatial branch uses four C2f stages with 1, 2, 2 and 1 bottlenecks. C2 comes from the spatial branch. At C3–C5, SGF adds gated wavelet features to the spatial features.

The wavelet branch uses a Haar transform to separate the low-frequency band (LL) from three detail bands (LH, HL and HH). CCWD compares local averages over 3 × 3 and 7 × 7 windows to weight the detail bands before downsampling.

![Wavelet downsampling](figures/ccwd.jpeg)

The cross-scale persistence wavelet convolution (CP-DWC) inside each CPWBlock measures how strongly each detail response persists across two wavelet scales. Directional gates refine the detail coefficients, and an inverse Haar transform maps the update back to the spatial grid.

![Cross-scale wavelet persistence](figures/wavelet_persistence.jpeg)

### Feature fusion

The dual-stream adaptive feature pyramid (DSA-FPN) applies SPPF and C2PSA to C5. Three top-down CSFuse blocks produce T4, T3 and T2. Three bottom-up blocks produce B3, B4 and B5. Each block projects both inputs, applies spatial gates and compares responses within four channel groups. Strong responses pass through a 1 × 1 convolution. Weak responses pass through depthwise separable convolution and channel attention. Each pyramid level supplies 64 channels to the detector.

![CSFuse](figures/csfuse.png)

### Dynamic auxiliary box loss

Let `s` be the ground-truth box area divided by the input image area. The loss scales the predicted and target boxes about their centers by `r(s)` and weights the center-distance term by `lambda(s)`.

```text
r(s)      = 0.5 + exp(-4s)
lambda(s) = 1 + exp(-4s)
L_box     = 1 - IoU(aux_pred, aux_gt) + lambda(s) * d²/c² + alpha * v
```

Here `d` is the distance between box centers and `c` is the diagonal of the smallest enclosing box. The aspect-ratio penalty uses the original boxes with `alpha = v / max(1 - IoU_orig + v, 1e-7)`. Gradients do not flow through alpha.

![Dynamic auxiliary box loss](figures/dynamic_loss.jpeg)
