# Third-party software and assets

The implementation depends on independently distributed packages; their code is not vendored here.

| Package | Role | Upstream |
|---|---|---|
| Ultralytics 8.3.113 | C2f/SPPF/C2PSA/Detect, assignment, DFL, trainer and evaluators | https://github.com/ultralytics/ultralytics/tree/v8.3.113 — AGPL-3.0 |
| PyTorch / torchvision | Tensor computation and training | https://pytorch.org/ — upstream BSD-style licenses |
| NumPy / SciPy | Numerical operators and calibration | https://numpy.org/ and https://scipy.org/ — upstream BSD-style licenses |
| Pillow / PyYAML | Image and configuration I/O | https://python-pillow.github.io/ and https://pyyaml.org/ — upstream licenses |
| THOP (through Ultralytics) | Supported-operator MAC estimate | https://github.com/ultralytics/thop — upstream license |
| LPIPS 0.1.4, optional | AlexNet perceptual metric | https://github.com/richzhang/PerceptualSimilarity — upstream BSD-style code license; pretrained backbones retain their terms |
| IQA-PyTorch 0.1.13, optional | NIQE implementation and pristine-model parameters | https://github.com/chaofengc/IQA-PyTorch — consult its version-specific code/model licenses, including NTU S-Lab terms |

The released code uses AGPL-3.0-or-later. Dependencies and pretrained models retain their upstream licenses.

Images in `docs/figures/` are extracted from the paper and retain their original copyright and attribution.
