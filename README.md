# MASTNet

[中文说明](README_zh.md) · [Data](docs/DATA.md) · [Architecture](docs/ARCHITECTURE.md) · [Experiments](docs/EXPERIMENTS.md) · [Figures](docs/FIGURES.md)

Code for *Tea Leaf Blight Detection from Low-Resolution UAV Images via Altitude-Conditioned Super-Resolution and Lightweight Detection Networks*.

MASTNet detects tea leaf blight in UAV images captured at different altitudes. GCID estimates blur and noise from registered images and generates training pairs for ACSRNet. ACSRNet reconstructs each image using its relative ground sampling distance (GSD). MASTNet then locates spots in the reconstructed image.

<img src="docs/figures/workflow.jpeg" alt="GCID calibration, ACSRNet reconstruction and MASTNet detection" width="800">

## Models

[ACSRNet](configs/models/ACSRNet.yaml) shares eight residual blocks across three PixelShuffle heads. With a 4 m reference flight, the input sizes and scales are as follows. All sizes use height × width.

| Altitude | Relative GSD | Input | Scale | Output |
|---|---:|---:|---:|---:|
| 8 m | 2 | 300 × 400 | ×2 | 600 × 800 |
| 12 m | 3 | 200 × 267 | ×3 | 600 × 800 |
| 16 m | 4 | 150 × 200 | ×4 | 600 × 800 |

[MASTNet](configs/models/MASTNet.yaml) combines spatial and wavelet features and predicts boxes at four pyramid levels (P2–P5). The detector has **4.03M parameters** and requires approximately **16.58 GFLOPs** per 600 × 800 image.

<img src="docs/figures/mastnet.png" alt="MASTNet backbone, feature pyramid and detection heads" width="1000">

## Repository layout

| Directory | Contents |
|---|---|
| [src/gcid](src/gcid) | Degradation calibration and image pair generation |
| [src/acsrnet](src/acsrnet) | Super-resolution model, training and evaluation |
| [src/mastnet](src/mastnet) | Detector and two-stage inference |
| [configs](configs) | Model, training and ablation settings |
| [examples](examples) | CSV and JSONL data formats |
| [tools](tools) | Data splitting, augmentation, tests and benchmarks |

## Installation

Use Python 3.10 and run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## Training

Raw multi-altitude UAV imagery is available from the corresponding author upon reasonable request. Follow the [data guide](docs/DATA.md) to create `configs/data/sr.yaml` and `configs/data/detection.yaml` for your images. The default training settings use CUDA.

Prepare low- and high-resolution pairs with GCID and train ACSRNet.

```bash
python -m acsrnet.train --config configs/train/acsrnet.yaml
```

Reconstruct the UAV crops with ACSRNet, annotate spots in YOLO format and train MASTNet.

```bash
python -m mastnet.train --config configs/train/mastnet.yaml
```

## Inference

For a 12 m image, use a 200 × 267 crop and the ×3 head. The output crop keeps the first 800 columns of the 600 × 801 reconstruction.

```bash
python -m mastnet.pipeline --sr-weights runs/ACSRNet/best.pt --det-weights runs/MASTNet/train/weights/best.pt --source input_x3.png --output runs/pipeline_x3 --relative-gsd 3 --scale 3 --output-size 600 800
```

`--source` accepts an image or a directory of crops from the same altitude. Choose a new output directory for each run. It contains reconstructed images in `sr/`, annotated images in `detections/` and box coordinates for both resolutions in `predictions.json`.

## ACSRNet + MASTNet results

Table 5 reports single-class mAP at IoU 0.50 on 2,150 real UAV crops from Tianjingshan (plots 4–6). Training and validation used Ba Town (plots 1–3).

| Altitude | Crops | Precision | Recall | mAP@0.5 |
|---|---:|---:|---:|---:|
| 8 m | 1,000 | 82.3% | 81.5% | 84.9% |
| 12 m | 600 | 79.4% | 78.4% | 82.4% |
| 16 m | 550 | 74.4% | 73.9% | 77.8% |

<img src="docs/figures/detection_results.jpeg" alt="Detection results by altitude" width="900">

[Evaluation and ablations](docs/EXPERIMENTS.md) · [Visual comparisons](docs/RESULTS.md) · [Tests and benchmarks](docs/VERIFICATION.md)

## License and citation

The code is licensed under [AGPL-3.0-or-later](LICENSE). Figures retain their original copyright. See [third-party licenses](THIRD_PARTY.md) and [citation information](CITATION.cff).
