# Experiments

## Environment

Use Python 3.10 with PyTorch 2.0.1 and torchvision 0.15.2. Install the pinned dependencies from [requirements.txt](../requirements.txt). For GPU training, select PyTorch wheels compatible with your CUDA setup.

## Training

Prepare the [data files](DATA.md) and train ACSRNet first. Use its best checkpoint to reconstruct the detection images for each altitude, then train MASTNet on the annotated crops.

| Model | Epochs | Batch size | Optimizer | Initial learning rate | Training settings |
|---|---:|---:|---|---:|---|
| ACSRNet | 200 | 8 | Adam | 0.0001 | [acsrnet.yaml](../configs/train/acsrnet.yaml) |
| MASTNet | 200 | 16 | AdamW | 0.001 | [mastnet.yaml](../configs/train/mastnet.yaml) |

Each ACSRNet batch contains crops of the same size and scale. The generator combines L1 reconstruction loss with adversarial loss weighted by 0.01. The best checkpoint maximizes mean validation PSNR across scales.

To resume interrupted training, use the latest checkpoint for each model.

```bash
python -m acsrnet.train --config configs/train/acsrnet.yaml --resume runs/ACSRNet/latest.pt
python -m mastnet.train --config configs/train/mastnet.yaml --resume runs/MASTNet/train/weights/last.pt
```

## Evaluation

```bash
python -m acsrnet.evaluate --data configs/data/sr.yaml --weights runs/ACSRNet/best.pt --split test --output runs/sr_test.json
python -m mastnet.val --weights runs/MASTNet/train/weights/best.pt --data configs/data/detection.yaml
python -m mastnet.test --weights runs/MASTNet/train/weights/best.pt --data configs/data/detection.yaml
```

ACSRNet reports RGB PSNR and SSIM for each scale and their macro averages. The default evaluation crops four pixels from each edge of the valid region. To include LPIPS and NIQE, install the optional quality metrics.

```bash
python -m pip install -e ".[quality]"
python -m acsrnet.evaluate --data configs/data/sr.yaml --weights runs/ACSRNet/best.pt --split test --quality --output runs/quality.json
```

MASTNet saves precision, recall, F1, mAP@0.5, AP75 and mAP@0.5:0.95 in `metrics.json` as fractions. Multiply by 100 for percentages. The paper uses mAP to mean mAP@0.5. AP75 is the stricter IoU 0.75 score in Table 7. For results by altitude, run `mastnet.test` with a separate test list for each flight height.

## Single-stage inference

Run reconstruction and detection separately to inspect the intermediate image.

```bash
python -m acsrnet.predict --weights runs/ACSRNet/best.pt --input input_x3.png --output sr.png --relative-gsd 3 --scale 3 --output-size 600 800
python -m mastnet.predict --weights runs/MASTNet/train/weights/best.pt --source sr.png
```

### GSD conditioning at inference

Use the same validation manifest and checkpoint for each run. The default uses matched GSD. Pass `--fixed-gsd 1` for the reference and repeat with 2, 3 and 4 for the mismatch matrix. Only the conditioning scalar changes. Each input keeps its original scale and valid region. Compare the per-scale PSNR and SSIM entries in `by_scale` across the five JSON files.

```bash
python -m acsrnet.evaluate --data configs/data/sr.yaml --weights runs/ACSRNet/best.pt --split val --output runs/matched.json
for g in 1 2 3 4; do
  python -m acsrnet.evaluate --data configs/data/sr.yaml --weights runs/ACSRNet/best.pt --split val --fixed-gsd "$g" --output "runs/fixed_$g.json"
done
```

Training the `full_wo_film` variant separately tests removal of the conditioning branch.

## ACSRNet ablations

The [ablation configurations](../configs/ablations) vary the degradation model, GSD conditioning, detail branch and discriminator spectral normalization (SN).

| Preset | Training pairs | GSD-FiLM | Detail branch | SN |
|---|---|---|---|---|
| `baseline` | Classical degradation | Off | Off | Off |
| `gcid` | GCID | Off | Off | Off |
| `gcid_film` | GCID | On | Off | Off |
| `gcid_film_detail` | GCID | On | On | Off |
| `full_wo_film` | GCID | Off | On | On |
| `full` | GCID | On | On | On |

For the baseline, list the classical degradation pairs in `data/classic/train.jsonl`. Use the same source frames, crop positions, validation set and test set across experiments.

```bash
python -m acsrnet.train --config configs/ablations/full_train.yaml
python -m acsrnet.train --config configs/ablations/full_wo_film_train.yaml
```

## MASTNet box regression

Compare the [dynamic loss](ARCHITECTURE.md#dynamic-auxiliary-box-loss) with CIoU and two fixed auxiliary box ratios (0.75 and 1.25). All four runs use the same detector architecture.

```bash
python -m mastnet.train --config configs/ablations/ciou_train.yaml
python -m mastnet.train --config configs/ablations/inner075_train.yaml
python -m mastnet.train --config configs/ablations/inner125_train.yaml
```

[Experimental results](RESULTS.md) · [Inference speed](VERIFICATION.md)
