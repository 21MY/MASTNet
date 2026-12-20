# Data preparation

Raw multi-altitude field images are available from the corresponding author upon reasonable request. Use the [example files](../examples) to prepare your own UAV images. Image dimensions below follow height × width.

## Field protocol (Table 1)

A total of 315 frames comprised 130 at 4 m and 80, 65 and 40 at 8, 12 and 16 m. Ba Town (plots 1–3) supplied the calibration and development frames. The split is by raw source frame before cropping, approximately 70% for training and 30% for validation. Keep Tianjingshan (plots 4–6) out of calibration, training and validation.

| Height | GCID pairs | SR train → augmented | SR val | Detector train | Detector val | Detector test |
|---|---:|---:|---:|---:|---:|---:|
| 8 m | 15 | 2,100 → 8,400 | 900 | 2,100 | 900 | 1,000 |
| 12 m | 10 | 1,500 → 6,000 | 650 | 1,200 | 520 | 600 |
| 16 m | 5 | 1,000 → 4,000 | 420 | 800 | 340 | 550 |
| Total | 30 | 4,600 → 18,400 | 1,970 | 4,100 | 1,760 | 2,150 |

The paired SR training and validation sets are synthesized from 4 m frames. The detector uses reconstructed **real** crops from higher flights. In the reconstructed images, annotate visible spots and merge adjacent spots separated by fewer than four pixels. The example commands below illustrate the file formats. The number of patches generated depends on the source list and crop settings.

## Directory layout

```text
data/
  frames.csv
  calibration.csv
  reference/
  registered/
  sr/
    HR/
    LR/
    train.jsonl
    val.jsonl
    test.jsonl
  detection/
    images/{train,val,test}/
    labels/{train,val,test}/
    index.csv
```

Create `configs/data/` and save the two YAML files below. Paths in each file are relative to its directory.

### `configs/data/sr.yaml`

```yaml
train: ../../data/sr/train.jsonl
val: ../../data/sr/val.jsonl
test: ../../data/sr/test.jsonl
crop_border: 4
```

### `configs/data/detection.yaml`

```yaml
path: ../../data/detection
train: images/train
val: images/val
test: images/test
names:
  0: TLB
input_hw: [600, 800]
split_index: index.csv
```

The detector resolves the image directories and index relative to `path`.

## 1. Split source frames

List the 4 m reference frames in [frames.csv](../examples/frames.csv) with columns `source_id,image,site`. Each frame has a unique ID. Image paths are relative to the CSV. Use at least two frames per development site.

```bash
python tools/split_frames.py --input data/frames.csv --output data/sources.csv --test-sites plot4 plot5 plot6 --train-ratio 0.7 --seed 42
```

The example reserves plots 4–6 for testing and splits frames from each remaining plot into training and validation sets. Replace the site names with those in your CSV. Keep all crops and flips of a frame in the same split.

## 2. Calibrate GCID

Pair registered RGB crops of the same area from training flights. The high-resolution (HR) dimensions equal the low-resolution (LR) dimensions multiplied by the scale. Save the pairs in [calibration.csv](../examples/calibration.csv).

```csv
hr,lr,scale,source_id,site,split
registered/hr01.png,registered/lr01.png,2,reference01,plot1,train
registered/hr02.png,registered/lr02.png,3,reference02,plot2,train
registered/hr03.png,registered/lr03.png,4,reference03,plot3,train
```

```bash
python -m gcid.degradation calibrate --pairs data/calibration.csv --output data/profile.json --mode altitude --trials 128 --seed 42
```

`--mode altitude` estimates blur and noise separately for each scale. Use `--mode shared` to fit one profile across altitudes.

## 3. Prepare ACSRNet pairs

Run the following command with a new output directory. GCID samples eight regions per reference frame and applies blur, area downsampling and noise at each scale.

```bash
python -m gcid.prepare --sources data/sources.csv --profile data/profile.json --output data/sr --height 600 --width 800 --scales 2 3 4 --patches-per-image 8 --seed 42
```

| Flight altitude | Scale | LR crop | HR crop | Valid region |
|---|---:|---:|---:|---:|
| 8 m | ×2 | 300 × 400 | 600 × 800 | 600 × 800 |
| 12 m | ×3 | 200 × 267 | 600 × 801 | 600 × 800 |
| 16 m | ×4 | 150 × 200 | 600 × 800 | 600 × 800 |

The command writes PNG pairs and the `train.jsonl` and `val.jsonl` lists. For `test.jsonl`, use registered LR and HR crops from the test plots. Each [JSONL record](../examples/sr_pairs.jsonl) describes one pair, with paths relative to the list.

```json
{"lr":"LR/example_s3.png","hr":"HR/example_s3.png","scale":3,"relative_gsd":3.0,"source_id":"reference01","valid_hw":[600,800]}
```

`scale` selects the upsampling head. `relative_gsd` is the ratio of the flight GSD to the reference GSD. At ×3, the HR crop includes one extra column on the right. `valid_hw` selects the first 600 × 800 pixels for training and evaluation.

The supplied SR training YAML files set `fourfold_flips: true`. Each epoch includes the original, horizontal, vertical and combined views of every training pair. LR and HR receive the same transform. At ×3 a horizontal flip moves the extra column to the left, so the loss uses columns 2–801 (one-based) for that view. Validation uses only the unflipped view. Disable this setting for already augmented manifests.

## 4. Prepare MASTNet images and labels

[Train ACSRNet](../README.md#training), then reconstruct the real UAV crops at their respective scales. For example, use the ×3 head for a 12 m crop.

```bash
python -m acsrnet.predict --weights runs/ACSRNet/best.pt --input input_x3.png --output data/detection/images/train/example.png --relative-gsd 3 --scale 3 --output-size 600 800
```

Save the corresponding labels in `data/detection/labels/train/example.txt`. Each line uses YOLO format with class `0` for tea leaf blight and normalized center coordinates, width and height. Use an empty file for an image without spots.

```text
0 0.4125 0.3750 0.0500 0.0800
```

Use the same layout for validation and test images. Add each image to [index.csv](../examples/detection_index.csv) using its original frame ID and a path relative to `data/detection/`.

```csv
source_id,site,split,image
reference01,plot1,train,images/train/example.png
reference02,plot1,val,images/val/other.png
heldout01,plot4,test,images/test/heldout.png
```

## 5. Apply offline flips to the detector training set

```bash
python tools/augment_detection.py --images data/detection/images/train --labels data/detection/labels/train --output data/detection/train_flips
```

The tool writes the original, horizontal, vertical and combined flips with matching boxes. Set `train: train_flips/images` in the detector YAML and replace training rows in `index.csv` with the four filenames per crop. Preserve the original frame ID and site. Keep validation and test images in their original orientation.
