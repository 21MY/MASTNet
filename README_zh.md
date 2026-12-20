# MASTNet

[English](README.md) · [数据准备](docs/DATA.md) · [网络结构](docs/ARCHITECTURE.md) · [实验设置](docs/EXPERIMENTS.md) · [论文插图](docs/FIGURES.md)

论文 *Tea Leaf Blight Detection from Low-Resolution UAV Images via Altitude-Conditioned Super-Resolution and Lightweight Detection Networks* 的配套代码。

本项目利用不同航高的无人机图像检测茶树叶枯病。GCID 从配准图像对中估计模糊和噪声，生成超分辨率训练样本。ACSRNet 根据相对地面采样距离（GSD）重建图像，MASTNet 在重建图像上定位病斑。

<img src="docs/figures/workflow.jpeg" alt="退化标定、超分辨率重建与病斑检测流程" width="800">

## 模型

[ACSRNet](configs/models/ACSRNet.yaml) 在三个 PixelShuffle 上采样分支之间共享 8 个残差块。以 4 m 航高为参考，各航高对应的重建倍率和图像尺寸如下，尺寸按高 × 宽排列。

| 航高 | 相对 GSD | 输入尺寸 | 重建倍率 | 输出尺寸 |
|---|---:|---:|---:|---:|
| 8 m | 2 | 300 × 400 | ×2 | 600 × 800 |
| 12 m | 3 | 200 × 267 | ×3 | 600 × 800 |
| 16 m | 4 | 150 × 200 | ×4 | 600 × 800 |

[MASTNet](configs/models/MASTNet.yaml) 融合空间特征和小波特征，在 P2 至 P5 四个尺度上检测病斑。检测器参数量约为 **4.03M**，输入尺寸为 600 × 800 时，计算量约为 **16.58 GFLOPs**。

<img src="docs/figures/mastnet.png" alt="MASTNet 主干网络、特征金字塔与检测头" width="1000">

## 项目结构

| 目录 | 内容 |
|---|---|
| [src/gcid](src/gcid) | 退化参数标定与图像对生成 |
| [src/acsrnet](src/acsrnet) | 超分辨率模型、训练与评估 |
| [src/mastnet](src/mastnet) | 检测模型与两阶段推理 |
| [configs](configs) | 网络结构、训练参数与消融实验配置 |
| [examples](examples) | CSV 和 JSONL 数据示例 |
| [tools](tools) | 数据划分、图像增强、测试与测速工具 |

## 安装

建议使用 Python 3.10，在仓库根目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## 训练

多航高无人机田间原始影像可向通讯作者提出合理请求获取。请按[数据准备说明](docs/DATA.md)创建 `configs/data/sr.yaml` 和 `configs/data/detection.yaml`，填入本地数据路径。默认训练配置使用 CUDA。

先使用 GCID 生成低分辨率和高分辨率图像对，训练 ACSRNet。

```bash
python -m acsrnet.train --config configs/train/acsrnet.yaml
```

使用 ACSRNet 重建无人机图像块，按 YOLO 格式标注病斑，再训练 MASTNet。

```bash
python -m mastnet.train --config configs/train/mastnet.yaml
```

## 推理

以 12 m 航高为例，输入 200 × 267 的图像块，选择 ×3 分支。重建图像尺寸为 600 × 801，保留前 800 列用于检测。

```bash
python -m mastnet.pipeline --sr-weights runs/ACSRNet/best.pt --det-weights runs/MASTNet/train/weights/best.pt --source input_x3.png --output runs/pipeline_x3 --relative-gsd 3 --scale 3 --output-size 600 800
```

`--source` 可指定单张图像或同一航高的图像目录。每次运行使用新的输出目录，其中 `sr/` 保存重建图像，`detections/` 保存检测结果图，`predictions.json` 记录原图和重建图上的检测框坐标。

## ACSRNet + MASTNet 实验结果

表 5 在天井山独立测试区（地块 4–6）的 2,150 张真实无人机图像块上报告单类别 mAP@0.5。训练和验证使用坝镇地块 1–3。

| 航高 | 图像块 | 精确率 | 召回率 | mAP@0.5 |
|---|---:|---:|---:|---:|
| 8 m | 1,000 | 82.3% | 81.5% | 84.9% |
| 12 m | 600 | 79.4% | 78.4% | 82.4% |
| 16 m | 550 | 74.4% | 73.9% | 77.8% |

<img src="docs/figures/detection_results.jpeg" alt="不同航高下的检测结果对比" width="900">

[评估与消融实验](docs/EXPERIMENTS.md) · [实验结果图](docs/RESULTS.md) · [测试与测速](docs/VERIFICATION.md)

## 许可与引用

代码采用 [AGPL-3.0-or-later](LICENSE) 许可，论文插图保留原有版权。参见[第三方许可](THIRD_PARTY.md)和[引用信息](CITATION.cff)。
