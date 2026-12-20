# Experimental results

## Cross-site detection

All accuracy entries below are percentages at IoU 0.50. Table 4 holds MASTNet fixed and varies reconstruction. Table 5 holds ACSRNet fixed and varies the detector.

| Reconstruction + detector | 8 m | 12 m | 16 m |
|---|---:|---:|---:|
| RFBDB-GAN + MASTNet | 82.9 | 79.4 | 72.6 |
| ACSRNet + LWDNet | 79.6 | 76.8 | 72.2 |
| ACSRNet + MASTNet | **84.9** | **82.4** | **77.8** |

With the same detector, ACSRNet improved mAP over RFBDB-GAN by 2.0, 3.0 and 5.2 percentage points. With the same reconstruction, MASTNet improved mAP over LWDNet by 5.3, 5.6 and 5.6 points.

## Localization (Table 7)

| Box loss | AP75 at 8 m | AP75 at 12 m | AP75 at 16 m |
|---|---:|---:|---:|
| CIoU | 68.4 | 62.7 | 54.3 |
| Inner-CIoU, r = 0.75 | 69.2 | 63.1 | 53.8 |
| Inner-CIoU, r = 1.25 | 68.9 | 64.5 | 56.7 |
| Dynamic auxiliary box loss | **70.6** | **66.2** | **59.4** |

Figure 22 below describes a controlled simulation of box regression. Table 7 evaluates detection on field imagery.

## Super-resolution quality

![Fig. 15: quantitative SR comparison](figures/sr_results.jpeg)

![Fig. 16: qualitative SR comparison](figures/sr_visual.jpeg)

## Detector comparison

![Fig. 19: quantitative detector comparison](figures/detection_results.jpeg)

![Fig. 20: qualitative detector comparison](figures/detection_visual.jpeg)

## Component and loss illustrations

![Fig. 21: component-ablation visualizations](figures/ablation_visual.jpeg)

![Fig. 22: auxiliary-box loss illustrations](figures/loss_results.png)

## Detector complexity

![Fig. 23: complexity](figures/complexity.png)

[Benchmark MASTNet on your hardware](VERIFICATION.md#mastnet-inference-speed).

[Evaluate matched and fixed GSD inputs with a single checkpoint](EXPERIMENTS.md#gsd-conditioning-at-inference).
