## table_1
| Model | Accuracy (%) | Precision (%) | Recall (%) | Specificity (%) | F1-Score (%) | ROC-AUC |
|---|---|---|---|---|---|---|
| ResNet-50 (Matched) | 99.78 ± 0.16 | 99.96 ± 0.10 | 99.69 ± 0.20 | 99.92 ± 0.17 | 99.82 ± 0.13 | 1.0000 ± 0.0000 |
| Ablation A (L3+GAP) | 99.78 ± 0.23 | 100.00 ± 0.00 | 99.65 ± 0.37 | 100.00 ± 0.00 | 99.82 ± 0.19 | 1.0000 ± 0.0000 |
| DeiT-Small | 99.66 ± 0.08 | 99.96 ± 0.10 | 99.51 ± 0.18 | 99.92 ± 0.17 | 99.73 ± 0.06 | 0.9999 ± 0.0001 |
| Ablation B (L3+1x1) | 99.61 ± 0.18 | 100.00 ± 0.00 | 99.38 ± 0.29 | 100.00 ± 0.00 | 99.69 ± 0.14 | 1.0000 ± 0.0001 |
| CNN-ViT Fusion | 99.61 ± 0.18 | 100.00 ± 0.00 | 99.38 ± 0.29 | 100.00 ± 0.00 | 99.69 ± 0.14 | 0.9999 ± 0.0001 |
| ResNet-18 | 99.58 ± 0.20 | 99.69 ± 0.12 | 99.65 ± 0.33 | 99.47 ± 0.21 | 99.67 ± 0.16 | 0.9999 ± 0.0000 |
| ResNet-50 (L4 only) | 99.52 ± 0.23 | 99.96 ± 0.10 | 99.29 ± 0.29 | 99.92 ± 0.17 | 99.62 ± 0.19 | 0.9998 ± 0.0001 |
| Custom 3-Layer CNN | 99.36 ± 0.32 | 99.47 ± 0.37 | 99.51 ± 0.29 | 99.08 ± 0.64 | 99.49 ± 0.25 | 0.9999 ± 0.0001 |

## table_2
| Model | Type | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | Latency Med (IQR) ms | Trainable / Updated (M) | Size (MiB) |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 (Matched) | CNN (Full FT) | 99.78 ± 0.16 | 99.96 ± 0.10 | 99.69 ± 0.20 | 99.82 ± 0.13 | 8.22 (2.55) fwd / 11.13 e2e | 23.51 / 23.51 (23.51 tot) | 90.00 |
| Ablation A (L3+GAP) | CNN Ablation (No ViT) | 99.78 ± 0.23 | 100.00 ± 0.00 | 99.65 ± 0.37 | 99.82 ± 0.19 | 6.48 (1.97) fwd / 9.12 e2e | 8.81 / 8.81 (8.81 tot) | 33.80 |
| DeiT-Small | ViT (Standalone) | 99.66 ± 0.08 | 99.96 ± 0.10 | 99.51 ± 0.18 | 99.73 ± 0.06 | 6.97 (2.18) fwd / 9.85 e2e | 21.67 / 21.67 (21.67 tot) | 82.71 |
| Ablation B (L3+1x1) | CNN Ablation (+1x1) | 99.61 ± 0.18 | 100.00 ± 0.00 | 99.38 ± 0.29 | 99.69 ± 0.14 | 6.22 (1.37) fwd / 9.30 e2e | 9.20 / 9.20 (9.20 tot) | 35.30 |
| CNN-ViT Fusion | CNN + Transformer | 99.61 ± 0.18 | 100.00 ± 0.00 | 99.38 ± 0.29 | 99.69 ± 0.14 | 9.01 (1.80) fwd / 11.82 e2e | 21.91 / 21.91 (21.91 tot) | 83.80 |
| ResNet-18 | CNN (Last-stage FT) | 99.58 ± 0.20 | 99.69 ± 0.12 | 99.65 ± 0.33 | 99.67 ± 0.16 | 4.04 (1.57) fwd / 6.45 e2e | 8.39 / 8.39 (11.18 tot) | 42.72 |
| ResNet-50 (L4 only) | CNN (Last-stage FT) | 99.52 ± 0.23 | 99.96 ± 0.10 | 99.29 ± 0.29 | 99.62 ± 0.19 | 9.30 (3.14) fwd / 10.85 e2e | 14.97 / 14.97 (23.51 tot) | 90.00 |
| Custom 3-Layer CNN | CNN (From Scratch) | 99.36 ± 0.32 | 99.47 ± 0.37 | 99.51 ± 0.29 | 99.49 ± 0.25 | 2.38 (0.73) fwd / 4.70 e2e | 51.48 / 51.48 (51.48 tot) | 196.37 |
| SVM-HOG | Classical (HOG+RBF) | 99.16 | 99.56 | 99.12 | 99.34 | 30.18 (9.59) CPU* | HOG+SVM | 200.41 |
| VGG-16 | CNN (Classifier FT) | 99.08 ± 0.27 | 99.52 ± 0.65 | 99.03 ± 0.33 | 99.27 ± 0.21 | 11.37 (0.45) fwd / 13.83 e2e | 119.55 / 119.55 (134.27 tot) | 512.21 |
| EfficientNet-B0 | CNN (Last-stage FT) | 97.34 ± 0.26 | 99.27 ± 0.19 | 96.51 ± 0.48 | 97.87 ± 0.21 | 12.36 (2.82) fwd / 14.09 e2e | 0.41 / 0.41 (4.01 tot) | 15.59 |
| RF-HOG | Classical (HOG+RF) | 96.70 ± 0.51 | 97.78 ± 0.55 | 97.00 ± 0.60 | 97.38 ± 0.41 | 42.06 (12.09) CPU* | HOG+RF | 14.00 |

## table_3
| Model | Errors Mean ± SD (n=715) | FP Mean / FN Mean | 95% t-CI Acc (%) | Seed-42 Wilson 95% CI (%) | Protocol F Clean (n=604) | With Neighbor (n=111) |
|---|---|---|---|---|---|---|
| ResNet-50 (Matched) | 1.6 ± 1.1 | 0.2 / 1.4 | 99.58–99.97 | 98.99–99.92 | 99.74 ± 0.19 | 100.00 ± 0.00 |
| Ablation A (L3+GAP) | 1.6 ± 1.7 | 0.0 / 1.6 | 99.49–100.00 | 99.47–100.00 | 99.74 ± 0.28 | 100.00 ± 0.00 |
| DeiT-Small | 2.4 ± 0.5 | 0.2 / 2.2 | 99.57–99.76 | 98.99–99.92 | 99.64 ± 0.14 | 99.82 ± 0.40 |
| Ablation B (L3+1x1) | 2.8 ± 1.3 | 0.0 / 2.8 | 99.38–99.83 | 98.99–99.92 | 99.54 ± 0.22 | 100.00 ± 0.00 |
| CNN-ViT Fusion | 2.8 ± 1.3 | 0.0 / 2.8 | 99.38–99.83 | 98.99–99.92 | 99.54 ± 0.22 | 100.00 ± 0.00 |
| ResNet-18 | 3.0 ± 1.4 | 1.4 / 1.6 | 99.33–99.83 | 98.77–99.86 | 99.50 ± 0.23 | 100.00 ± 0.00 |
| ResNet-50 (L4 only) | 3.4 ± 1.7 | 0.2 / 3.2 | 99.23–99.82 | 98.99–99.92 | 99.44 ± 0.28 | 100.00 ± 0.00 |
| Custom 3-Layer CNN | 4.6 ± 2.3 | 2.4 / 2.2 | 98.96–99.76 | 97.99–99.53 | 99.50 ± 0.26 | 98.56 ± 0.81 |
| SVM-HOG | 6 | 2.0 / 4.0 | N/A (determ.) | 98.18–99.61 | 99.34 | 98.20 |
| VGG-16 | 6.6 ± 1.9 | 2.2 / 4.4 | 98.74–99.42 | 98.18–99.61 | 98.97 ± 0.30 | 99.64 ± 0.49 |
| EfficientNet-B0 | 19.0 ± 1.9 | 3.2 / 15.8 | 97.02–97.67 | 95.39–97.96 | 97.02 ± 0.31 | 99.10 ± 0.00 |
| RF-HOG | 23.6 ± 3.6 | 10.0 / 13.6 | 96.07–97.33 | 94.40–97.28 | 97.12 ± 0.70 | 94.41 ± 0.75 |

## table_4
| Comparison (M1 vs M2) | ΔAcc Mean (pp) | 95% t-CI ΔAcc | Mean b / c (M1+ / M2+) | Median Exact p | Min–Max Exact p | Median (Min) Holm p |
|---|---|---|---|---|---|---|
| Ablation B (L3+1x1) vs Ablation A (L3+GAP) | -0.168 | [-0.313, -0.022] | 0.0 / 1.2 | 1.0000 | 0.5000–1.0000 | 1.0000 (1.0000) |
| CNN-ViT Fusion vs Ablation A (L3+GAP) | -0.168 | [-0.394, +0.059] | 0.4 / 1.6 | 0.5000 | 0.5000–1.0000 | 1.0000 (1.0000) |
| CNN-ViT Fusion vs Ablation B (L3+1x1) | +0.000 | [-0.123, +0.123] | 0.8 / 0.8 | 1.0000 | 1.0000–1.0000 | 1.0000 (1.0000) |
| CNN-ViT Fusion vs Custom 3-Layer CNN | +0.252 | [-0.289, +0.793] | 4.6 / 2.8 | 0.3750 | 0.1797–1.0000 | 1.0000 (1.0000) |
| CNN-ViT Fusion vs DeiT-Small | -0.056 | [-0.254, +0.142] | 0.6 / 1.0 | 1.0000 | 0.6250–1.0000 | 1.0000 (1.0000) |
| CNN-ViT Fusion vs ResNet-50 (L4 only) | +0.084 | [-0.114, +0.282] | 1.4 / 0.8 | 1.0000 | 0.6250–1.0000 | 1.0000 (1.0000) |
| CNN-ViT Fusion vs ResNet-50 (Matched) | -0.168 | [-0.478, +0.143] | 0.4 / 1.6 | 1.0000 | 0.1250–1.0000 | 1.0000 (0.8750) |

## table_5
| Model | Hardware Mode | Forward Med (ms) | End-to-End Med (ms) | End-to-End Throughput (img/s) | Illustrative 20 Parts/s (50 ms) Status | Illustrative 50 Parts/s (20 ms) Status |
|---|---|---|---|---|---|---|
| ResNet-50 (Matched) | GPU | 8.22 | 11.13 | 89.8 | Within budget | Within budget |
| Ablation A (L3+GAP) | GPU | 6.48 | 9.12 | 109.6 | Within budget | Within budget |
| Ablation B (L3+1x1) | GPU | 6.22 | 9.30 | 107.5 | Within budget | Within budget |
| CNN-ViT Fusion | GPU | 9.01 | 11.82 | 84.6 | Within budget | Within budget |
| DeiT-Small | GPU | 6.97 | 9.85 | 101.5 | Within budget | Within budget |
| ResNet-18 | GPU | 4.04 | 6.45 | 155.0 | Within budget | Within budget |
| Custom 3-Layer CNN | GPU | 2.38 | 4.70 | 212.7 | Within budget | Within budget |
| VGG-16 | GPU | 11.37 | 13.83 | 72.3 | Within budget | Within budget |
| EfficientNet-B0 | GPU | 12.36 | 14.09 | 71.0 | Within budget | Within budget |
| SVM-HOG | CPU (incl. HOG) | N/A (CPU) | 30.18 | 33.1 | Within budget | Exceeds budget |
| RF-HOG | CPU (incl. HOG) | N/A (CPU) | 42.06 | 23.8 | Within budget | Exceeds budget |

## table_6
| Model | FP32 Checkpoint (MiB) | Analytical INT8 Est. (MiB)* | Laptop RTX 3050 E2E (ms) | Embedded Edge (Jetson / Mobile) |
|---|---|---|---|---|
| ResNet-50 (Matched) | 90.00 | ~22.50* | 11.13 (GPU) | Not tested empirically |
| Ablation A (L3+GAP) | 33.80 | ~8.45* | 9.12 (GPU) | Not tested empirically |
| DeiT-Small | 82.71 | ~20.68* | 9.85 (GPU) | Not tested empirically |
| Ablation B (L3+1x1) | 35.30 | ~8.82* | 9.30 (GPU) | Not tested empirically |
| CNN-ViT Fusion | 83.80 | ~20.95* | 11.82 (GPU) | Not tested empirically |
| ResNet-18 | 42.72 | ~10.68* | 6.45 (GPU) | Not tested empirically |
| ResNet-50 (L4 only) | 90.00 | ~22.50* | 10.85 (GPU) | Not tested empirically |
| Custom 3-Layer CNN | 196.37 | ~49.09* | 4.70 (GPU) | Not tested empirically |
| SVM-HOG | 200.41 | N/A (non-NN) | 30.18 (CPU (incl. HOG)) | Not tested empirically |
| VGG-16 | 512.21 | ~128.05* | 13.83 (GPU) | Not tested empirically |
| EfficientNet-B0 | 15.59 | ~3.90* | 14.09 (GPU) | Not tested empirically |
| RF-HOG | 14.00 | N/A (non-NN) | 42.06 (CPU (incl. HOG)) | Not tested empirically |

## table_7
| Model | 5-Seed TP / FN / TN / FP | Seed-42 TP / FN / TN / FP | False Alarm Rate (%) | Missed Defect Rate (%) |
|---|---|---|---|---|
| ResNet-50 (Matched) | 2258 / 7 / 1309 / 1 | 451 / 2 / 262 / 0 | 0.08 | 0.31 |
| Ablation A (L3+GAP) | 2257 / 8 / 1310 / 0 | 453 / 0 / 262 / 0 | 0.00 | 0.35 |
| DeiT-Small | 2254 / 11 / 1309 / 1 | 451 / 2 / 262 / 0 | 0.08 | 0.49 |
| Ablation B (L3+1x1) | 2251 / 14 / 1310 / 0 | 451 / 2 / 262 / 0 | 0.00 | 0.62 |
| CNN-ViT Fusion | 2251 / 14 / 1310 / 0 | 451 / 2 / 262 / 0 | 0.00 | 0.62 |
| Custom 3-Layer CNN | 2254 / 11 / 1298 / 12 | 451 / 2 / 257 / 5 | 0.92 | 0.49 |
| ResNet-18 | 2257 / 8 / 1303 / 7 | 452 / 1 / 260 / 2 | 0.53 | 0.35 |
| ResNet-50 (L4 only) | 2249 / 16 / 1309 / 1 | 451 / 2 / 262 / 0 | 0.08 | 0.71 |
| VGG-16 | 2243 / 22 / 1299 / 11 | 447 / 6 / 262 / 0 | 0.84 | 0.97 |
| EfficientNet-B0 | 2186 / 79 / 1294 / 16 | 434 / 19 / 259 / 3 | 1.22 | 3.49 |

## table_8
| Metric | CNN-ViT Fusion (5-Seed) | Matched ResNet-50 / Abl. A | Illustrative Target | Assessment |
|---|---|---|---|---|
| Producer's Risk (FP Rate) | 0.00% (0.0/262) | 0.08% / 0.00% | < 2.0% | Met in offline test |
| Consumer's Risk (FN Rate) | 0.62% (2.8/453) | 0.31% / 0.35% | < 1.0% | Not demonstrated (95% CI up to 1.39%–1.86%) |
| Precision / Recall | 100.00% / 99.38% | 99.96% / 99.69% | > 98% / > 95% | Met in offline test |
| Measured E2E Latency (RTX 3050) | 11.82 ms (IQR 0.71) | 11.13 / 9.12 ms | < 50 ms | Met on host GPU; edge untested |
| Checkpoint Footprint | 83.80 MiB | 90.00 / 33.80 MiB | Target RAM | Edge RAM untested |

## table_9
| Study | Method | Accuracy (%) | Precision (%) | Recall (%) | Explainability | Protocol / Deployment Notes |
|---|---|---|---|---|---|---|
| Diep (2025) [8] | HiDraNet | 99.82 (mean) | 99.83 | 99.78 | None | Dabhi 300x300; custom hierarchical CNN |
| Sundaram & Zeid (2023) [46] | Smart Quality Inspection CNN | 99.86 | 99.62 | 100.00 | None | Dabhi dataset; shop-floor GUI prototype |
| Gupta et al. (2023) [47] | ResNet-50 Ensemble | 98.18 | 99.89 | — | None | Dabhi 512x512 variant; as reported in [8, 47] |
| Sambandam et al. (2023) [48] | MobileNetV2 | 98.17 | — | — | None | 4-class impeller task [8, 48]; not binary head-to-head |
| This Work (Matched ResNet-50) | ResNet-50 (conv1–L4, 5 seeds) | 99.78 ± 0.16 | 99.96 | 99.69 | Exploratory only | Protocols O/F/G + HSS-IAD; not field-validated |
| This Work (Ablation A) | ResNet-50 L3+GAP+MLP (5 seeds) | 99.78 ± 0.23 | 100.00 | 99.65 | Exploratory only | 8.81 M params, 33.8 MiB; matches full fusion |
| This Work (CNN-ViT Fusion) | ResNet-50 L3 + 4L ViT (5 seeds) | 99.61 ± 0.18 | 100.00 | 99.38 | Input-grad saliency | Measured RTX 3050 latency; edge untested |

## table_10
| Model | Adaptation Scope | Micro-batch x Accum | Total Params | Trainable (requires_grad) | Updated in Optimizer (best ckpt) | Size (MiB) |
|---|---|---|---|---|---|---|
| ResNet-50 (Matched) | ImageNet-1K; all layers (conv1..layer4 + fc) fine-tuned | 32 x 1 | 23,512,130 | 23,512,130 | 23,512,130 | 90.00 |
| Ablation A (L3+GAP) | ImageNet-1K ResNet-50 conv1..layer3 fine-tuned + GAP + MLP(1024->256->2) | 32 x 1 | 8,806,210 | 8,806,210 | 8,806,210 | 33.80 |
| DeiT-Small | ImageNet-1K deit_small_patch16_224; all layers fine-tuned | 32 x 1 | 21,666,434 | 21,666,434 | 21,666,434 | 82.71 |
| Ablation B (L3+1x1) | ImageNet-1K ResNet-50 conv1..layer3 + 1x1 conv(1024->512) + GAP + MLP(512->256->2) | 32 x 1 | 9,199,938 | 9,199,938 | 9,199,938 | 35.30 |
| CNN-ViT Fusion | ImageNet-1K ResNet-50 conv1..layer3 + 1x1 proj + learned PE + 4L Transformer + MLP | 16 x 2 | 21,909,826 | 21,909,826 | 21,909,826 | 83.80 |
| ResNet-18 | ImageNet-1K; conv1..layer3 frozen; layer4 + fc fine-tuned | 32 x 1 | 11,177,538 | 8,394,754 | 8,394,754 | 42.72 |
| ResNet-50 (L4 only) | ImageNet-1K; conv1..layer3 frozen; layer4 + fc fine-tuned | 32 x 1 | 23,512,130 | 14,968,834 | 14,968,834 | 90.00 |
| Custom 3-Layer CNN | All layers trained from scratch | 32 x 1 | 51,475,010 | 51,475,010 | 51,475,010 | 196.37 |
| VGG-16 | ImageNet-1K; features frozen; classifier (FC layers) fine-tuned | 16 x 2 | 134,268,738 | 119,554,050 | 119,554,050 | 512.21 |
| EfficientNet-B0 | ImageNet-1K; features.0..7 frozen; features.8 + classifier fine-tuned | 32 x 1 | 4,010,110 | 414,722 | 414,722 | 15.59 |

## table_11
| Model | Protocol O (n=715) | Protocol F Clean (n=604) | Protocol G Grouped (n=1,103) | Protocol G F1 (%) | Protocol G Errors Mean ± SD |
|---|---|---|---|---|---|
| Ablation A (L3+GAP) | 99.78 ± 0.23 | 99.74 ± 0.28 | 99.96 ± 0.08 | 99.97 ± 0.07 | 0.4 ± 0.9 |
| Ablation B (L3+1x1) | 99.61 ± 0.18 | 99.54 ± 0.22 | 99.96 ± 0.08 | 99.97 ± 0.07 | 0.4 ± 0.9 |
| ResNet-50 (Matched) | 99.78 ± 0.16 | 99.74 ± 0.19 | 99.95 ± 0.08 | 99.95 ± 0.07 | 0.6 ± 0.9 |
| CNN-ViT Fusion | 99.61 ± 0.18 | 99.54 ± 0.22 | 99.95 ± 0.05 | 99.95 ± 0.04 | 0.6 ± 0.5 |
| DeiT-Small | 99.66 ± 0.08 | 99.64 ± 0.14 | 99.91 ± 0.13 | 99.92 ± 0.11 | 1.0 ± 1.4 |
| Custom 3-Layer CNN | 99.36 ± 0.32 | 99.50 ± 0.26 | 98.91 ± 0.41 | 99.05 ± 0.36 | 12.0 ± 4.5 |
| SVM-HOG | 99.16 | 99.34 | 98.37 | 98.58 | 18 |
| RF-HOG | 96.70 ± 0.51 | 97.12 ± 0.70 | 93.22 ± 0.80 | 94.26 ± 0.64 | 74.8 ± 8.8 |

## table_12
| Model | Zero-Shot Acc (%) (n=160) | Zero-Shot ROC-AUC | Supervised Acc (%) (n=437) | Supervised Recall (%) | Supervised F1 (%) | Supervised ROC-AUC |
|---|---|---|---|---|---|---|
| ResNet-50 (Matched) | 58.00 ± 0.81 | 0.582 ± 0.011 | 98.99 ± 0.53 | 90.53 ± 13.11 | 88.39 ± 7.07 | 0.9983 ± 0.0021 |
| CNN-ViT Fusion | 57.12 ± 0.56 | 0.605 ± 0.036 | 98.40 ± 0.86 | 95.79 ± 4.40 | 84.56 ± 7.18 | 0.9977 ± 0.0013 |
| DeiT-Small | 57.00 ± 2.23 | 0.567 ± 0.025 | 98.26 ± 0.20 | 72.63 ± 5.77 | 78.35 ± 2.80 | 0.9890 ± 0.0070 |
| Ablation A (L3+GAP) | 57.75 ± 0.95 | 0.618 ± 0.014 | 97.39 ± 1.61 | 47.37 ± 44.35 | 49.28 ± 45.21 | 0.9699 ± 0.0387 |
| SVM-HOG | N/A | N/A | 95.65 | 0.00 | 0.00 | 0.9584 |
| Ablation B (L3+1x1) | 57.00 ± 0.28 | 0.623 ± 0.016 | 95.65 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.9342 ± 0.0297 |
| Custom 3-Layer CNN | 53.12 ± 2.69 | 0.517 ± 0.010 | 95.65 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.8870 ± 0.0318 |
| RF-HOG | N/A | N/A | 95.65 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.7945 ± 0.0335 |
| VGG-16 | 58.25 ± 1.49 | 0.530 ± 0.010 | Not tuned | Not tuned | Not tuned | Not tuned |
| ResNet-50 (L4 only) | 57.88 ± 1.30 | 0.574 ± 0.031 | Not tuned | Not tuned | Not tuned | Not tuned |
| ResNet-18 | 56.88 ± 0.00 | 0.566 ± 0.016 | Not tuned | Not tuned | Not tuned | Not tuned |
| EfficientNet-B0 | 55.50 ± 0.68 | 0.537 ± 0.012 | Not tuned | Not tuned | Not tuned | Not tuned |

## table_13
| Protocol | Comparison (M1 vs M2) | ΔAcc Mean (pp) | 95% t-CI ΔAcc | Mean b / c (M1+ / M2+) | Median Exact p | Min–Max Exact p | Median (Min) Holm p [Sig/5] |
|---|---|---|---|---|---|---|---|
| Protocol G (n=1,103) | Ablation B (L3+1x1) vs Ablation A (L3+GAP) | +0.000 | [-0.159, +0.159] | 0.4 / 0.4 | 1.0000 | 0.5000–1.0000 | 1.0000 (1.0000) [0/5] |
| Protocol G (n=1,103) | CNN-ViT Fusion vs Ablation A (L3+GAP) | -0.018 | [-0.112, +0.076] | 0.4 / 0.6 | 1.0000 | 1.0000–1.0000 | 1.0000 (1.0000) [0/5] |
| Protocol G (n=1,103) | CNN-ViT Fusion vs Ablation B (L3+1x1) | -0.018 | [-0.112, +0.076] | 0.4 / 0.6 | 1.0000 | 1.0000–1.0000 | 1.0000 (1.0000) [0/5] |
| Protocol G (n=1,103) | CNN-ViT Fusion vs Custom 3-Layer CNN | +1.034 | [+0.572, +1.495] | 12.0 / 0.6 | 0.0020 | 0.0000–0.0156 | 0.0117 (0.0002) [4/5] |
| Protocol G (n=1,103) | CNN-ViT Fusion vs DeiT-Small | +0.036 | [-0.135, +0.207] | 1.0 / 0.6 | 1.0000 | 0.5000–1.0000 | 1.0000 (1.0000) [0/5] |
| Protocol G (n=1,103) | CNN-ViT Fusion vs ResNet-50 (Matched) | -0.000 | [-0.113, +0.113] | 0.6 / 0.6 | 1.0000 | 1.0000–1.0000 | 1.0000 (1.0000) [0/5] |
| HSS-IAD Sup. (n=437) | Ablation B (L3+1x1) vs Ablation A (L3+GAP) | -1.739 | [-3.734, +0.256] | 1.4 / 9.0 | 0.0044 | 0.0026–1.0000 | 0.0205 (0.0103) [3/5] |
| HSS-IAD Sup. (n=437) | CNN-ViT Fusion vs Ablation A (L3+GAP) | +1.007 | [-0.422, +2.436] | 10.4 / 6.0 | 0.3750 | 0.0755–0.8036 | 0.7500 (0.4531) [0/5] |
| HSS-IAD Sup. (n=437) | CNN-ViT Fusion vs Ablation B (L3+1x1) | +2.746 | [+1.683, +3.809] | 18.2 / 6.2 | 0.0755 | 0.0000–0.1360 | 0.4531 (0.0001) [2/5] |
| HSS-IAD Sup. (n=437) | CNN-ViT Fusion vs Custom 3-Layer CNN | +2.746 | [+1.683, +3.809] | 18.2 / 6.2 | 0.0755 | 0.0000–0.1360 | 0.4531 (0.0001) [2/5] |
| HSS-IAD Sup. (n=437) | CNN-ViT Fusion vs DeiT-Small | +0.137 | [-0.899, +1.173] | 6.0 / 5.4 | 0.5811 | 0.1797–1.0000 | 1.0000 (0.5391) [0/5] |
| HSS-IAD Sup. (n=437) | CNN-ViT Fusion vs ResNet-50 (Matched) | -0.595 | [-1.669, +0.479] | 3.0 / 5.6 | 0.4531 | 0.0391–0.7905 | 0.7500 (0.2344) [0/5] |
