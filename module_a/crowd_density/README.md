# Crowd Density Estimation

## 1. Objective

Develop a deep-learning-based crowd density estimation system that generates spatial density maps and estimates the number of people in an image.

## 2. Dataset

**Dataset:** ShanghaiTech Crowd Counting Dataset

- Part A: High-density crowd scenes.
- Part B: Street scenes with varying crowd densities.
- Original dataset: 1,198 images with corresponding head-point annotations.

### Annotation preprocessing

- Inspected and validated all annotations.
- Removed invalid and out-of-bounds annotation points.
- Excluded three severely corrupted Part A training images.
- Generated cleaned annotations for 1,195 images.
- Retained 328,823 head-point annotations.

## 3. Density Map Generation

Generated ground-truth density maps using geometry-adaptive Gaussian kernels.

Configuration:

- Nearest neighbours (k): 3
- Gaussian scaling factor (β): 0.3
- Minimum sigma: 1.0
- Gaussian radius: 3 × sigma, rounded up.

Each Gaussian kernel is normalized so that the density-map sum represents the annotated person count.

All 1,195 generated density maps passed verification.

## 4. Dataset Preparation

Implemented custom PyTorch datasets for training and evaluation.

| Split      |    Images |
| ---------- | --------: |
| Training   |       558 |
| Validation |       139 |
| Testing    |       498 |
| **Total**  | **1,195** |

- Training and validation data were separated using a deterministic 80:20 split within each dataset part.
- Official test images remained untouched during training and model selection.
- Training uses 256×256 image patches with four patches sampled per image.
- Full-image evaluation uses non-overlapping tiles with padding where required.

## 5. Model Architecture

Implemented a lightweight CSRNet-inspired convolutional neural network.

**Architecture:**

- Frontend: Convolutional blocks with channels 3 → 32 → 64 → 128.
- Backend: Four dilated convolutional blocks.
- Output: Single-channel density map with Softplus activation.
- Total trainable parameters: 879,393.

Input patches: 256×256
Output density maps: 32×32

## 6. Training Configuration

| Parameter             | Value               |
| --------------------- | ------------------- |
| Optimizer             | Adam                |
| Initial learning rate | 0.0001              |
| Weight decay          | 0.00001             |
| Batch size            | 8                   |
| Maximum epochs        | 50                  |
| Patches per image     | 4                   |
| Hardware              | NVIDIA RTX 4050 GPU |

**Loss function:**

Combined loss = Density MSE Loss + 0.05 × Log-space Count Smooth L1 Loss.

Used ReduceLROnPlateau for learning-rate adjustment and early stopping based on validation performance.

The best checkpoint was selected at epoch 45 based on validation MAE.

## 7. Evaluation Results

### Overall performance

| Metric | Validation | Official Test |
| ------ | ---------: | ------------: |
| Images |        139 |           498 |
| MAE    |      80.21 |         58.92 |
| RMSE   |     180.35 |        117.31 |

### Per-part official test performance

| Metric | Part A | Part B |
| ------ | -----: | -----: |
| Images |    182 |    316 |
| MAE    | 122.09 |  22.54 |
| RMSE   | 186.93 |  39.55 |

The model performs better on Part B than Part A, indicating greater difficulty with highly dense crowd scenes.

## 8. Important Files

| File                                | Purpose                                            |
| ----------------------------------- | -------------------------------------------------- |
| `dataset.py`                        | Dataset loading and splitting                      |
| `patch_dataset.py`                  | Patch-based training and tiled evaluation datasets |
| `model.py`                          | Crowd density estimation architecture              |
| `train_density_model.py`            | Model training                                     |
| `evaluate_density_model.py`         | Model evaluation                                   |
|                                     |                                                    |
| `inspect_predicted_density_maps.py` | Density-map visualization                          |
| `models/crowd_density_best.pth`     | Best trained checkpoint                            |
| `models/training_history.json`      | Training history                                   |

## 10. Conclusion

A complete crowd density estimation pipeline was implemented using the ShanghaiTech dataset and a lightweight CNN architecture. The trained model generates spatial density maps and estimates people counts through tiled inference.

The resulting density estimates will serve as one of the inputs to the subsequent crowd behaviour and risk assessment components of GenEvac-Sentinel.
