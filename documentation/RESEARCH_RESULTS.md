# Preserved Research Results (Phases 2–6)

All metrics below are taken directly from the existing evaluation files in `runs/module_a/` and `module_a/*/README.md`. These components are preserved for the research paper and are **not** wired into the React + Gemini operational demonstration.

---

## 1. Person Detection (Phase 2 — YOLOv8n on CrowdHuman)
- **Checkpoint:** `models/person_detector_crowdhuman_yolov8n.pt` (~6.19 MB; trained 50 epochs, `imgsz=640`, `batch=4`, `max_det=500`, `conf=0.25`, COCO class `0` person).
- **Dataset:** CrowdHuman (`15,000` train / `339,565` boxes; `4,370` val / `99,481` boxes; total `19,370` images / `439,046` full-body `fbox` annotations).

| Metric (CrowdHuman Val) | Pretrained YOLOv8n | Fine-tuned YOLOv8n |
|---|---:|---:|
| Precision | 0.655 | **0.855** |
| Recall | 0.446 | **0.718** |
| mAP@50 | 0.511 | **0.830** |
| mAP@50-95 | 0.251 | **0.514** |

- **Limitation:** Unlabelled sample videos (`people-mall.mp4`, `people-1.mp4`) provide qualitative detection counts only, not formal accuracy.

---

## 2. Crowd-Density Estimation (Phase 3 — CSRNet-Inspired CNN)
- **Checkpoint:** `models/crowd_density_best.pth` (`879,393` trainable parameters, Softplus output, `256×256` patches → `32×32` density maps, selected at epoch 45).
- **Dataset:** ShanghaiTech cleaned (`1,195` images, `328,823` head points; split: `558` train, `139` val, `498` official test).

| Split / Subset | Images | MAE | RMSE |
|---|---:|---:|---:|
| Validation | 139 | 80.21 | — |
| **Official Test (Overall)** | **498** | **58.92** | **117.31** |
| Test — Part A (`part_A_final`) | 182 | 122.09 | 186.93 |
| Test — Part B (`part_B_final`) | 316 | 22.54 | 39.55 |

*(Source: `runs/module_a/crowd_density_evaluation/test_results.json`, `module_a/crowd_density/README.md`.)*

---

## 3. PETS-2009 S2.L1 Counting Validation (Phase 6.2)
- **Dataset:** `PETS-2009 S2.L1 View_001` (`795` frames, `4,650` GT boxes, mean GT = `5.849` pedestrians/frame — sparse crowd only).

| Model | MAE | RMSE | Mean Signed Error (Bias) | Mean Predicted Count |
|---|---:|---:|---:|---:|
| **YOLOv8n** (`conf=0.25`) | **1.318** | **1.696** | +1.291 | 7.140 |
| **CSRNet** (`patch=256`) | **8.068** | **8.333** | **+8.068** | 13.917 |

- **Interpretation:** CSRNet exhibits systematic domain-shift overcounting on sparse outdoor PETS-2009 scenes (minimum predicted count `8.675` vs. mean GT `5.849`). Neither model is validated for dense/Risky crowd detection from PETS S2.L1. *(Source: `runs/module_a/phase6/pets_s2l1_count_validation/evaluation_summary.json`.)*

---

## 4. Optical-Flow Motion Analysis (Phase 4 — UMN)
- **Method:** CPU Farneback optical flow (`cv2.calcOpticalFlowFarneback(0.5, 3, 15, 3, 5, 1.2, 0)`) on `data/raw/UMN/Crowd-Activity-All.avi` (`7,739` frames, `30 FPS`, `11` scenarios across `3` views, `134` 2-second intervals).
- **Threshold Sensitivity (`module_a/motion_analysis/README.md`):** `1.00 px/frame` retained as baseline (`0.50` inflates View 3 normal walking to `10.6%` moving pixels; `>= 1.25` drives View 2 normal activity to `0.0%`).
- **Limitation:** `px/frame` is uncalibrated image-space motion that varies strongly across camera viewpoints; `directional_consistency` is unreliable when `moving_pixel_percentage < 0.10%` (`16/134` intervals).

---

## 5. Temporal Crowd-Behaviour Analysis (Phase 5 — UMN Binary Anomaly)
- **Task:** Binary classification (`normal_baseline` vs. UMN `elevated_temporal_activity_candidate`, `n = 433` sequences).
  - **Approach A:** Frozen ResNet18 (`512-d`) + Bi-LSTM (`runs/module_a/temporal_analysis/approach_a_cnn_lstm/`).
  - **Approach B:** Frozen ResNet18 + Farneback + YOLOv8n (`522-d`) + Bi-LSTM (`approach_b_cnn_flow_lstm/`).

| Model & Split | Accuracy | Macro-F1 | Positive-Class F1 | FPR | Confusion Matrix (`TP / FP / FN / TN`) |
|---|---:|---:|---:|---:|---|
| **Approach A — LOSO** | 0.7737 | 0.7176 | 0.5917 | 0.2626 | `71 / 94 / 4 / 264` |
| **Approach B — LOSO** | **0.8961** | **0.8453** | **0.7568** | **0.1117** | `70 / 40 / 5 / 318` |
| **Approach A — LOVO** | 0.3672 | 0.3669 | 0.3538 | 0.7654 | `75 / 274 / 0 / 84` |
| **Approach B — LOVO** | 0.3210 | 0.3206 | 0.3378 | 0.8212 | `75 / 294 / 0 / 64` |

- **Critical Limitation:** Under Leave-One-View-Out (LOVO), both approaches collapse (`FPR = 76.5%–82.1%`), showing poor cross-camera generalization. Furthermore, UMN `Abnormal` events represent sparse running/scattering and **cannot** be treated as four-level `Risky` crowd labels.

---

## 6. HERMES Trajectory Features & Phase 6 Pilot Annotations
- **HERMES (`runs/module_a/phase6/hermes_trajectory_features/run_summary.json`):** `5` bottleneck widths (`2.4 m – 5.0 m`, `16 FPS` PeTrack TXT trajectories). Full-window tracked flow rises from `5.0955 p/s` (`2.4 m`) to `9.2185 p/s` (`5.0 m`), specific flow `J` ranges `1.7600–2.1231 p/s/m`, and per-pedestrian mean `0.5s` speed rises monotonically from `0.5263 m/s` (`2.4 m`) to `0.8218 m/s` (`5.0 m`). *(Tracked-subset estimates only; `348–352` tracked IDs vs. `400` nominal participants; no video-trajectory sync or homography.)*
- **Phase 6 Pilot Annotations (`195` ROI-window records across `137` 5-second windows):**
  - **Distribution:** `Normal: 71` (`HERMES: 18, PETS: 23, UMN: 30`), `Moderate: 56` (`HERMES`), `Dense: 54` (`HERMES`), `Risky: 14` (`HERMES ao-240-400` only), `Unassessable: 0`, `Abstained: 0`.

