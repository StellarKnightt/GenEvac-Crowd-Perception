# GenEvac Module A: Comprehensive Technical Research Report (Completed Work 1–6)

**Project:** GenEvac — Crowd Monitoring and Evacuation Behaviour Analysis  
**Scope:** Module A Completed Research Implementation (Work Items 1–6)  
**Document Purpose:** Primary technical reference for drafting an academic research paper  
**Status:** Retrospective technical record of completed experimental work  

---

## 1. Abstract and Executive Summary

This report documented the completed research implementation of **GenEvac Module A** across six sequential work packages (Work Items 1–6), spanning dataset preparation, person detection, crowd-density estimation, optical-flow motion analysis, temporal crowd-behaviour modelling, and four-level crowd-risk definition and annotation. All components were developed and evaluated as independent or experimentally coupled research modules to investigate whether visual and physical crowd signals could support interpretable crowd-risk assessment.

Across the completed experiments:
- **Person Detection (`YOLOv8n`):** Fine-tuning `YOLOv8n` on CrowdHuman (`15,000` training images / `339,565` boxes; `4,370` validation images / `99,481` boxes) improved validation Precision from `0.655` to `0.855`, Recall from `0.446` to `0.718`, `mAP@0.50` from `0.511` to `0.830`, and `mAP@0.50:0.95` from `0.251` to `0.514`. On independent sparse-crowd video (`PETS-2009 S2.L1`, `795` frames, `4,650` ground-truth boxes), the fine-tuned detector achieved `MAE = 1.3182`, `RMSE = 1.6957`, and mean signed error `+1.2906`.
- **Crowd-Density Estimation (`CrowdDensityNet`):** A custom CSRNet-inspired dilated convolutional network (`879,393` parameters) trained on `256x256` patches from cleaned ShanghaiTech (`1,195` images, `328,823` head annotations) achieved test `MAE = 58.9231` and `RMSE = 117.3112` across `498` test images (`Part A`: `MAE = 122.0901`, `RMSE = 186.9251`; `Part B`: `MAE = 22.5420`, `RMSE = 39.5454`). Under cross-dataset transfer to sparse `PETS-2009 S2.L1` frames (`mean GT = 5.8491`), the estimator systematically overcounted (`MAE = 8.0679`, `mean pred = 13.9169`), demonstrating severe domain-shift sensitivity.
- **Optical-Flow Motion Analysis (Farneback):** Dense Farneback optical flow extracted six interpretable motion metrics across `134` two-second intervals (`11` scenarios, `7,739` frames at `30 FPS`) of `UMN Crowd-Activity-All.avi`. Scene baselines varied substantially by camera view, and `directional_consistency` became numerically unstable when `moving_pixel_percentage < 0.10%` (`16 / 134` intervals).
- **Temporal Crowd-Behaviour Analysis (`CNN-LSTM` and `CNN+Flow-LSTM`):** Evaluated on `433` five-second sequences (`75` positive / `358` negative under UMN weak-reference markers), adding Stage 1 optical-flow features (Approach B) improved Leave-One-Scenario-Out (`LOSO`) accuracy from `0.7737` to `0.8961` and macro-F1 from `0.7176` to `0.8453` (`FPR` dropped from `0.2626` to `0.1117`). However, under Leave-One-Venue-Out (`LOVO`), both models failed to generalize across unseen camera venues (`Approach A`: `accuracy = 0.3672`, `FPR = 0.7654`; `Approach B`: `accuracy = 0.3210`, `FPR = 0.8212`).
- **Four-Level Crowd-Risk Taxonomy & Pilot Annotation:** A formal four-level taxonomy (`Normal`, `Moderate`, `Dense`, `Risky`) with separate `Unassessable` and `Abstained` outcomes was established, requiring critical congestion **and** independent dangerous movement instability for `Risky`. A custom Tkinter/SQLite annotation tool and frozen `ROI v1.0` definitions produced `195` audited zone-window annotations across `137` five-second windows (`Normal = 71`, `Moderate = 56`, `Dense = 54`, `Risky = 14`), alongside physical trajectory feature extraction across five `HERMES Bottleneck` widths (`2.4 m` to `5.0 m`).

Principal limitations included cross-camera venue overfitting in temporal classifiers, uncalibrated image-space versus physical-space measurements, systematic positive counting bias under domain shift, absence of multi-annotator agreement statistics (`single-annotator` pilot), and concentration of all `14` `Risky` annotations within a single `HERMES ao-240-400` run.

---

## 2. Introduction and Research Motivation

Public-space gatherings, transit hubs, corridors, and bottleneck exits present recurring crowd-safety challenges in which local congestion can transition rapidly into restricted mobility, shockwaves, or crowd crush. Conventional manual CCTV monitoring relies on continuous operator attention across multiple feeds and provides no structured, reproducible indicators of pre-incident congestion or movement instability.

Estimating crowd risk from monocular video presented four fundamental technical challenges that motivated this research:
1. **Density-Estimation Degradation Under Occlusion:** Bounding-box person detectors degrade in dense or heavily occluded crowds, whereas regression-based density estimators require point-level head supervision and suffer from scale and domain shift when transferred across camera perspectives.
2. **Ambiguity of Raw Motion Signals:** Global optical-flow magnitude increases during benign brisk walking as well as during chaotic dispersal, making raw pixel speed insufficient to distinguish orderly movement from dangerous instability.
3. **Importance of Temporal Behaviour Analysis:** Single-frame inspection cannot capture temporal persistence, stop-go compression waves, or sudden collective transitions over multi-second windows.
4. **Need for an Interpretable Crowd-Risk Taxonomy:** Existing anomaly datasets typically provide only binary normal/abnormal labels (such as UMN) rather than graded crowd-risk states that separate high-density orderly queues from critically congested, unstable crowds.

Accordingly, GenEvac Module A was designed as an incremental, empirically audited research programme to evaluate individual vision and trajectory signals, test their cross-scene generalization, and construct an evidence-based four-level crowd-risk annotation protocol.

---

## 3. Research Problem, Objectives, and Scope

### 3.1 Research Problem
The central research problem addressed by Module A was: *To what extent can computer-vision person detection, crowd-density estimation, optical-flow motion features, temporal sequence models, and physical trajectory analysis characterize crowd conditions, and how should crowd risk be rigorously defined and annotated from video?*

### 3.2 Research Objectives and Questions
1. **RQ1 (Person Detection):** How accurately does a lightweight detector (`YOLOv8n`) fine-tuned on crowded still images (`CrowdHuman`) detect pedestrians in validation images and transfer to independent multi-person surveillance video (`PETS-2009 S2.L1`)?
2. **RQ2 (Crowd-Density Estimation):** How accurately does a compact dilated CNN (`CrowdDensityNet`) trained on `ShanghaiTech` Part A and Part B estimate crowd counts across varying densities, and how does it behave under sparse-video transfer?
3. **RQ3 (Motion Analysis):** Which interpretable Farneback optical-flow statistics capture collective motion changes in `UMN`, and how sensitive are those statistics to camera-specific baselines and pixel-speed thresholds?
4. **RQ4 (Temporal Modelling):** Does fusing optical-flow features with frozen CNN representations (`Approach B`) improve temporal anomaly recognition over spatial CNN features alone (`Approach A`) under both within-venue (`LOSO`) and cross-venue (`LOVO`) evaluation?
5. **RQ5 (Risk Taxonomy & Annotation):** How can a reproducible, evidence-grounded four-level crowd-risk protocol (`Normal`, `Moderate`, `Dense`, `Risky`) be operationalized across heterogeneous datasets (`HERMES`, `PETS-2009`, `UMN`)?

### 3.3 Implemented Scope vs. Out-of-Scope Boundaries
- **Within Completed Scope (Work Items 1–6):** Dataset auditing, cleaning, and manifest generation; `YOLOv8n` fine-tuning and evaluation; `CrowdDensityNet` training and evaluation; Farneback optical-flow extraction and sensitivity analysis; Stage 1–5 temporal sequence modelling (`Tier 1`, `Approach A`, `Approach B`); `PETS-2009` counting validation; `HERMES` physical geometry and trajectory feature extraction; and Phase 6.3 single-annotator pilot annotation (`195` records).
- **Outside Completed Research Scope:** Real-time unified end-to-end deployment, multi-annotator inter-rater reliability measurement, calibrated homography/physical density estimation from uncalibrated monocular CCTV, and real-world emergency crowd-crush prediction.

---

## 4. Overall Research Architecture

The completed research components were developed and evaluated as **modular experimental pipelines** rather than a single unified real-time prediction model. Experimental integration occurred in two places: (i) **Phase 5 (`temporal_analysis`)**, which synchronized Phase 2 `YOLOv8n` counts, Phase 4 Farneback optical flow, and frozen `ResNet18` features over `0.5 s` UMN windows; and (ii) **Phase 6**, which audited Phase 2 and Phase 3 models on `PETS-2009 S2.L1` and developed the independent human-annotated four-level risk dataset.

```mermaid
flowchart TD
    D1["CrowdHuman"] --> P2["Work 2: YOLOv8n Person Detection"]
    D2["ShanghaiTech Part A & B"] --> P3["Work 3: CrowdDensityNet Density Estimation"]
    D3["UMN Crowd-Activity-All.avi"] --> P4["Work 4: Farneback Optical Flow"]
    P2 --> P5["Work 5: Temporal Sequence Analysis (0.5 s UMN Windows)"]
    P4 --> P5
    R18["Frozen ResNet18 (512-d)"] --> P5
    P5 --> A1["Approach A: ResNet18 + LSTM"]
    P5 --> A2["Approach B: ResNet18 + Flow + LSTM"]
    D4["PETS-2009 S2.L1"] --> V6["Work 6.1: Counting Validation (YOLOv8n & CrowdDensityNet)"]
    P2 --> V6
    P3 --> V6
    D5["HERMES Bottleneck (TXT + WKT + Video)"] --> H6["Work 6.2: Physical Geometry & Trajectory Features"]
    D3 --> M6["Work 6.3: Pilot Manifest & ROI v1.0"]
    D4 --> M6
    D5 --> M6
    M6 --> ANN["Single-Annotator Tool (Tkinter + SQLite, 195 Records)"]
```

**Figure 1:** *Completed Module A research architecture across Work Items 1–6, illustrating independent training pipelines, Phase 5 experimental feature fusion, and Phase 6 validation and annotation workflows.*

---

## 5. Dataset Description and Preparation

### 5.1 Primary Datasets Used

1. **CrowdHuman (Person Detection):** Used to fine-tune `YOLOv8n` for dense pedestrian detection. The dataset comprised `15,000` training images (`339,565` bounding-box instances) and `4,370` validation images (`99,481` bounding-box instances). Annotations in `.odgt` format were converted to YOLO format (`module_a/convert_crowdhuman_to_yolo.py`), selecting the `person` class (`class 0`), filtering ignored/unsure boxes (`extra.ignore`), and auditing out-of-bounds box clipping (`module_a/audit_crowdhuman_clipping.py`, `module_a/validate_crowdhuman_boxes.py`).
2. **ShanghaiTech Crowd Counting (Density Estimation):** Comprised `Part A` (high-density internet images, varying resolutions) and `Part B` (urban street surveillance views, lower density). Dataset auditing (`module_a/audit_shanghaitech.py`, `module_a/prepare_shanghaitech_cleaned_annotations.py`) retained `1,195` cleaned images containing `328,823` head annotations (`Part A train = 297` images / `161,689` heads; `Part A test = 182` images / `78,862` heads; `Part B train = 400` images / `49,151` heads; `Part B test = 316` images / `39,121` heads). Training images (`697` total) were split 80:20 into `558` training and `139` validation images; `498` test images were held out. Adaptive Gaussian density maps (`k_neighbors = 3`, `beta = 0.3`, `min_sigma = 1.0`) were generated and verified (`density_map_count = 328,822.9998`, max count error `0.000244`).
3. **UMN Unusual Crowd Activity (Optical Flow, Temporal Modelling, and Pilot Annotation):** Contained `Crowd-Activity-All.avi` (`7,739` frames, `30 FPS`, `257.967 s`, `320x240` resolution) spanning `11` scenarios across `3` camera views (`Lawn`: Scenarios 1–2; `Indoor/Hallway`: Scenarios 3–8; `Plaza`: Scenarios 9–11). Scene cuts were detected and verified (`module_a/motion_analysis/detect_umn_scene_cuts.py`, `verify_umn_boundaries.py`) and recorded in `runs/module_a/umn_scenarios/scenario_manifest.csv`. Weak binary labels derived from the burned-in banner were used strictly as weak references (`umn_weak_reference_markers.csv`), with documented banner lag in Scenarios 3, 5, and 8. During feature extraction and Phase 6 annotation, the top-left burned-in banner region was masked (`BANNER_BOX = (0, 0, 175, 34)` in `temporal_analysis`, `y < 30` in Phase 6 annotation).
4. **PETS-2009 S2.L1 View_001 (Counting Validation and Pilot Annotation):** Comprised `795` frames (`768x576`, approximate `7.0 FPS` timebase) with `4,650` ground-truth XML bounding-box pedestrian instances (`mean = 5.8491` persons/frame, `0` invalid boxes, `0` duplicate IDs). Because scenes were sparse, PETS-2009 was used for counting validation and `Normal` pilot annotation, not dense-crowd or `Risky` validation.
5. **HERMES Bottleneck (Physical Trajectory Features and Pilot Annotation):** Comprised five bottleneck-width experiments (`ao-240-400`, `ao-300-400`, `ao-360-400`, `ao-440-400`, `ao-500-400` corresponding to `2.4 m`, `3.0 m`, `3.6 m`, `4.4 m`, and `5.0 m` exit widths) with `16 FPS` physical `(X, Y)` floor-plane trajectories (`.txt`), WKT wall geometry (`2009bottleneck_metadata.json`), and unsynchronized `CAM1` / `CAM2` `.wmv` videos (`640x480`). Trajectory files covered `348` to `352` tracked pedestrian IDs per run (incomplete tracking relative to `~400` nominal participants). Pre-run waiting footage (e.g., `ao-500-400` prior to `75.5 s` / frame `1210`) was excluded from trajectory analysis and pilot annotation manifests.

### 5.2 Exploratory / Feasibility Datasets Inspected
- **NWPU-Crowd:** Inspection scripts (`module_a/inspect_nwpu.py`, `check_nwpu_images.py`, `verify_nwpu.py`) were created during Work 1 dataset preparation; NWPU-Crowd was not used for model training or evaluation.
- **UCSD Anomaly Dataset v1.2 (`UCSDped1`, `UCSDped2`):** Audited for Phase 5 Stage 5 feasibility (`runs/module_a/temporal_analysis/stage5_qualitative/ucsd_feasibility_summary.json`), confirming `34` train / `36` test clips in `UCSDped1` (`10` with pixel GT) and `16` train / `12` test clips in `UCSDped2`. UCSD anomalies (bicycles, skaters, carts, wheelchairs) were explicitly deemed non-equivalent to crowd panic/stampede.
- **Sample Exploratory Videos (`people-1.mp4`, `people-mall.mp4`):** Stored in `data/test/` and used exclusively for unlabelled Phase 5 Stage 5 qualitative checks (`sample_videos_summary.json`).

*(Note: Raw and processed dataset directories under `data/raw/` and `data/processed/` were later cleared from disk to save space, as recorded in `data/raw/note.md`, while all generated manifests, density maps, checkpoints, and evaluation artifacts were preserved.)*

| Dataset | Purpose | Samples / Frames | Split / Scenario Structure | Ground-Truth Annotations | Research Component |
| :--- | :--- | :--- | :--- | :--- | :--- |
| CrowdHuman | Dense person detection | `19,370` images (`439,046` boxes) | `15,000` train / `4,370` val | Person bounding boxes (`.odgt` -> YOLO) | Work 2 (`YOLOv8n`) |
| ShanghaiTech | Crowd-density regression | `1,195` cleaned images (`328,823` heads) | `558` train / `139` val / `498` test (`Part A`: `182`, `Part B`: `316`) | Point head coordinates -> adaptive Gaussian maps | Work 3 (`CrowdDensityNet`) |
| UMN | Motion & temporal modelling; pilot annotation | `7,739` frames (`30 FPS`, `257.97 s`) | `11` scenarios, `3` views; `134` 2s intervals / `433` 5s sequences | Weak burned-in banner labels; `30` Phase 6 pilot annotations | Works 4, 5, 6.3 |
| PETS-2009 S2.L1 | Sparse-crowd count validation; pilot annotation | `795` frames (`~7.0 FPS`) | Single sequence (`View_001`) | `4,650` XML pedestrian boxes; `23` Phase 6 pilot annotations | Works 6.1, 6.3 |
| HERMES Bottleneck | Physical kinematics & pilot risk annotation | `5` runs (`16 FPS` TXT); `348–352` tracked IDs/run | Widths `2.4, 3.0, 3.6, 4.4, 5.0 m`; `CAM1`/`CAM2` | Physical `(X, Y)` trajectories + WKT walls; `142` Phase 6 pilot annotations | Works 6.2, 6.3 |
| UCSD v1.2 & Sample Videos | Cross-dataset feasibility audit only | `UCSDped1` (`34/36`), `UCSDped2` (`16/12`), `2` `.mp4` | Observational / feasibility only | Non-pedestrian anomaly masks (UCSD); none (`.mp4`) | Work 5 (Stage 5) |

*Sources: `module_a/person_detection/README.md`, `runs/module_a/shanghaitech_density_maps/density_map_generation_report.json`, `runs/module_a/umn_scenarios/scenario_manifest.csv`, `runs/module_a/phase6/pets_s2l1_count_validation/evaluation_summary.json`, `runs/module_a/phase6/hermes_trajectory_features/run_summary.json`, `runs/module_a/phase6/pilot_manifest/manifest_validation_summary.json`, `runs/module_a/temporal_analysis/stage5_qualitative/ucsd_feasibility_summary.json`.*

---

## 6. Person Detection Using YOLOv8

### 6.1 Architecture and Training Configuration
Person detection was implemented using Ultralytics **YOLOv8n** (`models/person_detector_crowdhuman_yolov8n.pt`, `6,486,122` bytes), initialized from the pretrained `yolov8n.pt` checkpoint and fine-tuned on CrowdHuman (`class 0: person`, ignoring `extra.ignore` regions). Inference scripts (`module_a/person_detection/detect_people.py`, `detect_people_video.py`, `track_people_video.py`) used `conf = 0.25` and `imgsz = 640`. Specific fine-tuning optimizer, learning rate, epoch count, batch size, and training hardware metadata were **Not recorded** in the repository's saved artifacts.

### 6.2 Validation and Independent Video Results
On the CrowdHuman validation set (`4,370` images, `99,481` boxes), fine-tuning substantially improved all detection metrics over the pretrained COCO `yolov8n.pt` baseline. On independent sparse-crowd video (`PETS-2009 S2.L1`, `795` frames, `4,650` GT instances, `mean GT = 5.8491`), the fine-tuned detector achieved `MAE = 1.3182` and `RMSE = 1.6957` with a positive count bias (`+1.2906`).

| Evaluation Target | Model Checkpoint | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 | MAE | RMSE | Mean Signed Error |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CrowdHuman Val (`4,370` imgs) | Pretrained `yolov8n.pt` | `0.655` | `0.446` | `0.511` | `0.251` | — | — | — |
| CrowdHuman Val (`4,370` imgs) | Fine-tuned `person_detector_crowdhuman_yolov8n.pt` | `0.855` | `0.718` | `0.830` | `0.514` | — | — | — |
| PETS-2009 S2.L1 (`795` frames) | Fine-tuned `person_detector_crowdhuman_yolov8n.pt` | — | — | — | — | `1.3182` | `1.6957` | `+1.2906` |

*Sources: `module_a/person_detection/README.md`, `runs/module_a/phase6/pets_s2l1_count_validation/evaluation_summary.json`.*

Observed limitations included recall saturation (`0.718`) in heavily occluded CrowdHuman scenes, false positives / duplicate detections on low-resolution PETS-2009 pedestrians (`min_pred = 2.0`, `max_pred = 13.0`, `max_abs_error = 6.0`), and the absence of dense-crowd video bounding-box ground truth.

---

## 7. Crowd-Density Estimation

### 7.1 Model Architecture and Training Setup
Crowd-density estimation was implemented in `module_a/crowd_density/model.py` as `CrowdDensityNet` (`879,393` trainable parameters), a CSRNet-inspired encoder–decoder architecture:
- **Frontend:** Three convolutional stages (`3->32->32`, `32->64->64`, `64->128->128`), each `3x3` Conv + BatchNorm + ReLU followed by `2x2` MaxPool (`8x` spatial downsampling).
- **Backend:** Four dilated `3x3` convolutional blocks (`128` channels, `dilation = 2`, `padding = 2`) with BatchNorm and ReLU to expand the receptive field without further downsampling.
- **Output Head:** `1x1` Conv (`128->1`, initialized with `N(0, 0.001)` weights and `-4.0` bias) followed by `Softplus()` activation to enforce non-negative density predictions.

Training (`module_a/crowd_density/train_density_model.py`) used `256x256` random crops per epoch (`seed`-controlled), `MSELoss`, `Adam` optimizer (`initial lr = 1e-4`), and `ReduceLROnPlateau` (`min_lr = 1e-6`), running for `50` epochs (`models/training_history.json`). Best validation `MAE` reached `80.2119` (`final epoch 50 val_mae = 93.9379`, `val_rmse = 209.2807`, `lr = 6.25e-6`). Evaluation (`module_a/crowd_density/evaluate_density_model.py`) used non-overlapping `256x256` tile-based inference (`tile_batch_size = 8`).

### 7.2 Quantitative Evaluation and Domain-Transfer Results

| Dataset / Subset | Images / Frames | Mean GT Count | Mean Pred Count | MAE | RMSE | Mean Signed Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ShanghaiTech Part A (Test) | `182` | `433.3077` | `448.6946` | `122.0901` | `186.9251` | `+15.3869` |
| ShanghaiTech Part B (Test) | `316` | `123.8006` | `128.7720` | `22.5420` | `39.5454` | `+4.9713` |
| ShanghaiTech Overall (Test) | `498` | `236.9137` | `245.6915` | `58.9231` | `117.3112` | `+8.7778` |
| PETS-2009 S2.L1 (Video Transfer) | `795` | `5.8491` | `13.9169` | `8.0679` | `8.3329` | `+8.0679` |

*Sources: `runs/module_a/crowd_density_evaluation/test_results.json`, `models/training_history.json`, `runs/module_a/phase6/pets_s2l1_count_validation/evaluation_summary.json`.*

Part A exhibited substantially higher absolute error (`MAE = 122.0901`) than Part B (`MAE = 22.5420`) because Part A contains extreme crowd densities (`mean GT = 433.31` vs `123.80`) and wide perspective/resolution heterogeneity. Under transfer to sparse `PETS-2009 S2.L1` frames, `Softplus` background residuals accumulated across `256x256` tiles produced systematic overcounting in every frame (`min_pred = 8.6749`, `max_pred = 24.1153`, `bias = +8.0679`).

---

## 8. Optical-Flow-Based Motion Analysis

### 8.1 Farneback Computation and Extracted Features
Dense optical flow was computed between consecutive grayscale frames using OpenCV `cv2.calcOpticalFlowFarneback` (`pyr_scale = 0.5`, `levels = 3`, `winsize = 15`, `iterations = 3`, `poly_n = 5`, `poly_sigma = 1.2`, `flags = 0`) in `module_a/motion_analysis/evaluate_umn_motion_metrics.py` and `visualize_umn_optical_flow.py`. Polar coordinates $(r, \theta)$ were obtained via `cv2.cartToPolar`. Six interval-level metrics were computed across `134` two-second intervals (`60` frames at `30 FPS`) across all `11` UMN scenarios without crossing scenario boundaries:
1. `mean_motion`: spatial-temporal mean of flow magnitude $r$ (`px/frame`).
2. `mean_motion_delta`: frame-to-frame temporal change in `mean_motion`.
3. `median_motion`: median flow magnitude (`px/frame`).
4. `p95_motion`: 95th-percentile flow magnitude (`px/frame`).
5. `moving_pixel_percentage`: percentage of pixels with $r > \tau$, baseline $\tau = 1.00\text{ px/frame}$.
6. `directional_consistency`: magnitude-weighted resultant vector length over pixels exceeding $\tau$:
$$DC = \frac{\sqrt{\left(\sum_{r > \tau} r \cos\theta\right)^2 + \left(\sum_{r > \tau} r \sin\theta\right)^2}}{\sum_{r > \tau} r}$$

### 8.2 Scenario Baselines and Threshold Sensitivity
Mean motion varied sharply by scenario/camera view (`Scenarios 1–2 Lawn`: `0.1331–0.1774 px/frame`; `Scenarios 3–8 Hallway`: `0.0783–0.0999 px/frame`; `Scenarios 9–11 Plaza`: `0.2026–0.2715 px/frame`). Threshold sensitivity testing (`runs/module_a/optical_flow_inspection/threshold_sensitivity_comparison.csv`) confirmed that when `moving_pixel_percentage < 0.10%` (`16 / 134` intervals), `directional_consistency` became noisy and unreliable (e.g., `S04 Normal` dropped from `0.8848` at $\tau=1.0$ to `0.0833` at $\tau=2.0$ with `0.0006%` moving pixels). Crucially, global optical-flow magnitude could not distinguish benign running/dispersal from genuine panic or crowd crush.

*Sources: `runs/module_a/optical_flow_inspection/umn_optical_flow_metrics.csv`, `runs/module_a/optical_flow_inspection/threshold_sensitivity_comparison.csv`, `runs/module_a/umn_scenarios/scenario_manifest.csv`.*

---

## 9. Temporal Crowd-Behaviour Analysis

### 9.1 Sequence Construction and Implemented Models
Phase 5 (`module_a/temporal_analysis/`) extracted synchronized `0.5 s` (`15`-frame) windows across all `11` banner-masked UMN scenarios (`BANNER_BOX = (0, 0, 175, 34)`), yielding `433` overlapping `8`-step (`4.0 s`) sequences (`75` weak-reference positive, `358` negative). Three approaches were evaluated:
- **Tier 1 Causal Baseline (`temporal_baseline.py`):** Rule-based causal detector using rolling 20-window median/MAD baselines (`warmup = 4`, `ratio_threshold = 2.0`, `zscore_threshold = 3.0`, `persistence_sustained = 3`).
- **Approach A (`train_cnn_lstm.py`):** Frozen `ResNet18` (`512-d`) -> `Linear(512->128) + LayerNorm + ReLU + Dropout(0.3)` -> `LSTM(128->64, 1 layer)` -> `Dropout(0.3) + Linear(64->1)`, trained with `BCEWithLogitsLoss`, `LR = 1e-3`, `batch_size = 16`, `max_epochs = 40`, `seed = 42`.
- **Approach B (`train_cnn_flow_lstm.py`):** Late-fusion of `ResNet18` (`512->128`) and 5 Stage-1 flow features (`5->16`, including `mean_motion`, `moving_pixel_percentage`, `mean_motion_delta` plus 2 engineered/derived flow channels) -> `Concat(144->128)` -> `LSTM(128->64)` -> `Linear(64->1)`, trained with `AdamW(lr=1e-3, weight_decay=1e-3)`, `batch_size = 16`, `max_epochs = 40`, `patience = 8`.

### 9.2 Pooled Out-of-Fold Evaluation: LOSO vs. LOVO

| Model / Protocol | TP | FP | FN | TN | Accuracy | Pos Precision | Pos Recall | Pos F1 | Neg F1 | Macro F1 | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1 Sustained (`Fixed Params`) | `27` | `5` | `48` | `430` | — | `0.8438` | `0.3600` | `0.5047` | — | `0.7233` | `0.0115` |
| Approach A — LOSO (`11` folds) | `71` | `94` | `4` | `264` | `0.7737` | `0.4303` | `0.9467` | `0.5917` | `0.8435` | `0.7176` | `0.2626` |
| Approach A — LOVO (`3` folds) | `75` | `274` | `0` | `84` | `0.3672` | `0.2149` | `1.0000` | `0.3538` | `0.3801` | `0.3669` | `0.7654` |
| Approach B — LOSO (`11` folds) | `70` | `40` | `5` | `318` | `0.8961` | `0.6364` | `0.9333` | `0.7568` | `0.9339` | `0.8453` | `0.1117` |
| Approach B — LOVO (`3` folds) | `75` | `294` | `0` | `64` | `0.3210` | `0.2033` | `1.0000` | `0.3378` | `0.3033` | `0.3206` | `0.8212` |

*Sources: `runs/module_a/temporal_analysis/approach_b_cnn_flow_lstm/stage2_approach_a_b_comparison.json`, `runs/module_a/temporal_analysis/tier1_baseline/tier1_weak_reference_evaluation.json`.*

Under `LOSO` (where other scenarios from the same camera venue appeared in training), fusing optical flow (`Approach B`) substantially boosted `Macro F1` (`0.7176` -> `0.8453`) and halved `FPR` (`0.2626` -> `0.1117`). Under `LOVO` (unseen camera venue), both neural models collapsed (`FPR = 0.7654` and `0.8212`), proving that frozen ResNet18 + LSTM memorized venue appearance rather than venue-invariant crowd dynamics. Furthermore, UMN weak banner labels represented staged dispersal rather than validated four-level crowd risk.

---

## 10. Four-Level Crowd-Risk Definition and Annotation Methodology

### 10.1 Taxonomy and Evidence Rules
Phase 6.3.1 established a four-level ordinal crowd-risk taxonomy (`Normal`, `Moderate`, `Dense`, `Risky`), strictly separating `Unassessable` (insufficient visual/technical evidence) and `Abstained` (visible footage, ambiguous class) as non-risk outcomes:
- **Normal:** Low crowding, generally unrestricted mobility, and stable movement.
- **Moderate:** Moderate crowding or minor movement restriction, generally stable flow.
- **Dense:** High crowding and restricted mobility without sufficient independent evidence of dangerous instability. Orderly dense queues remained `Dense`, never `Risky`.
- **Risky:** Critical congestion (`E_CRIT_CONGESTION`) **together with** independent evidence of dangerous or unstable crowd movement (`E_STOP_GO_SHOCK`, `E_CRUSH_PUSH`, `E_CONFLICT_TURBULENCE`, or `E_FALL_BLOCKAGE` with a mandatory pre-incident critical-congestion note). Low movement alone never implied safety, nor did high density alone imply `Risky`.

### 10.2 Annotation Tool, ROI Definitions, and Final Pilot Statistics
A local single-annotator application (`module_a/phase6/pilot_annotator_app.py`, `annotator_backend.py`) using Tkinter, OpenCV, Pillow, and SQLite (`pilot_annotations.sqlite`) enforced `5.0 s` windows (`2.5 s` stride), frozen `roi_definitions_v1_0.json` polygons, mandatory UMN banner masking (`y < 30`), approximate `7.0 FPS` warnings on PETS-2009, and append-only revision logging.

| Dimension | Breakdown (Exact Counts) |
| :--- | :--- |
| Total Records / Unique Windows / Revisions | `195` zone-window records / `137` unique 5s windows / `243` revisions (`0` pending) |
| Risk Class Distribution | `Normal: 71`, `Moderate: 56`, `Dense: 54`, `Risky: 14`, `Unassessable: 0`, `Abstained: 0` |
| Dataset & Camera Distribution | `HERMES_Bottleneck`: `142` (`cam1: 26`, `cam2: 116`); `PETS-2009 View_001`: `23`; `UMN cam_umn`: `30` |
| Dataset × Class | `HERMES`: `Normal=18, Moderate=56, Dense=54, Risky=14`; `PETS`: `Normal=23`; `UMN`: `Normal=30` |
| Confidence Distribution | `High: 192`, `Medium: 3` |
| Evidence-Code Frequencies | `E_FREE_FLOW: 48`, `E_MOD_PACKING: 41`, `E_RESTRICTED_MOBILITY: 39`, `E_LOW_PACKING: 23`, `E_HIGH_PACKING: 23`, `E_ORDINARY_QUEUE: 21`, `E_CRIT_CONGESTION: 14`, `E_STOP_GO_SHOCK: 14` |

*Sources: `runs/module_a/phase6/pilot_annotations/pilot_annotations.sqlite`, `runs/module_a/phase6/pilot_manifest/manifest_validation_summary.json`, `runs/module_a/phase6/pilot_manifest/roi_definitions_v1_0.json`.*

All `14` `Risky` records occurred in `HERMES ao-240-400` (`2.4 m` bottleneck), where `E_CRIT_CONGESTION` and `E_STOP_GO_SHOCK` co-occurred. Because this pilot used a single annotator, inter-annotator agreement (`Cohen's kappa` / `Krippendorff's alpha`) was **Not recorded** and remains future work.

### 10.3 HERMES Physical Trajectory Feature Summary
Across the five `HERMES` runs (`16 FPS`, `TXT` source of truth, `module_a/phase6/extract_hermes_features.py`), narrowing the exit width (`5.0 m` -> `2.4 m`) reduced centred `0.5 s` pooled mean speed (`0.7264` -> `0.4359 m/s`) and full-window flow (`9.2185` -> `5.0955 p/s` at `y = 0.0 m`).

| Run | Exit Width (m) | Obs Duration (s) | Tracked IDs | Full-Window Flow `y=0.0` (p/s) | Width-Norm Flow (p/s/m) | Pooled Centred Speed (m/s) | Per-Ped Centred Speed (m/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ao-240-400` | `2.4` | `68.6875` | `352` | `5.0955` | `2.1231` | `0.4359` | `0.5263` |
| `ao-300-400` | `3.0` | `59.8750` | `348` | `5.8121` | `1.9374` | `0.4857` | `0.5913` |
| `ao-360-400` | `3.6` | `50.4375` | `350` | `6.9195` | `1.9221` | `0.5679` | `0.6540` |
| `ao-440-400` | `4.4` | `44.9375` | `350` | `7.7441` | `1.7600` | `0.6347` | `0.7146` |
| `ao-500-400` | `5.0` | `37.7500` | `348` | `9.2185` | `1.8437` | `0.7264` | `0.8218` |

*Source: `runs/module_a/phase6/hermes_trajectory_features/run_summary.json`.*

---

## 11. Cross-Component Experimental Findings

1. **Detection vs. Density Transfer:** Fine-tuned `YOLOv8n` transferred to sparse `PETS-2009` frames with modest positive bias (`+1.2906`), whereas `CrowdDensityNet` systematically overcounted (`+8.0679`) due to background `Softplus` residuals.
2. **Motion Baselines Are Camera-Dependent:** Farneback baselines shifted nearly threefold between indoor hallways (`~0.08 px/frame`) and outdoor plazas (`~0.27 px/frame`), invalidating fixed global pixel-speed thresholds.
3. **Temporal Models Overfit Venue Appearance:** `LOSO` improvements (`0.8453` Macro F1) did not survive `LOVO` (`0.3206` Macro F1), showing that sequence classifiers latched onto static camera appearance.
4. **Protocol Informed by Signal Gaps:** These empirical failures motivated the Phase 6 dual-condition `Risky` rule (`critical congestion` + `independent instability`) and evidence-coded human annotation.

---

## 12. Limitations and Threats to Validity

- **Dataset Limitations:** UMN staged dispersal lacked true crush dynamics; `HERMES` TXT tracking captured `348–352` of `~400` participants and lacked `CAM1`/`CAM2` synchronization; `PETS-2009` was strictly sparse (`~5.85` persons/frame) with approximate `7.0 FPS` timing.
- **Annotation Limitations:** Single-annotator pilot (`195` records) without multi-rater $\kappa$/$\alpha$; all `14` `Risky` examples originated from `HERMES ao-240-400`.
- **Model & Evaluation Limitations:** `YOLOv8n` training hyperparameters were not all logged in repo artifacts; `CrowdDensityNet` lacked sparse-background calibration; `LOVO` temporal generalization failed; and no unified multi-signal model was trained against the `195` Phase 6 labels.
- **Measurement Limitations:** Image-space optical flow (`px/frame`) and pixel ROIs lacked real-world spatial homography outside `HERMES` floor coordinates, and `5 s` / `2.5 s` windows introduced intentional overlap requiring `split_group_id` grouping in future splits.

---

## 13. Conclusion and Future Research

GenEvac Module A completed a full foundational research cycle: auditing and preparing five crowd datasets, benchmarking `YOLOv8n` person detection and `CrowdDensityNet` density regression, quantifying Farneback optical-flow baselines, exposing the `LOSO`-vs-`LOVO` venue-generalization gap in `CNN-LSTM` models, extracting `HERMES` physical kinematics, and producing `195` audited four-level crowd-risk pilot annotations.

Logical **future research directions** (not yet implemented) include:
1. Multi-annotator expansion across diverse `Risky` scenarios to compute quadratic-weighted Cohen's $\kappa$ and ordinal Krippendorff's $\alpha$.
2. Group-aware (`split_group_id`) multi-signal fusion and domain-adaptation methods evaluated directly against the Phase 6 four-level annotations.
3. Camera calibration / perspective normalization to bridge image-space features and physical crowd density ($\text{persons/m}^2$).

---

## 14. Reproducibility and Artifact Reference

### 14.1 Key Scripts, Checkpoints, and Evaluation Outputs
- **Person Detection:** `module_a/convert_crowdhuman_to_yolo.py`, `module_a/person_detection/detect_people.py`, `models/person_detector_crowdhuman_yolov8n.pt`, `module_a/phase6/validate_pets_s2l1_counts.py`, `runs/module_a/phase6/pets_s2l1_count_validation/evaluation_summary.json`.
- **Crowd-Density Estimation:** `module_a/generate_shanghaitech_density_maps.py`, `module_a/crowd_density/model.py`, `train_density_model.py`, `evaluate_density_model.py`, `models/crowd_density_best.pth`, `models/training_history.json`, `runs/module_a/crowd_density_evaluation/test_results.json`.
- **Optical Flow:** `module_a/motion_analysis/evaluate_umn_motion_metrics.py`, `visualize_umn_optical_flow.py`, `runs/module_a/optical_flow_inspection/umn_optical_flow_metrics.csv`, `threshold_sensitivity_comparison.csv`.
- **Temporal Analysis:** `module_a/temporal_analysis/extract_temporal_features.py`, `temporal_baseline.py`, `train_cnn_lstm.py`, `train_cnn_flow_lstm.py`, `evaluate_cnn_lstm_oof.py`, `runs/module_a/temporal_analysis/approach_b_cnn_flow_lstm/stage2_approach_a_b_comparison.json`.
- **Phase 6 Trajectory & Annotation:** `module_a/phase6/extract_hermes_features.py`, `prepare_pilot_manifest.py`, `pilot_annotator_app.py`, `annotator_backend.py`, `test_pilot_annotator.py`, `runs/module_a/phase6/pilot_manifest/roi_definitions_v1_0.json`, `runs/module_a/phase6/pilot_annotations/pilot_annotations.sqlite`.

### 14.2 Representative Reproduction Commands
```powershell
python module_a/crowd_density/evaluate_density_model.py --split test
python module_a/motion_analysis/evaluate_umn_motion_metrics.py
python module_a/temporal_analysis/evaluate_cnn_lstm_oof.py
python module_a/phase6/validate_pets_s2l1_counts.py
python module_a/phase6/extract_hermes_features.py
python module_a/phase6/test_pilot_annotator.py
```
*(Note: Commands requiring raw datasets in `data/raw/` depend on restoring the raw `CrowdHuman`, `ShanghaiTech`, `UMN`, `PETS-2009`, and `HERMES` files removed from disk per `data/raw/note.md`.)*

---

## Glossary of Terms and Abbreviations
- **CSRNet:** Congested Scene Recognition Network (dilated CNN density regressor).
- **DC (`directional_consistency`):** Magnitude-weighted resultant vector length of optical flow above threshold $\tau$.
- **FPR:** False-Positive Rate.
- **LOSO / LOVO:** Leave-One-Scenario-Out / Leave-One-Video-Out (venue-level) cross-validation.
- **MAE / RMSE:** Mean Absolute Error / Root Mean Squared Error.
- **OOF:** Out-of-Fold pooled evaluation predictions.
- **ROI:** Region of Interest (`roi_definitions_v1_0.json`).

---

## Literature References to Be Added During Paper Preparation
*(No external bibliographic entries were fabricated in this report. During manuscript drafting, add peer-reviewed citations for the following topics):*
1. **CrowdHuman & YOLOv8:** Shao et al. (CrowdHuman benchmark); Ultralytics YOLOv8 architecture.
2. **Crowd Density & CSRNet:** Zhang et al. (ShanghaiTech dataset and adaptive Gaussian geometry kernels); Li et al. (CSRNet dilated CNN).
3. **Optical Flow & UMN:** Farnebäck (two-frame polynomial expansion optical flow); University of Minnesota Unusual Crowd Activity dataset.
4. **PETS-2009 & HERMES:** Ferryman & Shahrokni (PETS-2009 benchmark); Seyfried et al. / Holl et al. (HERMES bottleneck pedestrian experiments).
5. **Crowd Risk & Turbulence:** Helbing, Johansson, & Al-Abideen (crowd turbulence and stop-go waves); Fruin (pedestrian level-of-service).

