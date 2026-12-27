# GenEvac-Sentinel Module A: Comprehensive Technical Research Report (Completed Work 1–6)

**Project:** GenEvac-Sentinel — Crowd Perception, Behaviour Analysis, and Risk Taxonomy (Module A)  
**Scope:** Completed Research Implementation (Work Items 1–6) and Module A Perception Checklist Audit  
**Code Version:** Git commit `b5a535f`  
**Status:** Retrospective technical record of completed research work  

---

## 1. Executive Summary and Research Scope

This technical report documented the completed research implementation of **GenEvac Module A** across Work Items 1 through 6 and audited every item of the **Module A (Perception) Checklist** against actual source code, checkpoints, datasets, and evaluation artifacts in the repository. All completed work was written retrospectively in past tense, and unimplemented or unverified items were explicitly distinguished from completed and verified results.

Across Work Items 1–6, the research programme established:
1. **Person Detection (`YOLOv8n`):** Fine-tuned on CrowdHuman (`15,000` train / `4,370` val images), achieving `P = 0.855`, `R = 0.718`, `mAP@0.50 = 0.830`, and `mAP@0.50:0.95 = 0.514` on CrowdHuman validation, and `MAE = 1.3182`, `RMSE = 1.6957`, mean signed error `+1.2906` across `795` frames (`4,650` GT boxes) of `PETS-2009 S2.L1`.
2. **Crowd-Density Estimation (`CrowdDensityNet`):** A CSRNet-style dilated convolutional network (`879,393` parameters) trained on cleaned ShanghaiTech (`1,195` images, `328,823` heads), achieving test `MAE = 58.9231`, `RMSE = 117.3112` (`Part A MAE = 122.0901`; `Part B MAE = 22.5420`) and `MAE = 8.0679` under zero-shot transfer to `PETS-2009 S2.L1`.
3. **Optical-Flow Motion Analysis (Farneback):** Six interval-level motion metrics across `134` two-second windows (`11` scenarios, `7,739` frames at `30 FPS`) of `UMN Crowd-Activity-All.avi`, establishing camera-specific baselines and `directional_consistency` instability below `0.10%` moving pixels.
4. **Temporal Crowd-Behaviour Analysis (`CNN-LSTM`):** Evaluated on `433` five-second UMN sequences, showing that fusing optical flow with frozen `ResNet18` features (`Approach B`) improved `LOSO` accuracy (`0.7737` -> `0.8961`) and macro-F1 (`0.7176` -> `0.8453`), whereas both approaches failed cross-venue `LOVO` generalization (`FPR = 0.7654` and `0.8212`).
5. **Four-Level Crowd-Risk Taxonomy & Pilot Annotation:** Defined `Normal`, `Moderate`, `Dense`, and `Risky` (plus `Unassessable` and `Abstained`), extracted `HERMES Bottleneck` physical kinematics across five widths (`2.4–5.0 m`), and produced `195` single-annotator pilot annotations across `137` five-second windows.

---

## 2. End-to-End Module A Research Workflow

The completed Module A research pipelines processed CCTV/surveillance video and benchmark image datasets through modular, experimentally evaluated stages rather than a single deployed real-time system.

```mermaid
flowchart TD
    V["CCTV / Benchmark Video & Image Input"] --> PP["Frame Sampling, Banner Masking & Dataset Preprocessing"]
    PP --> PD["Person Detection: Fine-Tuned YOLOv8n (conf=0.25, imgsz=640)"]
    PD --> PC["Per-Frame Bounding-Box Person Counting"]
    PP --> CD["Crowd-Density Estimation: CrowdDensityNet (256x256 Tiles)"]
    PP --> OF["Motion Analysis: Farneback Optical Flow (6 Interval Metrics)"]
    PD --> TA["Temporal Behaviour Analysis (0.5 s Windows, ResNet18 + Flow + LSTM)"]
    OF --> TA
    V --> P6["Four-Level Risk Taxonomy & Manual Annotation (5 s Windows, ROI v1.0)"]
    PC --> VAL["PETS-2009 S2.L1 Counting Validation & HERMES Physical Feature Extraction"]
    CD --> VAL
    TA --> OUT["Research Outputs: Checkpoints, Metrics, Annotations & Handoff Analysis"]
    P6 --> OUT
    VAL --> OUT
```

**Figure 1:** *End-to-end Module A research workflow across Work Items 1–6, showing input preprocessing, independent and fused perception pipelines, validation, and manual risk annotation.*

### Component-by-Component Summary

| Component | Input | Processing Method | Output | Model / Algorithm | Source Files | Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Preprocessing** | Raw `.odgt`, `.mat`, `.avi`, `.jpg`, `.wmv`, `.txt` | Ignore-box filtering, Gaussian density maps, scene-cut detection, banner masking | Cleaned YOLO labels, `.npy` maps, manifests | Custom Python / OpenCV / SciPy | `module_a/convert_crowdhuman_to_yolo.py`, `generate_shanghaitech_density_maps.py`, `detect_umn_scene_cuts.py` | Raw/processed datasets later cleared from disk (`data/raw/note.md`) |
| **Person Detection** | RGB images / video frames | Single-class (`person`) inference at `imgsz=640`, `conf=0.25` | Bounding boxes, per-frame counts | Fine-tuned `YOLOv8n` | `module_a/person_detection/detect_people.py`, `detect_people_video.py`, `track_people_video.py` | Recall saturation (`0.718`) in heavy occlusion; `+1.2906` bias on PETS |
| **Density Estimation** | RGB images / frames | `256x256` patch/tile regression + `Softplus` summation | Spatial density map, total count | `CrowdDensityNet` (`879,393` params) | `module_a/crowd_density/model.py`, `train_density_model.py`, `evaluate_density_model.py` | Severe positive bias (`+8.0679`) on sparse PETS scenes |
| **Optical Flow** | Consecutive grayscale UMN frames | Dense Farneback flow + polar magnitude/angle | 6 interval metrics (`px/frame`, `%`, `DC`) | `cv2.calcOpticalFlowFarneback` | `module_a/motion_analysis/evaluate_umn_motion_metrics.py`, `visualize_umn_optical_flow.py` | Camera-dependent baselines; `DC` unstable below `0.10%` moving pixels |
| **Temporal Behaviour** | `0.5 s` UMN windows (`8`-step sequences) | Frozen `ResNet18` (`512-d`) +/- 5 flow features -> `LSTM(64)` | Binary anomaly probability | `FrozenCnnLstm` / `FrozenCnnFlowLstm` | `module_a/temporal_analysis/train_cnn_lstm.py`, `train_cnn_flow_lstm.py`, `evaluate_cnn_lstm_oof.py` | Fails cross-venue `LOVO` generalization (`FPR >= 0.7654`); weak banner labels |
| **Risk Annotation** | `5.0 s` windows (`2.5 s` stride) from HERMES, PETS, UMN | Single-annotator inspection with `ROI v1.0` & UMN mask | `195` risk labels + evidence codes | Tkinter + OpenCV + SQLite | `module_a/phase6/pilot_annotator_app.py`, `annotator_backend.py`, `prepare_pilot_manifest.py` | Single annotator only; all `14` `Risky` samples from `HERMES ao-240-400` |

---

## 3. Module A (Perception) Checklist Verification

Status labels used strictly below: **Implemented and verified**, **Implemented but not independently validated**, **Partially implemented**, **Planned but not implemented**, **Not recorded**.

### Part 1: Already Claimed in the Paper

| Item | Checklist Requirement | Status | Repository Evidence & Findings |
| :--- | :--- | :--- | :--- |
| **1.1.1** | YOLOv8n fine-tuned on CrowdHuman (`person` only, ignore regions excluded) | **Implemented and verified** | `module_a/convert_crowdhuman_to_yolo.py` (`cls_remap: true`, ignores `extra.ignore`), `runs/detect/crowdhuman_finetune/args.yaml` |
| **1.1.2** | Final weights file and storage location | **Implemented and verified** | `runs/detect/crowdhuman_finetune/weights/best.pt` and `models/person_detector_crowdhuman_yolov8n.pt` (both `6,486,122` bytes) |
| **1.1.3** | Training config (epochs, batch, imgsz 640, LR, augmentation, seed) | **Implemented and verified** | `runs/detect/crowdhuman_finetune/args.yaml`: `epochs=50`, `patience=15`, `batch=4`, `imgsz=640`, `optimizer=auto`, `lr0=0.01`, `lrf=0.01`, `seed=0`, `deterministic=true`, `mosaic=1.0`, `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `erasing=0.4` |
| **1.1.4** | Dataset split: `15,000` train / `4,370` val images | **Implemented and verified** | `module_a/person_detection/README.md` (`15,000` train / `339,565` boxes; `4,370` val / `99,481` boxes) |
| **1.1.5** | Training log or curves (loss, mAP per epoch) | **Implemented and verified** | `runs/detect/crowdhuman_finetune/results.csv` (`50` epochs), `results.png`, `BoxPR_curve.png`, `BoxF1_curve.png` |
| **1.1.6** | Inference settings: `conf=0.25`, `imgsz=640` | **Implemented and verified** | `module_a/person_detection/detect_people_video.py` (`CONFIDENCE_THRESHOLD=0.25`, `IMAGE_SIZE=640`), `validate_pets_s2l1_counts.py` |
| **1.2.1** | Pretrained YOLOv8n val: `P=0.655, R=0.446, mAP@0.5=0.511` | **Implemented and verified** | `module_a/person_detection/README.md` (`mAP@0.50:0.95 = 0.251` also recorded) |
| **1.2.2** | Fine-tuned YOLOv8n val: `P=0.855, R=0.718, mAP@0.5=0.830` | **Implemented and verified** | `module_a/person_detection/README.md` and `runs/detect/crowdhuman_finetune/results.csv` (Epoch 50: `P=0.85508, R=0.71802, mAP50=0.82952, mAP50-95=0.51443`) |
| **1.2.3** | Script and output file producing detection numbers | **Partially implemented** | `results.csv` and `README.md` exist; the exact Ultralytics `val` CLI invocation script for pretrained baseline was **Not recorded** |
| **1.3.1** | PETS2009 S2.L1: `795` frames, `4,650` boxes, mean `5.85` | **Implemented and verified** | `runs/module_a/phase6/pets_s2l1_count_validation/evaluation_summary.json` (`795` frames, `4,650` boxes, `mean_gt_count=5.8490566`) |
| **1.3.2** | Fine-tuned detector on PETS: `MAE=1.32, RMSE=1.70, bias=+1.29` | **Implemented and verified** | `evaluation_summary.json` (`mae=1.3182`, `rmse=1.6957`, `mean_signed_error=+1.2906`) |
| **1.3.3** | Per-frame CSV & evaluation script | **Implemented and verified** | `module_a/phase6/validate_pets_s2l1_counts.py` -> `runs/module_a/phase6/pets_s2l1_count_validation/frame_count_comparison.csv` |
| **1.4.1** | CSRNet-style trained on ShanghaiTech (`1,195` imgs, `328,823` heads, Part A/B split) | **Implemented and verified** | `density_map_generation_report.json` (`1,195` imgs, `328,823` heads); `558` train / `139` val / `498` test (`Part A=182`, `Part B=316`) |
| **1.4.2** | `MAE 58.9` on ShanghaiTech and `MAE 8.07` on PETS2009 | **Implemented and verified** | `test_results.json` (`58.9231`) and `evaluation_summary.json` (`8.0679`) |
| **1.4.3** | Density weights and evaluation output | **Implemented and verified** | `models/crowd_density_best.pth`, `models/training_history.json`, `runs/module_a/crowd_density_evaluation/test_results.json` |
| **1.5.1–1.5.4** | Fixed-rate sampling, `N = round(mean count)`, video-to-N function, range `<= 80` | **Planned but not implemented** | `detect_people_video.py` runs on every frame (no fixed FPS subsampling) and outputs `average_people_per_frame` (2 decimals), not `N = round(mean)` or a `<= 80` range check |
| **1.6.1–1.6.3** | Original research web page (upload -> per-frame counts -> confirm N -> delete video) | **Planned but not implemented** | No research-phase web page exists under `module_a/`. **Paper wording recommendation:** Retain *"was designed"* and explicitly note that interactive web deployment was outside the completed research implementation. |

### Part 2: Needed for the Zone-Based Extension

| Item | Checklist Requirement | Status | Repository Evidence & Required Implementation |
| :--- | :--- | :--- | :--- |
| **2.1** | 4-zone or 3x3 grid division; user-drawn polygons; saved pixel borders | **Partially implemented** | `4-zone` and `3x3` grids are **Planned but not implemented**. Static camera-specific pixel polygons exist in `runs/module_a/phase6/pilot_manifest/roi_definitions_v1_0.json` for pilot annotation, not detector zone grids. |
| **2.2** | Ground-plane homography (4+ pts), physical zone area (m²), foot-point mapping | **Planned but not implemented** | Zero homography or bottom-centre foot-point projection exists in `module_a/`. (`HERMES` uses pre-recorded `16 FPS` floor `(X, Y)` coordinates, not video homography.) Requires `cv2.findHomography` from 4+ known floor points and `[ (x1+x2)/2, y2 ]` foot-point transform. |
| **2.3** | Per-zone count, per-zone density (`p/m²`), 95th-percentile + mean/max | **Partially implemented** | **Planned but not implemented** for video detections. **Implemented and verified** for `HERMES` physical trajectories in `module_a/phase6/extract_hermes_features.py` (`frame_level_roi_features.csv`, `run_summary.json`). |
| **2.4** | Risk-zone selection rule & simulation population rule | **Planned but not implemented** | No automated highest-p95-density selector or simulation population scaling rule exists in `module_a/`. |
| **2.5** | PETS2009 per-zone MAE, end-to-end `video -> N` error, `N +/- 20%` sensitivity | **Planned but not implemented** | Requires projecting PETS2009 GT boxes and detections onto calibrated ground-plane zones and running sensitivity sweeps. |

### Part 3: Handoff Format to Module B (Research-Output Perspective)

Module A's completed research implementation produced:
- **Measured / Ground-Truth Values:** PETS-2009 XML frame counts (`4,650` boxes); ShanghaiTech point-head counts (`328,823`); HERMES `16 FPS` tracked trajectories (`348–352` IDs/run) and WKT wall areas.
- **Model Predictions:** YOLOv8n bounding boxes and per-frame counts (`video_detection_results.json`, `frame_count_comparison.csv`); CSRNet density maps and counts (`test_results.json`); Farneback optical-flow metrics (`umn_optical_flow_metrics.csv`); CNN-LSTM anomaly probabilities (`loso_oof_predictions.csv`, `lovo_oof_predictions.csv`).
- **Manually Assigned Labels:** `195` Phase 6 single-annotator risk labels (`Normal`, `Moderate`, `Dense`, `Risky`) and evidence codes (`pilot_annotations.sqlite`).

**Missing Decisions Before Research-to-Simulation Handoff:**
1. Exact fixed frame-sampling rate (`sampled_fps`) and `N = round(mean)` vs `p95` selection rule (`population_for_simulation`).
2. Per-camera homography matrices and physical zone polygons (`area_m2`) mapping video zones to Module B simulation spawn areas.
3. Validation of per-zone counts on `PETS-2009` and resolution of whether `population_for_simulation` represents risk-zone count or whole-scene scaled population.

### Part 4: Reproducibility and Research Evidence

- **Code Version:** Git commit `b5a535f`.
- **Environment:** Python `3.11.7`, dependencies pinned in `requirements.txt` (`torch`, `ultralytics`, `opencv-python`, `numpy`, `scipy`, `scikit-learn`).
- **Hardware & Timing:** `YOLOv8n` fine-tuned on CUDA GPU (`device: "0"`, `50` epochs in `17,185.4 s` ≈ `4.77 h`). Exact GPU model name and per-frame inference latency (ms/frame) were **Not recorded**.
- **Dataset Licences:** Licence texts/checks for `CrowdHuman`, `ShanghaiTech`, and `PETS-2009` were **Not recorded** in the repository.
- **Public-Dataset Figures:** Representative figures/overlays in `runs/module_a/` originate from public benchmarks (`PETS-2009`, `UMN`, `HERMES`, `ShanghaiTech`).

---

## 4. Detailed Technical Chapters (Work Items 1–6)

### 4.1 Introduction, Motivation, and Research Problem
Public-space crowding can escalate from smooth flow into restricted mobility and dangerous turbulence. Module A investigated whether lightweight person detection (`YOLOv8n`), dilated-CNN density regression (`CrowdDensityNet`), dense optical flow (Farneback), and temporal sequence models (`CNN-LSTM`) could supply reliable signals for crowd monitoring, and how crowd risk should be rigorously defined and annotated beyond binary anomaly labels.

### 4.2 Dataset Preparation and Preprocessing
- **CrowdHuman:** `15,000` train (`339,565` boxes) / `4,370` val (`99,481` boxes); `.odgt` converted to single-class YOLO format with `extra.ignore` excluded (`module_a/convert_crowdhuman_to_yolo.py`, `audit_crowdhuman_clipping.py`).
- **ShanghaiTech:** `1,195` cleaned images (`328,823` heads) split into `558` train / `139` val / `498` test (`Part A=182`, `Part B=316`); adaptive Gaussian density maps (`k=3, beta=0.3, min_sigma=1.0`) verified to `0.000244` max count error (`density_map_generation_report.json`).
- **UMN:** `7,739` frames (`30 FPS`, `257.967 s`, `320x240`), `11` scenarios across `3` views (`Lawn`, `Hallway`, `Plaza`); banner masked (`BANNER_BOX=(0,0,175,34)` / `y < 30`).
- **PETS-2009 S2.L1:** `795` frames (`~7.0 FPS`), `4,650` XML boxes (`0` duplicates, `0` invalid boxes).
- **HERMES Bottleneck:** `5` widths (`2.4–5.0 m`), `16 FPS` physical `(X, Y)` TXT trajectories (`348–352` tracked IDs), unsynchronized `CAM1`/`CAM2` `.wmv` videos, pre-run waiting excluded.
- **Other Inspected Datasets:** `NWPU-Crowd` (`inspect_nwpu.py`), `UCSD Anomaly v1.2` (`ucsd_feasibility_summary.json`), and `people-1.mp4` / `people-mall.mp4` (`data/test/`). *(Note: Raw/processed datasets under `data/raw/` and `data/processed/` were later cleared per `data/raw/note.md`.)*

### 4.3 Person Detection Using YOLOv8n

| Evaluation Target | Checkpoint | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 | MAE | RMSE | Mean Signed Error |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CrowdHuman Val (`4,370` imgs) | Pretrained `yolov8n.pt` | `0.655` | `0.446` | `0.511` | `0.251` | — | — | — |
| CrowdHuman Val (`4,370` imgs) | Fine-tuned `best.pt` (Ep 50) | `0.855` | `0.718` | `0.830` | `0.514` | — | — | — |
| PETS-2009 S2.L1 (`795` frames) | `person_detector_crowdhuman_yolov8n.pt` | — | — | — | — | `1.3182` | `1.6957` | `+1.2906` |

*Sources: `module_a/person_detection/README.md`, `runs/detect/crowdhuman_finetune/results.csv`, `runs/module_a/phase6/pets_s2l1_count_validation/evaluation_summary.json`.*

### 4.4 CSRNet-Style Crowd-Density Estimation
`CrowdDensityNet` (`879,393` parameters, `module_a/crowd_density/model.py`) used a 3-stage Conv-BN-ReLU-MaxPool frontend (`8x` downsampling), 4 dilated `3x3` backend blocks (`dilation=2`), and a `1x1` Conv + `Softplus` head trained for `50` epochs on `256x256` patches (`MSELoss`, `Adam lr=1e-4`, `ReduceLROnPlateau`).

| Dataset / Subset | Samples | Mean GT Count | Mean Pred Count | MAE | RMSE | Mean Signed Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ShanghaiTech Part A (Test) | `182` | `433.3077` | `448.6946` | `122.0901` | `186.9251` | `+15.3869` |
| ShanghaiTech Part B (Test) | `316` | `123.8006` | `128.7720` | `22.5420` | `39.5454` | `+4.9713` |
| ShanghaiTech Overall (Test) | `498` | `236.9137` | `245.6915` | `58.9231` | `117.3112` | `+8.7778` |
| PETS-2009 S2.L1 (Transfer) | `795` | `5.8491` | `13.9169` | `8.0679` | `8.3329` | `+8.0679` |

*Sources: `runs/module_a/crowd_density_evaluation/test_results.json`, `runs/module_a/phase6/pets_s2l1_count_validation/evaluation_summary.json`.*

### 4.5 Farneback Optical-Flow Motion Analysis
Computed with `cv2.calcOpticalFlowFarneback(0.5, 3, 15, 3, 5, 1.2, 0)` across `134` two-second intervals (`tau = 1.00 px/frame`). Camera baselines differed sharply (`Hallway`: `0.0783–0.0999 px/frame`; `Lawn`: `0.1331–0.1774`; `Plaza`: `0.2026–0.2715`), and `directional_consistency` became noisy when `moving_pixel_percentage < 0.10%` (`16/134` intervals). Global flow speed alone could not distinguish benign running from panic.

*Sources: `runs/module_a/optical_flow_inspection/umn_optical_flow_metrics.csv`, `threshold_sensitivity_comparison.csv`.*

### 4.6 Temporal Crowd-Behaviour Analysis (Approach A & Approach B)
Evaluated across `433` five-second UMN sequences (`75` weak positive, `358` negative) using `FrozenCnnLstm` (`ResNet18 512->128 -> LSTM 64`, Approach A) and `FrozenCnnFlowLstm` (`ResNet18 + 5 flow features -> LSTM 64`, Approach B):

| Model & Protocol | TP | FP | FN | TN | Accuracy | Pos Prec | Pos Rec | Pos F1 | Neg F1 | Macro F1 | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1 Sustained (`Fixed`) | `27` | `5` | `48` | `430` | — | `0.8438` | `0.3600` | `0.5047` | — | `0.7233` | `0.0115` |
| Approach A — LOSO (`11` folds) | `71` | `94` | `4` | `264` | `0.7737` | `0.4303` | `0.9467` | `0.5917` | `0.8435` | `0.7176` | `0.2626` |
| Approach A — LOVO (`3` folds) | `75` | `274` | `0` | `84` | `0.3672` | `0.2149` | `1.0000` | `0.3538` | `0.3801` | `0.3669` | `0.7654` |
| Approach B — LOSO (`11` folds) | `70` | `40` | `5` | `318` | `0.8961` | `0.6364` | `0.9333` | `0.7568` | `0.9339` | `0.8453` | `0.1117` |
| Approach B — LOVO (`3` folds) | `75` | `294` | `0` | `64` | `0.3210` | `0.2033` | `1.0000` | `0.3378` | `0.3033` | `0.3206` | `0.8212` |

*Sources: `runs/module_a/temporal_analysis/approach_b_cnn_flow_lstm/stage2_approach_a_b_comparison.json`, `runs/module_a/temporal_analysis/tier1_baseline/tier1_weak_reference_evaluation.json`.*

### 4.7 Four-Level Crowd-Risk Taxonomy and Phase 6 Annotation
The Phase 6 taxonomy separated four ordinal risk classes (`Normal`, `Moderate`, `Dense`, `Risky`) from `Unassessable` and `Abstained` outcomes. `Risky` strictly required `E_CRIT_CONGESTION` **plus** independent dangerous instability (`E_STOP_GO_SHOCK`, `E_CRUSH_PUSH`, `E_CONFLICT_TURBULENCE`, or `E_FALL_BLOCKAGE` with pre-incident congestion note). A Tkinter/SQLite tool (`pilot_annotator_app.py`) annotated `195` zone-window records (`137` unique `5.0 s` windows, `2.5 s` stride, `243` revisions, `roi_definitions_v1_0.json`, UMN masked `y < 30`):
- **Classes:** `Normal = 71` (`HERMES: 18, PETS: 23, UMN: 30`), `Moderate = 56`, `Dense = 54`, `Risky = 14` (`HERMES ao-240-400` only), `Unassessable = 0`, `Abstained = 0`.
- **Confidence:** `High = 192`, `Medium = 3`.
- **Evidence Codes:** `E_FREE_FLOW: 48`, `E_MOD_PACKING: 41`, `E_RESTRICTED_MOBILITY: 39`, `E_LOW_PACKING: 23`, `E_HIGH_PACKING: 23`, `E_ORDINARY_QUEUE: 21`, `E_CRIT_CONGESTION: 14`, `E_STOP_GO_SHOCK: 14`.
- **Single-Annotator Disclosure:** Because only one annotator completed the pilot, inter-annotator agreement (`Cohen's kappa` / `Krippendorff's alpha`) was **Not recorded**.

*Sources: `runs/module_a/phase6/pilot_annotations/pilot_annotations.sqlite`, `runs/module_a/phase6/pilot_manifest/manifest_validation_summary.json`.*

### 4.8 HERMES Physical Trajectory Features

| Run | Width (m) | Obs Duration (s) | Tracked IDs | Flow `y=0.0` (p/s) | Width-Norm Flow (p/s/m) | Pooled Centred Speed (m/s) | Per-Ped Centred Speed (m/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ao-240-400` | `2.4` | `68.6875` | `352` | `5.0955` | `2.1231` | `0.4359` | `0.5263` |
| `ao-300-400` | `3.0` | `59.8750` | `348` | `5.8121` | `1.9374` | `0.4857` | `0.5913` |
| `ao-360-400` | `3.6` | `50.4375` | `350` | `6.9195` | `1.9221` | `0.5679` | `0.6540` |
| `ao-440-400` | `4.4` | `44.9375` | `350` | `7.7441` | `1.7600` | `0.6347` | `0.7146` |
| `ao-500-400` | `5.0` | `37.7500` | `348` | `9.2185` | `1.8437` | `0.7264` | `0.8218` |

*Source: `runs/module_a/phase6/hermes_trajectory_features/run_summary.json`.*

---

## 5. Limitations, Conclusions, and Reproducibility Index

### 5.1 Key Limitations & Threats to Validity
1. **Cross-Camera Overfitting:** `LOVO` collapse (`0.3210` accuracy) showed that UMN sequence models memorized venue appearance.
2. **Domain Shift in Density Regression:** `CrowdDensityNet` overcounted sparse `PETS-2009` scenes (`+8.0679` bias) due to `Softplus` background residuals.
3. **Unimplemented Zone & Population Pipeline:** Fixed-rate sampling (`N = round(mean)`), homography calibration, foot-point ground-plane mapping, and per-zone detector density remain unimplemented in `module_a/`.
4. **Annotation & Dataset Constraints:** Single-annotator pilot (`195` records), `Risky` restricted to `HERMES ao-240-400`, UMN banner lag, approximate `7.0 FPS` PETS timing, and missing dataset licence/per-frame latency records.

### 5.2 Reproducibility & Artifact Reference
- **Weights:** `models/person_detector_crowdhuman_yolov8n.pt`, `runs/detect/crowdhuman_finetune/weights/best.pt`, `models/crowd_density_best.pth`, `runs/module_a/temporal_analysis/approach_{a,b}*/{loso,lovo}/*/best_model.pt`.
- **Logs & Results:** `runs/detect/crowdhuman_finetune/{args.yaml,results.csv,results.png}`, `models/training_history.json`, `runs/module_a/crowd_density_evaluation/test_results.json`, `runs/module_a/phase6/pets_s2l1_count_validation/{evaluation_summary.json,frame_count_comparison.csv}`, `runs/module_a/optical_flow_inspection/{umn_optical_flow_metrics.csv,threshold_sensitivity_comparison.csv}`, `runs/module_a/temporal_analysis/approach_b_cnn_flow_lstm/stage2_approach_a_b_comparison.json`, `runs/module_a/phase6/pilot_annotations/pilot_annotations.sqlite`.
- **Reproduction Commands (when raw datasets are restored):**
```powershell
python module_a/crowd_density/evaluate_density_model.py --split test
python module_a/motion_analysis/evaluate_umn_motion_metrics.py
python module_a/temporal_analysis/evaluate_cnn_lstm_oof.py
python module_a/phase6/validate_pets_s2l1_counts.py
python module_a/phase6/extract_hermes_features.py
python module_a/phase6/test_pilot_annotator.py
```

### Glossary
- **CSRNet:** Congested Scene Recognition Network (dilated CNN density regressor).
- **DC:** Directional consistency (magnitude-weighted resultant vector length above threshold $\tau$).
- **LOSO / LOVO:** Leave-One-Scenario-Out / Leave-One-Video-Out cross-validation.
- **MAE / RMSE:** Mean Absolute Error / Root Mean Squared Error.
- **OOF:** Out-of-fold pooled predictions.
- **ROI:** Region of interest (`roi_definitions_v1_0.json`).

### Literature References to Be Added During Paper Preparation
*(No external references fabricated.)* Suggested citation topics: CrowdHuman (Shao et al.); YOLOv8 (Ultralytics); ShanghaiTech & CSRNet (Zhang et al.; Li et al.); Farnebäck optical flow; UMN Unusual Crowd Activity; PETS-2009 (Ferryman & Shahrokni); HERMES bottleneck experiments (Seyfried et al.); crowd turbulence (Helbing et al.).

