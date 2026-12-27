# GenEvac Module A — Threshold Sensitivity & Ablation Experiments (Paper Work)

**Folder:** `paper_work/`  
**Purpose:** Empirical sensitivity and ablation experiments on Module A research thresholds (Work Items 1–6) to provide quantitative justification and publication-ready figures for the academic paper, without retraining models or modifying any Phase 1–6 artifacts.

---

## 1. Overview of Experiments Conducted

| ID | Experiment | Thresholds Evaluated | Source Inputs (Read-Only) | Output Data & Figure |
| :--- | :--- | :--- | :--- | :--- |
| **A** | Temporal Probability Cutoff | `THRESHOLD` $\in [0.10, 0.90]$ (default `0.50`) | `approach_{a,b}*/{loso,lovo}_oof_predictions.csv` | `outputs/exp_a_temporal_threshold_sweep.csv`<br>`figures/exp_a_temporal_threshold_sweep.png` |
| **B** | Tier 1 Causal Anomaly Grid | `ZSCORE` $\{1.5..3.5\}$, `RATIO` $\{1.5..2.5\}$, `PERSISTENCE` $\{1..4\}$ | `umn_05s_features.csv`, `umn_weak_reference_markers.csv` | `outputs/exp_b_tier1_threshold_grid.csv`<br>`figures/exp_b_tier1_threshold_sensitivity.png` |
| **C** | Optical Flow & DC Gate | `MOTION_THRESHOLD` $\{0.5..2.0\}$ px/frame, `DC_MIN_MOVING_PCT` $\{0.10..1.00\}\%$ | `data/raw/UMN/Crowd-Activity-All.avi` (`127` full 2s intervals) | `outputs/exp_c_optical_flow_threshold_sweep.csv`<br>`outputs/exp_c_dc_gate_summary.csv`<br>`figures/exp_c_optical_flow_threshold_sweep.png` |
| **D** | YOLOv8n Confidence Sweep | `CONFIDENCE_THRESHOLD` $\{0.15..0.50\}$ (default `0.25`) | `person_detector_crowdhuman_yolov8n.pt`, `PETS-2009 S2.L1` (`795` frames) | `outputs/exp_d_yolo_pets_conf_sweep.csv`<br>`figures/exp_d_yolo_pets_conf_sweep.png` |
| **E** | HERMES Physical Risk Separation | Tracked density (`p/m²`) & `0.5 s` centred speed (`m/s`) | `pilot_annotations.csv` (`84` aligned HERMES records), `frame_level_roi_features.csv` | `outputs/exp_e_hermes_risk_features.csv`<br>`figures/exp_e_hermes_risk_distributions.png` |

---

## 2. Experiment A — Temporal Classifier Probability Threshold (`THRESHOLD = 0.50`)

### What We Did
Swept the sigmoid probability cutoff from `0.10` to `0.90` (step `0.05`) on the saved out-of-fold (OOF) predictions (`n = 433` sequences; `75` weak-reference positive, `358` negative) for **Approach A** (`ResNet18 + LSTM`) and **Approach B** (`ResNet18 + Flow + LSTM`) under both **LOSO** (Leave-One-Scenario-Out) and **LOVO** (Leave-One-Video-Out).

### Results

| Model & Protocol | ROC-AUC | PR-AUC | Macro-F1 @ `0.50` | FPR @ `0.50` | Best Macro-F1 (Threshold) | FPR @ Best |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Approach A (LOSO)** | `0.9410` | `0.7818` | `0.7176` | `0.2626` | `0.8324` (`0.90`) | `0.0615` |
| **Approach A (LOVO)** | `0.7732` | `0.4324` | `0.3669` | `0.7654` | `0.4572` (`0.90`) | `0.6089` |
| **Approach B (LOSO)** | `0.9653` | `0.8555` | `0.8453` | `0.1117` | `0.8540` (`0.90`) | `0.0754` |
| **Approach B (LOVO)** | `0.8466` | `0.6020` | `0.3206` | `0.8212` | `0.4000` (`0.90`) | `0.7235` |

![Experiment A](figures/exp_a_temporal_threshold_sweep.png)

### Answer for the Paper (Why `0.50` Was Used & What the Sweep Proves)
- `0.50` is the standard neutral decision boundary for `BCEWithLogitsLoss`, fixed *a priori* without threshold tuning.
- **Key paper finding:** Under **LOSO**, Approach B achieves `ROC-AUC = 0.9653` and `Macro-F1 = 0.8453` at `0.50` (nearly matching its peak `0.8540`). Under **LOVO**, even raising the threshold to `0.90` still leaves `FPR = 0.6089` (Approach A) and `0.7235` (Approach B)—proving that cross-venue failure is caused by **appearance overfitting across camera venues**, not a miscalibrated `0.50` threshold.

---

## 3. Experiment B — Tier 1 Causal Anomaly Thresholds (`ZSCORE`, `RATIO`, `PERSISTENCE`)

### What We Did
Evaluated a `5 × 4 × 4` (`80`-configuration) causal grid on `umn_05s_features.csv` (`510` windows across `11` UMN scenarios) over `ZSCORE_THRESHOLD` $\in \{1.5, 2.0, 2.5, 3.0, 3.5\}$, `RATIO_THRESHOLD` $\in \{1.5, 1.75, 2.0, 2.5\}$, and `PERSISTENCE_SUSTAINED` $\in \{1, 2, 3, 4\}$ (`0.5 s` to `2.0 s`).

### Results

| Configuration | TP | FP | FN | TN | Precision | Recall | Macro-F1 | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`z=3.0, ratio=2.0, persist=3`)** | `27` | `5` | `48` | `430` | `0.8438` | `0.3600` | `0.7233` | `0.0115` |
| **Peak Macro-F1 (`z=1.5, ratio=1.5, persist=3`)** | `35` | `6` | `40` | `429` | `0.8537` | `0.4667` | `0.7763` | `0.0138` |

![Experiment B](figures/exp_b_tier1_threshold_sensitivity.png)

### Answer for the Paper
- The original Tier 1 thresholds (`z = 3.0`, `ratio = 2.0`, `persistence = 3`) were fixed *a priori* as conservative `3σ` / `2×` statistical heuristics, prioritizing ultra-low false alarms (`FPR = 0.0115`).
- **Key paper finding:** Temporal persistence (`persistence = 3` windows = `1.5 s`) is the primary driver suppressing false positives (`FPR ~ 0.011–0.014` across `z = 1.5..3.5`). Relaxing `z` and `ratio` to `1.5` while keeping `persistence = 3` improves `Recall` (`0.3600` $\to$ `0.4667`) and `Macro-F1` (`0.7233` $\to$ `0.7763`) with negligible FPR cost (`+0.0023`).

---

## 4. Experiment C — Optical Flow Threshold (`MOTION_THRESHOLD`) & `DC` Gate

### What We Did
Computed consecutive-frame Farneback optical flow across all `127` complete `60`-frame (`2 s`) intervals of banner-masked `UMN Crowd-Activity-All.avi` (`11` scenarios, `3` camera views), sweeping `MOTION_THRESHOLD` $\tau \in \{0.5, 0.75, 1.0, 1.25, 1.5, 2.0\}$ px/frame and `DC_MIN_MOVING_PCT` $\in \{0.10, 0.25, 0.50, 1.00\}\%$.

### Results (Mean Across Views at $\tau = 0.5, 1.0, 2.0$ px/frame)

| Camera View | $\tau = 0.50$: Mov % / DC | $\tau = 1.00$: Mov % / DC | $\tau = 2.00$: Mov % / DC |
| :--- | :---: | :---: | :---: |
| **Hallway** | `4.0700%` / `0.5975` | `1.2854%` / `0.7322` | `0.3003%` / `0.2911` |
| **Lawn** | `6.4409%` / `0.3847` | `2.4669%` / `0.6372` | `1.1723%` / `0.2840` |
| **Plaza** | `16.1404%` / `0.3166` | `4.4454%` / `0.5091` | `1.4746%` / `0.6741` |

At $\tau = 1.0\text{ px/frame}$, gating `DC` below `DC_MIN_MOVING_PCT = 0.10%`, `0.25%`, `0.50%`, and `1.00%` flags `10.24%` (`13/127`), `22.05%` (`28/127`), `37.80%` (`48/127`), and `55.12%` (`70/127`) of intervals as too static for reliable `DC`.

![Experiment C](figures/exp_c_optical_flow_threshold_sweep.png)

### Answer for the Paper
- At $\tau = 0.5\text{ px/frame}$, background camera/compression noise inflates `moving_pixel_percentage` (`16.14%` in `Plaza`) and dilutes `DC` (`0.3166`). At $\tau = 2.0\text{ px/frame}$, `Hallway` normal walking nearly vanishes (`0.30%` moving pixels) and `DC` collapses (`0.2911`).
- **`MOTION_THRESHOLD = 1.0 px/frame`** sits in the stable middle regime across all three camera views, while **`DC_MIN_MOVING_PCT = 0.50%`** safely filters out near-static intervals (`37.8%` of calm 2s windows) without discarding active crowd motion.

---

## 5. Experiment D — YOLOv8n Confidence Threshold (`CONFIDENCE_THRESHOLD`) on PETS-2009 S2.L1

### What We Did
Evaluated the CrowdHuman-finetuned `YOLOv8n` checkpoint (`models/person_detector_crowdhuman_yolov8n.pt`, `imgsz = 640`, `class = 0`) across `795` frames of `PETS-2009 S2.L1` (`4,650` GT boxes, `mean GT = 5.8491`), sweeping `conf` $\in \{0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50\}$. *(Note: predictions were extracted once at `conf=0.15` before NMS and filtered per cutoff; at `0.25`, `MAE = 1.3874` vs. `1.3182` in standalone `conf=0.25` runs due to NMS candidate differences.)*

### Results

| Confidence Threshold | Mean GT Count | Mean Pred Count | MAE | RMSE | Mean Signed Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.15` | `5.8491` | `9.9975` | `4.1509` | `4.4459` | `+4.1484` |
| `0.20` | `5.8491` | `8.2013` | `2.3623` | `2.7477` | `+2.3522` |
| **`0.25` (Default)** | `5.8491` | `7.2164` | `1.3874` | `1.7948` | `+1.3673` |
| `0.30` | `5.8491` | `6.6403` | `0.8541` | `1.2322` | `+0.7912` |
| `0.35` | `5.8491` | `6.2956` | `0.5623` | `0.8965` | `+0.4465` |
| `0.40` | `5.8491` | `6.0881` | `0.4075` | `0.7022` | `+0.2390` |
| `0.50` | `5.8491` | `5.9509` | `0.3107` | `0.5881` | `+0.1019` |

![Experiment D](figures/exp_d_yolo_pets_conf_sweep.png)

### Answer for the Paper
- `CONFIDENCE_THRESHOLD = 0.25` is the standard Ultralytics YOLO default optimized for high-occlusion recall (CrowdHuman).
- **Key paper finding:** Under zero-shot transfer to sparse surveillance video (`PETS-2009`), `0.25` admits low-confidence background/duplicate detections (`+1.3673` bias). Increasing confidence to `0.40–0.50` reduces `MAE` by **~78%** (`1.3874` $\to$ `0.3107`) and eliminates nearly all positive count bias (`+0.1019`). In the paper, report `0.25` as the fixed *a priori* CrowdHuman baseline and present `0.15–0.50` as a post-hoc domain-transfer sensitivity curve.

---

## 6. Experiment E — Empirical Physical Risk Separation on Phase 6 HERMES Annotations

### What We Did
Aligned `84` HERMES ROI-matched 5-second annotated windows (`pilot_annotations.csv`) with `16 FPS` physical trajectory features (`frame_level_roi_features.csv`) to inspect how tracked crowd density ($\text{persons/m}^2$) and `0.5 s` centred speed ($\text{m/s}$) separate `Normal`, `Moderate`, `Dense`, and `Risky`.

### Results

| Annotated Class | Aligned Windows (`n`) | Tracked Density Median [IQR] ($\text{p/m}^2$) | 0.5 s Centred Speed Median [IQR] ($\text{m/s}$) |
| :--- | :---: | :---: | :---: |
| **Normal** | `10` | `0.4038` [`0.1537`, `0.5291`] | `0.9185` [`0.8786`, `1.6229`] |
| **Moderate** | `52` | `1.0121` [`0.9088`, `1.4597`] | `1.0654` [`0.9937`, `1.1084`] |
| **Dense** | `10` | `3.0097` [`2.2612`, `4.3347`] | `0.2735` [`0.2443`, `0.8310`] |
| **Risky** | `12` | `5.2540` [`4.6800`, `5.5205`] | `0.2411` [`0.2239`, `0.2730`] |

![Experiment E](figures/exp_e_hermes_risk_distributions.png)

### Answer for the Paper
- Phase 6 deliberately avoided inventing numerical crowd-risk thresholds *before* annotation. Post-hoc alignment shows clear physical separation: `Normal` (`~0.40 p/m²`), `Moderate` (`~1.01 p/m²`), `Dense` (`~3.01 p/m²`, sharp speed drop to `0.27 m/s`), and `Risky` (`~5.25 p/m²`, `0.24 m/s`).
- **Caveats to state in the paper:** HERMES density is **tracked-subset density** (`348–352` of `~400` participants), and all `Risky` windows come from `HERMES ao-240-400` (`2.4 m` bottleneck). Therefore, these ranges are **empirical descriptive observations**, not universal calibrated CCTV thresholds.

