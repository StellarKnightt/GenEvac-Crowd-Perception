# Module A: Temporal Crowd-Behaviour Analysis (Phase 5)

## 1. Objective

Analyze how crowd movement and behaviour evolve over consecutive time windows rather than isolated frames, without prematurely assigning Phase 6 risk levels or interpreting high motion as panic or evacuation.

### Current Stage Status

| Stage   | Description                                                             | Status       |
| ------- | ----------------------------------------------------------------------- | ------------ |
| Stage 1 | Overlay masking, 0.5 s optical-flow + YOLO + frozen ResNet18 extraction | **Complete** |
| Stage 2 | Tier 1 non-learned causal temporal persistence baseline                 | **Complete** |
| Stage 3 | Approach A: Pretrained frozen CNN + LSTM (LOVO & LOSO)                  | **Complete** |
| Stage 4 | Approach B: Frozen CNN + Stage 1 0.5 s optical flow + LSTM              | **Complete** |
| Stage 5 | Sample-video qualitative check, UCSD feasibility note, final docs       | **Complete** |

---

## 2. Stage 1: Synchronized 0.5-Second Feature Extraction

- **Video & Manifest:** `data/raw/UMN/Crowd-Activity-All.avi` (`320×240`, `30.0 FPS`, `7,739` frames) indexed by `runs/module_a/umn_scenarios/scenario_manifest.csv` (`11` scenarios, `3` camera views).
- **Overlay Masking (`inspect_umn_overlay.py`):** Masked the top-left `"Abnormal Crowd Activity"` banner region `(0, 0, 175, 34)` consistently across all frames before CNN, YOLO, and optical-flow extraction (`overlay_mask_verification.jpg`).
- **Weak Reference Markers (`umn_weak_reference_markers.csv`):** Banner presence per 0.5 s window is stored separately (`75` banner-present, `435` banner-absent) strictly as weak evaluation reference markers—never as model input features.
- **0.5-Second Alignment (`extract_temporal_features.py`):**
  - Each scenario is partitioned into non-overlapping `15`-frame (`0.500 s`) windows; trailing incomplete windows (`1–12` frames) are dropped so no window or sequence crosses a scenario boundary (`510` total windows).
  - **Optical flow (OpenCV CPU Farneback):** `mean_motion`, `mean_motion_delta`, `mean_motion_accel`, `median_motion`, `p95_motion`, `moving_pixel_percentage` (`> 1.0 px/frame`), `directional_consistency`.
  - **YOLO (`models/person_detector_crowdhuman_yolov8n.pt`, CUDA):** `person_count`, `mean_bbox_area_ratio`, `bbox_spread_x`, `bbox_spread_y` on the masked midpoint frame (contextual only).
  - **Frozen CNN (`ResNet18_Weights.IMAGENET1K_V1`, CUDA):** `512`-d feature vectors saved chronologically per scenario in `runs/module_a/temporal_analysis/cnn_features/scenario_XX_cnn.npy`.

---

## 3. Stage 2: Tier 1 Causal Temporal Persistence Baseline

Implemented in `module_a/temporal_analysis/temporal_baseline.py` with fixed a-priori parameters (zero tuning on weak markers).

### 3.1 Causal Rolling Baseline & Warm-Up

- **Warm-up (`window_idx < 4`, first 2.0 s per scenario):** Marked strictly as `baseline_warmup`; no elevated or sustained classifications are generated.
- **Causal baseline (`window_idx >= 4`):** Computed strictly from past windows `[max(0, t - 20) : t]` within the same scenario:
  $$\mu_t = \text{median}(\text{mean\_motion}_{[\max(0, t-20):t]}), \quad \sigma_t = \max\big(1.4826 \cdot \text{MAD}_{[\max(0, t-20):t]},\; 0.015\big)$$
  $$\text{rel\_motion\_ratio}_t = \frac{\text{mean\_motion}_t}{\max(\mu_t, 0.015)}, \quad \text{rel\_motion\_zscore}_t = \frac{\text{mean\_motion}_t - \mu_t}{\sigma_t}$$

### 3.2 Persistence & Descriptive Behaviour Indicators

- **Instantaneous elevation ($E_t$):** `rel_motion_ratio >= 2.0` AND `rel_motion_zscore >= 3.0` AND `moving_pixel_percentage >= 1.0%`.
- **Consecutive persistence ($P_t$):** Increments by 1 when $E_t = 1$, resets to 0 when $E_t = 0$.
- **Causal indicators:**
  - `baseline_warmup` (`t < 4`)
  - `normal_baseline` (`E_t = 0`)
  - `initial_elevated_window` (`P_t = 1`)
  - `short_consecutive_elevation` (`P_t = 2`)
  - `sustained_elevated_collective_candidate` (`P_t >= 3` and gated `directional_consistency >= 0.70`)
  - `sustained_elevated_multidirectional_candidate` (`P_t >= 3` and gated `directional_consistency <= 0.45`)
  - `sustained_elevated_mixed_candidate` (`P_t >= 3` and `0.45 < gated_dc < 0.70` or `moving_pixel_percentage < 0.50%`)
- **Retrospective spike characterization (post-hoc only):** `isolated_transient_spike` (`run_len == 1`), `short_2step_burst` (`run_len == 2`), `sustained_episode` (`run_len >= 3`).
- **YOLO contextual role:** `person_count`, `person_count_delta`, and bounding-box spread are logged as supporting context only and never trigger motion/dispersal classifications.

### 3.3 Stage 2 Validation Results

- **Event-level detection:** `11 / 11` scenarios detected (`0` missed events); detection timing relative to weak banner onset ranged from `-1.00 s` to `+0.50 s`.
- **Pre-banner onset lead vs. genuine normal false positives:** Defining the pre-banner onset lead interval as `[first_banner_seconds - 1.0 s, first_banner_seconds)`, all `5` banner-absent sustained windows (`S01 w=34` at `17.03 s`, `S09 w=39` at `206.07 s`, `S10 w=40–41` at `228.50–229.00 s`, `S11 w=50` at `256.07 s`) fall inside this `1.0 s` onset lead window (`pre_banner_onset_lead_windows = 5`). **Genuine normal-period sustained false positives: `0 / 510` (`0.00%`).**
- **FPR denominator clarification:**
  - All-window banner-absent FPR (`FP / (FP + TN)` over all `435` `weak_banner_label == 0` windows, including `44` `baseline_warmup` windows and `6` post-event banner-absent windows): `5 / 435 = 1.15%` (`0.0115`), compared to `25 / 435 = 5.75%` for single-window `E_t = 1`.
  - Eligible post-warm-up banner-absent FPR (excluding `44` `baseline_warmup` windows, keeping the `6` post-event banner-absent windows which have `0` sustained detections): `5 / 391 = 1.28%` (`0.0128`).
- **Window-level weak-reference alignment (`P_t >= 3` vs. `weak_banner_label`, fixed-parameter per-view evaluation — not cross-validation):**
  - Overall (`TP=27, FP=5, FN=48, TN=430`): `Macro-F1 = 0.7233`, `All-window FPR = 0.0115`, `Eligible post-warmup FPR = 0.0128`
  - View 1 (Lawn): `Macro-F1 = 0.7767`, `Prec = 0.8571`, `Rec = 0.4615`, `FPR = 0.0120`
  - View 2 (Hallway): `Macro-F1 = 0.7295`, `Prec = 1.0000`, `Rec = 0.3636`, `FPR = 0.0000`
  - View 3 (Plaza): `Macro-F1 = 0.5648`, `Prec = 0.2000`, `Rec = 0.1429`, `FPR = 0.0299`

### 3.4 Limitations

1. **Rolling baseline contamination on prolonged surges:** `means[max(0, t-20):t]` includes all past windows in the lookback, including elevated/sustained windows. This is stable for UMN's `1.5–3.5 s` surges, but surges lasting `> 5.0 s` (`> 10` windows) would shift the rolling median/MAD upward and attenuate relative scores.
2. Weak-label lag in UMN (banner lingers in Scenarios 3, 5, 8 after motion subsides, lowering window-level recall; banner appears `0.5–1.0 s` after motion onset in View 3, lowering window-level precision).
3. `directional_consistency` candidates remain descriptive only and do not confirm panic, radial dispersal, or evacuation.
4. Small-sample evaluation (`11` scenarios across `3` views) does not prove broad real-world generalization.

---

## 4. Stage 3A: Approach A — Frozen ResNet18 + LSTM

- **Sequences & Splits (`sequence_dataset.py`):** `433` chronological 8-step (`4.0 s`) sequences (`stride = 1`, `75` positive / `358` negative endpoint `weak_banner_label`s) across `11` scenarios and `3` views; deterministic `3` LOVO folds and `11` LOSO folds (`split_manifest.json`), with zero scenario/view leakage. Adjacent stride-1 sequences overlap by `7/8` steps and are not statistically independent.
- **Model (`train_cnn_lstm.py`):** Frozen Stage 1 `512`-d ResNet18 features → `Linear(512 -> 128) -> LayerNorm -> ReLU -> Dropout(0.3)` → `LSTM(128 -> 64)` → `Dropout(0.3) -> Linear(64 -> 1)` (`115,649` trainable classifier parameters, excluding frozen ResNet18). Train-only `StandardScaler`, train-only `pos_weight`, `AdamW(lr=1e-3, wd=1e-3)`, `batch_size=16`, early stopping `patience=8` on `val_loss`, fixed threshold `0.5`.
- **Corrected OOF Evaluation (`evaluate_cnn_lstm_oof.py`):** Uses direct confusion-matrix F1 (`2*TP/(2*TP+FP+FN)`, `2*TN/(2*TN+FP+FN)`), reports `0/0` precision/recall as `"undefined"`, and includes all folds in unweighted fold means.

---

## 5. Stage 4: Approach B — Frozen ResNet18 + Stage 1 Optical Flow + LSTM

- **Optical-Flow Inputs (`train_cnn_flow_lstm.py`):** Uses Stage 1's `0.5`-second banner-masked features (`umn_05s_features.csv`) exclusively (`5`-d): `mean_motion`, `moving_pixel_percentage`, `mean_motion_delta` (causally computed per scenario, `0.0` at `window_idx=0`), gated `directional_consistency`, and `dc_valid` (`1.0` if `moving_pixel_percentage >= 0.50%`, else `0.0`). Train-only `StandardScaler` fits valid DC steps (`dc_valid == 1.0`) only and sets gated steps to `0.0` in standardized space.
- **Architecture:** CNN branch (`512 -> 128`) + Flow branch (`5 -> 16`) → `Concat(144) -> Linear(144 -> 128) -> LayerNorm -> ReLU -> Dropout(0.3)` → `LSTM(128 -> 64)` → `Dropout(0.3) -> Linear(64 -> 1)` (`134,593` trainable classifier parameters, `+18,944` over Approach A, excluding frozen ResNet18).

### 5.1 Three-Way Comparison (`433` Matching Endpoint Sequences)

| System / Evaluation | CM (`TP / FP / FN / TN`) | Acc | Pos F1 | Neg F1 | Macro-F1 | FPR |
|---|---|---:|---:|---:|---:|---:|
| Stage 2 Baseline (`P >= 3`) | `27 / 5 / 48 / 353` | 0.8776 | 0.5047 | 0.9302 | **0.7174** | **0.0140** |
| Approach A — LOVO Pooled OOF | `75 / 274 / 0 / 84` | 0.3672 | 0.3538 | 0.3801 | **0.3669** | 0.7654 |
| Approach B — LOVO Pooled OOF | `75 / 294 / 0 / 64` | 0.3210 | 0.3378 | 0.3033 | **0.3206** | 0.8212 |
| Approach A — LOSO Pooled OOF | `71 / 94 / 4 / 264` | 0.7737 | 0.5917 | 0.8435 | **0.7176** | 0.2626 |
| Approach B — LOSO Pooled OOF | `70 / 40 / 5 / 318` | **0.8961** | **0.7568** | **0.9339** | **0.8453** | **0.1117** |

Unweighted fold-mean Macro-F1 (all folds included): Approach A LOVO `0.3092` vs. Approach B LOVO `0.2673`; Approach A LOSO `0.7481` vs. Approach B LOSO `0.8679`.

### 5.2 Interpretation & Limitations

- **LOSO improvement (plausible interpretation, not a proven causal finding):** When same-view scenarios are present in training, adding Stage 1's `0.5`-second banner-masked optical-flow features plausibly supplies explicit motion magnitude, temporal-delta, and directional-coherence cues that complement frozen ResNet18 spatial features, coinciding with a lower LOSO pooled FPR (`0.1117` vs. `0.2626`) and higher Macro-F1 (`0.8453` vs. `0.7176`). Because Approach B also adds `+18,944` projection/fusion parameters and no single-feature ablation was run, this improvement is a plausible interpretation rather than a proven causal isolation.
- **LOVO cross-view failure:** On Stage 1's `0.5`-second banner-masked features actually used by Approach B, median `mean_motion` is `0.2011` in View 3 vs. `0.0688` in View 2 (**`2.92×`** higher; `moving_pixel_percentage` median is `2.6216%` vs. `0.3212%`). (As separate supporting context, Phase 4's original 2-second unmasked metrics showed a similar `~2.8×` View 3 / View 2 ratio.) Without view-relative normalization, both frozen ResNet18 features and raw optical-flow magnitudes shift across unseen views, causing `LOVO_fold_1` and `LOVO_fold_2` to predict positive on `100%` of test sequences.
- **Dataset & label scope:** Small dataset (`11` scenarios, `3` views, `7` positives in View 3), overlapping stride-1 sequences, and weak banner reference labels for elevated temporal activity (not panic, stampedes, or real-world emergencies).

---

## 6. Stage 5: Sample-Video Qualitative Check & UCSD Feasibility Audit

Implemented in `module_a/temporal_analysis/run_stage5_qualitative.py`, with all outputs written exclusively to `runs/module_a/temporal_analysis/stage5_qualitative/`. No Stages 1–4 models, scalers, thresholds, or evaluation outputs were modified or retrained.

### 6.1 Sample-Video Preprocessing Protocol

Both unlabelled sample videos (`people-1.mp4` and `people-mall.mp4`) have 16:9 aspect ratios, whereas UMN is 4:3 (`320×240`, `30.0 FPS`). To avoid spatial distortion and frame-rate mismatch:

1. **Aspect-ratio preservation (centre 4:3 crop → `320×240` `cv2.INTER_AREA` → `BANNER_BOX=(0,0,175,34)` zero-fill):**
   - `people-1.mp4` (`1920×1080`, `25.0 FPS`, `341` frames): cropped `[:, 240:1680]` (`1440×1080`, `75.0%` horizontal FOV retained) before resizing.
   - `people-mall.mp4` (`1680×720`, `30.0 FPS`, `135` frames): cropped `[:, 360:1320]` (`960×720`, `57.1%` horizontal FOV retained) before resizing.
2. **Temporal windowing & optical-flow frame-rate normalization:**
   - `people-1.mp4` (`25.0 FPS`): `12`-frame windows (`0.480 s`, vs. UMN's `0.500 s` at `30.0 FPS`), yielding `28` complete windows (`24` post-warm-up) and `21` sliding `8`-step sequences (`stride = 1`). Raw Farneback flow vectors `(fx, fy)` are multiplied by `25.0 / 30.0` (`0.833333`) before `cartToPolar`, magnitude thresholding (`1.0 px/frame`), and directional consistency.
   - `people-mall.mp4` (`30.0 FPS`): `15`-frame windows (`0.500 s`), yielding `8` complete windows (`4` post-warm-up) and only `1` complete `8`-step sequence (`stride = 1`). No flow scaling is required (`1.0`).

### 6.2 Qualitative Observations (Unlabelled — Observational Only)

- **Stage 2 Causal Baseline (`stage2_sample_video_predictions.csv`):**
  - `people-1.mp4`: `28` windows (`4` `baseline_warmup`, `24` `normal_baseline`); `mean_motion` range `0.1733–0.2543 px/frame`, `rel_motion_ratio` `0.8092–1.2494`, `person_count` `18–27`, `0` elevated windows, `0` sustained windows (`P >= 3`).
  - `people-mall.mp4`: `8` windows (`4` `baseline_warmup`, `4` `normal_baseline`); `mean_motion` range `0.1883–0.2410 px/frame`, `rel_motion_ratio` `0.8075–1.0835`, `person_count` `77–88`, `0` elevated windows, `0` sustained windows (`P >= 3`).
  - Note: Stage 2 is **not** completely camera-independent or view-agnostic; while the rolling median/MAD normalizes local scale, `MOTION_THRESHOLD=1.0 px/frame`, `MOVING_PCT_THRESHOLD=1.0%`, and `MAD_FLOOR=0.015` depend on pixel resolution and FPS.
- **Approach B Exploratory Inference (`approach_b_sample_video_exploratory.csv`):**
  - Followed the approved Stage 5 scope of evaluating **all `11` LOSO checkpoints** without cherry-picking (`3` LOVO checkpoints were outside the Stage 5 exploratory inference scope).
  - `people-1.mp4` (`21` sequences): the descriptive cross-checkpoint average across the `11` separate LOSO models is `0.1282` (per-sequence mean range `0.0242–0.2344`, all `< 0.5`). Individual checkpoint probabilities vary widely on the same sequence (e.g., `scenario_05` up to `0.9911` vs. `scenario_03`/`08` `< 0.013`), reflecting cross-domain instability on unseen non-UMN scenes.
  - `people-mall.mp4` (`1` sequence): the descriptive cross-checkpoint average across the `11` separate LOSO models is `0.2231` (min `0.0016`, max `0.9846`, std `0.3362`).
  - Note: `0.1282` and `0.2231` are descriptive averages across `11` fold-specific LOSO models, **not** a validated ensemble or deployment prediction.

### 6.3 UCSD Anomaly Dataset Feasibility Audit (Read-Only)

- Inspected `data/raw/UCSD_Anomaly_Dataset.v1p2` (`UCSDped1`: `34` normal train clips, `36` test clips, `10` with `*_gt` pixel-level masks; `UCSDped2`: `16` normal train clips, `12` test clips, `12` with `*_gt` pixel-level masks).
- **Verdict (`ucsd_feasibility_summary.json`):** Direct transfer of the UMN-trained pipeline to UCSD is not feasible without re-annotation and retraining. UCSD anomalies encompass both non-pedestrian entities (e.g., bicycles, skaters, carts, wheelchairs) and anomalous pedestrian motion/trajectories (e.g., walking across a walkway or on surrounding grass) in a fixed side-on view, and the local annotations (`README.txt`, `UCSDped1.m`, `UCSDped2.m`) provide binary frame-level `gt_frame` ranges and pixel-level `*_gt` masks rather than per-class anomaly labels. By contrast, UMN captures collective evacuation-related motion changes across 3 views with weak banner labels. UCSD anomalies must **not** be equated with panic, stampedes, or real-world emergencies.

### 6.4 Downstream Usage Guidance & Scope Boundary

- **Recommended reference:** Use Stage 2 (`Macro-F1 = 0.7174`, `FPR = 0.0140`) when low false-alarm rate and causal interpretability are prioritized; use Approach B LOSO (`Macro-F1 = 0.8453`, `FPR = 0.1117`) only as a within-view learned benchmark on UMN. Neither model generalizes reliably across unseen camera views (Approach B LOVO `FPR = 0.8212`).
- **Scope boundary:** Phase 5 establishes temporal motion/activity analysis on UMN only and **does not** establish real-world emergency, panic, or stampede detection.

---

## 7. Reproducibility

```powershell
.\venv\Scripts\python.exe module_a\temporal_analysis\inspect_umn_overlay.py
.\venv\Scripts\python.exe module_a\temporal_analysis\extract_temporal_features.py
.\venv\Scripts\python.exe module_a\temporal_analysis\temporal_baseline.py
.\venv\Scripts\python.exe module_a\temporal_analysis\sequence_dataset.py
.\venv\Scripts\python.exe module_a\temporal_analysis\train_cnn_lstm.py
.\venv\Scripts\python.exe module_a\temporal_analysis\evaluate_cnn_lstm_oof.py
.\venv\Scripts\python.exe module_a\temporal_analysis\train_cnn_flow_lstm.py
.\venv\Scripts\python.exe module_a\temporal_analysis\run_stage5_qualitative.py
```
