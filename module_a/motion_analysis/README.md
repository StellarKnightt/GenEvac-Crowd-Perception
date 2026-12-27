# Module A: Optical-Flow-Based Motion Analysis (Phase 4)

## 1. Objective

Analyze crowd movement from video using dense optical flow in order to:

- Quantify frame-to-frame movement magnitude and direction.
- Aggregate motion measurements over fixed temporal intervals without skipping frames.
- Distinguish ordinary pedestrian movement from candidate intervals of increased, collective, or dispersive crowd activity.
- Prepare reliable motion features for downstream temporal analysis (Phase 5) and multi-signal risk assessment (Phase 7).

High optical-flow values are **not** automatically interpreted as panic, danger, or evacuation.

---

## 2. Dataset and Scenario Preparation

- **Video:** `data/raw/UMN/Crowd-Activity-All.avi`
- **Properties:** 30 FPS, 7,739 total frames (~257.97 seconds), 3 physical camera views (Lawn: Scenarios 1–2; Indoor Hallway: Scenarios 3–8; Outdoor Plaza: Scenarios 9–11), 11 logical scenarios.
- **Manifest:** `runs/module_a/umn_scenarios/scenario_manifest.csv`

The original video is kept intact and indexed via verified frame boundaries rather than split into separate video files.

### Boundary Scene-Cut Audit and Correction

Frame-to-frame inspection (`module_a/motion_analysis/inspect_umn_temporal_windows.py` and `boundary_frames_review.jpg`) identified four inter-scenario transitions occurring 1–2 frames before the original manifest `end_frame`. After preserving a backup (`runs/module_a/umn_scenarios/scenario_manifest.csv.bak`), the manifest was updated to align all 10 transitions to the exact scene-cut frames while maintaining contiguous coverage of all `7,739` frames (`0–7738`):

- `S02 -> S03`: `S02 end = 1452`, `S03 start = 1453` (previously `1454 / 1455`)
- `S05 -> S06`: `S05 end = 3454`, `S06 start = 3455` (previously `3455 / 3456`)
- `S06 -> S07`: `S06 end = 4033`, `S07 start = 4034` (previously `4035 / 4036`)
- `S07 -> S08`: `S07 end = 4928`, `S08 start = 4929` (previously `4930 / 4931`)

All 10 inter-scenario scene transitions now occur strictly between `end_frame -> start_frame` and are excluded from per-scenario optical-flow calculations (`S02` final interval `1406–1452`: `mean_motion=0.1040`, `S05` `3408–3454`: `0.0465`, `S06` `3996–4033`: `0.0505`, `S07` `4875–4928`: `0.0740`).

---

## 3. Methodology

### 3.1 Optical-Flow Configuration

Consecutive grayscale frames are processed with **OpenCV's CPU-based Farneback dense optical flow** (`cv2.calcOpticalFlowFarneback`, no CUDA acceleration) in `module_a/motion_analysis/visualize_umn_optical_flow.py`:

```python
cv2.calcOpticalFlowFarneback(
    previous_gray, current_gray, None,
    0.5, 3, 15, 3, 5, 1.2, 0
)
```

| Parameter | Value | Purpose |
| --- | ---: | --- |
| `pyr_scale` | 0.5 | Image pyramid scale factor |
| `levels` | 3 | Pyramid levels |
| `winsize` | 15 | Averaging window size |
| `iterations` | 3 | Iterations per pyramid level |
| `poly_n` | 5 | Pixel neighborhood size |
| `poly_sigma` | 1.2 | Gaussian standard deviation |
| `flags` | 0 | Standard Farneback mode |

Polar magnitude and angle are extracted via `cv2.cartToPolar(flow[..., 0], flow[..., 1])`.

### 3.2 Temporal Aggregation and Metrics

Optical flow is computed on every consecutive frame pair and aggregated over 2.0-second windows (60 frames at 30 FPS, with shorter trailing windows at scenario ends), producing 134 intervals across the 11 scenarios:

- `mean_motion`: Mean per-frame average optical-flow magnitude (px/frame).
- `mean_motion_delta`: Change in `mean_motion` relative to the previous interval within the same scenario (`0.0` for the first interval).
- `median_motion`: Mean per-frame median optical-flow magnitude (px/frame).
- `p95_motion`: Mean per-frame 95th percentile optical-flow magnitude (px/frame).
- `moving_pixel_percentage`: Mean per-frame percentage of pixels with `magnitude > motion_threshold` (`1.0` px/frame).
- `directional_consistency`: Mean per-frame magnitude-weighted resultant vector length normalized by mean magnitude over pixels exceeding `motion_threshold`:
  $$\text{DC} = \frac{\sqrt{\left(\frac{1}{N}\sum_{i \in M} m_i \cos\theta_i\right)^2 + \left(\frac{1}{N}\sum_{i \in M} m_i \sin\theta_i\right)^2}}{\frac{1}{N}\sum_{i \in M} m_i} \in [0, 1]$$
  - **Unidirectional flow** (most moving pixels share a common direction): approaches `1.0`.
  - **Multi-directional / split flow** (e.g., two or three exit paths): takes intermediate values (~`0.4–0.7`).
  - **Radial or opposing dispersal** (vectors cancel out): approaches `0.0`.
  - **Very low motion** (`moving_pixel_percentage < 0.10%`, observed in `16/134` intervals): **unreliable/unstable**, as a handful of noisy pixels (or `0` pixels, yielding `0.0`) dominates the vector sum. This metric must not be used alone to assign behavioural labels.

---

## 4. Exploratory Motion Threshold Analysis

An **exploratory threshold sensitivity analysis** (`module_a/motion_analysis/evaluate_umn_motion_metrics.py`) tested `0.50`, `0.75`, `1.00`, `1.25`, `1.50`, and `2.00` px/frame on representative normal and peak windows selected from the optical-flow measurements and visual inspection across all three camera views (`runs/module_a/optical_flow_inspection/threshold_sensitivity_comparison.csv`). Because these windows were chosen from observed flow measurements rather than independent frame-level ground-truth labels, this is an exploratory calibration check rather than an independent validation:

| Window | 0.50 | 0.75 | 1.00 (Baseline) | 1.25 | 1.50 | 2.00 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S01 Normal (Lawn) | 4.1% / 0.63 | 1.0% / 0.76 | 0.3% / 0.82 | 0.1% / 0.72 | 0.1% / 0.45 | 0.0% / 0.12 |
| S01 Peak (Lawn) | 25.4% / 0.18 | 22.0% / 0.18 | 19.3% / 0.19 | 17.1% / 0.21 | 15.0% / 0.23 | 11.0% / 0.29 |
| S04 Normal (Hallway) | 1.8% / 0.59 | 0.8% / 0.82 | 0.2% / 0.88 | 0.0% / 0.45 | 0.0% / 0.23 | 0.0% / 0.08 |
| S04 Peak (Hallway) | 14.4% / 0.93 | 12.3% / 0.94 | 10.1% / 0.95 | 8.1% / 0.96 | 6.4% / 0.97 | 3.6% / 0.98 |
| S09 Normal (Plaza) | 10.6% / 0.48 | 3.8% / 0.63 | 1.3% / 0.73 | 0.4% / 0.80 | 0.2% / 0.80 | 0.0% / 0.39 |
| S09 Peak (Plaza) | 33.3% / 0.10 | 29.2% / 0.11 | 25.6% / 0.13 | 22.7% / 0.16 | 19.6% / 0.19 | 13.8% / 0.24 |
| S10 Peak (Plaza) | 19.5% / 0.90 | 17.8% / 0.92 | 16.7% / 0.92 | 15.7% / 0.93 | 14.6% / 0.93 | 12.3% / 0.94 |

**Conclusion:** `1.00 px/frame` is retained as the baseline threshold. Lower thresholds (`0.50`) inflate normal walking/noise in View 3 to `10.6%`, while higher thresholds (`>= 1.25`) drive normal-activity pixels in View 2 to `0.0%` and destabilize `directional_consistency`.

---

## 5. Scenario Peak Results and Visual Interpretation

| Scenario | Camera View | Baseline Median `mean_motion` | Peak Interval (s) | Peak `mean_motion` | Peak `p95_motion` | Peak `moving_pixel_percentage` | Peak `directional_consistency` | Visual Pattern |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | View 1 (Lawn) | 0.1195 | 16.03–18.00 | 0.5571 | 2.7592 | 19.29% | 0.1928 | Radial dispersal |
| 2 | View 1 (Lawn) | 0.1079 | 42.87–44.83 | 0.3458 | 2.1135 | 10.90% | 0.3566 | Radial dispersal |
| 3 | View 2 (Hallway) | 0.0609 | 58.47–60.43 | 0.2280 | 1.2516 | 7.15% | 0.5976 | Multi-exit dispersal |
| 4 | View 2 (Hallway) | 0.0689 | 86.77–88.73 | 0.2496 | 1.6859 | 10.15% | 0.9532 | Collective unidirectional exit |
| 5 | View 2 (Hallway) | 0.0707 | 105.60–107.57 | 0.1611 | 0.9027 | 4.12% | 0.4291 | Multi-exit dispersal |
| 6 | View 2 (Hallway) | 0.0627 | 131.20–133.17 | 0.2487 | 1.6537 | 9.33% | 0.9350 | Collective unidirectional exit |
| 7 | View 2 (Hallway) | 0.0812 | 160.50–162.47 | 0.2332 | 1.4239 | 7.79% | 0.3485 | Multi-exit dispersal |
| 8 | View 2 (Hallway) | 0.0739 | 180.33–182.30 | 0.2007 | 1.0994 | 5.78% | 0.4567 | Multi-exit dispersal |
| 9 | View 3 (Plaza) | 0.1916 | 204.57–206.53 | 0.6844 | 2.8047 | 25.65% | 0.1321 | Radial dispersal |
| 10 | View 3 (Plaza) | 0.2275 | 228.50–230.47 | 0.5991 | 3.2083 | 16.73% | 0.9228 | Collective unidirectional exit |
| 11 | View 3 (Plaza) | 0.1830 | 255.07–257.03 | 0.4598 | 2.3501 | 17.34% | 0.2442 | Radial dispersal |

### Key Observations

- **Baseline variation across camera views:** View 3 (Plaza, baseline median `0.1916`) has ~2.8x the baseline `mean_motion` of View 2 (Hallway, `0.0692`) due to camera perspective, subject scale, and outdoor lighting/shadows. Any downstream threshold or classifier (Phase 5 / Phase 7) should account for view-specific baselines or relative changes (`mean_motion_delta`, ratio to baseline).
- **Dispersal vs. collective flow:** Combining magnitude (`mean_motion`, `p95_motion`, `moving_pixel_percentage`) with `directional_consistency` distinguishes radial dispersal (`dc <= 0.36` in Scenarios 1, 2, 9, 11) from collective unidirectional movement (`dc >= 0.92` in Scenarios 4, 6, 10).

---

## 6. Limitations and Scope Boundaries

### Known Limitations
1. **Perspective and scale dependence:** Pixel-per-frame flow is uncalibrated to physical meters/second and varies across camera views.
2. **Dataset banner artefact:** The UMN video includes a baked-in `"Abnormal Crowd Activity"` text overlay in the top-left corner during abnormal segments, introducing minor localized pixel changes when appearing/disappearing.
3. **Low-motion instability of directional consistency:** When `moving_pixel_percentage` is near zero (`< 0.10%`), `directional_consistency` is noisy and should be gated by a minimum moving-pixel count.
4. **Exploratory threshold calibration:** Threshold sensitivity was evaluated on intervals selected from observed flow rather than independent ground-truth annotations.

### Uncertain Interpretations & Future-Phase Work
- Optical flow measures pixel displacement only; it **cannot** reliably classify panic, emergency, or evacuation on its own (benign running, camera artefacts, and crowd dispersal can all produce high flow).
- Temporal sequence modelling (Phase 5), four-level risk taxonomy/annotation (Phase 6), and multi-signal risk fusion combining detection, density, and motion (Phase 7) are deferred to their respective future phases.

---

## 7. Scripts and Outputs

- `module_a/motion_analysis/visualize_umn_optical_flow.py`: Computes consecutive-frame Farneback flow, 2-second metrics, scenario contact sheets, and `runs/module_a/optical_flow_inspection/umn_optical_flow_metrics.csv`.
- `module_a/motion_analysis/plot_umn_optical_flow_metrics.py`: Generates per-scenario and full-timeline 4-panel plots in `runs/module_a/optical_flow_inspection/plots/`.
- `module_a/motion_analysis/inspect_umn_motion_peaks.py`: Generates `runs/module_a/optical_flow_inspection/top_motion_peak_inspection.jpg`.
- `module_a/motion_analysis/inspect_umn_temporal_windows.py`: Audits scenario boundaries and generates before/during/after vector + HSV sheets in `runs/module_a/optical_flow_inspection/temporal_inspection/`.
- `module_a/motion_analysis/evaluate_umn_motion_metrics.py`: Computes baseline-vs-peak summaries and threshold sensitivity (`runs/module_a/optical_flow_inspection/threshold_sensitivity_comparison.csv`).

