# Preserved Research Methodology (Phases 1–6)

This document summarizes the datasets, preprocessing, splits, and methodological boundaries of the preserved research components (`module_a/`).

---

## 1. Datasets & Splitting Policies
- **CrowdHuman (Phase 2):** `19,370` images (`15,000` train / `4,370` val) filtered to full-body `fbox` person boxes, excluding ignored/non-person boxes.
- **ShanghaiTech (Phase 3):** `1,195` cleaned images (`328,823` head points) split 80:20 deterministically within Part A and Part B (`558` train / `139` val / `498` official test). Geometry-adaptive Gaussian density maps (`k=3`, `beta=0.3`, `sigma_min=1.0`).
- **UMN (`Crowd-Activity-All.avi`, Phases 4–5):** `7,739` frames at `30 FPS` (`320×240`) segmented at verified hard scene cuts (`runs/module_a/umn_scenarios/scenario_manifest.csv`) into 11 scenarios across 3 views. Evaluated with **LOSO** (Leave-One-Scenario-Out) and **LOVO** (Leave-One-View-Out) cross-validation; top-left `"Abnormal Crowd Activity"` banner (`y < 30`) masked during temporal feature extraction and pilot annotation.
- **PETS-2009 `S2.L1 View_001` (Phase 6.2):** `795` JPEGs (`768×576`) aligned 1:1 with `PETS2009-S2L1.xml` (`4,650` GT boxes). Uses approximate nominal `7.0 FPS` rate (no timestamps in source XML). `S2.L2`/`S2.L3` image frames are absent from `data/raw/PETS-2009/`.
- **HERMES Bottleneck (Phase 6.2):** `5` widths (`ao-240-400` to `ao-500-400`), `16.0 FPS` PeTrack TXT trajectories (`x_cm, y_cm, z_cm`) and `640×480` `.wmv` videos (`cam1`, `cam2`). WKT wall polygons parsed directly from `2009bottleneck_metadata.json`. Pre-run waiting (`ao-500-400` frames `0–1209`) excluded from active occupancy/flow.

---

## 2. Methodological Safeguards
1. **No physical-to-image mixing without calibration:** HERMES lacks pixel-to-ground homography and `cam1`/`cam2`/trajectory frame sync markers; physical `p/m²` and `m/s` are kept separate from image-space models.
2. **Grouped dataset splitting (`split_group_id`):** Overlapping `2.5s` pilot windows and `cam1`/`cam2` from the same HERMES run (`HERMES_ao-240-400`) or UMN source (`UMN_Crowd-Activity-All`) share `split_group_id` to prevent temporal/scene leakage.
3. **High density alone ≠ `Risky`:** Preserved across both Phase 6 annotations and Phase 7 prompt/schema rules.

