# GenEvac Module A — Paper Figures & Experimental Assets Index

**Folder:** `paper_work/`  
All figures (`300 DPI` PNGs), threshold-sweep tables, and curated Phase 1–6 plots needed to draft the **GenEvac Module A** research paper are collected here. All original Phase 1–6 files remain untouched.

---

## 1. Core Summary Figures (Generated in `paper_work/figures/`)

| Figure | File | What It Shows | Source Artifacts |
| :--- | :--- | :--- | :--- |
| **Fig. 1** | [fig1_yolov8n_crowdhuman_training.png](figures/fig1_yolov8n_crowdhuman_training.png) | YOLOv8n 50-epoch CrowdHuman training/val losses, validation metrics (`P`, `R`, `mAP@0.50`, `mAP@0.50:0.95`), and Pretrained vs. Fine-Tuned bar comparison | `runs/detect/crowdhuman_finetune/results.csv`, `module_a/person_detection/README.md` |
| **Fig. 2** | [fig2_csrnet_shanghaitech_and_pets.png](figures/fig2_csrnet_shanghaitech_and_pets.png) | `CrowdDensityNet` 50-epoch train loss & val MAE, ShanghaiTech Test (`Part A`, `Part B`, `Overall`) MAE/RMSE, and `PETS-2009 S2.L1` YOLOv8n vs. `CrowdDensityNet` error comparison | `models/training_history.json`, `runs/module_a/crowd_density_evaluation/test_results.json`, `runs/module_a/phase6/pets_s2l1_count_validation/evaluation_summary.json` |
| **Fig. 3** | [fig3_temporal_loso_vs_lovo.png](figures/fig3_temporal_loso_vs_lovo.png) | Approach A vs. Approach B on UMN (`n=433`) under `LOSO` vs. `LOVO` (`Accuracy`, `Macro-F1`, `FPR`) and Approach B confusion-outcome counts (`TP, FP, FN, TN`) | `runs/module_a/temporal_analysis/approach_b_cnn_flow_lstm/stage2_approach_a_b_comparison.json` |
| **Fig. 4** | [fig4_phase6_annotation_and_hermes_overview.png](figures/fig4_phase6_annotation_and_hermes_overview.png) | Phase 6 pilot annotations (`195` records / `137` windows) by dataset & risk class, evidence-code frequencies, and HERMES flow & speed scaling across exit widths (`2.4–5.0 m`) | `runs/module_a/phase6/pilot_annotations/pilot_annotations.sqlite`, `runs/module_a/phase6/hermes_trajectory_features/run_summary.json` |

---

## 2. Threshold Sensitivity & Ablation Figures (`paper_work/figures/`)

Full methodology, tables, and paper-ready threshold answers are in [THRESHOLD_EXPERIMENTS_REPORT.md](THRESHOLD_EXPERIMENTS_REPORT.md).

| Figure | File | Thresholds Swept |
| :--- | :--- | :--- |
| **Exp. A** | [exp_a_temporal_threshold_sweep.png](figures/exp_a_temporal_threshold_sweep.png) | Temporal classifier probability cutoff `0.10–0.90` (ROC, PR, Macro-F1 for `LOSO` & `LOVO`) |
| **Exp. B** | [exp_b_tier1_threshold_sensitivity.png](figures/exp_b_tier1_threshold_sensitivity.png) | Tier 1 causal `ZSCORE` (`1.5–3.5`) & `PERSISTENCE` (`1–4` windows) |
| **Exp. C** | [exp_c_optical_flow_threshold_sweep.png](figures/exp_c_optical_flow_threshold_sweep.png) | Farneback `MOTION_THRESHOLD` (`0.5–2.0 px/frame`) across `Hallway`, `Lawn`, `Plaza` |
| **Exp. D** | [exp_d_yolo_pets_conf_sweep.png](figures/exp_d_yolo_pets_conf_sweep.png) | YOLOv8n `CONFIDENCE_THRESHOLD` (`0.15–0.50`) on `PETS-2009 S2.L1` (`795` frames) |
| **Exp. E** | [exp_e_hermes_risk_distributions.png](figures/exp_e_hermes_risk_distributions.png) | HERMES tracked density (`p/m²`) & `0.5 s` centred speed (`m/s`) across `Normal`, `Moderate`, `Dense`, `Risky` |

---

## 3. Curated Original Research Figures (`paper_work/figures/curated/`)

Copied directly (unmodified) from `runs/` for convenience:
- **YOLOv8n (CrowdHuman):** `yolo_crowdhuman_results.png`, `yolo_crowdhuman_BoxPR_curve.png`, `yolo_crowdhuman_BoxF1_curve.png`, `yolo_crowdhuman_confusion_matrix.png`
- **CSRNet / `CrowdDensityNet` (ShanghaiTech):** `csrnet_partA_scatter.png`, `csrnet_partB_scatter.png`, `csrnet_partA_IMG104_density.png`, `csrnet_partB_IMG17_density.png`
- **PETS-2009 Validation:** `pets_s2l1_yolo_vs_csrnet.png`
- **HERMES Bottleneck:** `hermes_bottleneck_flow_comparison.png`, `hermes_tracked_density_over_time.png`
- **UMN Tier 1 Baseline:** `umn_tier1_baseline_overview.png`

---

## 4. Scripts & Data Tables (`paper_work/`)
- **Scripts (`paper_work/scripts/`):** `run_csv_experiments.py`, `run_flow_and_yolo_experiments.py`, `generate_core_paper_figures.py`
- **Tables (`paper_work/outputs/`):** `exp_a_temporal_threshold_sweep.csv`, `exp_b_tier1_threshold_grid.csv`, `exp_c_optical_flow_threshold_sweep.csv`, `exp_c_dc_gate_summary.csv`, `exp_d_yolo_pets_conf_sweep.csv`, `exp_e_hermes_risk_features.csv`, `exp_abe_summary.json`, `exp_cd_summary.json`

