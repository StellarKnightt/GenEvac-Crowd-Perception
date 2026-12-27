"""Generate 4 publication-ready summary figures & curate key existing plots into paper_work/figures/.

Read-only with respect to all Phase 1-6 artifacts.
"""

import json
import pathlib
import shutil
import sqlite3
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "paper_work" / "figures"
CURATED_DIR = FIG_DIR / "curated"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CURATED_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def curate_existing_figures():
    to_copy = [
        ("runs/detect/crowdhuman_finetune/results.png", "yolo_crowdhuman_results.png"),
        ("runs/detect/crowdhuman_finetune/BoxPR_curve.png", "yolo_crowdhuman_BoxPR_curve.png"),
        ("runs/detect/crowdhuman_finetune/BoxF1_curve.png", "yolo_crowdhuman_BoxF1_curve.png"),
        ("runs/detect/crowdhuman_finetune/confusion_matrix_normalized.png", "yolo_crowdhuman_confusion_matrix.png"),
        ("runs/module_a/crowd_density_evaluation/plots/part_A_final_scatter.png", "csrnet_partA_scatter.png"),
        ("runs/module_a/crowd_density_evaluation/plots/part_B_final_scatter.png", "csrnet_partB_scatter.png"),
        ("runs/module_a/crowd_density_evaluation/density_map_inspection/part_A_final_IMG_104.png", "csrnet_partA_IMG104_density.png"),
        ("runs/module_a/crowd_density_evaluation/density_map_inspection/part_B_final_IMG_17.png", "csrnet_partB_IMG17_density.png"),
        ("runs/module_a/phase6/pets_s2l1_count_validation/model_comparison.png", "pets_s2l1_yolo_vs_csrnet.png"),
        ("runs/module_a/phase6/hermes_trajectory_features/plots/bottleneck_flow_comparison.png", "hermes_bottleneck_flow_comparison.png"),
        ("runs/module_a/phase6/hermes_trajectory_features/plots/tracked_density_over_time.png", "hermes_tracked_density_over_time.png"),
        ("runs/module_a/temporal_analysis/tier1_baseline/plots/tier1_overview.png", "umn_tier1_baseline_overview.png"),
    ]
    copied = []
    for src_rel, dst_name in to_copy:
        src = ROOT / src_rel
        if src.exists():
            shutil.copy2(src, CURATED_DIR / dst_name)
            copied.append(dst_name)
    return copied


def fig1_yolov8n_crowdhuman():
    df = pd.read_csv(ROOT / "runs/detect/crowdhuman_finetune/results.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    axes[0].plot(df["epoch"], df["train/box_loss"], label="Train Box Loss", lw=1.8)
    axes[0].plot(df["epoch"], df["val/box_loss"], label="Val Box Loss", lw=1.8)
    axes[0].plot(df["epoch"], df["train/cls_loss"], label="Train Cls Loss", lw=1.5, ls="--")
    axes[0].plot(df["epoch"], df["val/cls_loss"], label="Val Cls Loss", lw=1.5, ls="--")
    axes[0].set_title("YOLOv8n CrowdHuman Training Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=7.5)

    axes[1].plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP@0.50", lw=2, color="#2563eb")
    axes[1].plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP@0.50:0.95", lw=2, color="#7c3aed")
    axes[1].plot(df["epoch"], df["metrics/precision(B)"], label="Precision", lw=1.4, ls="--", color="#16a34a")
    axes[1].plot(df["epoch"], df["metrics/recall(B)"], label="Recall", lw=1.4, ls="--", color="#ea580c")
    axes[1].set_title("Validation Metrics Across 50 Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.35, 0.92)
    axes[1].legend(fontsize=7.5)

    metrics = ["Precision", "Recall", "mAP@0.50", "mAP@0.50:0.95"]
    pre = [0.655, 0.446, 0.511, 0.251]
    fine = [0.855, 0.718, 0.830, 0.514]
    x = np.arange(len(metrics))
    w = 0.35
    axes[2].bar(x - w / 2, pre, w, label="Pretrained yolov8n.pt", color="#94a3b8")
    axes[2].bar(x + w / 2, fine, w, label="Fine-Tuned (CrowdHuman)", color="#1d4ed8")
    for xi, p_v, f_v in zip(x, pre, fine):
        axes[2].text(xi - w / 2, p_v + 0.015, f"{p_v:.3f}", ha="center", fontsize=7.5)
        axes[2].text(xi + w / 2, f_v + 0.015, f"{f_v:.3f}", ha="center", fontsize=7.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(metrics, fontsize=8.5)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_title("CrowdHuman Val: Pretrained vs. Fine-Tuned")
    axes[2].legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_yolov8n_crowdhuman_training.png", bbox_inches="tight")
    plt.close(fig)


def fig2_csrnet_shanghaitech_and_pets():
    hist = json.loads((ROOT / "models/training_history.json").read_text(encoding="utf-8"))
    epochs = [h["epoch"] for h in hist]
    tr_loss = [h["train_loss"] for h in hist]
    val_mae = [h["val_mae"] for h in hist]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax0_r = axes[0].twinx()
    l1 = axes[0].plot(epochs, tr_loss, color="#2563eb", lw=1.8, label="Train Loss (MSE)")
    l2 = ax0_r.plot(epochs, val_mae, color="#dc2626", lw=1.8, ls="--", label="Val MAE")
    axes[0].set_title("CrowdDensityNet 50-Epoch Training")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss", color="#2563eb")
    ax0_r.set_ylabel("Val MAE", color="#dc2626")
    lns = l1 + l2
    axes[0].legend(lns, [l.get_label() for l in lns], fontsize=7.5, loc="upper right")

    subsets = ["Part A\n(n=182)", "Part B\n(n=316)", "Overall\n(n=498)"]
    maes = [122.0901, 22.5420, 58.9231]
    rmses = [186.9251, 39.5454, 117.3112]
    x = np.arange(len(subsets))
    w = 0.35
    axes[1].bar(x - w / 2, maes, w, label="MAE", color="#0284c7")
    axes[1].bar(x + w / 2, rmses, w, label="RMSE", color="#7c3aed")
    for xi, m_v, r_v in zip(x, maes, rmses):
        axes[1].text(xi - w / 2, m_v + 3, f"{m_v:.1f}", ha="center", fontsize=7.5)
        axes[1].text(xi + w / 2, r_v + 3, f"{r_v:.1f}", ha="center", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(subsets)
    axes[1].set_ylim(0, 215)
    axes[1].set_title("ShanghaiTech Test Set Errors")
    axes[1].set_ylabel("Count Error (persons)")
    axes[1].legend(fontsize=8)

    pets_m = ["MAE", "RMSE", "Mean Signed Error"]
    yolo_v = [1.3182, 1.6957, 1.2906]
    csr_v = [8.0679, 8.3329, 8.0679]
    x2 = np.arange(len(pets_m))
    axes[2].bar(x2 - w / 2, yolo_v, w, label="YOLOv8n (conf=0.25)", color="#16a34a")
    axes[2].bar(x2 + w / 2, csr_v, w, label="CrowdDensityNet", color="#ea580c")
    for xi, y_v, c_v in zip(x2, yolo_v, csr_v):
        axes[2].text(xi - w / 2, y_v + 0.2, f"{y_v:.2f}", ha="center", fontsize=7.5)
        axes[2].text(xi + w / 2, c_v + 0.2, f"{c_v:.2f}", ha="center", fontsize=7.5)
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels(pets_m, fontsize=8.5)
    axes[2].set_ylim(0, 10.0)
    axes[2].set_title("PETS-2009 S2.L1 Transfer (795 Frames)")
    axes[2].set_ylabel("Error (persons/frame)")
    axes[2].legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_csrnet_shanghaitech_and_pets.png", bbox_inches="tight")
    plt.close(fig)


def fig3_temporal_loso_vs_lovo():
    comp = json.loads((ROOT / "runs/module_a/temporal_analysis/approach_b_cnn_flow_lstm/stage2_approach_a_b_comparison.json").read_text(encoding="utf-8"))
    keys = [
        ("A-LOSO", "approach_a_cnn_lstm_loso_pooled_oof"),
        ("B-LOSO", "approach_b_cnn_flow_lstm_loso_pooled_oof"),
        ("A-LOVO", "approach_a_cnn_lstm_lovo_pooled_oof"),
        ("B-LOVO", "approach_b_cnn_flow_lstm_lovo_pooled_oof"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    labels = [k[0] for k in keys]
    accs = [comp[k[1]]["overall"]["accuracy"] for k in keys]
    mf1s = [comp[k[1]]["overall"]["macro_f1"] for k in keys]
    fprs = [comp[k[1]]["overall"]["fpr"] for k in keys]

    x = np.arange(len(labels))
    w = 0.26
    axes[0].bar(x - w, accs, w, label="Accuracy", color="#2563eb")
    axes[0].bar(x, mf1s, w, label="Macro-F1", color="#16a34a")
    axes[0].bar(x + w, fprs, w, label="False Positive Rate", color="#dc2626")
    for xi, a, m, f in zip(x, accs, mf1s, fprs):
        axes[0].text(xi - w, a + 0.015, f"{a:.2f}", ha="center", fontsize=7.5)
        axes[0].text(xi, m + 0.015, f"{m:.2f}", ha="center", fontsize=7.5)
        axes[0].text(xi + w, f + 0.015, f"{f:.2f}", ha="center", fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("UMN Temporal Models: LOSO vs. LOVO (n=433)")
    axes[0].set_ylabel("Score / Rate")
    axes[0].legend(fontsize=8)

    # Panel 2: Approach B LOSO vs LOVO confusion matrix comparison (normalized counts)
    cm_loso = comp["approach_b_cnn_flow_lstm_loso_pooled_oof"]["overall"]["confusion_matrix"]
    cm_lovo = comp["approach_b_cnn_flow_lstm_lovo_pooled_oof"]["overall"]["confusion_matrix"]
    cats = ["TP", "FP", "FN", "TN"]
    v_loso = [cm_loso["tp"], cm_loso["fp"], cm_loso["fn"], cm_loso["tn"]]
    v_lovo = [cm_lovo["tp"], cm_lovo["fp"], cm_lovo["fn"], cm_lovo["tn"]]
    x2 = np.arange(len(cats))
    w2 = 0.35
    axes[1].bar(x2 - w2 / 2, v_loso, w2, label="Approach B (LOSO)", color="#0284c7")
    axes[1].bar(x2 + w2 / 2, v_lovo, w2, label="Approach B (LOVO)", color="#f97316")
    for xi, v1, v2 in zip(x2, v_loso, v_lovo):
        axes[1].text(xi - w2 / 2, v1 + 5, str(v1), ha="center", fontsize=8)
        axes[1].text(xi + w2 / 2, v2 + 5, str(v2), ha="center", fontsize=8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylim(0, 360)
    axes[1].set_title("Approach B Confusion Outcomes: LOSO vs. LOVO")
    axes[1].set_ylabel("Sequence Count (out of 433)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_temporal_loso_vs_lovo.png", bbox_inches="tight")
    plt.close(fig)


def fig4_phase6_annotation_and_hermes():
    db = sqlite3.connect(ROOT / "runs/module_a/phase6/pilot_annotations/pilot_annotations.sqlite")
    db.row_factory = sqlite3.Row
    anns = db.execute("SELECT * FROM annotations").fetchall()
    db.close()

    rs = json.loads((ROOT / "runs/module_a/phase6/hermes_trajectory_features/run_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # Panel 1: Class distribution by dataset
    classes = ["Normal", "Moderate", "Dense", "Risky"]
    datasets = ["HERMES_Bottleneck", "PETS-2009", "UMN"]
    ds_colors = {"HERMES_Bottleneck": "#2563eb", "PETS-2009": "#16a34a", "UMN": "#9333ea"}
    bottom = np.zeros(len(classes))
    for ds in datasets:
        counts = [sum(1 for r in anns if r["dataset"] == ds and r["label"] == c) for c in classes]
        axes[0].bar(classes, counts, bottom=bottom, label=ds.replace("_Bottleneck", ""), color=ds_colors[ds], alpha=0.85)
        bottom += np.array(counts)
    for xi, tot in enumerate(bottom):
        axes[0].text(xi, tot + 1.5, f"{int(tot)}", ha="center", fontweight="bold", fontsize=8.5)
    axes[0].set_ylim(0, 82)
    axes[0].set_title("Phase 6 Pilot Annotations (N=195, 137 Windows)")
    axes[0].set_ylabel("Annotated Zone-Window Records")
    axes[0].legend(fontsize=8)

    # Panel 2: Evidence codes
    ev = Counter()
    for r in anns:
        for c in json.loads(r["evidence_codes_json"] or "[]"):
            ev[c] += 1
    items = sorted(ev.items(), key=lambda x: x[1])
    axes[1].barh([k for k, _ in items], [v for _, v in items], color="#0284c7", alpha=0.85)
    for yi, (_, v) in enumerate(items):
        axes[1].text(v + 0.8, yi, str(v), va="center", fontsize=8)
    axes[1].set_xlim(0, 56)
    axes[1].set_title("Phase 6 Evidence-Code Frequencies")
    axes[1].set_xlabel("Record Count")

    # Panel 3: HERMES Bottleneck width vs flow & speed
    runs = ["ao-240-400", "ao-300-400", "ao-360-400", "ao-440-400", "ao-500-400"]
    widths = [rs[r]["b_exit_m"] for r in runs]
    flows = [rs[r]["flow"]["y_0.0"]["full_window_flow_p_s"] for r in runs]
    speeds = [rs[r]["per_pedestrian_mean_speed_05s_centered_m_s"] for r in runs]

    ax2_r = axes[2].twinx()
    l1 = axes[2].plot(widths, flows, marker="o", lw=2, color="#dc2626", label="Full-Window Flow (p/s)")
    l2 = ax2_r.plot(widths, speeds, marker="s", lw=2, color="#16a34a", label="Per-Ped Speed (m/s)")
    axes[2].set_title("HERMES Bottleneck: Flow & Speed vs. Width")
    axes[2].set_xlabel("Bottleneck Exit Width (m)")
    axes[2].set_ylabel("Flow at y=0.0 m (ped/s)", color="#dc2626")
    ax2_r.set_ylabel("Mean Centred Speed (m/s)", color="#16a34a")
    lns = l1 + l2
    axes[2].legend(lns, [l.get_label() for l in lns], fontsize=7.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_phase6_annotation_and_hermes_overview.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    copied = curate_existing_figures()
    fig1_yolov8n_crowdhuman()
    fig2_csrnet_shanghaitech_and_pets()
    fig3_temporal_loso_vs_lovo()
    fig4_phase6_annotation_and_hermes()
    print("CURATED_COUNT:", len(copied), copied)
    print("CORE_FIGS_DONE")

