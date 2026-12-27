"""Run Experiments A, B, and E for GenEvac Module A paper threshold analysis.

Read-only with respect to all Phase 1-6 inputs; writes only to paper_work/.
"""

import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, f1_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "paper_work" / "outputs"
FIG_DIR = ROOT / "paper_work" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def compute_binary_metrics(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_pos = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    f1_neg = (2 * tn / (2 * tn + fp + fn)) if (2 * tn + fp + fn) > 0 else 0.0
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": round(acc, 4), "precision": round(prec, 4),
        "recall": round(rec, 4), "f1_pos": round(f1_pos, 4),
        "macro_f1": round(macro_f1, 4), "fpr": round(fpr, 4),
    }


def run_experiment_a():
    """Experiment A: Temporal probability threshold sweep (Approach A & B, LOSO & LOVO)."""
    sources = {
        "Approach A (LOSO)": ROOT / "runs/module_a/temporal_analysis/approach_a_cnn_lstm/loso_oof_predictions.csv",
        "Approach A (LOVO)": ROOT / "runs/module_a/temporal_analysis/approach_a_cnn_lstm/lovo_oof_predictions.csv",
        "Approach B (LOSO)": ROOT / "runs/module_a/temporal_analysis/approach_b_cnn_flow_lstm/loso_oof_predictions.csv",
        "Approach B (LOVO)": ROOT / "runs/module_a/temporal_analysis/approach_b_cnn_flow_lstm/lovo_oof_predictions.csv",
    }
    thresholds = np.round(np.arange(0.10, 0.95, 0.05), 2)
    sweep_rows = []
    auc_summary = {}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for name, path in sources.items():
        df = pd.read_csv(path)
        y_true = df["weak_banner_label"].values.astype(int)
        y_prob = df["pred_prob"].values.astype(float)

        fpr_curve, tpr_curve, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr_curve, tpr_curve)
        prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        auc_summary[name] = {"roc_auc": round(float(roc_auc), 4), "pr_auc": round(float(pr_auc), 4)}

        axes[0].plot(fpr_curve, tpr_curve, lw=2, label=f"{name} (AUC={roc_auc:.3f})")
        axes[1].plot(rec_curve, prec_curve, lw=2, label=f"{name} (AP={pr_auc:.3f})")

        f1s = []
        for th in thresholds:
            y_pred = (y_prob >= th).astype(int)
            m = compute_binary_metrics(y_true, y_pred)
            m["model_protocol"] = name
            m["threshold"] = float(th)
            sweep_rows.append(m)
            f1s.append(m["macro_f1"])

        axes[2].plot(thresholds, f1s, marker="o", ms=3, lw=1.8, label=name)

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_title("ROC Curves (LOSO vs. LOVO)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7.5, loc="lower right")

    axes[1].set_title("Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=7.5, loc="lower left")

    axes[2].axvline(0.5, color="red", linestyle="--", lw=1.2, label="Default (0.50)")
    axes[2].set_title("Macro-F1 vs. Decision Threshold")
    axes[2].set_xlabel("Probability Threshold")
    axes[2].set_ylabel("Macro-F1")
    axes[2].legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp_a_temporal_threshold_sweep.png", bbox_inches="tight")
    plt.close(fig)

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(OUT_DIR / "exp_a_temporal_threshold_sweep.csv", index=False)

    best_rows = {}
    for name in sources:
        sub = sweep_df[sweep_df["model_protocol"] == name]
        best = sub.loc[sub["macro_f1"].idxmax()].to_dict()
        default = sub[sub["threshold"] == 0.50].iloc[0].to_dict()
        best_rows[name] = {"auc": auc_summary[name], "at_0.50": default, "best_macro_f1": best}
    return best_rows


def run_experiment_b():
    """Experiment B: Tier 1 causal baseline threshold grid on umn_05s_features.csv."""
    feat = pd.read_csv(ROOT / "runs/module_a/temporal_analysis/umn_05s_features.csv")
    markers = pd.read_csv(ROOT / "runs/module_a/temporal_analysis/umn_weak_reference_markers.csv")
    df = feat.merge(markers[["scenario_id", "window_idx", "weak_banner_label"]], on=["scenario_id", "window_idx"])

    warmup = 4
    lookback = 20
    mad_floor = 0.015
    moving_pct_thresh = 1.0

    z_grid = [1.5, 2.0, 2.5, 3.0, 3.5]
    r_grid = [1.5, 1.75, 2.0, 2.5]
    p_grid = [1, 2, 3, 4]

    # Precompute causal rolling stats per scenario
    rel_ratios = np.zeros(len(df))
    rel_zs = np.zeros(len(df))
    eligible = np.zeros(len(df), dtype=bool)

    for sid, grp in df.groupby("scenario_id", sort=False):
        idxs = grp.index.to_numpy()
        vals = grp["mean_motion"].to_numpy()
        for k, idx in enumerate(idxs):
            if k < warmup:
                continue
            hist = vals[max(0, k - lookback):k]
            med = float(np.median(hist))
            mad = max(float(np.median(np.abs(hist - med))), mad_floor)
            rel_ratios[idx] = vals[k] / max(med, mad_floor)
            rel_zs[idx] = (vals[k] - med) / (1.4826 * mad)
            eligible[idx] = True

    y_true = df["weak_banner_label"].to_numpy().astype(int)
    mov_pct = df["moving_pixel_percentage"].to_numpy()
    scen_ids = df["scenario_id"].to_numpy()

    rows = []
    for p_req in p_grid:
        for z_th in z_grid:
            for r_th in r_grid:
                raw_flag = eligible & (rel_zs >= z_th) & (rel_ratios >= r_th) & (mov_pct >= moving_pct_thresh)
                sustained = np.zeros(len(df), dtype=int)
                for sid in np.unique(scen_ids):
                    mask = np.where(scen_ids == sid)[0]
                    run_len = 0
                    for idx in mask:
                        run_len = (run_len + 1) if raw_flag[idx] else 0
                        if run_len >= p_req:
                            sustained[idx] = 1
                m = compute_binary_metrics(y_true, sustained)
                m.update({"persistence": p_req, "zscore_thresh": z_th, "ratio_thresh": r_th})
                rows.append(m)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "exp_b_tier1_threshold_grid.csv", index=False)

    # Plot 1: Recall & FPR vs Z-score across Persistence (at ratio=2.0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sub_r2 = res_df[res_df["ratio_thresh"] == 2.0]
    for p_req in p_grid:
        sp = sub_r2[sub_r2["persistence"] == p_req]
        axes[0].plot(sp["zscore_thresh"], sp["macro_f1"], marker="o", lw=1.8, label=f"Persistence={p_req} ({p_req*0.5:.1f}s)")
        axes[1].plot(sp["zscore_thresh"], sp["fpr"], marker="s", lw=1.8, label=f"Persistence={p_req} ({p_req*0.5:.1f}s)")

    axes[0].axvline(3.0, color="red", linestyle="--", lw=1.2, label="Baseline (z=3.0)")
    axes[0].set_title("Tier 1 Macro-F1 vs. Z-Score (Ratio=2.0)")
    axes[0].set_xlabel("Z-Score Threshold")
    axes[0].set_ylabel("Macro-F1")
    axes[0].legend(fontsize=8)

    axes[1].axvline(3.0, color="red", linestyle="--", lw=1.2, label="Baseline (z=3.0)")
    axes[1].set_title("Tier 1 False Positive Rate vs. Z-Score (Ratio=2.0)")
    axes[1].set_xlabel("Z-Score Threshold")
    axes[1].set_ylabel("FPR (Banner-Absent Windows)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp_b_tier1_threshold_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    best = res_df.loc[res_df["macro_f1"].idxmax()].to_dict()
    baseline = res_df[(res_df["persistence"] == 3) & (res_df["zscore_thresh"] == 3.0) & (res_df["ratio_thresh"] == 2.0)].iloc[0].to_dict()
    return {"baseline_z3_r2_p3": baseline, "best_macro_f1": best}


def run_experiment_e():
    """Experiment E: HERMES physical kinematics vs. Phase 6 human-annotated risk classes."""
    ann = pd.read_csv(ROOT / "runs/module_a/phase6/pilot_annotations/exports/pilot_annotations.csv")
    roi_df = pd.read_csv(ROOT / "runs/module_a/phase6/hermes_trajectory_features/frame_level_roi_features.csv")

    hermes_ann = ann[ann["dataset"] == "HERMES_Bottleneck"].copy()
    zone_map = {
        "upstream_approach": "upstream",
        "throat_entry": "bottleneck_throat",
        "downstream_exit": "downstream_fixed",
    }

    aligned = []
    for _, row in hermes_ann.iterrows():
        roi_name = zone_map[row["zone_id"]]
        sub = roi_df[
            (roi_df["run_name"] == row["video_id"])
            & (roi_df["roi_name"] == roi_name)
            & (roi_df["frame"] >= row["start_frame"])
            & (roi_df["frame"] < row["end_frame"])
        ]
        if len(sub) == 0:
            continue
        aligned.append({
            "record_id": row["record_id"],
            "video_id": row["video_id"],
            "zone_id": row["zone_id"],
            "label": row["label"],
            "mean_density_p_m2": float(sub["tracked_subset_density_p_m2"].mean()),
            "p95_density_p_m2": float(np.percentile(sub["tracked_subset_density_p_m2"], 95)),
            "mean_speed_05s_centered_m_s": float(sub["mean_speed_05s_centered_m_s"].mean()),
            "mean_speed_std_05s_centered_m_s": float(sub["std_speed_05s_centered_m_s"].mean()),
            "mean_tracked_count": float(sub["tracked_count"].mean()),
        })

    al_df = pd.DataFrame(aligned)
    al_df.to_csv(OUT_DIR / "exp_e_hermes_risk_features.csv", index=False)

    order = ["Normal", "Moderate", "Dense", "Risky"]
    colors = {"Normal": "#22c55e", "Moderate": "#eab308", "Dense": "#f97316", "Risky": "#ef4444"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, col, title, ylabel in [
        (axes[0], "mean_density_p_m2", "Tracked Density by Risk Class", "Mean Tracked Density (p/m²)"),
        (axes[1], "mean_speed_05s_centered_m_s", "0.5s Centred Speed by Risk Class", "Mean Speed (m/s)"),
    ]:
        data = [al_df[al_df["label"] == lbl][col].dropna().to_numpy() for lbl in order]
        bp = ax.boxplot(data, tick_labels=order, patch_artist=True)
        for patch, lbl in zip(bp["boxes"], order):
            patch.set_facecolor(colors[lbl])
            patch.set_alpha(0.65)
        ax.set_title(title)
        ax.set_ylabel(ylabel)

    for lbl in order:
        sub = al_df[al_df["label"] == lbl]
        axes[2].scatter(
            sub["mean_density_p_m2"],
            sub["mean_speed_05s_centered_m_s"],
            c=colors[lbl], label=f"{lbl} (n={len(sub)})", alpha=0.8, edgecolors="k", linewidths=0.4
        )
    axes[2].set_title("Tracked Density vs. Mean Speed (HERMES)")
    axes[2].set_xlabel("Mean Tracked Density (p/m²)")
    axes[2].set_ylabel("Mean 0.5s Centred Speed (m/s)")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp_e_hermes_risk_distributions.png", bbox_inches="tight")
    plt.close(fig)

    summary = {}
    for lbl in order:
        sub = al_df[al_df["label"] == lbl]
        summary[lbl] = {
            "n": int(len(sub)),
            "density_median": round(float(sub["mean_density_p_m2"].median()), 4),
            "density_iqr": [round(float(sub["mean_density_p_m2"].quantile(0.25)), 4), round(float(sub["mean_density_p_m2"].quantile(0.75)), 4)],
            "speed_median": round(float(sub["mean_speed_05s_centered_m_s"].median()), 4),
            "speed_iqr": [round(float(sub["mean_speed_05s_centered_m_s"].quantile(0.25)), 4), round(float(sub["mean_speed_05s_centered_m_s"].quantile(0.75)), 4)],
        }
    return summary


if __name__ == "__main__":
    results = {
        "experiment_a": run_experiment_a(),
        "experiment_b": run_experiment_b(),
        "experiment_e": run_experiment_e(),
    }
    (OUT_DIR / "exp_abe_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))

