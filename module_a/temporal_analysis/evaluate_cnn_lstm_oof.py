"""
evaluate_cnn_lstm_oof.py — Stage 3A Step 2 Evaluation Audit & Correction
=======================================================================
Non-retraining evaluation script that:
1. Loads saved fold checkpoints (best_model.pt) and fold scalers
   (scaler_mean.npy, scaler_std.npy) without modifying or retraining any model.
2. Runs test-set inference for all 3 LOVO folds and 11 LOSO folds using the
   exact split_manifest.json test sets and fixed threshold = 0.5.
3. Verifies 100% confusion-matrix match against original fold metrics.json files
   (which are preserved untouched for traceability).
4. Recomputes fold-level metrics using the mathematically consistent F1 formula:
     F1_pos = 2*TP / (2*TP + FP + FN)  if (2*TP + FP + FN) > 0 else "undefined"
     F1_neg = 2*TN / (2*TN + FP + FN)  if (2*TN + FP + FN) > 0 else "undefined"
   Genuine zero-denominator precision/recall remain "undefined".
   All folds are included in unweighted fold-mean aggregation.
5. Generates pooled out-of-fold (OOF) evaluations for LOVO (433 unique seq_ids)
   and LOSO (433 unique seq_ids), verifying every sequence is tested once.
6. Re-evaluates Stage 2 (persistence_count >= 3) vs Stage 3 LOVO pooled OOF vs
   Stage 3 LOSO pooled OOF on the exact same 433 endpoint sequence IDs.

Outputs (inside approach_a_cnn_lstm/):
  - lovo_oof_predictions.csv
  - loso_oof_predictions.csv
  - lovo_aggregate_corrected.json
  - loso_aggregate_corrected.json
  - stage2_comparison_corrected.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Import architecture and dataset helpers without triggering training
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cnn_lstm import (  # noqa: E402
    CnnSequenceDataset,
    FrozenCnnLstm,
    MANIFEST_CSV,
    OUT_DIR,
    S2_CSV,
    SPLIT_JSON,
    THRESHOLD,
    BATCH_SIZE,
    load_cnn_cache,
)


def compute_metrics_corrected(
    y_true: np.ndarray,
    y_pred_bin: np.ndarray,
    class_names: tuple[str, str] = ("normal_baseline", "elevated_temporal_activity_candidate"),
) -> dict:
    """
    Compute binary classification metrics with mathematically consistent F1:
      F1_pos = 2*TP / (2*TP + FP + FN) if (2*TP + FP + FN) > 0 else "undefined"
      F1_neg = 2*TN / (2*TN + FP + FN) if (2*TN + FP + FN) > 0 else "undefined"
    Precision and recall are reported as "undefined" when their denominator is 0.
    """
    tp = int(((y_pred_bin == 1) & (y_true == 1)).sum())
    fp = int(((y_pred_bin == 1) & (y_true == 0)).sum())
    fn = int(((y_pred_bin == 0) & (y_true == 1)).sum())
    tn = int(((y_pred_bin == 0) & (y_true == 0)).sum())
    n = tp + fp + fn + tn

    # Positive class
    pos_prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
    pos_recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
    pos_f1_denom = 2 * tp + fp + fn
    pos_f1 = (2 * tp / pos_f1_denom) if pos_f1_denom > 0 else None

    # Negative class
    neg_prec = (tn / (tn + fn)) if (tn + fn) > 0 else None
    neg_recall = (tn / (tn + fp)) if (tn + fp) > 0 else None
    neg_f1_denom = 2 * tn + fp + fn
    neg_f1 = (2 * tn / neg_f1_denom) if neg_f1_denom > 0 else None

    # Macro-F1
    macro_f1 = ((pos_f1 + neg_f1) / 2.0) if (pos_f1 is not None and neg_f1 is not None) else None

    accuracy = ((tp + tn) / n) if n > 0 else None
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else None

    def _fmt(v):
        return round(float(v), 4) if v is not None else "undefined"

    return {
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "accuracy": _fmt(accuracy),
        "positive_class": {
            "name": class_names[1],
            "precision": _fmt(pos_prec),
            "recall": _fmt(pos_recall),
            "f1": _fmt(pos_f1),
        },
        "negative_class": {
            "name": class_names[0],
            "precision": _fmt(neg_prec),
            "recall": _fmt(neg_recall),
            "f1": _fmt(neg_f1),
        },
        "macro_f1": _fmt(macro_f1),
        "fpr": _fmt(fpr),
        "n_total": n,
        "n_positive_true": int(y_true.sum()),
        "n_negative_true": int((y_true == 0).sum()),
    }


def _safe_mean(values: list) -> float | str:
    vals = [v for v in values if isinstance(v, (int, float))]
    if len(vals) != len(values):
        return "undefined"
    return round(float(np.mean(vals)), 4) if vals else "undefined"


def evaluate_split_group(
    split_type: str,
    folds_dict: dict,
    manifest: pd.DataFrame,
    cnn_cache: dict[int, np.ndarray],
    device: torch.device,
) -> tuple[pd.DataFrame, dict]:
    """Run checkpoint inference on all folds of LOVO or LOSO and verify CMs."""
    subdir = "lovo" if split_type == "LOVO" else "loso"
    oof_records = []
    fold_summaries = {}

    for fold_key, fold_def in folds_dict.items():
        fold_dir = OUT_DIR / subdir / fold_key
        fold_name = f"{split_type}_{fold_key}"

        # Load saved scaler and checkpoint
        scaler_mean = np.load(str(fold_dir / "scaler_mean.npy"))
        scaler_std = np.load(str(fold_dir / "scaler_std.npy"))
        model = FrozenCnnLstm().to(device)
        model.load_state_dict(
            torch.load(str(fold_dir / "best_model.pt"), map_location=device, weights_only=True)
        )
        model.eval()

        # Test rows in manifest order (matching train_cnn_lstm.py)
        test_ids = fold_def["test"]["seq_ids"]
        test_rows = manifest[manifest["seq_id"].isin(test_ids)].copy().reset_index(drop=True)
        test_ds = CnnSequenceDataset(test_rows, cnn_cache, scaler_mean, scaler_std)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        all_logits, all_labels = [], []
        with torch.no_grad():
            for x_batch, y_batch in test_loader:
                logits = model(x_batch.to(device))
                all_logits.append(logits.cpu().numpy())
                all_labels.append(y_batch.numpy())

        all_logits = np.concatenate(all_logits)
        all_labels = np.concatenate(all_labels).astype(int)
        all_probs = torch.sigmoid(torch.from_numpy(all_logits)).numpy()
        all_preds = (all_probs >= THRESHOLD).astype(int)

        # Verify against original metrics.json confusion matrix
        with open(str(fold_dir / "metrics.json")) as f:
            orig_metrics = json.load(f)

        corr_metrics = compute_metrics_corrected(all_labels, all_preds)
        assert corr_metrics["confusion_matrix"] == orig_metrics["confusion_matrix"], (
            f"{fold_name}: CM mismatch! {corr_metrics['confusion_matrix']} vs {orig_metrics['confusion_matrix']}"
        )

        # Store per-sequence OOF predictions
        for idx in range(len(test_rows)):
            r = test_rows.iloc[idx]
            oof_records.append({
                "seq_id": int(r["seq_id"]),
                "scenario_id": int(r["scenario_id"]),
                "camera_view": int(r["camera_view"]),
                "endpoint_window_idx": int(r["endpoint_window_idx"]),
                "end_seconds": float(r["end_seconds"]),
                "fold": fold_name,
                "weak_banner_label": int(all_labels[idx]),
                "pred_logit": round(float(all_logits[idx]), 6),
                "pred_prob": round(float(all_probs[idx]), 6),
                "pred_label": int(all_preds[idx]),
            })

        fold_summaries[fold_name] = {
            **corr_metrics,
            "best_epoch": orig_metrics["best_epoch"],
            "best_val_loss": orig_metrics["best_val_loss"],
        }

    oof_df = pd.DataFrame(oof_records).sort_values("seq_id").reset_index(drop=True)

    # Strict OOF coverage checks
    assert len(oof_df) == 433, f"{split_type}: expected 433 OOF predictions, got {len(oof_df)}"
    assert oof_df["seq_id"].nunique() == 433, f"{split_type}: duplicate seq_ids in OOF"
    assert (oof_df["seq_id"].values == manifest.sort_values("seq_id")["seq_id"].values).all(), (
        f"{split_type}: OOF seq_ids do not match manifest"
    )
    assert (oof_df["weak_banner_label"].values == manifest.sort_values("seq_id")["weak_banner_label"].values).all(), (
        f"{split_type}: OOF labels do not match manifest"
    )

    # Pooled OOF metrics
    pooled_metrics = compute_metrics_corrected(
        oof_df["weak_banner_label"].values,
        oof_df["pred_label"].values,
    )
    pooled_per_view = {}
    for v in [1, 2, 3]:
        sub = oof_df[oof_df["camera_view"] == v]
        pooled_per_view[f"view_{v}"] = compute_metrics_corrected(
            sub["weak_banner_label"].values, sub["pred_label"].values
        )
    pooled_per_scen = {}
    for s in range(1, 12):
        sub = oof_df[oof_df["scenario_id"] == s]
        pooled_per_scen[f"scenario_{s:02d}"] = compute_metrics_corrected(
            sub["weak_banner_label"].values, sub["pred_label"].values
        )

    # Unweighted fold-level means (all folds included!)
    fold_list = list(fold_summaries.values())
    unweighted_fold_means = {
        "n_folds": len(fold_list),
        "mean_macro_f1": _safe_mean([m["macro_f1"] for m in fold_list]),
        "mean_pos_f1": _safe_mean([m["positive_class"]["f1"] for m in fold_list]),
        "mean_pos_precision": _safe_mean([m["positive_class"]["precision"] for m in fold_list]),
        "mean_pos_recall": _safe_mean([m["positive_class"]["recall"] for m in fold_list]),
        "mean_neg_f1": _safe_mean([m["negative_class"]["f1"] for m in fold_list]),
        "mean_neg_recall": _safe_mean([m["negative_class"]["recall"] for m in fold_list]),
        "mean_fpr": _safe_mean([m["fpr"] for m in fold_list]),
        "mean_accuracy": _safe_mean([m["accuracy"] for m in fold_list]),
        "note": (
            "Unweighted mean across all folds (no fold excluded). "
            "neg_precision is undefined when TN+FN=0 (reported per fold, not averaged)."
        ),
    }

    agg = {
        "split_type": split_type,
        "zero_denominator_convention": (
            "F1_pos = 2*TP / (2*TP + FP + FN) when denominator > 0; "
            "F1_neg = 2*TN / (2*TN + FP + FN) when denominator > 0. "
            "Thus when TN=0, FN=0, FP>0, neg_precision is 'undefined' (0/0) "
            "while F1_neg = 0.0 and Macro-F1 = (F1_pos + 0.0) / 2. "
            "All folds are included in fold-mean aggregation."
        ),
        "pooled_out_of_fold": {
            "n_unique_seq_ids": int(oof_df["seq_id"].nunique()),
            "overall": pooled_metrics,
            "per_view": pooled_per_view,
            "per_scenario": pooled_per_scen,
        },
        "unweighted_fold_mean": unweighted_fold_means,
        "per_fold": fold_summaries,
        "statistical_note": (
            "Adjacent stride-1 sequences overlap by 7 of 8 steps and are NOT "
            "statistically independent observations. Pooled OOF and fold-mean "
            "metrics are distinct aggregations and are reported separately."
        ),
    }
    return oof_df, agg


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running non-retraining OOF evaluation audit on device: {device}")

    manifest = pd.read_csv(str(MANIFEST_CSV)).sort_values("seq_id").reset_index(drop=True)
    with open(str(SPLIT_JSON)) as f:
        splits = json.load(f)
    cnn_cache = load_cnn_cache()

    # Evaluate LOVO
    lovo_oof, lovo_agg = evaluate_split_group("LOVO", splits["lovo"], manifest, cnn_cache, device)
    lovo_oof.to_csv(str(OUT_DIR / "lovo_oof_predictions.csv"), index=False)
    with open(str(OUT_DIR / "lovo_aggregate_corrected.json"), "w") as f:
        json.dump(lovo_agg, f, indent=2)

    # Evaluate LOSO
    loso_oof, loso_agg = evaluate_split_group("LOSO", splits["loso"], manifest, cnn_cache, device)
    loso_oof.to_csv(str(OUT_DIR / "loso_oof_predictions.csv"), index=False)
    with open(str(OUT_DIR / "loso_aggregate_corrected.json"), "w") as f:
        json.dump(loso_agg, f, indent=2)

    # Stage 2 on exact same 433 endpoint seq_ids
    s2 = pd.read_csv(str(S2_CSV))
    s2["stage2_pred"] = (s2["persistence_count"] >= 3).astype(int)
    ep = manifest[["seq_id", "scenario_id", "camera_view", "endpoint_window_idx", "weak_banner_label"]].rename(
        columns={"endpoint_window_idx": "window_idx"}
    )
    s2_merged = ep.merge(
        s2[["scenario_id", "window_idx", "stage2_pred"]],
        on=["scenario_id", "window_idx"],
        how="left",
    )
    assert len(s2_merged) == 433 and s2_merged["stage2_pred"].isna().sum() == 0
    assert (s2_merged["seq_id"].values == lovo_oof["seq_id"].values).all()
    assert (s2_merged["seq_id"].values == loso_oof["seq_id"].values).all()

    s2_overall = compute_metrics_corrected(
        s2_merged["weak_banner_label"].values, s2_merged["stage2_pred"].values
    )
    s2_per_view = {}
    for v in [1, 2, 3]:
        sub = s2_merged[s2_merged["camera_view"] == v]
        s2_per_view[f"view_{v}"] = compute_metrics_corrected(
            sub["weak_banner_label"].values, sub["stage2_pred"].values
        )

    comparison_corrected = {
        "comparison_note": (
            "Evaluated on the exact same 433 endpoint seq_ids (weak_banner_label: "
            "75 positive, 358 negative). Stage 2 is causal (no training); Stage 3 LOVO "
            "and LOSO pooled metrics come from out-of-fold predictions where each of "
            "the 433 sequences is tested exactly once. Pooled OOF and unweighted fold-mean "
            "metrics are reported separately. Neither system detects panic, stampedes, "
            "or emergencies."
        ),
        "stage2_causal_temporal_baseline": {
            "prediction_rule": "persistence_count >= 3 (sustained_elevated_*_candidate)",
            "overall_433_endpoints": s2_overall,
            "per_view": s2_per_view,
        },
        "stage3a_cnn_lstm_lovo_pooled_oof": lovo_agg["pooled_out_of_fold"],
        "stage3a_cnn_lstm_lovo_fold_mean": lovo_agg["unweighted_fold_mean"],
        "stage3a_cnn_lstm_loso_pooled_oof": loso_agg["pooled_out_of_fold"],
        "stage3a_cnn_lstm_loso_fold_mean": loso_agg["unweighted_fold_mean"],
    }
    with open(str(OUT_DIR / "stage2_comparison_corrected.json"), "w") as f:
        json.dump(comparison_corrected, f, indent=2)

    # Print verification summary
    print("\n[OK] All 14 fold confusion matrices matched original metrics.json 100%.")
    print(f"LOVO Fold 2 corrected: neg_f1={lovo_agg['per_fold']['LOVO_fold_2']['negative_class']['f1']}, "
          f"macro_f1={lovo_agg['per_fold']['LOVO_fold_2']['macro_f1']}")
    print(f"LOSO S05 corrected:    neg_f1={loso_agg['per_fold']['LOSO_scenario_05']['negative_class']['f1']}, "
          f"macro_f1={loso_agg['per_fold']['LOSO_scenario_05']['macro_f1']}")
    print("\n--- Pooled OOF vs Fold-Mean Summary ---")
    print("Stage 2 (433 endpoints):    ", s2_overall["confusion_matrix"],
          "macro_f1=", s2_overall["macro_f1"], "pos_f1=", s2_overall["positive_class"]["f1"],
          "fpr=", s2_overall["fpr"])
    lv_p = lovo_agg["pooled_out_of_fold"]["overall"]
    print("LOVO Pooled OOF (433 seqs): ", lv_p["confusion_matrix"],
          "macro_f1=", lv_p["macro_f1"], "pos_f1=", lv_p["positive_class"]["f1"],
          "fpr=", lv_p["fpr"])
    print("LOVO Unweighted Fold Mean:   macro_f1=", lovo_agg["unweighted_fold_mean"]["mean_macro_f1"],
          "pos_f1=", lovo_agg["unweighted_fold_mean"]["mean_pos_f1"],
          "fpr=", lovo_agg["unweighted_fold_mean"]["mean_fpr"])
    ls_p = loso_agg["pooled_out_of_fold"]["overall"]
    print("LOSO Pooled OOF (433 seqs): ", ls_p["confusion_matrix"],
          "macro_f1=", ls_p["macro_f1"], "pos_f1=", ls_p["positive_class"]["f1"],
          "fpr=", ls_p["fpr"])
    print("LOSO Unweighted Fold Mean:   macro_f1=", loso_agg["unweighted_fold_mean"]["mean_macro_f1"],
          "pos_f1=", loso_agg["unweighted_fold_mean"]["mean_pos_f1"],
          "fpr=", loso_agg["unweighted_fold_mean"]["mean_fpr"])

    return 0


if __name__ == "__main__":
    sys.exit(main())

