"""Stage 2: Tier 1 non-learned causal temporal persistence baseline.

Reads Stage 1 0.5-second features (umn_05s_features.csv) and computes
strictly causal, per-scenario rolling baselines, persistence states, and
descriptive behaviour indicators without modifying Stage 1 or Phase 2-4
outputs. Evaluates against umn_weak_reference_markers.csv strictly at
evaluation time (zero threshold tuning).
"""

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGE1_CSV = ROOT / "runs/module_a/temporal_analysis/umn_05s_features.csv"
WEAK_MARKERS_CSV = (
    ROOT / "runs/module_a/temporal_analysis/umn_weak_reference_markers.csv"
)
OUT_DIR = ROOT / "runs/module_a/temporal_analysis/tier1_baseline"
PLOTS_DIR = OUT_DIR / "plots"

# Fixed a-priori parameters (not tuned on weak reference markers)
WARMUP_WINDOWS = 4       # 2.0 s at 0.5 s/window
BASELINE_LOOKBACK = 20   # 10.0 s trailing window
MAD_FLOOR = 0.015        # px/frame minimum scale
RATIO_THRESHOLD = 2.0
ZSCORE_THRESHOLD = 3.0
MOVING_PCT_THRESHOLD = 1.0
PERSISTENCE_SUSTAINED = 3  # >= 1.5 s consecutive elevation
DC_MIN_MOVING_PCT = 0.50   # gate below 0.50% moving pixels
DC_COLLECTIVE_THRESHOLD = 0.70
DC_MULTIDIR_THRESHOLD = 0.45

CAMERA_VIEWS = {
    1: "View 1 (Lawn)",
    2: "View 1 (Lawn)",
    3: "View 2 (Hallway)",
    4: "View 2 (Hallway)",
    5: "View 2 (Hallway)",
    6: "View 2 (Hallway)",
    7: "View 2 (Hallway)",
    8: "View 2 (Hallway)",
    9: "View 3 (Plaza)",
    10: "View 3 (Plaza)",
    11: "View 3 (Plaza)",
}


def load_csv(path):
    with open(path, "r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def classify_directional_candidate(gated_dc):
    """Assign descriptive directional candidate when sustained motion holds."""
    if gated_dc is None or math.isnan(gated_dc):
        return "sustained_elevated_mixed_candidate"
    if gated_dc >= DC_COLLECTIVE_THRESHOLD:
        return "sustained_elevated_collective_candidate"
    if gated_dc <= DC_MULTIDIR_THRESHOLD:
        return "sustained_elevated_multidirectional_candidate"
    return "sustained_elevated_mixed_candidate"


def process_scenario(rows):
    """Run causal rolling baseline and persistence logic on one scenario."""
    rows = sorted(rows, key=lambda r: int(r["window_idx"]))
    means = [float(r["mean_motion"]) for r in rows]
    results = []

    persistence = 0
    prev_pcount = None

    for t, row in enumerate(rows):
        w_idx = int(row["window_idx"])
        assert w_idx == t, f"Non-contiguous window_idx {w_idx} != {t}"

        mean_m = means[t]
        mov_pct = float(row["moving_pixel_percentage"])
        raw_dc = float(row["directional_consistency"])
        gated_dc = raw_dc if mov_pct >= DC_MIN_MOVING_PCT else float("nan")

        pcount = int(row["person_count"])
        pcount_delta = 0 if prev_pcount is None else (pcount - prev_pcount)
        prev_pcount = pcount

        if t < WARMUP_WINDOWS:
            # Warm-up: compute expanding median for logging only, no detection
            hist = means[: t + 1]
            mu = float(np.median(hist))
            mad = float(np.median(np.abs(np.array(hist) - mu)))
            sigma = max(1.4826 * mad, MAD_FLOOR)
            rel_ratio = mean_m / max(mu, MAD_FLOOR)
            rel_z = (mean_m - mu) / sigma
            elevated = 0
            persistence = 0
            indicator = "baseline_warmup"
        else:
            start_lb = max(0, t - BASELINE_LOOKBACK)
            hist = means[start_lb:t]  # strictly past windows only
            mu = float(np.median(hist))
            mad = float(np.median(np.abs(np.array(hist) - mu)))
            sigma = max(1.4826 * mad, MAD_FLOOR)
            rel_ratio = mean_m / max(mu, MAD_FLOOR)
            rel_z = (mean_m - mu) / sigma

            elevated = int(
                rel_ratio >= RATIO_THRESHOLD
                and rel_z >= ZSCORE_THRESHOLD
                and mov_pct >= MOVING_PCT_THRESHOLD
            )
            persistence = (persistence + 1) if elevated == 1 else 0

            if elevated == 0:
                indicator = "normal_baseline"
            elif persistence == 1:
                indicator = "initial_elevated_window"
            elif persistence == 2:
                indicator = "short_consecutive_elevation"
            else:
                indicator = classify_directional_candidate(gated_dc)

        results.append(
            {
                "scenario_id": int(row["scenario_id"]),
                "camera_view": CAMERA_VIEWS[int(row["scenario_id"])],
                "window_idx": w_idx,
                "start_frame": int(row["start_frame"]),
                "end_frame": int(row["end_frame"]),
                "start_seconds": float(row["start_seconds"]),
                "end_seconds": float(row["end_seconds"]),
                "mean_motion": mean_m,
                "p95_motion": float(row["p95_motion"]),
                "moving_pixel_percentage": mov_pct,
                "raw_directional_consistency": raw_dc,
                "gated_directional_consistency": (
                    "" if math.isnan(gated_dc) else round(gated_dc, 6)
                ),
                "person_count": pcount,
                "person_count_delta": pcount_delta,
                "bbox_spread_x": float(row["bbox_spread_x"]),
                "bbox_spread_y": float(row["bbox_spread_y"]),
                "causal_baseline_mean": mu,
                "causal_baseline_sigma": sigma,
                "rel_motion_ratio": rel_ratio,
                "rel_motion_zscore": rel_z,
                "elevated_flag": elevated,
                "persistence_count": persistence,
                "behaviour_indicator": indicator,
                "retrospective_event_type": "none",  # filled post-hoc below
            }
        )

    # Retrospective characterization (post-hoc only, separate from causal output)
    n = len(results)
    i = 0
    while i < n:
        if results[i]["elevated_flag"] == 1:
            j = i
            while j + 1 < n and results[j + 1]["elevated_flag"] == 1:
                j += 1
            run_len = j - i + 1
            if run_len == 1:
                tag = "isolated_transient_spike"
            elif run_len == 2:
                tag = "short_2step_burst"
            else:
                tag = "sustained_episode"
            for k in range(i, j + 1):
                results[k]["retrospective_event_type"] = tag
            i = j + 1
        else:
            i += 1

    return results


def compute_binary_metrics(y_true, y_pred):
    """Compute window-level TP, FP, FN, TN, Precision, Recall, Macro-F1, FPR."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_pos = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    prec_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_neg = (
        (2 * prec_neg * rec_neg / (prec_neg + rec_neg))
        if (prec_neg + rec_neg) > 0
        else 0.0
    )
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_positive": round(f1_pos, 4),
        "macro_f1": round(macro_f1, 4),
        "fpr_on_banner_absent": round(fpr, 4),
    }


def evaluate_against_weak_markers(preds, markers):
    """Evaluate event-level and window-level alignment against weak markers."""
    assert len(preds) == len(markers)
    for p, m in zip(preds, markers):
        assert (
            p["scenario_id"] == int(m["scenario_id"])
            and p["window_idx"] == int(m["window_idx"])
            and p["start_frame"] == int(m["start_frame"])
        )

    by_scen_p, by_scen_m = {}, {}
    for p, m in zip(preds, markers):
        sid = p["scenario_id"]
        by_scen_p.setdefault(sid, []).append(p)
        by_scen_m.setdefault(sid, []).append(int(m["weak_banner_label"]))

    event_level = []
    per_scenario_metrics = []

    for sid in sorted(by_scen_p):
        sp = by_scen_p[sid]
        sm = by_scen_m[sid]
        sustained_idx = [
            idx for idx, r in enumerate(sp) if r["persistence_count"] >= PERSISTENCE_SUSTAINED
        ]
        banner_idx = [idx for idx, lbl in enumerate(sm) if lbl == 1]

        detected = len(sustained_idx) > 0
        first_banner_sec = sp[banner_idx[0]]["start_seconds"] if banner_idx else None
        first_sustained_sec = (
            sp[sustained_idx[0]]["start_seconds"] if detected else None
        )
        delay_sec = (
            round(first_sustained_sec - first_banner_sec, 3)
            if (detected and first_banner_sec is not None)
            else None
        )

        # Normal-period (banner-absent) breakdown:
        # Pre-banner onset lead window = [first_banner_sec - 1.0s, first_banner_sec)
        pre_banner_end = banner_idx[0] if banner_idx else len(sp)
        normal_absent_indices = [
            idx for idx in range(pre_banner_end)
            if sp[idx]["behaviour_indicator"] != "baseline_warmup"
        ]
        lead_start_sec = (first_banner_sec - 1.0) if first_banner_sec is not None else None
        pre_banner_lead_windows = [
            sp[idx]
            for idx in normal_absent_indices
            if sp[idx]["persistence_count"] >= PERSISTENCE_SUSTAINED
            and lead_start_sec is not None
            and lead_start_sec - 1e-6 <= sp[idx]["start_seconds"] < first_banner_sec
        ]
        genuine_normal_sustained_fp = sum(
            1
            for idx in normal_absent_indices
            if sp[idx]["persistence_count"] >= PERSISTENCE_SUSTAINED
            and (
                lead_start_sec is None
                or sp[idx]["start_seconds"] < lead_start_sec - 1e-6
            )
        )
        single_fp_pre = sum(
            1 for idx in normal_absent_indices if sp[idx]["elevated_flag"] == 1
        )

        last_b_idx = (len(sm) - 1 - sm[::-1].index(1)) if banner_idx else len(sp) - 1
        post_banner_absent_windows = len(sp) - 1 - last_b_idx
        post_banner_sustained_fp = sum(
            1
            for idx in range(last_b_idx + 1, len(sp))
            if sp[idx]["persistence_count"] >= PERSISTENCE_SUSTAINED
        )

        # Dominant sustained directional indicator
        sustained_labels = [
            sp[idx]["behaviour_indicator"] for idx in sustained_idx
        ]
        dominant_dir = (
            max(set(sustained_labels), key=sustained_labels.count)
            if sustained_labels
            else "none_missed"
        )

        event_level.append(
            {
                "scenario_id": sid,
                "camera_view": CAMERA_VIEWS[sid],
                "total_windows": len(sp),
                "banner_windows": len(banner_idx),
                "sustained_windows": len(sustained_idx),
                "detected_sustained_event": detected,
                "missed_event": not detected,
                "first_banner_seconds": first_banner_sec,
                "first_sustained_seconds": first_sustained_sec,
                "detection_delay_vs_banner_sec": delay_sec,
                "pre_banner_single_elevated_fp": single_fp_pre,
                "pre_banner_onset_lead_windows": len(pre_banner_lead_windows),
                "pre_banner_onset_lead_timestamps": [
                    w["start_seconds"] for w in pre_banner_lead_windows
                ],
                "genuine_normal_sustained_fp": genuine_normal_sustained_fp,
                "post_banner_absent_windows": post_banner_absent_windows,
                "post_banner_sustained_fp": post_banner_sustained_fp,
                "max_rel_motion_ratio": round(max(r["rel_motion_ratio"] for r in sp), 3),
                "max_persistence": max(r["persistence_count"] for r in sp),
                "dominant_sustained_indicator": dominant_dir,
            }
        )

        y_pred_sust = [
            1 if r["persistence_count"] >= PERSISTENCE_SUSTAINED else 0 for r in sp
        ]
        wm = compute_binary_metrics(sm, y_pred_sust)
        wm["scenario_id"] = sid
        wm["camera_view"] = CAMERA_VIEWS[sid]
        per_scenario_metrics.append(wm)

    # Per-view evaluation grouping (non-learned baseline, not cross-validation)
    per_view_metrics = []
    for view in ["View 1 (Lawn)", "View 2 (Hallway)", "View 3 (Plaza)"]:
        vp = [p for p in preds if p["camera_view"] == view]
        vm = [
            int(m["weak_banner_label"])
            for p, m in zip(preds, markers)
            if p["camera_view"] == view
        ]
        y_pred_sust = [
            1 if r["persistence_count"] >= PERSISTENCE_SUSTAINED else 0 for r in vp
        ]
        res = compute_binary_metrics(vm, y_pred_sust)
        res["camera_view"] = view
        per_view_metrics.append(res)

    y_all_true = [int(m["weak_banner_label"]) for m in markers]
    y_all_sust = [
        1 if r["persistence_count"] >= PERSISTENCE_SUSTAINED else 0 for r in preds
    ]
    y_all_single = [r["elevated_flag"] for r in preds]

    warmup_count = sum(
        1 for p in preds if p["behaviour_indicator"] == "baseline_warmup"
    )
    elig_pairs = [
        (int(m["weak_banner_label"]), 1 if p["persistence_count"] >= PERSISTENCE_SUSTAINED else 0)
        for p, m in zip(preds, markers)
        if p["behaviour_indicator"] != "baseline_warmup" and int(m["weak_banner_label"]) == 0
    ]
    elig_fp = sum(1 for _, yp in elig_pairs if yp == 1)
    elig_denom = len(elig_pairs)

    return {
        "note": (
            "Weak-reference evaluation only. UMN banner timestamps are not "
            "independent ground truth and exhibit known lag in Scenarios 3, 5, and 8. "
            "Per-view and per-scenario groupings are fixed-parameter evaluations, not CV folds."
        ),
        "fixed_parameters": {
            "warmup_windows": WARMUP_WINDOWS,
            "baseline_lookback_windows": BASELINE_LOOKBACK,
            "mad_floor": MAD_FLOOR,
            "ratio_threshold": RATIO_THRESHOLD,
            "zscore_threshold": ZSCORE_THRESHOLD,
            "moving_pct_threshold": MOVING_PCT_THRESHOLD,
            "persistence_sustained": PERSISTENCE_SUSTAINED,
            "dc_min_moving_pct": DC_MIN_MOVING_PCT,
            "dc_collective_threshold": DC_COLLECTIVE_THRESHOLD,
            "dc_multidirectional_threshold": DC_MULTIDIR_THRESHOLD,
        },
        "overall_window_level_sustained": compute_binary_metrics(y_all_true, y_all_sust),
        "overall_window_level_single_window": compute_binary_metrics(
            y_all_true, y_all_single
        ),
        "fpr_breakdown": {
            "all_banner_absent_fp": elig_fp,
            "all_banner_absent_total": sum(1 for y in y_all_true if y == 0),
            "all_banner_absent_fpr": round(elig_fp / sum(1 for y in y_all_true if y == 0), 4),
            "warmup_windows_excluded": warmup_count,
            "eligible_post_warmup_banner_absent_total": elig_denom,
            "eligible_post_warmup_banner_absent_fpr": round(elig_fp / elig_denom, 4),
            "post_banner_absent_windows_total": sum(
                e["post_banner_absent_windows"] for e in event_level
            ),
            "post_banner_sustained_fp_total": sum(
                e["post_banner_sustained_fp"] for e in event_level
            ),
        },
        "per_view_evaluation": per_view_metrics,
        "per_scenario_evaluation": per_scenario_metrics,
        "event_level_per_scenario": event_level,
    }


def generate_plots(preds, markers):
    """Plot full timeline and per-scenario Tier 1 relative motion & persistence."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    times = [(p["start_seconds"] + p["end_seconds"]) / 2 for p in preds]
    ratios = [p["rel_motion_ratio"] for p in preds]
    pers = [p["persistence_count"] for p in preds]
    weak = [int(m["weak_banner_label"]) for m in markers]

    fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True)
    axes[0].plot(times, ratios, linewidth=1.0, label="rel_motion_ratio")
    axes[0].axhline(RATIO_THRESHOLD, color="gray", linestyle="--", linewidth=0.9, label="Ratio >= 2.0")
    axes[0].set_ylabel("Relative Motion Ratio")
    axes[0].set_title("Stage 2 Tier 1 Causal Baseline: Relative Motion & Persistence Across UMN")
    axes[0].legend(loc="upper right")

    axes[1].step(times, pers, where="mid", linewidth=1.1, color="tab:purple", label="Persistence count P_t")
    axes[1].axhline(PERSISTENCE_SUSTAINED, color="red", linestyle="--", linewidth=0.9, label="Sustained (P >= 3)")
    axes[1].set_ylabel("Consecutive Elevated Windows")
    axes[1].set_xlabel("Video Time (seconds)")
    axes[1].legend(loc="upper right")

    for ax in axes:
        for t, w in zip(times, weak):
            if w == 1:
                ax.axvspan(t - 0.25, t + 0.25, color="red", alpha=0.12)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    overview_path = PLOTS_DIR / "tier1_overview.png"
    plt.savefig(overview_path, dpi=160, bbox_inches="tight")
    plt.close()
    print("Saved plot:", overview_path)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_rows = load_csv(STAGE1_CSV)
    weak_markers = load_csv(WEAK_MARKERS_CSV)

    by_scenario = {}
    for row in raw_rows:
        by_scenario.setdefault(int(row["scenario_id"]), []).append(row)

    all_preds = []
    for sid in sorted(by_scenario):
        all_preds.extend(process_scenario(by_scenario[sid]))

    pred_csv = OUT_DIR / "umn_tier1_baseline_predictions.csv"
    with open(pred_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_preds[0].keys()))
        writer.writeheader()
        writer.writerows(all_preds)

    eval_summary = evaluate_against_weak_markers(all_preds, weak_markers)
    eval_json = OUT_DIR / "tier1_weak_reference_evaluation.json"
    with open(eval_json, "w", encoding="utf-8") as file:
        json.dump(eval_summary, file, indent=2)

    generate_plots(all_preds, weak_markers)

    print("\nSTAGE 2 EVENT-LEVEL SUMMARY (11 SCENARIOS)")
    print("=" * 105)
    print(
        f"{'Scen':>4} {'View':<16} {'Det':>4} {'BanSec':>7} {'SustSec':>7} "
        f"{'Delay':>7} {'PreLead':>7} {'GenFP':>6} {'PostBan':>7} {'Dominant Indicator'}"
    )
    for ev in eval_summary["event_level_per_scenario"]:
        det_str = "YES" if ev["detected_sustained_event"] else "MISS"
        ban_s = f"{ev['first_banner_seconds']:.2f}" if ev["first_banner_seconds"] is not None else "-"
        sus_s = f"{ev['first_sustained_seconds']:.2f}" if ev["first_sustained_seconds"] is not None else "-"
        del_s = f"{ev['detection_delay_vs_banner_sec']:+.2f}" if ev["detection_delay_vs_banner_sec"] is not None else "MISS"
        print(
            f"{ev['scenario_id']:4d} {ev['camera_view']:<16} {det_str:>4} {ban_s:>7} {sus_s:>7} "
            f"{del_s:>7} {ev['pre_banner_onset_lead_windows']:7d} {ev['genuine_normal_sustained_fp']:6d} "
            f"{ev['post_banner_absent_windows']:7d} {ev['dominant_sustained_indicator']}"
        )

    print("\nPER-VIEW WINDOW METRICS (Sustained P >= 3 vs Weak Banner; non-CV):")
    for vf in eval_summary["per_view_evaluation"]:
        print(
            f"  {vf['camera_view']:<16}: Macro-F1={vf['macro_f1']:.4f}, "
            f"Prec={vf['precision']:.4f}, Rec={vf['recall']:.4f}, FPR={vf['fpr_on_banner_absent']:.4f}"
        )

    fb = eval_summary["fpr_breakdown"]
    print(
        f"\nFPR Breakdown: All banner-absent={fb['all_banner_absent_fp']}/{fb['all_banner_absent_total']} "
        f"({fb['all_banner_absent_fpr']:.4f}) | Eligible post-warmup={fb['all_banner_absent_fp']}/{fb['eligible_post_warmup_banner_absent_total']} "
        f"({fb['eligible_post_warmup_banner_absent_fpr']:.4f}, {fb['warmup_windows_excluded']} warmup excluded, "
        f"{fb['post_banner_absent_windows_total']} post-banner kept)"
    )

    ov_s = eval_summary["overall_window_level_sustained"]
    ov_1 = eval_summary["overall_window_level_single_window"]
    print(
        f"\nOverall Window-Level: Sustained Macro-F1={ov_s['macro_f1']:.4f} (FPR={ov_s['fpr_on_banner_absent']:.4f}) "
        f"| Single-window Macro-F1={ov_1['macro_f1']:.4f} (FPR={ov_1['fpr_on_banner_absent']:.4f})"
    )
    print("Saved CSV:", pred_csv)
    print("Saved JSON:", eval_json)
    print("SUCCESS: Stage 2 Tier 1 baseline completed.")


if __name__ == "__main__":
    main()

