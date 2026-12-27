"""Phase 6.2: HERMES Bottleneck TXT trajectory feature-extraction pipeline."""

import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
HERMES_DIR = ROOT_DIR / "data" / "raw" / "HERMES_Bottleneck"
META_PATH = HERMES_DIR / "metadata" / "2009bottleneck_metadata.json"
TXT_DIR = HERMES_DIR / "trajectories" / "2009bottleneck_trajectories_txt"
OUT_DIR = ROOT_DIR / "runs" / "module_a" / "phase6" / "hermes_trajectory_features"
PLOT_DIR = OUT_DIR / "plots"

FPS = 16.0
DT = 1.0 / FPS
SMOOTH_STEPS = 8  # 0.5 s at 16 FPS


def parse_wkt_gap(wkt: str) -> tuple[float, float]:
    """Extract exact clear bottleneck gap [gap_x_min, gap_x_max] from WKT wall holes."""
    rings_raw = re.findall(r"\(([^()]+)\)", wkt)
    holes = []
    for ring_str in rings_raw[1:]:
        pts = np.array([[float(v) for v in p.strip().split()] for p in ring_str.strip().split(",")], dtype=np.float64)
        holes.append(pts)
    holes.sort(key=lambda h: h[:, 0].mean())
    return float(holes[0][:, 0].max()), float(holes[1][:, 0].min())


def build_rois(gap_x_min: float, gap_x_max: float) -> dict:
    """Define the 4 ROI specs with non-overlapping Y-band boundaries."""
    gap_w = gap_x_max - gap_x_min
    return {
        "upstream": {"x_min": -2.0, "x_max": 3.8, "y_min": 0.5, "y_max": 4.5, "y_max_inc": True, "area_m2": 23.2},
        "throat": {"x_min": gap_x_min, "x_max": gap_x_max, "y_min": -0.5, "y_max": 0.5, "y_max_inc": False, "area_m2": gap_w * 1.0},
        "downstream_fixed": {"x_min": -2.0, "x_max": 3.8, "y_min": -4.5, "y_max": -0.5, "y_max_inc": False, "area_m2": 23.2},
        "downstream_core": {"x_min": gap_x_min, "x_max": gap_x_max, "y_min": -4.5, "y_max": -0.5, "y_max_inc": False, "area_m2": gap_w * 4.0},
    }


def compute_pedestrian_kinematics(run_name: str, arr: np.ndarray) -> pd.DataFrame:
    """Compute raw (1-frame) and 0.5s (8-frame) kinematics per pedestrian."""
    df = pd.DataFrame({
        "run_name": run_name,
        "pedestrian_id": arr[:, 0].astype(np.int64),
        "frame": arr[:, 1].astype(np.int64),
        "x_m": arr[:, 2] / 100.0,
        "y_m": arr[:, 3] / 100.0,
    })
    df["time_s"] = df["frame"] * DT
    df = df.sort_values(["pedestrian_id", "frame"], kind="mergesort").reset_index(drop=True)

    # Verify no duplicate (pedestrian_id, frame)
    if df.duplicated(subset=["pedestrian_id", "frame"]).any():
        raise ValueError(f"Duplicate (pedestrian_id, frame) found in {run_name}")

    g = df.groupby("pedestrian_id", sort=False)
    df["track_duration_s"] = (g["frame"].transform("max") - g["frame"].transform("min")) * DT

    # Raw adjacent-frame velocity (causal backward difference; NaN at track start)
    df_f = g["frame"].diff()
    if not ((df_f.isna()) | (df_f == 1)).all():
        raise ValueError(f"Non-contiguous frame step detected in {run_name}")
    df["vx_raw_m_s"] = g["x_m"].diff(1) / DT
    df["vy_raw_m_s"] = g["y_m"].diff(1) / DT
    df["speed_raw_m_s"] = np.hypot(df["vx_raw_m_s"], df["vy_raw_m_s"])

    # Causal backward-looking 0.5s (8-frame) displacement velocity (NaN for first 8 frames)
    dt_05 = SMOOTH_STEPS * DT
    df["vx_05s_m_s"] = g["x_m"].diff(SMOOTH_STEPS) / dt_05
    df["vy_05s_m_s"] = g["y_m"].diff(SMOOTH_STEPS) / dt_05
    df["speed_05s_m_s"] = np.hypot(df["vx_05s_m_s"], df["vy_05s_m_s"])

    # Non-causal centred 0.5s (8-frame) displacement velocity: (p[t+4] - p[t-4]) / 0.5
    half = SMOOTH_STEPS // 2
    df["vx_05s_centered_m_s"] = (g["x_m"].shift(-half) - g["x_m"].shift(half)) / dt_05
    df["vy_05s_centered_m_s"] = (g["y_m"].shift(-half) - g["y_m"].shift(half)) / dt_05
    df["speed_05s_centered_m_s"] = np.hypot(df["vx_05s_centered_m_s"], df["vy_05s_centered_m_s"])

    # Acceleration from causal 0.5s speed over 0.5s step (NaN where window unavailable)
    df["accel_05s_m_s2"] = g["speed_05s_m_s"].diff(SMOOTH_STEPS) / dt_05
    return df


def compute_roi_frame_features(run_name: str, kin_df: pd.DataFrame, rois: dict) -> tuple[pd.DataFrame, dict]:
    """Compute frame-level ROI occupancy, tracked-subset density, and movement stats."""
    obs_start = int(kin_df["frame"].min())
    obs_end = int(kin_df["frame"].max())
    all_frames = np.arange(obs_start, obs_end + 1, dtype=np.int64)
    total_obs_frames = len(all_frames)

    frame_total_tracked = kin_df.groupby("frame")["pedestrian_id"].nunique().reindex(all_frames, fill_value=0)

    roi_rows = []
    roi_summaries = {}

    for roi_name, spec in rois.items():
        y_upper = (kin_df["y_m"] <= spec["y_max"]) if spec["y_max_inc"] else (kin_df["y_m"] < spec["y_max"])
        in_roi = (
            (kin_df["x_m"] >= spec["x_min"])
            & (kin_df["x_m"] <= spec["x_max"])
            & (kin_df["y_m"] >= spec["y_min"])
            & y_upper
        )
        sub = kin_df.loc[in_roi]
        area = spec["area_m2"]

        # Group by frame
        grp = sub.groupby("frame")
        counts_series = grp["pedestrian_id"].nunique().reindex(all_frames, fill_value=0)

        # Verify ROI count never exceeds total tracked pedestrians in frame
        if (counts_series > frame_total_tracked).any():
            raise ValueError(f"ROI count exceeded total tracked pedestrians in {run_name}/{roi_name}")

        # Precompute stats per active frame
        agg = grp.agg(
            mean_speed_05s=("speed_05s_m_s", "mean"),
            median_speed_05s=("speed_05s_m_s", "median"),
            p95_speed_05s=("speed_05s_m_s", lambda s: float(np.nanpercentile(s.dropna(), 95)) if s.notna().any() else np.nan),
            std_speed_05s=("speed_05s_m_s", lambda s: float(s.std(ddof=0)) if s.notna().any() else np.nan),
            std_vx_05s=("vx_05s_m_s", lambda s: float(s.std(ddof=0)) if s.notna().any() else np.nan),
            std_vy_05s=("vy_05s_m_s", lambda s: float(s.std(ddof=0)) if s.notna().any() else np.nan),
            mean_speed_raw=("speed_raw_m_s", "mean"),
            std_speed_raw=("speed_raw_m_s", lambda s: float(s.std(ddof=0)) if s.notna().any() else np.nan),
            mean_speed_05s_centered=("speed_05s_centered_m_s", "mean"),
            median_speed_05s_centered=("speed_05s_centered_m_s", "median"),
            p95_speed_05s_centered=("speed_05s_centered_m_s", lambda s: float(np.nanpercentile(s.dropna(), 95)) if s.notna().any() else np.nan),
            std_speed_05s_centered=("speed_05s_centered_m_s", lambda s: float(s.std(ddof=0)) if s.notna().any() else np.nan),
        ).reindex(all_frames)

        df_roi = pd.DataFrame({
            "run_name": run_name,
            "roi_name": roi_name,
            "frame": all_frames,
            "time_s": all_frames * DT,
            "tracked_count": counts_series.values,
            "roi_area_m2": area,
            "tracked_subset_density_p_m2": counts_series.values / area,
            "mean_speed_05s_m_s": agg["mean_speed_05s"].values,
            "median_speed_05s_m_s": agg["median_speed_05s"].values,
            "p95_speed_05s_m_s": agg["p95_speed_05s"].values,
            "std_speed_05s_m_s": agg["std_speed_05s"].values,
            "std_vx_05s_m_s": agg["std_vx_05s"].values,
            "std_vy_05s_m_s": agg["std_vy_05s"].values,
            "mean_speed_raw_m_s": agg["mean_speed_raw"].values,
            "std_speed_raw_m_s": agg["std_speed_raw"].values,
            "mean_speed_05s_centered_m_s": agg["mean_speed_05s_centered"].values,
            "median_speed_05s_centered_m_s": agg["median_speed_05s_centered"].values,
            "p95_speed_05s_centered_m_s": agg["p95_speed_05s_centered"].values,
            "std_speed_05s_centered_m_s": agg["std_speed_05s_centered"].values,
        })
        roi_rows.append(df_roi)

        c_all = counts_series.values.astype(np.float64)
        c_act = c_all[c_all > 0]
        roi_summaries[roi_name] = {
            "roi_area_m2": round(area, 4),
            "obs_start_frame": obs_start,
            "obs_end_frame": obs_end,
            "total_observed_frames": total_obs_frames,
            "active_frame_count": int(len(c_act)),
            "unique_tracked_pedestrians": int(sub["pedestrian_id"].nunique()),
            "mean_occupancy_all_frames": round(float(c_all.mean()), 3),
            "median_occupancy_all_frames": round(float(np.median(c_all)), 3),
            "p95_occupancy_all_frames": round(float(np.percentile(c_all, 95)), 3),
            "max_occupancy": int(c_all.max()),
            "mean_occupancy_active_frames": round(float(c_act.mean()) if len(c_act) else 0.0, 3),
            "mean_tracked_subset_density_all_frames_p_m2": round(float(c_all.mean() / area), 4),
            "mean_tracked_subset_density_active_frames_p_m2": round(float((c_act.mean() if len(c_act) else 0.0) / area), 4),
            "max_tracked_subset_density_p_m2": round(float(c_all.max() / area), 4),
        }

    return pd.concat(roi_rows, ignore_index=True), roi_summaries


def compute_crossing_events(run_name: str, kin_df: pd.DataFrame, b_exit_m: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Detect first +Y to -Y crossing per pedestrian at Y=0.0m and Y=-0.5m, plus 1s flow."""
    obs_start = int(kin_df["frame"].min())
    obs_end = int(kin_df["frame"].max())
    sec_start = int(np.floor(obs_start * DT))
    sec_end = int(np.floor(obs_end * DT))
    sec_bins = np.arange(sec_start, sec_end + 1, dtype=np.int64)

    events = []
    flow_dfs = []
    flow_summary = {}

    grouped = list(kin_df.groupby("pedestrian_id", sort=False))

    for y_line in [0.0, -0.5]:
        line_events = []
        for pid, pdf in grouped:
            ys = pdf["y_m"].values
            frs = pdf["frame"].values
            cross_idx = np.where((ys[:-1] > y_line) & (ys[1:] <= y_line))[0]
            if len(cross_idx) > 0:
                i = int(cross_idx[0])
                alpha = float((ys[i] - y_line) / (ys[i] - ys[i + 1]))
                interp_frame = float(frs[i] + alpha)
                interp_time_s = interp_frame * DT
                line_events.append({
                    "run_name": run_name,
                    "crossing_line_y_m": y_line,
                    "pedestrian_id": int(pid),
                    "interp_frame": round(interp_frame, 4),
                    "interp_time_s": round(interp_time_s, 4),
                })

        ev_df = pd.DataFrame(line_events)
        if ev_df["pedestrian_id"].nunique() != len(ev_df):
            raise ValueError(f"Duplicate crossing event in {run_name} at Y={y_line}")
        events.append(ev_df)

        sec_idx = np.floor(ev_df["interp_time_s"].values).astype(np.int64)
        counts = pd.Series(sec_idx).value_counts().reindex(sec_bins, fill_value=0).sort_index()
        f_df = pd.DataFrame({
            "run_name": run_name,
            "crossing_line_y_m": y_line,
            "time_bin_s": counts.index.values,
            "crossing_count": counts.values,
            "flow_rate_tracked_p_s": counts.values.astype(np.float64),
            "width_normalized_flow_tracked_p_s_m": counts.values.astype(np.float64) / b_exit_m,
        })
        flow_dfs.append(f_df)

        active_f = f_df[f_df["crossing_count"] > 0]
        # Continuous elapsed observation duration matching interpolated crossing interval [t_start, t_end]
        obs_dur_s = (obs_end - obs_start) * DT
        full_win_flow = float(len(ev_df) / obs_dur_s)
        flow_summary[f"y_{y_line:.1f}"] = {
            "total_crossings_tracked": int(len(ev_df)),
            "obs_duration_s": round(float(obs_dur_s), 4),
            "mean_flow_active_1s_p_s": round(float(active_f["flow_rate_tracked_p_s"].mean()) if len(active_f) else 0.0, 4),
            "full_window_flow_p_s": round(full_win_flow, 4),
            "width_normalized_full_window_flow_p_s_m": round(float(full_win_flow / b_exit_m), 4),
            "peak_1s_flow_p_s": int(f_df["crossing_count"].max()),
            "mean_width_norm_flow_active_1s_p_s_m": round(float(active_f["width_normalized_flow_tracked_p_s_m"].mean()) if len(active_f) else 0.0, 4),
        }

    return pd.concat(events, ignore_index=True), pd.concat(flow_dfs, ignore_index=True), flow_summary


def generate_plots(kin_all: pd.DataFrame, roi_all: pd.DataFrame, flow_all: pd.DataFrame, summary: dict):
    """Generate all 6 required diagnostic plots."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    runs = list(summary.keys())

    # 1. Speed distributions (0.5s vs raw)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for r in runs:
        sub = kin_all[kin_all["run_name"] == r]
        s05 = sub["speed_05s_m_s"].dropna().values
        sraw = sub["speed_raw_m_s"].dropna().values
        axes[0].hist(s05, bins=50, range=(0, 3.0), density=True, histtype="step", linewidth=1.5, label=r)
        axes[1].hist(sraw, bins=50, range=(0, 3.0), density=True, histtype="step", linewidth=1.5, label=r)
    axes[0].set_title("0.5s Smoothed Speed Distribution (m/s)")
    axes[1].set_title("Raw 1-Frame Speed Distribution (m/s)")
    for ax in axes:
        ax.set_xlabel("Speed (m/s)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "speed_distributions_all_runs.png", dpi=150)
    plt.close(fig)

    # 2. ROI occupancy over time & 3. Tracked-subset density over time & 4. Mean speed over time
    for metric, fname, ylabel, title in [
        ("tracked_count", "roi_occupancy_over_time.png", "Tracked Pedestrians", "ROI Tracked Occupancy Over Time"),
        ("tracked_subset_density_p_m2", "tracked_density_over_time.png", "Tracked-Subset Density (p/m²)", "ROI Tracked-Subset Density Over Time"),
        ("mean_speed_05s_m_s", "mean_speed_over_time_by_roi.png", "Mean 0.5s Speed (m/s)", "ROI Mean 0.5s Speed Over Time"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=False)
        for ax, roi in zip(axes.flat, ["upstream", "throat", "downstream_fixed", "downstream_core"]):
            for r in runs:
                sub = roi_all[(roi_all["run_name"] == r) & (roi_all["roi_name"] == roi)]
                t_rel = sub["time_s"].values - sub["time_s"].values[0]
                ax.plot(t_rel, sub[metric].values, linewidth=1.1, label=r)
            ax.set_title(f"ROI: {roi}")
            ax.set_xlabel("Elapsed Time in TXT Window (s)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5)
        fig.suptitle(title, fontsize=13)
        fig.tight_layout()
        fig.savefig(PLOT_DIR / fname, dpi=150)
        plt.close(fig)

    # 5. Bottleneck flow comparison across 5 widths (primary: full-window, secondary: active-1s)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    widths = [summary[r]["b_exit_m"] for r in runs]
    for y_line, color in [(0.0, "#1f77b4"), (-0.5, "#ff7f0e")]:
        key = f"y_{y_line:.1f}"
        f_full = [summary[r]["flow"][key]["full_window_flow_p_s"] for r in runs]
        j_full = [summary[r]["flow"][key]["width_normalized_full_window_flow_p_s_m"] for r in runs]
        f_act = [summary[r]["flow"][key]["mean_flow_active_1s_p_s"] for r in runs]
        j_act = [summary[r]["flow"][key]["mean_width_norm_flow_active_1s_p_s_m"] for r in runs]
        axes[0].plot(widths, f_full, "o-", color=color, linewidth=1.8, label=f"Full-window Y={y_line:.1f}m")
        axes[0].plot(widths, f_act, "s--", color=color, linewidth=1.1, alpha=0.65, label=f"Active-1s Y={y_line:.1f}m")
        axes[1].plot(widths, j_full, "o-", color=color, linewidth=1.8, label=f"Full-window Y={y_line:.1f}m")
        axes[1].plot(widths, j_act, "s--", color=color, linewidth=1.1, alpha=0.65, label=f"Active-1s Y={y_line:.1f}m")
    axes[0].set_title("Tracked Flow Rate vs. Bottleneck Width")
    axes[0].set_xlabel("Bottleneck Width b_Exit (m)")
    axes[0].set_ylabel("Flow Rate (ped/s)")
    axes[1].set_title("Width-Normalized Tracked Flow vs. Width")
    axes[1].set_xlabel("Bottleneck Width b_Exit (m)")
    axes[1].set_ylabel("Specific Flow J (ped/s/m)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "bottleneck_flow_comparison.png", dpi=150)
    plt.close(fig)

    # 6. Downstream fixed-footprint vs downstream-core density comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(runs))
    w = 0.35
    fixed_mean = [summary[r]["rois"]["downstream_fixed"]["mean_tracked_subset_density_active_frames_p_m2"] for r in runs]
    core_mean = [summary[r]["rois"]["downstream_core"]["mean_tracked_subset_density_active_frames_p_m2"] for r in runs]
    ax.bar(x - w / 2, fixed_mean, width=w, label="Downstream Fixed (23.2 m²)")
    ax.bar(x + w / 2, core_mean, width=w, label="Downstream Core (4.0 × b_Exit m²)")
    ax.set_xticks(x)
    ax.set_xticklabels(runs)
    ax.set_ylabel("Mean Active-Frame Tracked Density (p/m²)")
    ax.set_title("Downstream Fixed-Footprint vs. Downstream-Core Tracked-Subset Density")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "downstream_fixed_vs_core_density.png", dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    kin_list, roi_list, ev_list, flow_list = [], [], [], []
    summary = {}

    for run_meta in meta["experiment"]["run"]:
        r = run_meta["run_name"]
        b_exit_m = float(run_meta["parameter"]["b_Exit [m]"])
        gap_x_min, gap_x_max = parse_wkt_gap(run_meta["wkt_geometry"])
        rois = build_rois(gap_x_min, gap_x_max)

        arr = np.loadtxt(TXT_DIR / f"{r}.txt")
        kin_df = compute_pedestrian_kinematics(r, arr)
        roi_df, roi_sum = compute_roi_frame_features(r, kin_df, rois)
        ev_df, flow_df, flow_sum = compute_crossing_events(r, kin_df, b_exit_m)

        kin_list.append(kin_df)
        roi_list.append(roi_df)
        ev_list.append(ev_df)
        flow_list.append(flow_df)

        summary[r] = {
            "b_exit_m": b_exit_m,
            "gap_x_min_m": gap_x_min,
            "gap_x_max_m": gap_x_max,
            "obs_start_frame": int(kin_df["frame"].min()),
            "obs_end_frame": int(kin_df["frame"].max()),
            "obs_duration_s": round(float((kin_df["frame"].max() - kin_df["frame"].min()) * DT), 4),
            "unique_tracked_pedestrians": int(kin_df["pedestrian_id"].nunique()),
            "mean_speed_05s_m_s": round(float(kin_df["speed_05s_m_s"].mean()), 4),
            "mean_speed_05s_centered_m_s": round(float(kin_df["speed_05s_centered_m_s"].mean()), 4),
            "mean_speed_raw_m_s": round(float(kin_df["speed_raw_m_s"].mean()), 4),
            "per_pedestrian_mean_speed_05s_m_s": round(float(kin_df.groupby("pedestrian_id")["speed_05s_m_s"].mean().mean()), 4),
            "per_pedestrian_mean_speed_05s_centered_m_s": round(float(kin_df.groupby("pedestrian_id")["speed_05s_centered_m_s"].mean().mean()), 4),
            "rois": roi_sum,
            "flow": flow_sum,
        }
        print(f"Processed {r}: frames [{summary[r]['obs_start_frame']}, {summary[r]['obs_end_frame']}], peds={summary[r]['unique_tracked_pedestrians']}")

    kin_all = pd.concat(kin_list, ignore_index=True)
    roi_all = pd.concat(roi_list, ignore_index=True)
    ev_all = pd.concat(ev_list, ignore_index=True)
    flow_all = pd.concat(flow_list, ignore_index=True)

    # Validation checks on finite numeric columns
    for col in ["x_m", "y_m", "time_s", "track_duration_s"]:
        assert np.isfinite(kin_all[col].values).all(), f"Non-finite values in {col}"
    assert np.isfinite(roi_all["tracked_subset_density_p_m2"].values).all()

    kin_all.to_csv(OUT_DIR / "pedestrian_kinematics.csv", index=False)
    roi_all.to_csv(OUT_DIR / "frame_level_roi_features.csv", index=False)
    ev_all.to_csv(OUT_DIR / "bottleneck_crossing_events.csv", index=False)
    flow_all.to_csv(OUT_DIR / "flow_rate_1s.csv", index=False)

    with open(OUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    generate_plots(kin_all, roi_all, flow_all, summary)
    print("\nSaved all outputs to:", OUT_DIR)


if __name__ == "__main__":
    main()

