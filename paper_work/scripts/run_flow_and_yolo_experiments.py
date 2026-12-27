"""Run Experiments C (UMN Optical Flow threshold sweep) and D (YOLOv8n PETS confidence sweep).

Read-only with respect to all Phase 1-6 inputs; writes only to paper_work/.
"""

import csv
import json
import math
import os
import pathlib
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "paper_work" / "outputs"
FIG_DIR = ROOT / "paper_work" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "paper_work" / ".ultralytics_cfg"))

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def calc_dc(mag, ang, tau):
    mask = mag > tau
    moving_pct = float(np.mean(mask) * 100.0)
    if not np.any(mask):
        return moving_pct, 0.0
    mags = mag[mask]
    angs = ang[mask]
    mean_m = float(np.mean(mags))
    if mean_m <= 1e-8:
        return moving_pct, 0.0
    fx = float(np.mean(mags * np.cos(angs)))
    fy = float(np.mean(mags * np.sin(angs)))
    dc = math.hypot(fx, fy) / mean_m
    return moving_pct, min(max(dc, 0.0), 1.0)


def run_experiment_c():
    """Sweep MOTION_THRESHOLD across all 134 2s intervals of UMN Crowd-Activity-All.avi."""
    video_path = ROOT / "data/raw/UMN/Crowd-Activity-All.avi"
    manifest_path = ROOT / "runs/module_a/umn_scenarios/scenario_manifest.csv"
    scen_view = {
        1: "Lawn", 2: "Lawn",
        3: "Hallway", 4: "Hallway", 5: "Hallway", 6: "Hallway", 7: "Hallway", 8: "Hallway",
        9: "Plaza", 10: "Plaza", 11: "Plaza",
    }
    taus = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

    scenarios = list(csv.DictReader(open(manifest_path, encoding="utf-8")))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open UMN video: {video_path}")

    rows = []
    for sc in scenarios:
        sid = int(sc["scenario_id"])
        s_start = int(sc["start_frame"])
        s_end = int(sc["end_frame"])
        view = scen_view[sid]

        cap.set(cv2.CAP_PROP_POS_FRAMES, s_start)
        interval_idx = 0
        f_idx = s_start
        prev_gray = None
        acc = {t: {"mov": [], "dc": []} for t in taus}

        while f_idx <= s_end:
            ret, frame = cap.read()
            if not ret:
                break
            # Mask burned-in banner (y < 34, x < 175)
            frame[:34, :175] = 0
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                for t in taus:
                    mp, dc = calc_dc(mag, ang, t)
                    acc[t]["mov"].append(mp)
                    acc[t]["dc"].append(dc)
            prev_gray = gray
            f_idx += 1

            # 60-frame (2s) intervals matching Phase 4
            if len(acc[taus[0]]["mov"]) == 59:
                for t in taus:
                    mean_mp = float(np.mean(acc[t]["mov"]))
                    mean_dc = float(np.mean(acc[t]["dc"]))
                    rows.append({
                        "scenario_id": sid,
                        "camera_view": view,
                        "interval_idx": interval_idx,
                        "motion_threshold": t,
                        "moving_pixel_percentage": round(mean_mp, 4),
                        "directional_consistency": round(mean_dc, 4),
                    })
                interval_idx += 1
                acc = {t: {"mov": [], "dc": []} for t in taus}

    cap.release()
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp_c_optical_flow_threshold_sweep.csv", index=False)

    # Gate instability analysis across DC_MIN_MOVING_PCT
    gates = [0.10, 0.25, 0.50, 1.00]
    gate_rows = []
    sub_1 = df[df["motion_threshold"] == 1.0]
    for g in gates:
        gated_frac = float(np.mean(sub_1["moving_pixel_percentage"] < g))
        gate_rows.append({"dc_min_moving_pct": g, "gated_intervals": int(np.sum(sub_1["moving_pixel_percentage"] < g)), "total_intervals": len(sub_1), "gated_fraction": round(gated_frac, 4)})
    pd.DataFrame(gate_rows).to_csv(OUT_DIR / "exp_c_dc_gate_summary.csv", index=False)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for view, clr in [("Lawn", "#2563eb"), ("Hallway", "#dc2626"), ("Plaza", "#16a34a")]:
        sv = df[df["camera_view"] == view].groupby("motion_threshold")["moving_pixel_percentage"].mean()
        sd = df[df["camera_view"] == view].groupby("motion_threshold")["directional_consistency"].mean()
        axes[0].plot(sv.index, sv.values, marker="o", lw=2, color=clr, label=view)
        axes[1].plot(sd.index, sd.values, marker="s", lw=2, color=clr, label=view)

    axes[0].axvline(1.0, color="black", linestyle="--", lw=1.2, label="Baseline (1.0 px/frame)")
    axes[0].set_title("Mean Moving-Pixel % vs. Flow Threshold")
    axes[0].set_xlabel("Motion Threshold (px/frame)")
    axes[0].set_ylabel("Moving Pixels (%)")
    axes[0].legend(fontsize=8)

    axes[1].axvline(1.0, color="black", linestyle="--", lw=1.2, label="Baseline (1.0 px/frame)")
    axes[1].set_title("Mean Directional Consistency vs. Flow Threshold")
    axes[1].set_xlabel("Motion Threshold (px/frame)")
    axes[1].set_ylabel("Directional Consistency")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp_c_optical_flow_threshold_sweep.png", bbox_inches="tight")
    plt.close(fig)

    summary_by_tau = df.groupby(["camera_view", "motion_threshold"])[["moving_pixel_percentage", "directional_consistency"]].mean().round(4).reset_index().to_dict(orient="records")
    return {"total_rows": len(df), "dc_gate_at_tau_1": gate_rows, "by_view_and_tau": summary_by_tau}


def run_experiment_d():
    """Sweep YOLOv8n confidence threshold on all 795 PETS-2009 S2.L1 frames."""
    from ultralytics import YOLO

    xml_path = ROOT / "data/raw/PETS-2009/annotations/PETS2009-S2L1.xml"
    frames_dir = ROOT / "data/raw/PETS-2009/frames/S2_L1_View001"
    weights_path = ROOT / "models/person_detector_crowdhuman_yolov8n.pt"

    tree = ET.parse(xml_path)
    gt_counts = {}
    for frame_el in tree.getroot().findall(".//frame"):
        fnum = int(frame_el.attrib["number"])
        objs = frame_el.findall("./objectlist/object")
        gt_counts[fnum] = len(objs)

    frame_files = sorted(frames_dir.glob("*.jpg"))
    # Run once at lowest conf=0.10 and filter per conf threshold for exact & fast sweep!
    confs = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    model = YOLO(str(weights_path))

    per_frame_confs = []
    gt_arr = []
    for fpath in frame_files:
        # frame_0000.jpg -> 0
        fnum = int(fpath.stem.split("_")[-1])
        gt_arr.append(gt_counts[fnum])
        res = model.predict(source=str(fpath), imgsz=640, conf=0.15, classes=[0], max_det=500, verbose=False)[0]
        box_confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.array([])
        per_frame_confs.append(box_confs)

    gt_arr = np.array(gt_arr, dtype=float)
    rows = []
    for c in confs:
        pred_arr = np.array([float(np.sum(bc >= c)) for bc in per_frame_confs])
        err = pred_arr - gt_arr
        rows.append({
            "conf_threshold": c,
            "frames": len(gt_arr),
            "mean_gt_count": round(float(np.mean(gt_arr)), 4),
            "mean_pred_count": round(float(np.mean(pred_arr)), 4),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "mean_signed_error": round(float(np.mean(err)), 4),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp_d_yolo_pets_conf_sweep.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    axes[0].plot(df["conf_threshold"], df["mae"], marker="o", lw=2, label="MAE")
    axes[0].plot(df["conf_threshold"], df["rmse"], marker="s", lw=2, label="RMSE")
    axes[0].axvline(0.25, color="red", linestyle="--", lw=1.2, label="Default (0.25)")
    axes[0].set_title("PETS-2009 S2.L1 Counting Error vs. Confidence")
    axes[0].set_xlabel("YOLOv8n Confidence Threshold")
    axes[0].set_ylabel("Error (persons/frame)")
    axes[0].legend(fontsize=8)

    axes[1].plot(df["conf_threshold"], df["mean_signed_error"], marker="^", lw=2, color="#7c3aed", label="Mean Signed Error (Pred - GT)")
    axes[1].axhline(0.0, color="gray", linestyle=":", lw=1)
    axes[1].axvline(0.25, color="red", linestyle="--", lw=1.2, label="Default (0.25)")
    axes[1].set_title("PETS-2009 S2.L1 Count Bias vs. Confidence")
    axes[1].set_xlabel("YOLOv8n Confidence Threshold")
    axes[1].set_ylabel("Mean Signed Error (persons/frame)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp_d_yolo_pets_conf_sweep.png", bbox_inches="tight")
    plt.close(fig)
    return rows


if __name__ == "__main__":
    out = {
        "experiment_c": run_experiment_c(),
        "experiment_d": run_experiment_d(),
    }
    (OUT_DIR / "exp_cd_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("EXP_CD_DONE")

