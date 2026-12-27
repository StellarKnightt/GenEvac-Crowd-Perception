"""
run_stage5_qualitative.py — Stage 5: Qualitative Inference & Cross-Dataset Feasibility Audit
=============================================================================================
GenEvac Module A | Phase 5 Completion

Scope (read-only w.r.t. all Stages 1-4 artifacts):
  1. Feature extraction from two unlabelled sample videos with approved spatial
     preprocessing (4:3 centre crop → 320×240 INTER_AREA → banner mask), flow
     normalisation (×25/30 for people-1.mp4, ×1 for people-mall.mp4), consistent
     window sizes (12 frames / 0.480 s for 25 FPS; 15 frames / 0.500 s for 30 FPS).
  2. Stage 2 causal temporal baseline applied to extracted features using exact
     parameters from temporal_baseline.py (no threshold changes).
  3. Approach B checkpoint inventory across all 14 saved LOSO+LOVO checkpoints.
  4. Approach B exploratory inference across all 11 LOSO checkpoints (no cherry-picking;
     distribution over checkpoints reported for every sample sequence).
  5. UCSD feasibility audit (read-only semantic analysis; no cross-dataset evaluation).
  6. Summary JSON, timeline plots, and status update.

Constraints:
  - No retraining, no threshold tuning, no modification of Stages 1-4 files.
  - No cherry-picking Approach B checkpoints.
  - No unsupported performance claims for unlabelled sample videos.
  - UCSD anomalies must NOT be equated with stampede / panic / emergency.
  - All outputs written exclusively to runs/module_a/temporal_analysis/stage5_qualitative/.

Preprocessing corrections (approved):
  Correction 1 — Aspect ratio:
    people-1.mp4   : 1920×1080 → centre 4:3 crop [:, 240:1680] (1440×1080) → 320×240
    people-mall.mp4: 1680×720  → centre 4:3 crop [:, 360:1320] (960×720)   → 320×240
    After resize: apply BANNER_BOX=(0,0,175,34) zero-fill mask.
  Correction 2 — Optical-flow frame-rate normalisation:
    people-1.mp4 (25 FPS): multiply flow vectors by 25.0/30.0 BEFORE cartToPolar /
      magnitude / threshold / DC calculation.
    people-mall.mp4 (30 FPS): no correction needed.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
MODULE_TA = Path(__file__).resolve().parent

SAMPLE_VIDEOS = {
    "people-1": ROOT / "data/raw/sample_videos/people-1.mp4",
    "people-mall": ROOT / "data/raw/sample_videos/people-mall.mp4",
}
YOLO_WEIGHTS = ROOT / "models/person_detector_crowdhuman_yolov8n.pt"
UCSD_ROOT = ROOT / "data/raw/UCSD_Anomaly_Dataset.v1p2"

OUT_DIR = ROOT / "runs/module_a/temporal_analysis/stage5_qualitative"

APPROACH_B_DIR = ROOT / "runs/module_a/temporal_analysis/approach_b_cnn_flow_lstm"

# Bring TA module onto path so we can import helpers without modifying them
sys.path.insert(0, str(MODULE_TA))
from inspect_umn_overlay import BANNER_BOX, mask_banner  # noqa: E402
from train_cnn_flow_lstm import FrozenCnnFlowLstm  # noqa: E402

# ---------------------------------------------------------------------------
# Constants matching Stages 1-4 exactly
# ---------------------------------------------------------------------------
# Stage 2 parameters (from temporal_baseline.py — not modified)
WARMUP_WINDOWS    = 4
BASELINE_LOOKBACK = 20
MAD_FLOOR         = 0.015
RATIO_THRESHOLD   = 2.0
ZSCORE_THRESHOLD  = 3.0
MOVING_PCT_THRESHOLD  = 1.0
PERSISTENCE_SUSTAINED = 3
DC_MIN_MOVING_PCT     = 0.50
DC_COLLECTIVE_THRESHOLD  = 0.70
DC_MULTIDIR_THRESHOLD    = 0.45

# Stage 1 / Approach B constants
MOTION_THRESHOLD  = 1.0  # px/frame (same as Stage 1)
SEQ_LEN           = 8    # Approach B sequence length
THRESHOLD         = 0.5  # Fixed Approach B classification threshold
DC_MIN_MOV_PCT    = 0.50 # Gating threshold for dc_valid

# Reference FPS for flow normalisation
UMN_FPS = 30.0

# Video-specific window sizes
VIDEO_CONFIG = {
    "people-1":    {"native_fps": 25.0, "window_frames": 12, "window_dur": 0.480,
                    "crop": (240, 1680), "flow_scale": 25.0 / 30.0},
    "people-mall": {"native_fps": 30.0, "window_frames": 15, "window_dur": 0.500,
                    "crop": (360, 1320), "flow_scale": 1.0},
}

# ---------------------------------------------------------------------------
# Model builders (frozen — same as Stage 1)
# ---------------------------------------------------------------------------
def build_frozen_resnet18():
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, weights.transforms()


def extract_cnn_feature(cnn_model, preprocess, frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = preprocess(Image.fromarray(rgb)).unsqueeze(0).cuda()
    with torch.no_grad():
        feat = cnn_model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
    return feat


def extract_yolo_features(yolo_model, frame_bgr):
    results = yolo_model.predict(
        source=frame_bgr, imgsz=640, conf=0.25, classes=[0],
        device=0, verbose=False,
    )
    boxes = results[0].boxes
    h, w = frame_bgr.shape[:2]
    if boxes is None or len(boxes) == 0:
        return 0, 0.0, 0.0, 0.0
    xyxy = boxes.xyxy.cpu().numpy()
    cx = ((xyxy[:, 0] + xyxy[:, 2]) * 0.5) / w
    cy = ((xyxy[:, 1] + xyxy[:, 3]) * 0.5) / h
    areas = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])) / (w * h)
    return int(len(xyxy)), float(np.mean(areas)), float(np.std(cx)), float(np.std(cy))

# ---------------------------------------------------------------------------
# Spatial preprocessing helpers
# ---------------------------------------------------------------------------
def centre_crop_43(frame_bgr, crop_x):
    """Crop 4:3 from a 16:9 frame, then resize to 320×240."""
    x1, x2 = crop_x
    cropped = frame_bgr[:, x1:x2]          # (H, x2-x1, 3)
    resized = cv2.resize(cropped, (320, 240), interpolation=cv2.INTER_AREA)
    return resized


def preprocess_frame(frame_bgr, crop_x):
    """Full spatial preprocessing pipeline for sample videos."""
    r = centre_crop_43(frame_bgr, crop_x)
    r = mask_banner(r, BANNER_BOX)
    return r

# ---------------------------------------------------------------------------
# Optical-flow helpers (matching Stage 1 Farneback params exactly)
# ---------------------------------------------------------------------------
def calc_flow_raw(prev_bgr, curr_bgr):
    """Return raw (fx, fy) Farneback flow arrays (no scale applied yet)."""
    pg = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    cg = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(pg, cg, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    return flow[..., 0], flow[..., 1]   # fx, fy


def calc_directional_consistency(magnitude, angle, threshold=MOTION_THRESHOLD):
    mask = magnitude > threshold
    if not np.any(mask):
        return 0.0
    mags = magnitude[mask]
    angs = angle[mask]
    mean_mag = float(np.mean(mags))
    if mean_mag <= 1e-8:
        return 0.0
    fx = float(np.mean(mags * np.cos(angs)))
    fy = float(np.mean(mags * np.sin(angs)))
    return float(np.clip(np.hypot(fx, fy) / mean_mag, 0.0, 1.0))

# ---------------------------------------------------------------------------
# Feature extraction for one sample video
# ---------------------------------------------------------------------------
def extract_sample_video_features(
    video_name: str,
    yolo_model,
    cnn_model,
    preprocess,
) -> list[dict]:
    """
    Extract 0.5s-equivalent temporal features from a sample video.

    Returns a list of window-level feature dicts with the same column schema
    as umn_05s_features.csv (plus video_name and flow_scale columns).
    """
    cfg = VIDEO_CONFIG[video_name]
    video_path = SAMPLE_VIDEOS[video_name]
    crop_x     = cfg["crop"]
    win_frames = cfg["window_frames"]
    flow_scale = cfg["flow_scale"]
    native_fps = cfg["native_fps"]
    win_dur    = cfg["window_dur"]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    num_windows  = (total_frames - 1) // win_frames  # -1: first frame is "prev"
    print(f"  {video_name}: total_frames={total_frames}, win_frames={win_frames}, "
          f"num_windows={num_windows}, flow_scale={flow_scale:.6f}")

    # Read first frame as "prev"
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, prev_raw = cap.read()
    if not ok:
        raise RuntimeError(f"Cannot read first frame of {video_path}")
    prev_masked = preprocess_frame(prev_raw, crop_x)

    rows = []
    prev_mean_motion = None
    prev_delta = 0.0

    for w_idx in range(num_windows):
        mags, movs, dcs = [], [], []
        mid_offset = win_frames // 2
        mid_masked = None

        for step in range(win_frames):
            ok, curr_raw = cap.read()
            if not ok:
                # Partial trailing window — drop
                break
            curr_masked = preprocess_frame(curr_raw, crop_x)
            if step == mid_offset:
                mid_masked = curr_masked

            # Raw flow vectors, then apply frame-rate scale correction
            fx, fy = calc_flow_raw(prev_masked, curr_masked)
            fx_s = fx * flow_scale
            fy_s = fy * flow_scale

            mag, ang = cv2.cartToPolar(fx_s, fy_s)
            mags.append(float(np.mean(mag)))
            movs.append(float(np.count_nonzero(mag > MOTION_THRESHOLD) / mag.size * 100.0))
            dcs.append(calc_directional_consistency(mag, ang, MOTION_THRESHOLD))
            prev_masked = curr_masked
        else:
            # Only append if the window completed cleanly
            if mid_masked is None:
                # Edge case: very short video — use last frame
                mid_masked = prev_masked

            mean_m  = float(np.mean(mags))
            delta_m = 0.0 if prev_mean_motion is None else (mean_m - prev_mean_motion)
            accel_m = 0.0 if prev_mean_motion is None else (delta_m - prev_delta)
            prev_mean_motion = mean_m
            prev_delta = delta_m

            w_start_frame = 1 + w_idx * win_frames
            w_end_frame   = w_start_frame + win_frames - 1
            mid_frame     = w_start_frame + mid_offset

            p_count, bbox_area, spread_x, spread_y = extract_yolo_features(
                yolo_model, mid_masked
            )
            cnn_vec = extract_cnn_feature(cnn_model, preprocess, mid_masked)

            rows.append({
                "video_name":               video_name,
                "window_idx":               w_idx,
                "start_frame":              w_start_frame,
                "end_frame":                w_end_frame,
                "midpoint_frame":           mid_frame,
                "start_seconds":            round(w_start_frame / native_fps, 3),
                "end_seconds":              round(w_end_frame   / native_fps, 3),
                "duration_seconds":         round(win_dur, 3),
                "window_frames":            win_frames,
                "flow_scale_applied":       round(flow_scale, 6),
                "mean_motion":              mean_m,
                "mean_motion_delta":        delta_m,
                "mean_motion_accel":        accel_m,
                "moving_pixel_percentage":  float(np.mean(movs)),
                "directional_consistency":  float(np.mean(dcs)),
                "person_count":             p_count,
                "mean_bbox_area_ratio":     bbox_area,
                "bbox_spread_x":            spread_x,
                "bbox_spread_y":            spread_y,
                # CNN stored separately — keep as list to save to .npy later
                "_cnn_vec":                 cnn_vec,
            })
            continue

        # We hit a 'break' (partial window) — stop
        print(f"  {video_name}: partial window {w_idx} at step {step} — stopping.")
        break

    cap.release()
    print(f"  {video_name}: extracted {len(rows)} complete windows.")
    return rows


# ---------------------------------------------------------------------------
# Stage 2 causal baseline on sample video features
# ---------------------------------------------------------------------------
def classify_directional_candidate_s2(gated_dc):
    if gated_dc is None or math.isnan(gated_dc):
        return "sustained_elevated_mixed_candidate"
    if gated_dc >= DC_COLLECTIVE_THRESHOLD:
        return "sustained_elevated_collective_candidate"
    if gated_dc <= DC_MULTIDIR_THRESHOLD:
        return "sustained_elevated_multidirectional_candidate"
    return "sustained_elevated_mixed_candidate"


def run_stage2_baseline_on_video(video_rows: list[dict]) -> list[dict]:
    """
    Apply Stage 2 causal rolling baseline exactly as in temporal_baseline.py.
    No labels available — produces observational output only.
    """
    rows = sorted(video_rows, key=lambda r: r["window_idx"])
    means = [r["mean_motion"] for r in rows]
    results = []
    persistence = 0
    prev_pcount = None

    for t, row in enumerate(rows):
        mean_m  = means[t]
        mov_pct = float(row["moving_pixel_percentage"])
        raw_dc  = float(row["directional_consistency"])
        gated_dc = raw_dc if mov_pct >= DC_MIN_MOVING_PCT else float("nan")

        pcount = int(row["person_count"])
        pcount_delta = 0 if prev_pcount is None else (pcount - prev_pcount)
        prev_pcount = pcount

        if t < WARMUP_WINDOWS:
            hist = means[:t + 1]
            mu    = float(np.median(hist))
            mad   = float(np.median(np.abs(np.array(hist) - mu)))
            sigma = max(1.4826 * mad, MAD_FLOOR)
            rel_ratio = mean_m / max(mu, MAD_FLOOR)
            rel_z     = (mean_m - mu) / sigma
            elevated  = 0
            persistence = 0
            indicator = "baseline_warmup"
        else:
            start_lb = max(0, t - BASELINE_LOOKBACK)
            hist = means[start_lb:t]
            mu    = float(np.median(hist))
            mad   = float(np.median(np.abs(np.array(hist) - mu)))
            sigma = max(1.4826 * mad, MAD_FLOOR)
            rel_ratio = mean_m / max(mu, MAD_FLOOR)
            rel_z     = (mean_m - mu) / sigma

            elevated = int(
                rel_ratio >= RATIO_THRESHOLD
                and rel_z   >= ZSCORE_THRESHOLD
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
                indicator = classify_directional_candidate_s2(gated_dc)

        results.append({
            "video_name":               row["video_name"],
            "window_idx":               t,
            "start_frame":              row["start_frame"],
            "end_frame":                row["end_frame"],
            "start_seconds":            row["start_seconds"],
            "end_seconds":              row["end_seconds"],
            "duration_seconds":         row["duration_seconds"],
            "mean_motion":              mean_m,
            "moving_pixel_percentage":  mov_pct,
            "raw_directional_consistency": raw_dc,
            "gated_directional_consistency": (
                "" if math.isnan(gated_dc) else round(gated_dc, 6)
            ),
            "person_count":             pcount,
            "person_count_delta":       pcount_delta,
            "causal_baseline_mean":     mu,
            "causal_baseline_sigma":    sigma,
            "rel_motion_ratio":         rel_ratio,
            "rel_motion_zscore":        rel_z,
            "elevated_flag":            elevated,
            "persistence_count":        persistence,
            "behaviour_indicator":      indicator,
            # Observational note — no reference labels available
            "note_no_labels":           "unlabelled sample video — observational only",
        })

    return results


# ---------------------------------------------------------------------------
# Approach B checkpoint inventory
# ---------------------------------------------------------------------------
def build_checkpoint_inventory() -> list[dict]:
    """
    Load all 14 training_log.json files from approach_b_cnn_flow_lstm.
    Records fold name, fold type, train/val/test scenario_ids, and
    whether the checkpoint file exists.
    """
    inventory = []
    fold_types = {
        "lovo": ["fold_1", "fold_2", "fold_3"],
        "loso": [f"scenario_{i:02d}" for i in range(1, 12)],
    }
    for fold_type, fold_names in fold_types.items():
        for fold_name in fold_names:
            fold_dir = APPROACH_B_DIR / fold_type / fold_name
            log_path  = fold_dir / "training_log.json"
            ckpt_path = fold_dir / "best_model.pt"
            scaler_path = fold_dir / "scalers.npz"
            metrics_path = fold_dir / "metrics.json"

            entry = {
                "fold_type":      fold_type,
                "fold_name":      fold_name,
                "fold_dir":       str(fold_dir),
                "checkpoint_exists": ckpt_path.exists(),
                "scalers_exists":    scaler_path.exists(),
                "metrics_exists":    metrics_path.exists(),
                "log_exists":        log_path.exists(),
                "train_scenarios":   None,
                "val_scenarios":     None,
                "test_scenarios":    None,
                "best_val_loss":     None,
                "best_epoch":        None,
                "total_epochs_run":  None,
            }

            if log_path.exists():
                try:
                    with open(log_path, "r", encoding="utf-8") as fh:
                        log = json.load(fh)
                    entry["train_scenarios"] = log.get("train_scenarios")
                    entry["val_scenarios"]   = log.get("val_scenarios")
                    entry["test_scenarios"]  = log.get("test_scenarios")
                    entry["best_val_loss"]   = log.get("best_val_loss")
                    entry["best_epoch"]      = log.get("best_epoch")
                    entry["total_epochs_run"] = log.get("total_epochs_run")
                except Exception as exc:
                    entry["log_parse_error"] = str(exc)

            inventory.append(entry)

    return inventory


# ---------------------------------------------------------------------------
# Approach B exploratory inference on sample videos
# ---------------------------------------------------------------------------
def run_approach_b_inference(
    all_video_rows: dict[str, list[dict]],
    inventory: list[dict],
) -> list[dict]:
    """
    Run Approach B exploratory inference on 8-step sequences from sample videos
    across all 11 LOSO checkpoints. No cherry-picking.

    For each video, build as many non-overlapping 8-step sequences as possible,
    then run inference with each of the 11 LOSO checkpoints independently.
    Returns a flat list of per-sequence × per-checkpoint records.
    """
    # Only LOSO checkpoints (LOVO had FPR=0.82, excluded from exploratory inference)
    loso_entries = [e for e in inventory if e["fold_type"] == "loso"]

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for Approach B inference.")

    results = []

    for video_name, rows in all_video_rows.items():
        rows_sorted = sorted(rows, key=lambda r: r["window_idx"])
        n_windows   = len(rows_sorted)

        # Build sliding-window 8-step sequences (stride=1, matching UMN sequence_manifest.csv)
        sequences = []
        for start in range(0, n_windows - SEQ_LEN + 1):
            end = start + SEQ_LEN  # exclusive
            seq_rows = rows_sorted[start:end]
            if len(seq_rows) == SEQ_LEN:
                sequences.append({
                    "video_name":        video_name,
                    "seq_start_win_idx": seq_rows[0]["window_idx"],
                    "seq_end_win_idx":   seq_rows[-1]["window_idx"],
                    "seq_start_seconds": seq_rows[0]["start_seconds"],
                    "seq_end_seconds":   seq_rows[-1]["end_seconds"],
                    "rows":              seq_rows,
                })

        print(f"  {video_name}: {n_windows} windows → {len(sequences)} 8-step sequences "
              f"(stride=1)")

        if len(sequences) == 0:
            print(f"  WARNING: {video_name} has no complete 8-step sequences — skipping inference.")
            continue

        # Collect per-checkpoint probabilities
        checkpoint_probs: dict[str, list[float]] = {
            e["fold_name"]: [] for e in loso_entries
        }

        for entry in loso_entries:
            fold_name  = entry["fold_name"]
            fold_dir   = Path(entry["fold_dir"])
            ckpt_path  = fold_dir / "best_model.pt"
            scaler_path = fold_dir / "scalers.npz"

            if not ckpt_path.exists() or not scaler_path.exists():
                print(f"  SKIP {fold_name}: checkpoint or scalers missing.")
                checkpoint_probs[fold_name] = [float("nan")] * len(sequences)
                continue

            # Load scalers
            scalers = np.load(str(scaler_path))
            cnn_mean  = scalers["cnn_mean"]    # (512,)
            cnn_std   = scalers["cnn_std"]     # (512,)
            fc_mean   = scalers["flow_cont_mean"]  # (3,)
            fc_std    = scalers["flow_cont_std"]   # (3,)
            dc_mean   = float(np.asarray(scalers["dc_mean"]).item())
            dc_std    = float(np.asarray(scalers["dc_std"]).item())

            # Load model
            model = FrozenCnnFlowLstm().cuda().eval()
            state = torch.load(str(ckpt_path), map_location="cuda", weights_only=True)
            model.load_state_dict(state)

            probs_this_fold = []
            for seq in sequences:
                # Build (8, 512) CNN and (8, 5) flow arrays
                cnn_arr  = np.stack([r["_cnn_vec"] for r in seq["rows"]], axis=0)   # (8, 512)
                flow_rows = seq["rows"]

                mm   = np.array([r["mean_motion"]              for r in flow_rows], dtype=np.float32)
                mvp  = np.array([r["moving_pixel_percentage"]  for r in flow_rows], dtype=np.float32)
                dlt  = np.array([r["mean_motion_delta"]        for r in flow_rows], dtype=np.float32)
                dc_r = np.array([r["directional_consistency"]  for r in flow_rows], dtype=np.float32)
                dc_v = (mvp >= DC_MIN_MOV_PCT).astype(np.float32)

                # Standardise CNN
                cnn_std_safe = np.where(cnn_std > 0, cnn_std, 1.0)
                cnn_scaled = (cnn_arr - cnn_mean) / cnn_std_safe  # (8, 512)

                # Standardise continuous flow
                fc_arr = np.stack([mm, mvp, dlt], axis=1)  # (8, 3)
                fc_std_safe = np.where(fc_std > 0, fc_std, 1.0)
                fc_scaled = (fc_arr - fc_mean) / fc_std_safe  # (8, 3)

                # Standardise DC (gated)
                dc_std_safe = float(dc_std) if float(dc_std) > 0 else 1.0
                dc_scaled = np.where(
                    dc_v == 1.0,
                    (dc_r - float(dc_mean)) / dc_std_safe,
                    0.0,
                ).astype(np.float32)

                flow_scaled = np.stack([
                    fc_scaled[:, 0],
                    fc_scaled[:, 1],
                    fc_scaled[:, 2],
                    dc_scaled,
                    dc_v,
                ], axis=1)  # (8, 5)

                x_cnn  = torch.from_numpy(cnn_scaled[None]).float().cuda()   # (1,8,512)
                x_flow = torch.from_numpy(flow_scaled[None]).float().cuda()  # (1,8,5)

                with torch.no_grad():
                    logit = model(x_cnn, x_flow)
                    prob  = float(torch.sigmoid(logit).cpu().item())
                probs_this_fold.append(prob)

            checkpoint_probs[fold_name] = probs_this_fold

        # Flatten into records
        for s_idx, seq in enumerate(sequences):
            fold_probs = {
                fn: checkpoint_probs[fn][s_idx]
                for fn in checkpoint_probs
            }
            valid_probs = [v for v in fold_probs.values() if not math.isnan(v)]
            mean_prob = float(np.mean(valid_probs))  if valid_probs else float("nan")
            min_prob  = float(np.min(valid_probs))   if valid_probs else float("nan")
            max_prob  = float(np.max(valid_probs))   if valid_probs else float("nan")
            std_prob  = float(np.std(valid_probs))   if valid_probs else float("nan")
            pred_at_05 = int(mean_prob >= THRESHOLD) if valid_probs else -1

            rec = {
                "video_name":          seq["video_name"],
                "seq_idx":             s_idx,
                "seq_start_win_idx":   seq["seq_start_win_idx"],
                "seq_end_win_idx":     seq["seq_end_win_idx"],
                "seq_start_seconds":   seq["seq_start_seconds"],
                "seq_end_seconds":     seq["seq_end_seconds"],
                "n_loso_checkpoints":  len([v for v in fold_probs.values() if not math.isnan(v)]),
                "mean_prob_across_checkpoints": round(mean_prob, 6),
                "min_prob_across_checkpoints":  round(min_prob,  6),
                "max_prob_across_checkpoints":  round(max_prob,  6),
                "std_prob_across_checkpoints":  round(std_prob,  6),
                "pred_at_threshold_0_5_on_mean": pred_at_05,
                "note": "Exploratory only. No reference labels. Mean over all 11 LOSO checkpoints.",
            }
            # Per-checkpoint columns
            for fn, prob in sorted(fold_probs.items()):
                rec[f"prob_{fn}"] = round(prob, 6) if not math.isnan(prob) else "nan"
            results.append(rec)

    return results


# ---------------------------------------------------------------------------
# UCSD feasibility audit (read-only)
# ---------------------------------------------------------------------------
def run_ucsd_feasibility_audit() -> dict:
    """
    Semantic read-only audit of UCSD Anomaly Dataset v1.2.
    Does not load any model, run evaluation, or make cross-dataset claims.
    """
    audit = {
        "dataset_path": str(UCSD_ROOT),
        "dataset_found": UCSD_ROOT.exists(),
        "subsets": {},
        "semantic_differences_vs_umn": [],
        "feasibility_verdict": "",
        "note": (
            "Read-only feasibility audit. No model was applied to UCSD data. "
            "UCSD anomalies (bicycles, skaters, carts, wheelchairs) are fundamentally "
            "different from UMN evacuation-related motion. No cross-dataset performance "
            "claims are made. UCSD anomalies must NOT be equated with stampede, "
            "panic, or emergency-evacuation behaviour."
        ),
    }

    if not UCSD_ROOT.exists():
        audit["feasibility_verdict"] = (
            "UCSD dataset not found at expected path. Audit skipped."
        )
        return audit

    for subset in ["UCSDped1", "UCSDped2"]:
        subset_dir = UCSD_ROOT / subset
        if not subset_dir.exists():
            audit["subsets"][subset] = {"found": False}
            continue

        train_dir = subset_dir / "Train"
        test_dir  = subset_dir / "Test"

        train_clips = sorted([d.name for d in train_dir.iterdir() if d.is_dir()]) \
            if train_dir.exists() else []
        test_clips  = sorted([d.name for d in test_dir.iterdir()  if d.is_dir()]) \
            if test_dir.exists()  else []

        # Count test clips with pixel-level GT masks (*_gt directories)
        gt_clips = []
        if test_dir.exists():
            for d in test_dir.iterdir():
                if d.is_dir() and d.name.endswith("_gt"):
                    gt_clips.append(d.name)
        gt_clips = sorted(gt_clips)

        # Inspect any available readme / annotation files
        annotation_files = []
        for ext in ("*.m", "*.txt", "*.json", "*.csv", "*.mat"):
            annotation_files.extend([f.name for f in subset_dir.rglob(ext)])

        # Count total frames per clip (sample a few train clips)
        sample_frame_counts = {}
        for clip in train_clips[:3]:
            clip_dir = train_dir / clip
            tif_files = list(clip_dir.glob("*.tif"))
            sample_frame_counts[clip] = len(tif_files)

        audit["subsets"][subset] = {
            "found":               True,
            "n_train_clips":       len(train_clips),
            "n_test_clips":        len(test_clips),
            "n_test_clips_with_gt": len(gt_clips),
            "gt_clip_names":       gt_clips[:10],  # first 10
            "annotation_files_found": annotation_files[:20],
            "sample_train_clip_frame_counts": sample_frame_counts,
            "train_clips_sample":  train_clips[:5],
            "test_clips_sample":   test_clips[:5],
        }

    audit["semantic_differences_vs_umn"] = [
        {
            "aspect":     "Anomaly definition",
            "ucsd":       "Non-pedestrian objects (bicycles, skaters, skateboards, carts, "
                          "wheelchairs) or unusual pedestrian paths in a fixed walkway scene.",
            "umn":        "Collective evacuation-related motion change. Annotated by a "
                          "graphical banner overlay — a weak, secondary signal with known "
                          "temporal lag in Scenarios 3, 5, and 8.",
        },
        {
            "aspect":     "Ground truth",
            "ucsd":       "Frame-level and pixel-level binary masks for anomalous objects. "
                          "Independent from the visual content (no graphical overlays).",
            "umn":        "Weak banner label: presence of an 'Abnormal Crowd Activity' banner "
                          "superimposed on the video. Not independently annotated.",
        },
        {
            "aspect":     "Scene geometry",
            "ucsd":       "Fixed outdoor pedestrian walkways, side-on camera view, strong "
                          "perspective effects. Resolution: ~240×158 pixels (ped1) or ~360×240 (ped2).",
            "umn":        "Three distinct indoor/outdoor views (Lawn, Hallway, Plaza), all "
                          "top-down or oblique. Native 320×240 resolution.",
        },
        {
            "aspect":     "Optical-flow semantics",
            "ucsd":       "Anomaly = foreign object introducing atypical local flow; crowd "
                          "baseline flow is relatively homogeneous (pedestrian foot traffic).",
            "umn":        "Anomaly = collective speed increase and direction change across "
                          "the scene; baseline varies strongly by view (Lawn vs Hallway vs Plaza).",
        },
        {
            "aspect":     "Temporal structure",
            "ucsd":       "Variable-length clips; anomaly events may be single frames or "
                          "span entire clips. No sliding-window temporal protocol.",
            "umn":        "0.5-second (15-frame at 30 FPS) sliding windows; 8-step sequences "
                          "for LSTM; causal rolling baseline with 2.0 s warm-up.",
        },
        {
            "aspect":     "Transfer feasibility",
            "ucsd":       "No shared label semantics, no shared scene geometry, no matching "
                          "annotation protocol. Direct model transfer would not be meaningful.",
            "umn":        "Reference domain. The GenEvac Module A pipeline is fitted and "
                          "evaluated exclusively on UMN with no external dataset.",
        },
    ]

    audit["feasibility_verdict"] = (
        "Direct transfer of the UMN-trained pipeline (Stage 2 or Approach B) to UCSD is "
        "not feasible without re-annotation and retraining: the anomaly definitions, scene "
        "geometry, annotation protocols, and temporal structures are fundamentally different. "
        "UCSD could serve as a future negative-control dataset to measure specificity of the "
        "pipeline against non-crowd anomalies, but this would require a separate study with "
        "clearly defined protocol. No cross-dataset evaluation is performed in Stage 5."
    )

    return audit


# ---------------------------------------------------------------------------
# Timeline plots
# ---------------------------------------------------------------------------
def plot_stage2_timeline(stage2_rows: list[dict], video_name: str, out_path: Path):
    times   = [(r["start_seconds"] + r["end_seconds"]) / 2 for r in stage2_rows]
    ratios  = [r["rel_motion_ratio"]  for r in stage2_rows]
    pers    = [r["persistence_count"] for r in stage2_rows]
    flags   = [r["elevated_flag"]     for r in stage2_rows]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    cfg = VIDEO_CONFIG[video_name]

    axes[0].plot(times, [r["mean_motion"] for r in stage2_rows],
                 linewidth=1.2, color="steelblue", label="mean_motion (px/frame, corrected)")
    axes[0].set_ylabel("Mean Motion (px/frame)")
    axes[0].set_title(
        f"Stage 5 — Stage 2 Causal Baseline on '{video_name}'\n"
        f"({cfg['native_fps']} FPS native, {cfg['window_frames']}-frame windows "
        f"= {cfg['window_dur']:.3f} s, flow_scale={cfg['flow_scale']:.4f})\n"
        f"[Observational only — no reference labels]"
    )
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(times, ratios, linewidth=1.2, color="darkorange", label="rel_motion_ratio")
    axes[1].axhline(RATIO_THRESHOLD, color="gray", linestyle="--",
                    linewidth=0.9, label=f"Ratio threshold ({RATIO_THRESHOLD})")
    axes[1].set_ylabel("Relative Motion Ratio")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)
    for t, f in zip(times, flags):
        if f == 1:
            axes[1].axvspan(t - cfg["window_dur"] / 2, t + cfg["window_dur"] / 2,
                            color="red", alpha=0.18)

    axes[2].step(times, pers, where="mid", linewidth=1.2,
                 color="mediumpurple", label="Persistence count")
    axes[2].axhline(PERSISTENCE_SUSTAINED, color="red", linestyle="--",
                    linewidth=0.9, label=f"Sustained (P>={PERSISTENCE_SUSTAINED})")
    axes[2].set_ylabel("Consecutive Elevated Windows")
    axes[2].set_xlabel("Video Time (seconds)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.3)
    axes[2].axvspan(0, WARMUP_WINDOWS * cfg["window_dur"], color="grey", alpha=0.12,
                    label="Warm-up region")

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  Saved Stage 2 timeline: {out_path}")


def plot_approach_b_timeline(infer_rows: list[dict], video_name: str, out_path: Path):
    video_rows = [r for r in infer_rows if r["video_name"] == video_name]
    if not video_rows:
        print(f"  No Approach B sequences for {video_name} — skipping plot.")
        return

    seq_times = [
        (r["seq_start_seconds"] + r["seq_end_seconds"]) / 2
        for r in video_rows
    ]
    mean_probs = [r["mean_prob_across_checkpoints"] for r in video_rows]
    min_probs  = [r["min_prob_across_checkpoints"]  for r in video_rows]
    max_probs  = [r["max_prob_across_checkpoints"]  for r in video_rows]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(seq_times, mean_probs, "o-", linewidth=1.5, color="steelblue",
            label="Mean prob (11 LOSO checkpoints)")
    ax.fill_between(seq_times, min_probs, max_probs, alpha=0.25, color="steelblue",
                    label="Min–Max range across checkpoints")
    ax.axhline(THRESHOLD, color="red", linestyle="--", linewidth=0.9,
               label=f"Decision threshold ({THRESHOLD})")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Sigmoid Probability")
    ax.set_xlabel("Sequence Mid-point Time (seconds)")
    ax.set_title(
        f"Stage 5 — Approach B Exploratory Inference on '{video_name}'\n"
        f"Mean ± range over 11 LOSO checkpoints  |  "
        f"[Exploratory only — no reference labels, no cherry-picking]"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  Saved Approach B timeline: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("Stage 5: Qualitative Inference & Cross-Dataset Feasibility Audit")
    print("=" * 70)

    # --- Check CUDA ---
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for YOLOv8 and ResNet18 feature extraction."
        )
    if not YOLO_WEIGHTS.exists():
        raise FileNotFoundError(f"YOLO weights not found: {YOLO_WEIGHTS}")
    for vname, vpath in SAMPLE_VIDEOS.items():
        if not vpath.exists():
            raise FileNotFoundError(f"Sample video not found: {vpath}")

    # =========================================================================
    # STEP 1: Feature extraction
    # =========================================================================
    print("\n[1/6] Feature extraction from sample videos...")
    yolo_model  = YOLO(str(YOLO_WEIGHTS))
    cnn_model, preprocess = build_frozen_resnet18()

    all_video_rows: dict[str, list[dict]] = {}
    csv_rows_no_cnn: list[dict] = []

    for vname in ["people-1", "people-mall"]:
        print(f"  Extracting: {vname}")
        rows = extract_sample_video_features(vname, yolo_model, cnn_model, preprocess)
        all_video_rows[vname] = rows

        # Save CNN features as .npy
        cnn_arr = np.stack([r["_cnn_vec"] for r in rows], axis=0)
        npy_path = OUT_DIR / f"{vname.replace('-', '_')}_cnn_features.npy"
        np.save(str(npy_path), cnn_arr)
        print(f"  Saved CNN features: {npy_path}  shape={cnn_arr.shape}")

        # Collect CSV rows (drop _cnn_vec)
        for r in rows:
            row_copy = {k: v for k, v in r.items() if k != "_cnn_vec"}
            csv_rows_no_cnn.append(row_copy)

    # Save features CSV
    feat_csv = OUT_DIR / "sample_videos_features.csv"
    if csv_rows_no_cnn:
        df_feat = pd.DataFrame(csv_rows_no_cnn)
        df_feat.to_csv(str(feat_csv), index=False)
        print(f"  Saved features CSV: {feat_csv}  ({len(df_feat)} rows)")
        # Verify no NaN/Inf in numeric columns
        num_cols = df_feat.select_dtypes(include=[np.number]).columns
        nan_count = df_feat[num_cols].isnull().sum().sum()
        inf_count = np.isinf(df_feat[num_cols].values.astype(float)).sum()
        print(f"  NaN={nan_count}, Inf={inf_count} in numeric feature columns (expect 0,0)")

    # =========================================================================
    # STEP 2: Stage 2 causal baseline
    # =========================================================================
    print("\n[2/6] Running Stage 2 causal baseline on sample videos...")
    all_stage2_rows: list[dict] = []
    for vname in ["people-1", "people-mall"]:
        s2_rows = run_stage2_baseline_on_video(all_video_rows[vname])
        all_stage2_rows.extend(s2_rows)
        n_warmup   = sum(1 for r in s2_rows if r["behaviour_indicator"] == "baseline_warmup")
        n_elevated = sum(1 for r in s2_rows if r["elevated_flag"] == 1)
        n_sustained = sum(1 for r in s2_rows if r["persistence_count"] >= PERSISTENCE_SUSTAINED)
        print(f"  {vname}: {len(s2_rows)} windows | warmup={n_warmup} | "
              f"elevated={n_elevated} | sustained(P>={PERSISTENCE_SUSTAINED})={n_sustained}")

    s2_csv = OUT_DIR / "stage2_sample_video_predictions.csv"
    pd.DataFrame(all_stage2_rows).to_csv(str(s2_csv), index=False)
    print(f"  Saved Stage 2 predictions: {s2_csv}")

    # =========================================================================
    # STEP 3: Approach B checkpoint inventory
    # =========================================================================
    print("\n[3/6] Building Approach B checkpoint inventory...")
    inventory = build_checkpoint_inventory()
    n_ok     = sum(1 for e in inventory if e["checkpoint_exists"] and e["scalers_exists"])
    n_loso   = sum(1 for e in inventory if e["fold_type"] == "loso" and e["checkpoint_exists"])
    n_lovo   = sum(1 for e in inventory if e["fold_type"] == "lovo" and e["checkpoint_exists"])
    print(f"  Total folds inventoried: {len(inventory)} "
          f"(LOSO={n_loso} ckpt ok, LOVO={n_lovo} ckpt ok, total ok={n_ok})")

    inv_path = OUT_DIR / "approach_b_checkpoint_inventory.json"
    with open(str(inv_path), "w", encoding="utf-8") as fh:
        json.dump(inventory, fh, indent=2)
    print(f"  Saved inventory: {inv_path}")

    # =========================================================================
    # STEP 4: Approach B exploratory inference
    # =========================================================================
    print("\n[4/6] Running Approach B exploratory inference (11 LOSO checkpoints)...")
    infer_rows = run_approach_b_inference(all_video_rows, inventory)
    if infer_rows:
        infer_csv = OUT_DIR / "approach_b_sample_video_exploratory.csv"
        pd.DataFrame(infer_rows).to_csv(str(infer_csv), index=False)
        print(f"  Saved inference results: {infer_csv}  ({len(infer_rows)} rows)")
        # Print summary per video
        for vname in ["people-1", "people-mall"]:
            vrows = [r for r in infer_rows if r["video_name"] == vname]
            if not vrows:
                print(f"  {vname}: no complete 8-step sequences.")
                continue
            mean_probs = [r["mean_prob_across_checkpoints"] for r in vrows]
            print(f"  {vname}: {len(vrows)} sequences | "
                  f"mean-of-means={np.mean(mean_probs):.4f} | "
                  f"min={np.min(mean_probs):.4f} | max={np.max(mean_probs):.4f}")
    else:
        print("  WARNING: No Approach B inference rows generated.")

    # =========================================================================
    # STEP 5: UCSD feasibility audit
    # =========================================================================
    print("\n[5/6] Running UCSD feasibility audit (read-only)...")
    ucsd_audit = run_ucsd_feasibility_audit()
    for subset, info in ucsd_audit.get("subsets", {}).items():
        if info.get("found"):
            print(f"  {subset}: train={info['n_train_clips']} clips, "
                  f"test={info['n_test_clips']} clips, "
                  f"gt_masks={info['n_test_clips_with_gt']} test clips")
        else:
            print(f"  {subset}: NOT FOUND")
    ucsd_path = OUT_DIR / "ucsd_feasibility_summary.json"
    with open(str(ucsd_path), "w", encoding="utf-8") as fh:
        json.dump(ucsd_audit, fh, indent=2)
    print(f"  Saved UCSD audit: {ucsd_path}")

    # =========================================================================
    # STEP 6: Plots + summary JSON
    # =========================================================================
    print("\n[6/6] Generating timeline plots and summary JSON...")

    for vname in ["people-1", "people-mall"]:
        s2_vid_rows = [r for r in all_stage2_rows if r["video_name"] == vname]
        if s2_vid_rows:
            plot_stage2_timeline(
                s2_vid_rows, vname,
                OUT_DIR / f"{vname.replace('-', '_')}_stage2_timeline.png"
            )
        if infer_rows:
            plot_approach_b_timeline(
                infer_rows, vname,
                OUT_DIR / f"{vname.replace('-', '_')}_approach_b_timeline.png"
            )

    # Build summary JSON
    summary = {
        "stage": 5,
        "purpose": "Qualitative check and cross-dataset feasibility audit (Phase 5 close).",
        "constraints": [
            "No retraining, no threshold changes, no modification of Stages 1-4 artifacts.",
            "LOSO Approach B checkpoints used for exploratory inference (all 11; no cherry-picking).",
            "LOVO checkpoints excluded from inference (LOVO pooled FPR=0.82).",
            "No reference labels available for sample videos — results are observational only.",
            "UCSD anomalies (bicycles, skateboards, carts) are NOT equated with "
            "stampede / panic / emergency behaviour.",
        ],
        "spatial_preprocessing": {
            "people-1.mp4": {
                "native_resolution":    "1920×1080 (16:9)",
                "centre_4_3_crop":      "[:, 240:1680] → 1440×1080",
                "resize_to":            "320×240 (cv2.INTER_AREA)",
                "banner_mask":          "BANNER_BOX=(0,0,175,34) zero-filled after resize",
                "horizontal_fov_retained": "75% (480 columns cropped; 240 each side)",
            },
            "people-mall.mp4": {
                "native_resolution":    "1680×720 (16:9)",
                "centre_4_3_crop":      "[:, 360:1320] → 960×720",
                "resize_to":            "320×240 (cv2.INTER_AREA)",
                "banner_mask":          "BANNER_BOX=(0,0,175,34) zero-filled after resize",
                "horizontal_fov_retained": "57.1% (720 columns cropped; 360 each side)",
            },
        },
        "optical_flow_correction": {
            "people-1.mp4": {
                "native_fps":           25.0,
                "reference_fps":        30.0,
                "scale_factor":         round(25.0 / 30.0, 6),
                "applied_before":       "cartToPolar, magnitude thresholding, DC calculation",
                "window_frames":        12,
                "window_duration_s":    0.480,
            },
            "people-mall.mp4": {
                "native_fps":           30.0,
                "reference_fps":        30.0,
                "scale_factor":         1.0,
                "applied_before":       "N/A (no correction needed)",
                "window_frames":        15,
                "window_duration_s":    0.500,
            },
        },
        "sample_video_summary": {},
        "approach_b_summary": {},
        "checkpoint_inventory_summary": {
            "total_folds": len(inventory),
            "loso_checkpoints_found":  n_loso,
            "lovo_checkpoints_found":  n_lovo,
            "checkpoints_with_scalers_ok": n_ok,
        },
        "ucsd_feasibility": {
            "verdict": ucsd_audit.get("feasibility_verdict", ""),
            "subsets_found": {
                k: v.get("found", False)
                for k, v in ucsd_audit.get("subsets", {}).items()
            },
        },
    }

    for vname in ["people-1", "people-mall"]:
        s2_vid_rows = [r for r in all_stage2_rows if r["video_name"] == vname]
        cfg = VIDEO_CONFIG[vname]
        n_w = len(s2_vid_rows)
        n_wu = sum(1 for r in s2_vid_rows if r["behaviour_indicator"] == "baseline_warmup")
        n_el = sum(1 for r in s2_vid_rows if r["elevated_flag"] == 1)
        n_su = sum(1 for r in s2_vid_rows if r["persistence_count"] >= PERSISTENCE_SUSTAINED)
        n_seq = sum(1 for r in infer_rows if r["video_name"] == vname) if infer_rows else 0
        mean_m = [r["mean_motion"] for r in s2_vid_rows]
        summary["sample_video_summary"][vname] = {
            "total_windows":          n_w,
            "warmup_windows":         n_wu,
            "post_warmup_windows":    n_w - n_wu,
            "elevated_windows":       n_el,
            "sustained_windows_p3":   n_su,
            "approach_b_sequences":   n_seq,
            "mean_motion_range_px_frame": [
                round(float(min(mean_m)), 4),
                round(float(max(mean_m)), 4),
            ] if mean_m else [None, None],
            "window_duration_s":      cfg["window_dur"],
            "note": (
                f"Only {n_w - n_wu} post-warmup windows available for detection. "
                "No reference labels — observational only."
            ),
        }

    if infer_rows:
        for vname in ["people-1", "people-mall"]:
            vrows = [r for r in infer_rows if r["video_name"] == vname]
            if vrows:
                mean_probs = [r["mean_prob_across_checkpoints"] for r in vrows]
                summary["approach_b_summary"][vname] = {
                    "n_sequences":        len(vrows),
                    "n_loso_checkpoints": vrows[0]["n_loso_checkpoints"],
                    "mean_of_means":      round(float(np.mean(mean_probs)), 4),
                    "min_mean_prob":      round(float(np.min(mean_probs)), 4),
                    "max_mean_prob":      round(float(np.max(mean_probs)), 4),
                    "note": "Exploratory only. Mean over all 11 LOSO checkpoints. No cherry-picking.",
                }
            else:
                summary["approach_b_summary"][vname] = {
                    "n_sequences": 0,
                    "note": "No complete 8-step sequences available.",
                }

    summary_path = OUT_DIR / "sample_videos_summary.json"
    with open(str(summary_path), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"  Saved summary JSON: {summary_path}")

    # =========================================================================
    # Final file listing
    # =========================================================================
    print("\n" + "=" * 70)
    print("Stage 5 complete. Output files in:", OUT_DIR)
    files = sorted(OUT_DIR.iterdir())
    for f in files:
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name:55s}  {size_kb:8.1f} KB")
    print("=" * 70)
    print("SUCCESS: run_stage5_qualitative.py finished.")


if __name__ == "__main__":
    main()

