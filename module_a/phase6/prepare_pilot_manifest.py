"""Phase 6.3.2: Freeze ROI v1.0 definitions, generate pilot annotation manifest, and validate."""
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT_DIR / "runs" / "module_a" / "phase6" / "pilot_manifest"
PREVIEW_DIR = OUT_DIR / "previews"

ROI_VERSION = "v1.0"
WINDOW_DURATION_S = 5.0
WINDOW_STRIDE_S = 2.5

# Exact approved ROI polygons (v1.0) — do not alter without approval
ROI_DEFINITIONS = {
    "roi_version": ROI_VERSION,
    "rois": {
        "cam2::ao-240-400::throat_entry": {
            "dataset": "HERMES_Bottleneck",
            "camera_id": "cam2",
            "video_id": "ao-240-400",
            "zone_id": "throat_entry",
            "image_width": 640,
            "image_height": 480,
            "polygon_px": [[20, 145], [200, 145], [200, 320], [20, 320]],
        },
        "cam2::ao-360-400::throat_entry": {
            "dataset": "HERMES_Bottleneck",
            "camera_id": "cam2",
            "video_id": "ao-360-400",
            "zone_id": "throat_entry",
            "image_width": 640,
            "image_height": 480,
            "polygon_px": [[20, 115], [200, 115], [200, 345], [20, 345]],
        },
        "cam2::ao-500-400::throat_entry": {
            "dataset": "HERMES_Bottleneck",
            "camera_id": "cam2",
            "video_id": "ao-500-400",
            "zone_id": "throat_entry",
            "image_width": 640,
            "image_height": 480,
            "polygon_px": [[20, 80], [200, 80], [200, 385], [20, 385]],
        },
        "cam2::shared::downstream_exit": {
            "dataset": "HERMES_Bottleneck",
            "camera_id": "cam2",
            "video_id": "shared_all_runs",
            "zone_id": "downstream_exit",
            "image_width": 640,
            "image_height": 480,
            "polygon_px": [[215, 90], [620, 90], [620, 355], [215, 355]],
        },
        "cam1::ao-240-400::upstream_approach": {
            "dataset": "HERMES_Bottleneck",
            "camera_id": "cam1",
            "video_id": "ao-240-400",
            "zone_id": "upstream_approach",
            "image_width": 640,
            "image_height": 480,
            "polygon_px": [[20, 20], [535, 20], [535, 460], [20, 460]],
        },
        "View_001::S2_L1::concourse_walkway": {
            "dataset": "PETS-2009",
            "camera_id": "View_001",
            "video_id": "S2_L1",
            "zone_id": "concourse_walkway",
            "image_width": 768,
            "image_height": 576,
            "polygon_px": [[0, 195], [420, 185], [670, 115], [768, 115], [768, 430], [450, 330], [0, 265]],
        },
        "cam_umn::UMN_S2_Indoor::indoor_lobby": {
            "dataset": "UMN",
            "camera_id": "cam_umn",
            "video_id": "UMN_S2_Indoor",
            "zone_id": "indoor_lobby",
            "image_width": 320,
            "image_height": 240,
            "polygon_px": [[35, 75], [215, 75], [255, 230], [15, 230]],
        },
        "cam_umn::UMN_S3_Plaza::plaza_center": {
            "dataset": "UMN",
            "camera_id": "cam_umn",
            "video_id": "UMN_S3_Plaza",
            "zone_id": "plaza_center",
            "image_width": 320,
            "image_height": 240,
            "polygon_px": [[15, 35], [295, 35], [265, 195], [15, 195]],
        },
    },
    "viewer_masks": {
        "UMN": [
            {
                "x_min": 0,
                "y_min": 0,
                "x_max": 320,
                "y_max": 30,
                "reason": "mask_umn_burned_in_anomaly_banner",
            }
        ]
    },
}

INCLUDED_SEGMENTS = [
    {
        "manifest_id": "P_HERMES_240_C2",
        "dataset": "HERMES_Bottleneck",
        "video_id": "ao-240-400",
        "camera_id": "cam2",
        "split_group_id": "HERMES_ao-240-400",
        "source_rel_path": "data/raw/HERMES_Bottleneck/videos/2009bottleneck_video_cam2/ao-240-400.wmv",
        "source_type": "video",
        "valid_start_time_s": 2.0,
        "valid_end_time_s": 70.0,
        "roi_refs": ["cam2::ao-240-400::throat_entry", "cam2::shared::downstream_exit"],
    },
    {
        "manifest_id": "P_HERMES_240_C1",
        "dataset": "HERMES_Bottleneck",
        "video_id": "ao-240-400",
        "camera_id": "cam1",
        "split_group_id": "HERMES_ao-240-400",
        "source_rel_path": "data/raw/HERMES_Bottleneck/videos/2009bottleneck_video_cam1/ao-240-400.wmv",
        "source_type": "video",
        "valid_start_time_s": 2.0,
        "valid_end_time_s": 70.0,
        "roi_refs": ["cam1::ao-240-400::upstream_approach"],
    },
    {
        "manifest_id": "P_HERMES_360_C2",
        "dataset": "HERMES_Bottleneck",
        "video_id": "ao-360-400",
        "camera_id": "cam2",
        "split_group_id": "HERMES_ao-360-400",
        "source_rel_path": "data/raw/HERMES_Bottleneck/videos/2009bottleneck_video_cam2/ao-360-400.wmv",
        "source_type": "video",
        "valid_start_time_s": 2.0,
        "valid_end_time_s": 51.0,
        "roi_refs": ["cam2::ao-360-400::throat_entry", "cam2::shared::downstream_exit"],
    },
    {
        "manifest_id": "P_HERMES_500_C2",
        "dataset": "HERMES_Bottleneck",
        "video_id": "ao-500-400",
        "camera_id": "cam2",
        "split_group_id": "HERMES_ao-500-400",
        "source_rel_path": "data/raw/HERMES_Bottleneck/videos/2009bottleneck_video_cam2/ao-500-400.wmv",
        "source_type": "video",
        "valid_start_time_s": 75.5,
        "valid_end_time_s": 113.0,
        "roi_refs": ["cam2::ao-500-400::throat_entry", "cam2::shared::downstream_exit"],
    },
    {
        "manifest_id": "P_PETS_S2L1_V1",
        "dataset": "PETS-2009",
        "video_id": "S2_L1",
        "camera_id": "View_001",
        "split_group_id": "PETS_S2_L1",
        "source_rel_path": "data/raw/PETS-2009/frames/S2_L1_View001",
        "source_type": "frame_dir",
        "fps_override": 7.0,
        "valid_start_time_s": 0.0,
        "valid_end_time_s": 60.0,
        "roi_refs": ["View_001::S2_L1::concourse_walkway"],
    },
    {
        "manifest_id": "P_UMN_S2_IND",
        "dataset": "UMN",
        "video_id": "UMN_S2_Indoor",
        "camera_id": "cam_umn",
        "split_group_id": "UMN_Crowd-Activity-All",
        "source_rel_path": "data/raw/UMN/Crowd-Activity-All.avi",
        "source_type": "video",
        "valid_start_time_s": 145.0,
        "valid_end_time_s": 185.0,
        "roi_refs": ["cam_umn::UMN_S2_Indoor::indoor_lobby"],
    },
    {
        "manifest_id": "P_UMN_S3_PLZ",
        "dataset": "UMN",
        "video_id": "UMN_S3_Plaza",
        "camera_id": "cam_umn",
        "split_group_id": "UMN_Crowd-Activity-All",
        "source_rel_path": "data/raw/UMN/Crowd-Activity-All.avi",
        "source_type": "video",
        "valid_start_time_s": 186.6,
        "valid_end_time_s": 226.6,
        "roi_refs": ["cam_umn::UMN_S3_Plaza::plaza_center"],
    },
]

EXCLUDED_SEGMENTS = [
    {
        "dataset": "HERMES_Bottleneck",
        "video_id": "ao-500-400",
        "camera_id": "cam2",
        "manifest_status": "excluded",
        "exclusion_reason": "hermes_preroll_waiting",
        "start_time_s": 0.0,
        "end_time_s": 75.5,
    },
    {
        "dataset": "HERMES_Bottleneck",
        "video_id": "ao-500-400",
        "camera_id": "cam2",
        "manifest_status": "excluded",
        "exclusion_reason": "hermes_postrun_empty",
        "start_time_s": 113.0,
        "end_time_s": 119.5,
    },
    {
        "dataset": "HERMES_Bottleneck",
        "video_id": "ao-360-400",
        "camera_id": "cam2",
        "manifest_status": "excluded",
        "exclusion_reason": "hermes_postrun_empty",
        "start_time_s": 51.0,
        "end_time_s": 65.4375,
    },
    {
        "dataset": "HERMES_Bottleneck",
        "video_id": "ao-240-400",
        "camera_id": "cam2",
        "manifest_status": "excluded",
        "exclusion_reason": "hermes_preroll_and_empty_tail",
        "start_time_s": 0.0,
        "end_time_s": 2.0,
    },
    {
        "dataset": "UMN",
        "video_id": "Crowd-Activity-All",
        "camera_id": "cam_umn",
        "manifest_status": "excluded",
        "exclusion_reason": "scene_cut_boundary_buffer",
        "start_time_s": 185.0,
        "end_time_s": 186.6,
    },
    {
        "dataset": "sample_videos",
        "video_id": "people-mall.mp4",
        "camera_id": "cam_sample",
        "manifest_status": "excluded",
        "exclusion_reason": "duration_lt_window",
        "start_time_s": 0.0,
        "end_time_s": 4.5,
    },
]


def inspect_source(seg: dict) -> tuple[int, int, float, int]:
    """Return (width, height, fps, total_frames) from actual source."""
    src = ROOT_DIR / seg["source_rel_path"]
    if not src.exists():
        raise FileNotFoundError(f"Source missing: {src}")
    if seg["source_type"] == "frame_dir":
        files = sorted(src.glob("*.jpg"))
        if not files:
            raise ValueError(f"No JPEG frames in {src}")
        img0 = cv2.imread(str(files[0]))
        h, w = img0.shape[:2]
        return w, h, float(seg["fps_override"]), len(files)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {src}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w, h, fps, nf


def time_to_frame_ge(t_s: float, fps: float) -> int:
    """First frame index with timestamp (frame / fps) >= t_s."""
    return int(math.ceil(t_s * fps - 1e-9))


def read_source_frame(source_rel_path: str, source_type: str, frame_idx: int) -> np.ndarray:
    src = ROOT_DIR / source_rel_path
    if source_type == "frame_dir":
        files = sorted(src.glob("*.jpg"))
        return cv2.imread(str(files[frame_idx]))
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, img = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read frame {frame_idx} from {src}")
    return img


def generate_random_window_previews(records_df: pd.DataFrame) -> list[str]:
    """Generate 1 preview strip per dataset from randomly selected windows (seed=42)."""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    saved = []

    for ds in ["HERMES_Bottleneck", "PETS-2009", "UMN"]:
        sub = records_df[records_df["dataset"] == ds]
        pick_idx = rng.choice(list(sub.index))
        row = sub.loc[pick_idx]
        roi = ROI_DEFINITIONS["rois"][row["roi_ref"]]
        pts = np.array(roi["polygon_px"], dtype=np.int32)
        masks = ROI_DEFINITIONS["viewer_masks"].get(ds, [])

        f_s = int(row["start_frame"])
        f_e = int(row["end_frame"])
        f_m = (f_s + f_e) // 2
        sample_frames = [("Start", f_s), ("Mid", f_m), ("End-1", f_e - 1)]

        panels = []
        for tag, fi in sample_frames:
            img = read_source_frame(row["source_rel_path"], row["source_type"], fi)
            # Apply blind mask (e.g. UMN burned-in banner y < 30)
            for m in masks:
                cv2.rectangle(img, (m["x_min"], m["y_min"]), (m["x_max"], m["y_max"]), (0, 0, 0), -1)
            overlay = img.copy()
            cv2.fillPoly(overlay, [pts], (0, 255, 0))
            blended = cv2.addWeighted(overlay, 0.18, img, 0.82, 0)
            cv2.polylines(blended, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            h, w = blended.shape[:2]
            cv2.rectangle(blended, (0, 0), (w, 24), (0, 0, 0), -1)
            t_f = fi / float(row["fps"])
            cv2.putText(
                blended,
                f"{row['record_id']} | {tag} f={fi} ({t_f:.2f}s)",
                (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38 if w >= 640 else 0.28,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            panels.append(blended)

        out_path = PREVIEW_DIR / f"random_preview_{ds}.png"
        cv2.imwrite(str(out_path), np.hstack(panels))
        saved.append(str(out_path.relative_to(ROOT_DIR)))

    return saved


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    clip_manifest = []
    zone_records = []
    video_window_ids = set()

    for seg in INCLUDED_SEGMENTS:
        w, h, fps, total_frames = inspect_source(seg)
        vid_dur = total_frames / fps
        t0, t1 = seg["valid_start_time_s"], seg["valid_end_time_s"]
        assert 0.0 <= t0 < t1 <= vid_dur + 1e-9, f"Out of bounds in {seg['manifest_id']}"

        # Validate ROI dimensions match source video dimensions
        for rref in seg["roi_refs"]:
            roi = ROI_DEFINITIONS["rois"][rref]
            assert roi["image_width"] == w and roi["image_height"] == h, f"ROI dim mismatch for {rref}"

        clip_entry = {
            **seg,
            "manifest_status": "included",
            "image_width": w,
            "image_height": h,
            "fps": fps,
            "total_source_frames": total_frames,
            "source_duration_s": round(vid_dur, 4),
            "roi_version": ROI_VERSION,
        }
        clip_manifest.append(clip_entry)

        # Generate complete 5.0 s windows with 2.5 s stride
        n_win = int(math.floor((t1 - t0 - WINDOW_DURATION_S + 1e-9) / WINDOW_STRIDE_S)) + 1
        masks = ROI_DEFINITIONS["viewer_masks"].get(seg["dataset"], [])

        for k in range(n_win):
            ws = round(t0 + k * WINDOW_STRIDE_S, 4)
            we = round(ws + WINDOW_DURATION_S, 4)
            sf = time_to_frame_ge(ws, fps)
            ef = time_to_frame_ge(we, fps)
            assert 0 <= sf < ef <= total_frames, f"Frame range [{sf}, {ef}) out of [0, {total_frames}) for {seg['manifest_id']}"

            window_id = f"{seg['manifest_id']}_W{k:03d}"
            video_window_ids.add(window_id)

            for rref in seg["roi_refs"]:
                roi = ROI_DEFINITIONS["rois"][rref]
                zone_id = roi["zone_id"]
                record_id = f"{window_id}__{zone_id}"
                zone_records.append({
                    "record_id": record_id,
                    "window_id": window_id,
                    "manifest_id": seg["manifest_id"],
                    "dataset": seg["dataset"],
                    "video_id": seg["video_id"],
                    "camera_id": seg["camera_id"],
                    "zone_id": zone_id,
                    "split_group_id": seg["split_group_id"],
                    "source_rel_path": seg["source_rel_path"],
                    "source_type": seg["source_type"],
                    "roi_version": ROI_VERSION,
                    "roi_ref": rref,
                    "start_time_s": ws,
                    "end_time_s": we,
                    "start_frame": sf,
                    "end_frame": ef,
                    "fps": fps,
                    "image_width": w,
                    "image_height": h,
                    "viewer_mask_regions": json.dumps(masks),
                    "annotation_status": "pending",
                })

    # Assertions on exact expected totals
    assert len(video_window_ids) == 137, f"Expected 137 video windows, got {len(video_window_ids)}"
    assert len(zone_records) == 195, f"Expected 195 zone-window records, got {len(zone_records)}"

    # Write ROI definitions
    with open(OUT_DIR / "roi_definitions_v1_0.json", "w", encoding="utf-8") as f:
        json.dump(ROI_DEFINITIONS, f, indent=2)

    # Write clip manifest
    with open(OUT_DIR / "pilot_clip_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"included": clip_manifest, "excluded": EXCLUDED_SEGMENTS}, f, indent=2)

    # Write annotation manifest (JSONL + CSV)
    df_records = pd.DataFrame(zone_records)
    df_records.to_csv(OUT_DIR / "pilot_annotation_manifest.csv", index=False)
    with open(OUT_DIR / "pilot_annotation_manifest.jsonl", "w", encoding="utf-8") as f:
        for rec in zone_records:
            f.write(json.dumps(rec) + "\n")

    # Generate random window previews
    preview_paths = generate_random_window_previews(df_records)

    # Write validation summary
    val_summary = {
        "roi_version": ROI_VERSION,
        "window_duration_s": WINDOW_DURATION_S,
        "window_stride_s": WINDOW_STRIDE_S,
        "total_included_segments": len(clip_manifest),
        "total_excluded_segments": len(EXCLUDED_SEGMENTS),
        "total_video_camera_windows": len(video_window_ids),
        "total_zone_window_records": len(zone_records),
        "all_frame_ranges_valid": True,
        "all_annotation_status_pending": bool((df_records["annotation_status"] == "pending").all()),
        "per_segment_counts": (
            df_records.groupby("manifest_id")
            .agg(video_windows=("window_id", "nunique"), zone_window_records=("record_id", "count"))
            .to_dict(orient="index")
        ),
        "random_preview_files": preview_paths,
    }
    with open(OUT_DIR / "manifest_validation_summary.json", "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2)

    print(f"Manifest generated successfully in: {OUT_DIR}")
    print(f"Video-camera windows: {len(video_window_ids)}")
    print(f"Zone-window records:  {len(zone_records)}")
    print("Random previews:", preview_paths)


if __name__ == "__main__":
    main()

