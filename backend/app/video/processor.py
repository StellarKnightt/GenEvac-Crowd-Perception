"""OpenCV video metadata, windowing, ROI overlay, and frame extraction utilities."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.core.config import PHASE6_ROI_JSON


def load_phase6_rois() -> dict[str, Any]:
    if not PHASE6_ROI_JSON.exists():
        return {}
    with open(PHASE6_ROI_JSON, "r", encoding="utf-8") as f:
        return json.load(f).get("rois", {})


def match_phase6_source(filename: str) -> str | None:
    low = filename.lower()
    for key in ("ao-240-400", "ao-360-400", "ao-500-400"):
        if key in low:
            return key
    if "crowd-activity-all" in low or "umn" in low:
        return "UMN"
    if "s2_l1" in low or "pets" in low:
        return "PETS-2009"
    return None


def extract_video_metadata(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file with OpenCV: {video_path.name}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            raise ValueError("Video stream has invalid FPS, dimensions, or zero frames.")
        duration_s = frame_count / fps
        est_windows = int(math.floor((duration_s - 5.0 + 1e-9) / 5.0)) + 1 if duration_s >= 5.0 else (1 if duration_s > 0 else 0)
        return {
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_s": round(duration_s, 3),
            "estimated_windows_5s": est_windows,
        }
    finally:
        cap.release()


def compute_windows(
    duration_s: float,
    window_duration_s: float,
    stride_s: float,
    max_windows: int,
) -> list[tuple[int, float, float, bool]]:
    """
    Compute (window_index, start_s, end_s, is_incomplete) tuples.
    Includes a trailing incomplete window only if duration_s < window_duration_s.
    """
    if duration_s <= 0:
        return []
    if duration_s < window_duration_s:
        return [(0, 0.0, round(duration_s, 3), True)]

    windows: list[tuple[int, float, float, bool]] = []
    t = 0.0
    idx = 0
    while t + window_duration_s <= duration_s + 1e-6 and len(windows) < max_windows:
        end_t = min(duration_s, t + window_duration_s)
        windows.append((idx, round(t, 3), round(end_t, 3), False))
        idx += 1
        t += stride_s
    return windows


def apply_roi_overlay(
    image_rgb: np.ndarray,
    roi_type: str,
    coordinates: list[list[float]],
    is_umn: bool = False,
) -> Image.Image:
    """Apply UMN y < 30 blind mask if UMN, and draw ROI polygon without altering crowd content."""
    arr = image_rgb.copy()
    if is_umn:
        h, w = arr.shape[:2]
        arr[0 : min(30, h), 0 : min(320, w)] = 0

    img = Image.fromarray(arr)
    if roi_type != "full_frame" and len(coordinates) >= 3:
        pts = [(float(x), float(y)) for x, y in coordinates]
        draw = ImageDraw.Draw(img, "RGBA")
        draw.polygon(pts, fill=(59, 130, 246, 32), outline=(59, 130, 246, 255), width=2)
    elif roi_type == "rectangle" and len(coordinates) == 2:
        (x1, y1), (x2, y2) = coordinates
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        draw = ImageDraw.Draw(img, "RGBA")
        draw.polygon(pts, fill=(59, 130, 246, 32), outline=(59, 130, 246, 255), width=2)
    return img


def extract_preview_frame(
    video_path: Path,
    frame_index: int = 0,
    roi_type: str = "full_frame",
    coordinates: list[list[float]] | None = None,
    is_umn: bool = False,
) -> bytes:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path.name}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        idx = max(0, min(total - 1, frame_index))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, bgr = cap.read()
        if not ret or bgr is None:
            raise ValueError(f"Failed to decode frame {idx}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = apply_roi_overlay(rgb, roi_type, coordinates or [], is_umn=is_umn)
        import io
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()
    finally:
        cap.release()


def sample_window_frames(
    video_path: Path,
    fps: float,
    total_frames: int,
    start_s: float,
    end_s: float,
    frames_per_window: int,
    roi_type: str,
    coordinates: list[list[float]],
    out_dir: Path,
    analysis_id: str,
    window_index: int,
    is_umn: bool = False,
) -> list[dict[str, Any]]:
    """Extract distinct frames evenly across [start_s, end_s), save JPEGs, and return metadata + bytes."""
    start_f = max(0, min(total_frames - 1, int(math.ceil(start_s * fps - 1e-9))))
    end_f = max(start_f + 1, min(total_frames, int(math.ceil(end_s * fps - 1e-9))))
    span = end_f - start_f

    count = min(frames_per_window, span)
    raw_offsets = [int(round((i + 0.5) * span / count)) for i in range(count)]
    # Ensure strictly increasing unique frame indices where span >= count
    seen: set[int] = set()
    indices: list[int] = []
    for off in raw_offsets:
        f_idx = max(start_f, min(end_f - 1, start_f + off))
        while f_idx in seen and f_idx + 1 < end_f:
            f_idx += 1
        if f_idx not in seen:
            seen.add(f_idx)
            indices.append(f_idx)

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path.name}")

    results: list[dict[str, Any]] = []
    try:
        import io
        for order, f_idx in enumerate(indices, start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, bgr = cap.read()
            if not ret or bgr is None:
                raise ValueError(f"Failed to read frame {f_idx}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = apply_roi_overlay(rgb, roi_type, coordinates, is_umn=is_umn)
            t_s = round(f_idx / fps, 3)

            fname = f"w{window_index:03d}_f{order:02d}_{f_idx}.jpg"
            fpath = out_dir / fname
            img.save(fpath, format="JPEG", quality=90)

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=90)

            results.append(
                {
                    "frame_order": order,
                    "frame_index": f_idx,
                    "timestamp_s": t_s,
                    "image_url": f"/api/frames/{analysis_id}/{fname}",
                    "image_bytes": buf.getvalue(),
                }
            )
    finally:
        cap.release()
    return results

