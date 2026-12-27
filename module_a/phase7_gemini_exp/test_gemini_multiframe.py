"""Isolated 5-frame Gemini Vision API experiment (GenEvac Module A)."""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
PHASE6_DIR = ROOT_DIR / "module_a" / "phase6"
if str(PHASE6_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE6_DIR))

from annotator_backend import (  # noqa: E402
    DEFAULT_MANIFEST_CSV,
    DEFAULT_ROI_JSON,
    WindowFrameSource,
    load_pilot_manifest,
    load_roi_definitions,
)

MODEL_ID = "gemini-3.5-flash-lite"
DEFAULT_RECORD_ID = "P_HERMES_360_C2_W005__throat_entry"
HUMAN_CSV = ROOT_DIR / "runs" / "module_a" / "phase6" / "pilot_annotations" / "exports" / "pilot_annotations.csv"
OUT_DIR = ROOT_DIR / "runs" / "module_a" / "phase7_gemini_exp" / "multiframe_test"


class MultiFrameCrowdRiskResponse(BaseModel):
    risk_level: str = Field(
        description="One of: Normal, Moderate, Dense, Risky, or Uncertain / Insufficient Evidence"
    )
    reason: str = Field(description="Concise explanation grounded in visible ROI evidence across the 5 frames")
    visible_evidence: list[str] = Field(description="Concrete visual observations inside the green ROI")
    temporal_observations: list[str] = Field(
        description="Frame-to-frame movement, progression, or stability observations across Frames 1-5"
    )
    uncertainty: str = Field(
        description="Visual or temporal limitations, explicitly noting 5 sampled frames cannot prove continuous persistence"
    )


PROMPT = """You are assisting with an academic crowd-risk research prototype.
You are given 5 chronological frames sampled approximately 1.0 second apart from a single 5-second video window.
Inspect ONLY the green-outlined ROI polygon (`throat_entry`) across Frames 1 to 5 and classify the crowd condition using Phase 6 criteria:
- Normal: low crowding and unrestricted movement.
- Moderate: increasing crowding or minor restriction, with generally stable flow.
- Dense: high crowding and restricted mobility, without sufficient evidence of dangerous instability.
- Risky: critical congestion combined with independent evidence of dangerous or unstable movement (e.g., sustained stop-go compression waves, crushing/swaying, chaotic turbulence, or a fall/pile-up in an already critically congested crowd).
- Uncertain / Insufficient Evidence: use this if visual or temporal evidence is insufficient rather than forcing a confident classification.

Important rules:
- Dense, smoothly moving crowds MUST remain Dense.
- Do NOT classify as Risky merely because people are close together.
- Look for visible evidence of sustained instability across the sampled frames.
- Five sampled frames (~1 second apart) CANNOT prove continuous temporal persistence across the full 5-second window; explicitly acknowledge this limitation in `uncertainty`.

Return ONLY valid JSON with keys: `risk_level`, `reason`, `visible_evidence`, `temporal_observations`, `uncertainty`."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated 5-frame Gemini Vision API test")
    parser.add_argument("--record-id", default=DEFAULT_RECORD_ID)
    args = parser.parse_args()

    load_dotenv(ROOT_DIR / ".env")
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY not found in .env or environment.")

    manifest_df = load_pilot_manifest(DEFAULT_MANIFEST_CSV)
    roi_defs = load_roi_definitions(DEFAULT_ROI_JSON)
    match = manifest_df[manifest_df["record_id"] == args.record_id]
    if len(match) != 1:
        raise ValueError(f"Record not found or not unique: {args.record_id}")
    row = match.iloc[0].to_dict()

    roi_info = roi_defs["rois"][str(row["roi_ref"])]
    pts = [(float(x), float(y)) for x, y in roi_info["polygon_px"]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = WindowFrameSource(row, max_cached_frames=8)
    try:
        # 5 evenly spaced frames ~1.0s apart centered within the 5s window (e.g. offsets 8, 24, 40, 56, 72 at 16 FPS)
        n = src.num_frames
        local_indices = [int(round((i + 0.5) * n / 5.0)) for i in range(5)]
        local_indices = [max(0, min(n - 1, idx)) for idx in local_indices]
        assert len(set(local_indices)) == 5, f"Sampled frames are not distinct: {local_indices}"

        sampled_meta = []
        content_parts: list[object] = [PROMPT]

        for k, lidx in enumerate(local_indices, start=1):
            rgb = src.get_frame(lidx)
            abs_f = src.start_frame + lidx
            t_s = src.frame_timestamp_s(lidx)
            assert src.start_frame <= abs_f < src.end_frame

            img = Image.fromarray(rgb)
            draw = ImageDraw.Draw(img, "RGBA")
            draw.polygon(pts, outline=(0, 255, 0, 255), width=2)

            fname = f"frame_{k:02d}_f{abs_f}_t{t_s:.2f}s.jpg"
            fpath = OUT_DIR / fname
            img.save(fpath, format="JPEG", quality=92)

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=92)
            content_parts.append(f"Frame {k} (t={t_s:.2f}s):")
            content_parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))

            sampled_meta.append(
                {
                    "frame_order": k,
                    "local_idx": lidx,
                    "abs_frame": abs_f,
                    "timestamp_s": round(t_s, 3),
                    "image_path": str(fpath.relative_to(ROOT_DIR)),
                }
            )
    finally:
        src.release()

    client = genai.Client()
    t0 = time.perf_counter()
    success = False
    error_msg = None
    raw_text = ""
    parsed_json = None

    try:
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=content_parts,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=MultiFrameCrowdRiskResponse,
                temperature=0.1,
            ),
        )
        raw_text = response.text or ""
        parsed_json = json.loads(raw_text)
        success = True
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
    latency_s = round(time.perf_counter() - t0, 3)

    (OUT_DIR / "raw_response.txt").write_text(raw_text, encoding="utf-8")

    # Read human annotation ONLY after Gemini call for reference comparison
    human_df = pd.read_csv(HUMAN_CSV)
    h_row = human_df[human_df["record_id"] == args.record_id].iloc[0]
    human_ref = {
        "human_label": str(h_row["label"]),
        "human_evidence_codes": str(h_row["evidence_codes"]).split(";") if pd.notna(h_row["evidence_codes"]) else [],
        "human_confidence": str(h_row["confidence"]),
        "comparison_note": "Reference comparison only; NOT a validated accuracy measurement.",
        "exact_label_match": (parsed_json.get("risk_level") == str(h_row["label"])) if parsed_json else None,
    }

    result = {
        "record_id": str(row["record_id"]),
        "dataset": str(row["dataset"]),
        "video_id": str(row["video_id"]),
        "camera_id": str(row["camera_id"]),
        "zone_id": str(row["zone_id"]),
        "roi_version": str(row["roi_version"]),
        "roi_ref": str(row["roi_ref"]),
        "window_time_s": [float(row["start_time_s"]), float(row["end_time_s"])],
        "window_frames": [int(row["start_frame"]), int(row["end_frame"])],
        "model_id": MODEL_ID,
        "sampled_frames": sampled_meta,
        "api_success": success,
        "latency_s": latency_s,
        "response_json": parsed_json,
        "reference_comparison": human_ref,
        "error": error_msg,
    }

    with open(OUT_DIR / "multiframe_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()

