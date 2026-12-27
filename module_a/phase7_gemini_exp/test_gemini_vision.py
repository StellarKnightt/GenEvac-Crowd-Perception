"""Isolated Gemini Vision API connectivity smoke test (GenEvac Module A)."""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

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
OUT_DIR = ROOT_DIR / "runs" / "module_a" / "phase7_gemini_exp"


class CrowdRiskResponse(BaseModel):
    risk_level: str = Field(description="One of: Normal, Moderate, Dense, Risky")
    reason: str = Field(description="Concise explanation grounded in visible ROI evidence")
    visible_evidence: list[str] = Field(description="List of concrete visual observations inside the ROI")
    uncertainty: str = Field(description="Visual or temporal limitations, including single-frame limitation")


PROMPT = """You are assisting with an academic crowd-risk research prototype.
Inspect ONLY the highlighted green ROI polygon in this single video frame and classify the visible crowd condition into one of four levels:
- Normal: Low crowding, wide spacing, unrestricted movement.
- Moderate: Increasing crowding or minor restriction, orderly clustering/queues, stable flow.
- Dense: High crowding and restricted movement / limited free space. Note: Dense but smoothly moving crowds MUST remain Dense, NOT Risky.
- Risky: Critical congestion combined with independent evidence of dangerous or unstable movement (e.g., stop-go compression waves, crushing/swaying, chaotic turbulence, or a fall/pile-up in an already critically congested crowd).

Important limitations:
- A single static image CANNOT establish temporal persistence, speed, or stop-go waves. Explicitly acknowledge this limitation in `uncertainty`.
- Do not force a confident Risky classification when temporal or visual evidence in a single frame is insufficient.

Return ONLY valid JSON with keys: `risk_level`, `reason`, `visible_evidence`, `uncertainty`."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Gemini Vision API smoke test")
    parser.add_argument("--record-id", default=DEFAULT_RECORD_ID)
    args = parser.parse_args()

    # Load .env without ever printing or storing GEMINI_API_KEY
    load_dotenv(ROOT_DIR / ".env")
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY not found in .env or environment.")

    manifest_df = load_pilot_manifest(DEFAULT_MANIFEST_CSV)
    roi_defs = load_roi_definitions(DEFAULT_ROI_JSON)
    match = manifest_df[manifest_df["record_id"] == args.record_id]
    if len(match) != 1:
        raise ValueError(f"Record not found or not unique: {args.record_id}")
    row = match.iloc[0].to_dict()

    # Extract midpoint frame via WindowFrameSource (automatically enforces UMN y < 30 mask if UMN)
    src = WindowFrameSource(row, max_cached_frames=4)
    mid_idx = src.num_frames // 2
    try:
        rgb = src.get_frame(mid_idx)
        abs_frame = src.start_frame + mid_idx
        t_s = src.frame_timestamp_s(mid_idx)
    finally:
        src.release()

    img = Image.fromarray(rgb)
    roi_info = roi_defs["rois"][str(row["roi_ref"])]
    pts = [(float(x), float(y)) for x, y in roi_info["polygon_px"]]
    draw = ImageDraw.Draw(img, "RGBA")
    draw.polygon(pts, fill=(0, 255, 0, 35), outline=(0, 255, 0, 255), width=2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame_path = OUT_DIR / "smoke_test_frame.jpg"
    img.save(frame_path, format="JPEG", quality=92)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    image_bytes = buf.getvalue()

    client = genai.Client()
    t0 = time.perf_counter()
    success = False
    error_msg = None
    parsed_json = None
    raw_text = None

    try:
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=[
                PROMPT,
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CrowdRiskResponse,
                temperature=0.1,
            ),
        )
        raw_text = response.text
        parsed_json = json.loads(raw_text)
        success = True
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
    latency_s = round(time.perf_counter() - t0, 3)

    result = {
        "record_id": str(row["record_id"]),
        "dataset": str(row["dataset"]),
        "video_id": str(row["video_id"]),
        "camera_id": str(row["camera_id"]),
        "zone_id": str(row["zone_id"]),
        "roi_version": str(row["roi_version"]),
        "roi_ref": str(row["roi_ref"]),
        "window_time_s": [float(row["start_time_s"]), float(row["end_time_s"])],
        "sampled_frame_idx": int(abs_frame),
        "sampled_time_s": round(float(t_s), 3),
        "model_id": MODEL_ID,
        "api_success": success,
        "latency_s": latency_s,
        "response_json": parsed_json,
        "error": error_msg,
        "frame_image_path": str(frame_path.relative_to(ROOT_DIR)),
    }

    out_json = OUT_DIR / "smoke_test_result.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()

