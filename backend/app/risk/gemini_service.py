"""Gemini Vision API service implementing Phase 6 crowd-risk taxonomy & guardrails."""
from __future__ import annotations

import json
import time
from typing import Any

from google import genai
from google.genai import types

from app.core.config import DEFAULT_GEMINI_MODEL, GEMINI_MAX_RETRIES, get_gemini_api_key
from app.schemas.models import GeminiStructuredOutput

CROWD_RISK_PROMPT = """You are assisting with GenEvac Module A, an academic crowd-monitoring and evacuation-behaviour analysis prototype.
You are given chronological frames sampled from a short video window inside the highlighted assessment ROI (or full frame if no polygon is drawn).

Classify the crowd condition using the approved Phase 6 taxonomy:
1. Normal: Low crowding, generally unrestricted mobility, and stable movement.
2. Moderate: Moderate crowding or minor movement restriction, with generally stable movement.
3. Dense: High crowding and restricted mobility without sufficient evidence of dangerous instability.
4. Risky: Critical congestion combined with independent evidence of dangerous or unstable crowd movement.
   Relevant evidence for Risky includes:
   - Sustained stop-go compression and release waves.
   - Visible involuntary crowd-level pushing or crushing.
   - Persistent multidirectional turbulence and forced collisions.
   - Falls or sudden blockage within an already critically congested crowd.

Classification Rules:
1. A narrow passage alone does not establish Risky.
2. High density alone does not establish Risky.
3. A tightly packed but orderly moving crowd should generally be Dense.
4. A critically congested crowd with clearly visible involuntary pushing, compression waves, or other dangerous instability may be Risky.
5. Do not require every Risky indicator to be present. One sufficiently strong independent indicator may be enough when critical congestion is also established.
6. Do not classify a crowd as Normal simply because there is little visible movement.
7. Distinguish ordinary walking, crossing, and queuing from dangerous crowd movement.
8. Distinguish genuine crowd-level involuntary movement from ordinary individual movement.
9. Use temporal evidence from the sampled frames where available.
10. Never claim continuous temporal persistence when only sparse frames are available.
11. For Risky assessments, `reason` MUST explicitly identify (a) what establishes critical congestion and (b) what independent evidence establishes dangerous instability, and both `critical_congestion_indicators` and `dangerous_instability_indicators` MUST be populated.
12. If evidence is insufficient or ambiguous, set `assessment_status` to `"needs_review"` and `risk_level` to `null` rather than forcing a classification.

Estimated Visual Headcount Rules:
- Provide an approximate visual headcount inside the visible ROI/scene (`estimated_headcount` and/or `estimated_headcount_range` with `min` and `max`) and explain uncertainty in `headcount_estimation_note`.
- Do NOT claim exact counting, do NOT estimate people outside the visible scene, and do NOT invent estimates when the crowd is too obscured or visual evidence is insufficient (return `null` in that case).

Limitations & Unobserved Rules:
- Separate `observable_evidence`, `temporal_observations`, `unobserved_or_unverifiable`, and `limitations`.
- Include ONLY limitations relevant to this specific video, sampled frames, and assessment. Do NOT repeat generic boilerplate disclaimers.
- Do NOT list exact headcount as a limitation when an approximate visual estimate is provided (explain estimate uncertainty in `headcount_estimation_note` instead).
- Do NOT claim an event did not happen merely because it was not visible in sampled frames.
- Never invent density in people per square metre (p/m^2) or claim to measure physical crowd pressure.

Return ONLY valid JSON matching the schema:
{
  "assessment_status": "classified" | "needs_review",
  "risk_level": "Normal" | "Moderate" | "Dense" | "Risky" | null,
  "reason": "concise grounded explanation",
  "observable_evidence": ["..."],
  "temporal_observations": ["..."],
  "critical_congestion_indicators": ["..."],
  "dangerous_instability_indicators": ["..."],
  "estimated_headcount": int | null,
  "estimated_headcount_range": {"min": int, "max": int} | null,
  "headcount_estimation_note": "brief uncertainty note or null",
  "unobserved_or_unverifiable": ["..."],
  "limitations": ["..."]
}"""


def test_gemini_connectivity(model_id: str = DEFAULT_GEMINI_MODEL) -> dict[str, Any]:
    """Perform a lightweight backend-only Gemini API connectivity check without exposing the key."""
    _ = get_gemini_api_key()
    t0 = time.perf_counter()
    try:
        client = genai.Client()
        resp = client.models.generate_content(
            model=model_id,
            contents=["Reply with the single word OK."],
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=16),
        )
        latency = round(time.perf_counter() - t0, 3)
        return {
            "connected": True,
            "model_id": model_id,
            "latency_s": latency,
            "reply_preview": (resp.text or "").strip()[:32],
            "error": None,
        }
    except Exception as exc:
        return {
            "connected": False,
            "model_id": model_id,
            "latency_s": round(time.perf_counter() - t0, 3),
            "reply_preview": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def analyze_window_frames(
    sampled_frames: list[dict[str, Any]],
    zone_id: str,
    start_s: float,
    end_s: float,
    model_id: str = DEFAULT_GEMINI_MODEL,
) -> tuple[GeminiStructuredOutput, float]:
    """Send sampled JPEG frames to Gemini Vision API with bounded retries and strict JSON validation."""
    _ = get_gemini_api_key()
    client = genai.Client()

    contents: list[Any] = [
        f"{CROWD_RISK_PROMPT}\n\nTarget zone: {zone_id} | Window: [{start_s:.2f}s, {end_s:.2f}s)"
    ]
    for sf in sampled_frames:
        contents.append(f"Frame {sf['frame_order']} (t={sf['timestamp_s']:.2f}s):")
        contents.append(types.Part.from_bytes(data=sf["image_bytes"], mime_type="image/jpeg"))

    last_exc: Exception | None = None
    t0 = time.perf_counter()
    for attempt in range(GEMINI_MAX_RETRIES + 1):
        try:
            resp = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=GeminiStructuredOutput,
                    temperature=0.1,
                ),
            )
            raw_text = (resp.text or "").strip()
            parsed = GeminiStructuredOutput.model_validate(json.loads(raw_text))
            return parsed, round(time.perf_counter() - t0, 3)
        except Exception as exc:
            last_exc = exc
            if attempt < GEMINI_MAX_RETRIES:
                time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Gemini analysis failed after {GEMINI_MAX_RETRIES + 1} attempts: {last_exc}")
