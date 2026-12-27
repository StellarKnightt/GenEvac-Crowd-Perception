"""FastAPI REST & WebSocket routes for GenEvac Module A."""
from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse, Response

from app.core.config import (
    ALLOWED_VIDEO_EXTENSIONS,
    FRAMES_DIR,
    MAX_UPLOAD_SIZE_BYTES,
    UPLOADS_DIR,
    ensure_runtime_dirs,
    has_gemini_api_key,
)
from app.database.db import DatabaseRepository, utc_now_iso
from app.events.module_b_adapter import ModuleBAdapter
from app.risk.gemini_service import test_gemini_connectivity
from app.schemas.models import AnalysisCreateRequest, AppSettings, RoiCreateRequest
from app.services.analysis_runner import AnalysisRunner
from app.video.processor import (
    compute_windows,
    extract_preview_frame,
    extract_video_metadata,
    load_phase6_rois,
    match_phase6_source,
)
from app.websocket.manager import ws_manager

ensure_runtime_dirs()
db = DatabaseRepository()
module_b_adapter = ModuleBAdapter(db)
runner = AnalysisRunner(db, module_b_adapter)

router = APIRouter()


def _safe_id(value: str) -> str:
    if not value or any(c in value for c in ("/", "\\", "..")):
        raise HTTPException(status_code=400, detail="Invalid identifier.")
    return value


# ── System ───────────────────────────────────────────────────────────────────

@router.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "genevac-module-a", "timestamp": utc_now_iso()}


@router.get("/api/system/status")
def system_status() -> dict[str, Any]:
    settings = db.get_settings()
    assessments = db.list_assessments()
    last_success = assessments[0]["created_at"] if assessments else None
    return {
        "backend_status": "online",
        "gemini_key_configured": has_gemini_api_key(),
        "gemini_model": settings["gemini_model"],
        "module_b_connected": False,
        "module_b_status": "Local outbox active | Awaiting Module B integration",
        "last_successful_analysis": last_success,
        "timestamp": utc_now_iso(),
    }


@router.post("/api/system/test-gemini")
def run_gemini_test() -> dict[str, Any]:
    if not has_gemini_api_key():
        raise HTTPException(status_code=400, detail="GEMINI_API_KEY is not configured in root .env.")
    settings = db.get_settings()
    return test_gemini_connectivity(model_id=settings["gemini_model"])


# ── Videos & ROIs ────────────────────────────────────────────────────────────

@router.post("/api/videos/upload")
async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
    ensure_runtime_dirs()
    orig_name = Path(file.filename or "upload.mp4").name
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}",
        )

    video_id = str(uuid.uuid4())
    stored_name = f"{video_id}{ext}"
    dest = UPLOADS_DIR / stored_name

    total_bytes = 0
    try:
        with open(dest, "wb") as out_f:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(status_code=413, detail="Uploaded file exceeds 500 MB limit.")
                out_f.write(chunk)

        meta = extract_video_metadata(dest)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid or unreadable video: {exc}")

    now = utc_now_iso()
    matched = match_phase6_source(orig_name)
    video_rec = {
        "video_id": video_id,
        "original_filename": orig_name,
        "stored_filename": stored_name,
        "file_size_bytes": total_bytes,
        "duration_s": meta["duration_s"],
        "fps": meta["fps"],
        "width": meta["width"],
        "height": meta["height"],
        "frame_count": meta["frame_count"],
        "estimated_windows_5s": meta["estimated_windows_5s"],
        "matched_phase6_source": matched,
        "created_at": now,
    }
    db.insert_video(video_rec)

    # Create default full-frame ROI automatically
    default_roi = {
        "roi_id": str(uuid.uuid4()),
        "video_id": video_id,
        "zone_id": "full_frame",
        "roi_type": "full_frame",
        "coordinates": [],
        "phase6_roi_ref": None,
        "roi_version": "default",
        "created_at": now,
    }
    db.insert_roi(default_roi)

    return {k: v for k, v in video_rec.items() if k != "stored_filename"}


@router.get("/api/videos")
def list_videos() -> list[dict[str, Any]]:
    return [{k: v for k, v in vrec.items() if k != "stored_filename"} for vrec in db.list_videos()]


@router.get("/api/videos/{video_id}")
def get_video(video_id: str) -> dict[str, Any]:
    v = db.get_video(_safe_id(video_id))
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    return {k: val for k, val in v.items() if k != "stored_filename"}


@router.get("/api/videos/{video_id}/preview")
def video_preview(
    video_id: str,
    frame: int = Query(default=0, ge=0),
    roi_id: Optional[str] = Query(default=None),
) -> Response:
    v = db.get_video(_safe_id(video_id))
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    roi_type = "full_frame"
    coords: list[list[float]] = []
    if roi_id:
        r = db.get_roi(_safe_id(roi_id))
        if r and r["video_id"] == video_id:
            roi_type = r["roi_type"]
            coords = r["coordinates"]
    is_umn = v.get("matched_phase6_source") == "UMN"
    try:
        jpeg = extract_preview_frame(
            UPLOADS_DIR / v["stored_filename"],
            frame_index=frame,
            roi_type=roi_type,
            coordinates=coords,
            is_umn=is_umn,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return Response(content=jpeg, media_type="image/jpeg")


@router.get("/api/videos/{video_id}/stream")
def stream_video(video_id: str) -> FileResponse:
    v = db.get_video(_safe_id(video_id))
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    path = UPLOADS_DIR / v["stored_filename"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video file missing.")
    return FileResponse(path)


@router.delete("/api/videos/{video_id}")
def delete_video(video_id: str) -> dict[str, Any]:
    v = db.get_video(_safe_id(video_id))
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    path = UPLOADS_DIR / v["stored_filename"]
    path.unlink(missing_ok=True)
    db.delete_video(video_id)
    return {"deleted": True, "video_id": video_id}


@router.get("/api/videos/{video_id}/roi")
def get_video_rois(video_id: str) -> dict[str, Any]:
    v = db.get_video(_safe_id(video_id))
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    custom_rois = db.list_rois_for_video(video_id)
    phase6_all = load_phase6_rois()
    matched = v.get("matched_phase6_source")
    phase6_matches = []
    if matched:
        for ref, rdata in phase6_all.items():
            if matched.lower() in ref.lower() or matched.lower() in str(rdata.get("dataset", "")).lower():
                phase6_matches.append({"roi_ref": ref, **rdata})
    return {"rois": custom_rois, "phase6_suggestions": phase6_matches}


@router.post("/api/videos/{video_id}/roi")
def create_video_roi(video_id: str, body: RoiCreateRequest) -> dict[str, Any]:
    v = db.get_video(_safe_id(video_id))
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")

    coords = body.coordinates
    roi_version = "custom"
    if body.roi_type == "phase6_approved":
        if not body.phase6_roi_ref:
            raise HTTPException(status_code=400, detail="phase6_roi_ref is required for phase6_approved ROI.")
        p6 = load_phase6_rois()
        if body.phase6_roi_ref not in p6:
            raise HTTPException(status_code=404, detail="Phase 6 ROI reference not found.")
        coords = [[float(x), float(y)] for x, y in p6[body.phase6_roi_ref]["polygon_px"]]
        roi_version = "v1.0"
    elif body.roi_type == "rectangle" and len(coords) != 2 and len(coords) != 4:
        raise HTTPException(status_code=400, detail="Rectangle ROI requires 2 corner points or 4 polygon points.")
    elif body.roi_type == "polygon" and len(coords) < 3:
        raise HTTPException(status_code=400, detail="Polygon ROI requires at least 3 points.")

    roi_rec = {
        "roi_id": str(uuid.uuid4()),
        "video_id": video_id,
        "zone_id": body.zone_id.strip(),
        "roi_type": body.roi_type,
        "coordinates": coords,
        "phase6_roi_ref": body.phase6_roi_ref,
        "roi_version": roi_version,
        "created_at": utc_now_iso(),
    }
    db.insert_roi(roi_rec)
    return roi_rec


# ── Analysis & Frames ────────────────────────────────────────────────────────

@router.post("/api/analysis")
async def start_analysis(body: AnalysisCreateRequest) -> dict[str, Any]:
    if not body.confirmed_external_api:
        raise HTTPException(
            status_code=400,
            detail="Explicit confirmation is required before sending sampled frames to Google Gemini API.",
        )
    v = db.get_video(_safe_id(body.video_id))
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")

    rois = db.list_rois_for_video(body.video_id)
    if body.roi_id:
        roi = db.get_roi(_safe_id(body.roi_id))
        if not roi or roi["video_id"] != body.video_id:
            raise HTTPException(status_code=404, detail="ROI not found for video.")
    elif rois:
        roi = rois[0]
    else:
        raise HTTPException(status_code=400, detail="No ROI defined for video.")

    windows = compute_windows(
        duration_s=float(v["duration_s"]),
        window_duration_s=body.window_duration_s,
        stride_s=body.stride_s,
        max_windows=body.max_windows,
    )
    if not windows:
        raise HTTPException(status_code=400, detail="Video duration is too short to form an analysis window.")

    now = utc_now_iso()
    analysis_id = str(uuid.uuid4())
    analysis_rec = {
        "analysis_id": analysis_id,
        "video_id": body.video_id,
        "roi_id": roi["roi_id"],
        "zone_id": roi["zone_id"],
        "mode": body.mode,
        "window_duration_s": body.window_duration_s,
        "stride_s": body.stride_s,
        "frames_per_window": body.frames_per_window,
        "max_windows": body.max_windows,
        "model_id": body.model_id,
        "status": "queued",
        "total_windows": len(windows),
        "completed_windows": 0,
        "current_window_index": 0,
        "error_message": None,
        "created_at": now,
        "updated_at": now,
    }
    db.create_analysis(analysis_rec)

    loop = asyncio.get_running_loop()
    runner.start_job(analysis_rec, v, roi, loop=loop)
    return analysis_rec


@router.get("/api/analysis")
def list_analyses() -> list[dict[str, Any]]:
    return db.list_analyses()


@router.get("/api/analysis/{analysis_id}")
def get_analysis(analysis_id: str) -> dict[str, Any]:
    a = db.get_analysis(_safe_id(analysis_id))
    if not a:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    assessments = db.list_assessments(analysis_id=analysis_id)
    return {**a, "assessments": assessments}


@router.get("/api/analysis/{analysis_id}/progress")
def get_analysis_progress(analysis_id: str) -> dict[str, Any]:
    a = db.get_analysis(_safe_id(analysis_id))
    if not a:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    return a


@router.post("/api/analysis/{analysis_id}/cancel")
def cancel_analysis(analysis_id: str) -> dict[str, Any]:
    a = db.get_analysis(_safe_id(analysis_id))
    if not a:
        raise HTTPException(status_code=404, detail="Analysis job not found.")
    signalled = runner.request_cancel(analysis_id)
    return {"analysis_id": analysis_id, "cancel_requested": signalled}


@router.get("/api/frames/{analysis_id}/{filename}")
def get_sampled_frame(analysis_id: str, filename: str) -> FileResponse:
    aid = _safe_id(analysis_id)
    fname = _safe_id(filename)
    fpath = FRAMES_DIR / aid / fname
    if not fpath.exists() or not fpath.is_file():
        raise HTTPException(status_code=404, detail="Sampled frame not found.")
    return FileResponse(fpath, media_type="image/jpeg")


# ── Assessments ──────────────────────────────────────────────────────────────

@router.get("/api/assessments")
def list_assessments(
    risk_level: Optional[str] = None,
    source: Optional[str] = None,
    zone: Optional[str] = None,
    search: Optional[str] = None,
) -> list[dict[str, Any]]:
    return db.list_assessments(risk_level=risk_level, source_name=source, zone_id=zone, search=search)


@router.get("/api/assessments/{assessment_id}")
def get_assessment(assessment_id: str) -> dict[str, Any]:
    a = db.get_assessment(_safe_id(assessment_id))
    if not a:
        raise HTTPException(status_code=404, detail="Assessment not found.")
    return a


@router.get("/api/assessments/{assessment_id}/export")
def export_assessment(assessment_id: str) -> Response:
    a = db.get_assessment(_safe_id(assessment_id))
    if not a:
        raise HTTPException(status_code=404, detail="Assessment not found.")
    return Response(
        content=json.dumps(a, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="assessment_{assessment_id}.json"'},
    )


# ── Events & Module B Outbox ─────────────────────────────────────────────────

@router.get("/api/events")
def list_events(
    risk_level: Optional[str] = None,
    delivery_status: Optional[str] = None,
    event_type: Optional[str] = None,
) -> list[dict[str, Any]]:
    return db.list_events(risk_level=risk_level, delivery_status=delivery_status, event_type=event_type)


@router.get("/api/events/export")
def export_events() -> Response:
    events = db.list_events()
    return Response(
        content=json.dumps(events, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="genevac_events.json"'},
    )


@router.get("/api/events/{event_id}")
def get_event(event_id: str) -> dict[str, Any]:
    e = db.get_event(_safe_id(event_id))
    if not e:
        raise HTTPException(status_code=404, detail="Event not found.")
    return e


@router.get("/api/module-b/outbox")
def get_module_b_outbox() -> dict[str, Any]:
    events = db.list_events()
    return {
        "integration_enabled": False,
        "status_message": "Local event generated | Awaiting Module B integration",
        "total_events": len(events),
        "events": events,
    }


@router.get("/api/module-b/outbox/export")
def export_module_b_outbox(fmt: str = Query(default="jsonl", pattern="^(json|jsonl)$")) -> Response:
    events = db.list_events()
    if fmt == "json":
        payloads = [e["payload"] for e in events]
        return Response(
            content=json.dumps(payloads, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="module_b_outbox.json"'},
        )
    content = "\n".join(json.dumps(e["payload"]) for e in events)
    return PlainTextResponse(
        content=content,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="module_b_outbox.jsonl"'},
    )


# ── Analytics ────────────────────────────────────────────────────────────────

@router.get("/api/analytics/overview")
def analytics_overview() -> dict[str, Any]:
    analyses = db.list_analyses()
    assessments = db.list_assessments()
    events = db.list_events()
    counts = {"Normal": 0, "Moderate": 0, "Dense": 0, "Risky": 0, "needs_review": 0}
    for a in assessments:
        if a["assessment_status"] == "needs_review":
            counts["needs_review"] += 1
        elif a["risk_level"] in counts:
            counts[a["risk_level"]] += 1
    avg_latency = (
        round(sum(float(a["processing_time_s"]) for a in assessments) / len(assessments), 3)
        if assessments
        else 0.0
    )
    return {
        "total_sessions": len(analyses),
        "total_assessments": len(assessments),
        "normal_count": counts["Normal"],
        "moderate_count": counts["Moderate"],
        "dense_count": counts["Dense"],
        "risky_count": counts["Risky"],
        "needs_review_count": counts["needs_review"],
        "total_events": len(events),
        "average_latency_s": avg_latency,
        "last_analysis_at": assessments[0]["created_at"] if assessments else None,
    }


@router.get("/api/analytics/risk-distribution")
def analytics_risk_distribution() -> list[dict[str, Any]]:
    assessments = db.list_assessments()
    counts = {"Normal": 0, "Moderate": 0, "Dense": 0, "Risky": 0, "Needs Review": 0}
    for a in assessments:
        if a["assessment_status"] == "needs_review":
            counts["Needs Review"] += 1
        elif a["risk_level"] in counts:
            counts[a["risk_level"]] += 1
    return [{"risk_level": k, "count": v} for k, v in counts.items()]


@router.get("/api/analytics/risk-trends")
def analytics_risk_trends() -> list[dict[str, Any]]:
    assessments = list(reversed(db.list_assessments()))
    score_map = {"Normal": 1, "Moderate": 2, "Dense": 3, "Risky": 4}
    return [
        {
            "index": i + 1,
            "created_at": a["created_at"],
            "window_label": f"{a['start_seconds']}s-{a['end_seconds']}s",
            "risk_level": a["risk_level"] or "Needs Review",
            "severity_score": score_map.get(a["risk_level"], 0),
            "processing_time_s": a["processing_time_s"],
        }
        for i, a in enumerate(assessments)
    ]


@router.get("/api/analytics/sources")
def analytics_sources() -> dict[str, Any]:
    assessments = db.list_assessments()
    by_source: dict[str, int] = {}
    by_zone: dict[str, int] = {}
    for a in assessments:
        by_source[a["source_name"]] = by_source.get(a["source_name"], 0) + 1
        by_zone[a["zone_id"]] = by_zone.get(a["zone_id"], 0) + 1
    return {
        "by_source": [{"name": k, "count": v} for k, v in by_source.items()],
        "by_zone": [{"name": k, "count": v} for k, v in by_zone.items()],
    }


# ── Settings ─────────────────────────────────────────────────────────────────

@router.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return db.get_settings()


@router.put("/api/settings")
def update_settings(body: AppSettings) -> dict[str, Any]:
    return db.update_settings(body.model_dump(exclude={"storage_path"}))


# ── WebSocket ────────────────────────────────────────────────────────────────

@router.websocket("/ws/analysis/{analysis_id}")
async def analysis_ws(websocket: WebSocket, analysis_id: str) -> None:
    await ws_manager.connect(analysis_id, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(analysis_id, websocket)

