"""Automated backend test suite for GenEvac Module A FastAPI application (zero live API calls)."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.database.db import DatabaseRepository
from app.events.module_b_adapter import ModuleBAdapter
from app.main import app
from app.schemas.models import GeminiStructuredOutput, HeadcountRange, ModuleBEvent
from app.services.analysis_runner import AnalysisRunner
from app.video.processor import compute_windows


def _make_synthetic_mp4(path: Path, fps: float = 10.0, num_frames: int = 60, w: int = 320, h: int = 240) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), "OpenCV VideoWriter failed"
    for i in range(num_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 4) % 255
        cv2.putText(frame, f"F{i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    uploads = tmp_path / "uploads"
    frames = tmp_path / "frames"
    outbox = tmp_path / "outbox"
    uploads.mkdir()
    frames.mkdir()
    outbox.mkdir()
    db_file = tmp_path / "test_app.sqlite"

    test_db = DatabaseRepository(db_file)
    test_adapter = ModuleBAdapter(test_db, outbox_dir=outbox)
    test_runner = AnalysisRunner(test_db, test_adapter)

    monkeypatch.setattr(routes, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(routes, "FRAMES_DIR", frames)
    monkeypatch.setattr(routes, "db", test_db)
    monkeypatch.setattr(routes, "module_b_adapter", test_adapter)
    monkeypatch.setattr(routes, "runner", test_runner)
    monkeypatch.setattr("app.services.analysis_runner.UPLOADS_DIR", uploads)
    monkeypatch.setattr("app.services.analysis_runner.FRAMES_DIR", frames)

    with TestClient(app) as client:
        yield client, tmp_path


def test_health_and_system_status(isolated_client):
    client, _ = isolated_client
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    s = client.get("/api/system/status")
    assert s.status_code == 200
    assert s.json()["module_b_connected"] is False


def test_video_upload_validation_and_metadata(isolated_client):
    client, tmp_path = isolated_client

    # Reject invalid extension
    bad = client.post("/api/videos/upload", files={"file": ("bad.txt", b"not a video", "text/plain")})
    assert bad.status_code == 400

    # Valid synthetic MP4 (6.0s at 10 FPS)
    vid_path = tmp_path / "demo_clip.mp4"
    _make_synthetic_mp4(vid_path, fps=10.0, num_frames=60)
    with open(vid_path, "rb") as f:
        res = client.post("/api/videos/upload", files={"file": ("demo_clip.mp4", f, "video/mp4")})
    assert res.status_code == 200
    meta = res.json()
    assert meta["width"] == 320 and meta["height"] == 240
    assert meta["frame_count"] == 60
    assert meta["duration_s"] == pytest.approx(6.0, abs=0.2)

    # Preview frame check
    prev = client.get(f"/api/videos/{meta['video_id']}/preview?frame=5")
    assert prev.status_code == 200
    assert prev.headers["content-type"] == "image/jpeg"


def test_incomplete_video_windows():
    # 3.2s video with 5.0s nominal window -> 1 incomplete window
    wins = compute_windows(duration_s=3.2, window_duration_s=5.0, stride_s=5.0, max_windows=5)
    assert len(wins) == 1
    assert wins[0][3] is True and wins[0][1] == 0.0 and wins[0][2] == 3.2

    # 12.0s video with 5.0s window / 5.0s stride -> 2 complete windows
    wins2 = compute_windows(duration_s=12.0, window_duration_s=5.0, stride_s=5.0, max_windows=5)
    assert len(wins2) == 2
    assert all(w[3] is False for w in wins2)


def test_roi_and_full_mocked_analysis_pipeline(isolated_client):
    client, tmp_path = isolated_client
    vid_path = tmp_path / "sample.mp4"
    _make_synthetic_mp4(vid_path, fps=10.0, num_frames=60)
    with open(vid_path, "rb") as f:
        vid = client.post("/api/videos/upload", files={"file": ("sample.mp4", f, "video/mp4")}).json()

    # Create polygon ROI
    roi_res = client.post(
        f"/api/videos/{vid['video_id']}/roi",
        json={"zone_id": "test_zone", "roi_type": "polygon", "coordinates": [[10, 10], [200, 10], [200, 200], [10, 200]]},
    )
    assert roi_res.status_code == 200
    roi = roi_res.json()

    # Require explicit confirmation
    unconf = client.post("/api/analysis", json={"video_id": vid["video_id"], "roi_id": roi["roi_id"], "confirmed_external_api": False})
    assert unconf.status_code == 400

    mock_out = GeminiStructuredOutput(
        assessment_status="classified",
        risk_level="Dense",
        reason="Mocked dense steady crowd inside ROI.",
        observable_evidence=["High packing inside polygon"],
        temporal_observations=["Steady progression across 5 frames"],
        unobserved_or_unverifiable=["Continuous motion between 1s frames"],
        limitations=["Sparse 5-frame sampling"],
    )

    with patch("app.services.analysis_runner.analyze_window_frames", return_value=(mock_out, 0.12)):
        start_res = client.post(
            "/api/analysis",
            json={
                "video_id": vid["video_id"],
                "roi_id": roi["roi_id"],
                "window_duration_s": 5.0,
                "stride_s": 5.0,
                "frames_per_window": 5,
                "max_windows": 5,
                "confirmed_external_api": True,
            },
        )
        assert start_res.status_code == 200
        aid = start_res.json()["analysis_id"]

        for _ in range(40):
            prog = client.get(f"/api/analysis/{aid}/progress").json()
            if prog["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

    assert prog["status"] == "completed"
    assert prog["completed_windows"] == 1

    # Verify assessment & sampled frames
    assessments = client.get("/api/assessments").json()
    assert len(assessments) == 1
    a = assessments[0]
    assert a["risk_level"] == "Dense"
    assert len(a["sampled_frames"]) == 5

    # Verify Module B event schema & null signals (never 0)
    events = client.get("/api/events").json()
    assert len(events) == 1
    ev = ModuleBEvent.model_validate(events[0]["payload"])
    assert ev.schema_version == "1.0"
    assert ev.signals.person_count is None
    assert ev.signals.crowd_density is None
    assert "Awaiting Module B integration" in events[0]["delivery_status"]

    # Outbox export check
    outbox_jsonl = client.get("/api/module-b/outbox/export?fmt=jsonl")
    assert outbox_jsonl.status_code == 200
    assert len(outbox_jsonl.text.strip().splitlines()) == 1


def test_needs_review_and_error_handling(isolated_client):
    client, tmp_path = isolated_client
    vid_path = tmp_path / "short.mp4"
    _make_synthetic_mp4(vid_path, fps=10.0, num_frames=40)
    with open(vid_path, "rb") as f:
        vid = client.post("/api/videos/upload", files={"file": ("short.mp4", f, "video/mp4")}).json()

    needs_review_out = GeminiStructuredOutput(
        assessment_status="needs_review",
        risk_level=None,
        reason="Insufficient visibility to classify reliably.",
        observable_evidence=[],
        temporal_observations=[],
        unobserved_or_unverifiable=["Instability between frames"],
        limitations=["Short trailing segment"],
    )

    with patch("app.services.analysis_runner.analyze_window_frames", return_value=(needs_review_out, 0.08)):
        aid = client.post(
            "/api/analysis",
            json={"video_id": vid["video_id"], "confirmed_external_api": True},
        ).json()["analysis_id"]

        for _ in range(40):
            prog = client.get(f"/api/analysis/{aid}/progress").json()
            if prog["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

    assert prog["status"] == "completed"
    ov = client.get("/api/analytics/overview").json()
    assert ov["needs_review_count"] == 1
    assert ov["risky_count"] == 0

    # Gemini failure path -> marks job failed cleanly
    with patch("app.services.analysis_runner.analyze_window_frames", side_effect=RuntimeError("Quota exceeded")):
        aid2 = client.post(
            "/api/analysis",
            json={"video_id": vid["video_id"], "confirmed_external_api": True},
        ).json()["analysis_id"]
        for _ in range(40):
            prog2 = client.get(f"/api/analysis/{aid2}/progress").json()
            if prog2["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)
    assert prog2["status"] == "failed"
    assert "Quota exceeded" in (prog2["error_message"] or "")


def test_settings_default_roi_mode_persistence(isolated_client):
    client, _ = isolated_client
    s0 = client.get("/api/settings").json()
    assert s0["default_roi_mode"] == "full_frame"

    updated = {
        "gemini_model": s0["gemini_model"],
        "default_window_duration_s": 5.0,
        "default_stride_s": 5.0,
        "default_max_windows": 5,
        "default_roi_mode": "polygon",
        "module_b_enabled": False,
        "module_b_endpoint_url": None,
        "storage_path": s0["storage_path"],
    }
    put_res = client.put("/api/settings", json=updated)
    assert put_res.status_code == 200
    assert put_res.json()["default_roi_mode"] == "polygon"

    s1 = client.get("/api/settings").json()
    assert s1["default_roi_mode"] == "polygon"


def test_headcount_risky_and_orderly_dense_validation():
    # 1. Estimated headcount + range
    dense_hc = GeminiStructuredOutput(
        assessment_status="classified",
        risk_level="Dense",
        reason="Tightly packed but orderly moving crowd.",
        observable_evidence=["Minimal spacing between pedestrians"],
        temporal_observations=["Steady forward progression across 5 frames"],
        estimated_headcount=90,
        estimated_headcount_range=HeadcountRange(min=80, max=100),
        headcount_estimation_note="AI visual estimate; occlusion may affect accuracy.",
        unobserved_or_unverifiable=[],
        limitations=[],
    )
    assert dense_hc.estimated_headcount == 90
    assert dense_hc.estimated_headcount_range.min == 80

    # 2. Unavailable headcount (null)
    no_hc = GeminiStructuredOutput(
        assessment_status="classified",
        risk_level="Dense",
        reason="Orderly dense crowd with heavy overhead shadow obscuring individuals.",
        observable_evidence=["Dense packing"],
        temporal_observations=["Orderly movement"],
        estimated_headcount=None,
        estimated_headcount_range=None,
        headcount_estimation_note="Crowd too obscured for visual count estimate.",
    )
    assert no_hc.estimated_headcount is None

    # 3. Risky requires BOTH critical congestion AND independent instability
    risky_ok = GeminiStructuredOutput(
        assessment_status="classified",
        risk_level="Risky",
        reason="Critical congestion with sustained stop-go compression waves.",
        observable_evidence=["Zero maneuverability in bottleneck"],
        temporal_observations=["Back-and-forth surging across Frames 1-5"],
        critical_congestion_indicators=["Continuous body-to-body compression in narrow throat"],
        dangerous_instability_indicators=["Sustained stop-go compression waves"],
        estimated_headcount=45,
        headcount_estimation_note="Approximate visual count inside ROI.",
    )
    assert risky_ok.risk_level == "Risky"

    with pytest.raises(ValueError):
        GeminiStructuredOutput(
            assessment_status="classified",
            risk_level="Risky",
            reason="High density only",
            critical_congestion_indicators=["Tightly packed"],
            dangerous_instability_indicators=[],
        )


def test_backward_compatibility_and_new_field_persistence(isolated_client, tmp_path: Path):
    client, _ = isolated_client

    # Simulate legacy SQLite DB without new headcount/indicator columns
    legacy_db_path = tmp_path / "legacy.sqlite"
    conn = sqlite3.connect(str(legacy_db_path))
    conn.executescript(
        """
        CREATE TABLE videos (video_id TEXT PRIMARY KEY, original_filename TEXT, stored_filename TEXT, file_size_bytes INTEGER, duration_s REAL, fps REAL, width INTEGER, height INTEGER, frame_count INTEGER, estimated_windows_5s INTEGER, matched_phase6_source TEXT, created_at TEXT);
        CREATE TABLE rois (roi_id TEXT PRIMARY KEY, video_id TEXT, zone_id TEXT, roi_type TEXT, coordinates_json TEXT, phase6_roi_ref TEXT, roi_version TEXT, created_at TEXT);
        CREATE TABLE analyses (analysis_id TEXT PRIMARY KEY, video_id TEXT, roi_id TEXT, zone_id TEXT, mode TEXT, window_duration_s REAL, stride_s REAL, frames_per_window INTEGER, max_windows INTEGER, model_id TEXT, status TEXT, total_windows INTEGER, completed_windows INTEGER, current_window_index INTEGER, error_message TEXT, created_at TEXT, updated_at TEXT);
        CREATE TABLE assessments (assessment_id TEXT PRIMARY KEY, analysis_id TEXT, video_id TEXT, source_name TEXT, zone_id TEXT, window_index INTEGER, start_seconds REAL, end_seconds REAL, sampled_timestamps_json TEXT, sampled_frames_json TEXT, assessment_status TEXT, risk_level TEXT, reason TEXT, observable_evidence_json TEXT, temporal_observations_json TEXT, unobserved_json TEXT, limitations_json TEXT, model_id TEXT, processing_time_s REAL, created_at TEXT);
        CREATE TABLE events (event_id TEXT PRIMARY KEY, assessment_id TEXT, analysis_id TEXT, event_type TEXT, risk_level TEXT, source_name TEXT, zone_id TEXT, delivery_status TEXT, payload_json TEXT, created_at TEXT);
        INSERT INTO assessments VALUES ('leg-1', 'a-1', 'v-1', 'old.mp4', 'zone1', 0, 0.0, 5.0, '[0.5]', '[]', 'classified', 'Dense', 'Legacy dense record', '["Packed"]', '["Steady"]', '[]', '[]', 'gemini-3.5-flash-lite', 1.2, '2026-01-01T00:00:00Z');
        """
    )
    conn.commit()
    conn.close()

    migrated = DatabaseRepository(legacy_db_path)
    leg = migrated.get_assessment("leg-1")
    assert leg is not None
    assert leg["risk_level"] == "Dense"
    assert leg["estimated_headcount"] is None
    assert leg["critical_congestion_indicators"] == []

    # Persist & retrieve new fields via API
    vid_path = tmp_path / "new_fields.mp4"
    _make_synthetic_mp4(vid_path, fps=10.0, num_frames=60)
    with open(vid_path, "rb") as f:
        vid = client.post("/api/videos/upload", files={"file": ("new_fields.mp4", f, "video/mp4")}).json()

    risky_mock = GeminiStructuredOutput(
        assessment_status="classified",
        risk_level="Risky",
        reason="Critical congestion with visible involuntary pushing.",
        observable_evidence=["Extreme packing"],
        temporal_observations=["Lurching across frames"],
        critical_congestion_indicators=["Zero free floor space"],
        dangerous_instability_indicators=["Involuntary crowd-level pushing"],
        estimated_headcount=90,
        estimated_headcount_range=HeadcountRange(min=80, max=100),
        headcount_estimation_note="AI visual estimate; occlusion affects accuracy.",
    )
    with patch("app.services.analysis_runner.analyze_window_frames", return_value=(risky_mock, 0.15)):
        aid = client.post(
            "/api/analysis",
            json={"video_id": vid["video_id"], "confirmed_external_api": True},
        ).json()["analysis_id"]
        for _ in range(40):
            prog = client.get(f"/api/analysis/{aid}/progress").json()
            if prog["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)
    assert prog["status"] == "completed"

    items = client.get("/api/assessments").json()
    assert len(items) == 1
    detail = client.get(f"/api/assessments/{items[0]['assessment_id']}").json()
    assert detail["estimated_headcount"] == 90
    assert detail["estimated_headcount_range"] == {"min": 80, "max": 100}
    assert detail["critical_congestion_indicators"] == ["Zero free floor space"]
    assert detail["dangerous_instability_indicators"] == ["Involuntary crowd-level pushing"]
    assert detail["event_id"] is not None
    assert "Awaiting Module B integration" in detail["event_delivery_status"]


def test_headcount_sanitization_and_preservation(isolated_client, tmp_path: Path):
    client, _ = isolated_client

    # 1. Valid headcount without a range
    v_no_range = GeminiStructuredOutput.model_validate(
        {
            "assessment_status": "classified",
            "risk_level": "Normal",
            "reason": "Sparse flow",
            "estimated_headcount": 12,
            "estimated_headcount_range": None,
            "headcount_estimation_note": "AI visual estimate.",
        }
    )
    assert v_no_range.estimated_headcount == 12
    assert v_no_range.estimated_headcount_range is None

    # 2. Valid headcount within a range (inclusive boundary)
    v_in_range = GeminiStructuredOutput.model_validate(
        {
            "assessment_status": "classified",
            "risk_level": "Moderate",
            "reason": "Orderly queue",
            "estimated_headcount": 50,
            "estimated_headcount_range": {"min": 50, "max": 70},
        }
    )
    assert v_in_range.estimated_headcount == 50
    assert v_in_range.estimated_headcount_range.min == 50

    # 3-9. Invalid / contradictory / implausible headcounts must be discarded without failing assessment
    invalid_payloads = [
        # 3. Headcount outside its range
        {"estimated_headcount": 40, "estimated_headcount_range": {"min": 50, "max": 70}},
        # 4. Minimum greater than maximum
        {"estimated_headcount": None, "estimated_headcount_range": {"min": 90, "max": 60}},
        # 5. Negative estimate
        {"estimated_headcount": -5, "estimated_headcount_range": None},
        # 6. Fractional estimate
        {"estimated_headcount": 12.5, "estimated_headcount_range": None},
        # 7. Negative range boundary
        {"estimated_headcount": 10, "estimated_headcount_range": {"min": -1, "max": 20}},
        # 8. Estimate exceeding 100,000
        {"estimated_headcount": 100001, "estimated_headcount_range": None},
        # 9. Range boundary exceeding 100,000
        {"estimated_headcount": 500, "estimated_headcount_range": {"min": 400, "max": 150000}},
    ]
    for bad_hc in invalid_payloads:
        out = GeminiStructuredOutput.model_validate(
            {
                "assessment_status": "classified",
                "risk_level": "Dense",
                "reason": "Tightly packed orderly crowd.",
                **bad_hc,
            }
        )
        assert out.risk_level == "Dense"
        assert out.estimated_headcount is None
        assert out.estimated_headcount_range is None
        assert out.headcount_estimation_note is not None and "Discarded" in out.headcount_estimation_note

    # 10. Invalid headcount with otherwise valid Risky assessment -> Risky preserved
    risky_bad_hc = GeminiStructuredOutput.model_validate(
        {
            "assessment_status": "classified",
            "risk_level": "Risky",
            "reason": "Critical congestion with stop-go shockwaves.",
            "critical_congestion_indicators": ["Zero free space"],
            "dangerous_instability_indicators": ["Stop-go compression waves"],
            "estimated_headcount": 999999,
            "estimated_headcount_range": {"min": 50, "max": 100},
        }
    )
    assert risky_bad_hc.risk_level == "Risky"
    assert risky_bad_hc.estimated_headcount is None
    assert risky_bad_hc.estimated_headcount_range is None

    # 11. Invalid headcount with Dense persisted end-to-end without invalidating pipeline
    vid_path = tmp_path / "hc_sanitized.mp4"
    _make_synthetic_mp4(vid_path, fps=10.0, num_frames=60)
    with open(vid_path, "rb") as f:
        vid = client.post("/api/videos/upload", files={"file": ("hc_sanitized.mp4", f, "video/mp4")}).json()

    with patch("app.services.analysis_runner.analyze_window_frames", return_value=(out, 0.1)):
        aid = client.post(
            "/api/analysis",
            json={"video_id": vid["video_id"], "confirmed_external_api": True},
        ).json()["analysis_id"]
        for _ in range(40):
            prog = client.get(f"/api/analysis/{aid}/progress").json()
            if prog["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)
    assert prog["status"] == "completed"
    saved = client.get("/api/assessments").json()[0]
    assert saved["risk_level"] == "Dense"
    assert saved["estimated_headcount"] is None
    assert saved["estimated_headcount_range"] is None
    assert "Discarded" in (saved["headcount_estimation_note"] or "")




