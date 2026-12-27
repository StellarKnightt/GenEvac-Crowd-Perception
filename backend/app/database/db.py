"""Modular SQLite persistence layer for GenEvac Module A."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.core.config import DB_PATH, DEFAULT_GEMINI_MODEL


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseRepository:
    """SQLite repository designed for easy swap to PostgreSQL later."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    video_id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    duration_s REAL NOT NULL,
                    fps REAL NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    frame_count INTEGER NOT NULL,
                    estimated_windows_5s INTEGER NOT NULL,
                    matched_phase6_source TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rois (
                    roi_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    roi_type TEXT NOT NULL,
                    coordinates_json TEXT NOT NULL,
                    phase6_roi_ref TEXT,
                    roi_version TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    roi_id TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    window_duration_s REAL NOT NULL,
                    stride_s REAL NOT NULL,
                    frames_per_window INTEGER NOT NULL,
                    max_windows INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    total_windows INTEGER NOT NULL,
                    completed_windows INTEGER NOT NULL,
                    current_window_index INTEGER NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS assessments (
                    assessment_id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    window_index INTEGER NOT NULL,
                    start_seconds REAL NOT NULL,
                    end_seconds REAL NOT NULL,
                    sampled_timestamps_json TEXT NOT NULL,
                    sampled_frames_json TEXT NOT NULL,
                    assessment_status TEXT NOT NULL,
                    risk_level TEXT,
                    reason TEXT NOT NULL,
                    observable_evidence_json TEXT NOT NULL,
                    temporal_observations_json TEXT NOT NULL,
                    unobserved_json TEXT NOT NULL,
                    limitations_json TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    processing_time_s REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    assessment_id TEXT NOT NULL,
                    analysis_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    risk_level TEXT,
                    source_name TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    delivery_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                """
            )
            # Safe additive migration for existing SQLite databases
            existing_cols = {
                r[1] for r in conn.execute("PRAGMA table_info(assessments)").fetchall()
            }
            migrations = [
                ("critical_congestion_indicators_json", "TEXT DEFAULT '[]'"),
                ("dangerous_instability_indicators_json", "TEXT DEFAULT '[]'"),
                ("estimated_headcount", "INTEGER"),
                ("estimated_headcount_range_json", "TEXT"),
                ("headcount_estimation_note", "TEXT"),
            ]
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE assessments ADD COLUMN {col_name} {col_def}")

    # ── Videos ───────────────────────────────────────────────────────────────

    def insert_video(self, v: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO videos (
                    video_id, original_filename, stored_filename, file_size_bytes,
                    duration_s, fps, width, height, frame_count, estimated_windows_5s,
                    matched_phase6_source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    v["video_id"], v["original_filename"], v["stored_filename"],
                    v["file_size_bytes"], v["duration_s"], v["fps"], v["width"],
                    v["height"], v["frame_count"], v["estimated_windows_5s"],
                    v.get("matched_phase6_source"), v["created_at"],
                ),
            )

    def list_videos(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM videos ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_video(self, video_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
        return dict(row) if row else None

    def delete_video(self, video_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
            conn.execute("DELETE FROM rois WHERE video_id = ?", (video_id,))
        return cur.rowcount > 0

    # ── ROIs ─────────────────────────────────────────────────────────────────

    def insert_roi(self, r: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rois (
                    roi_id, video_id, zone_id, roi_type, coordinates_json,
                    phase6_roi_ref, roi_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r["roi_id"], r["video_id"], r["zone_id"], r["roi_type"],
                    json.dumps(r["coordinates"]), r.get("phase6_roi_ref"),
                    r["roi_version"], r["created_at"],
                ),
            )

    def list_rois_for_video(self, video_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM rois WHERE video_id = ? ORDER BY created_at DESC", (video_id,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["coordinates"] = json.loads(d.pop("coordinates_json"))
            out.append(d)
        return out

    def get_roi(self, roi_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM rois WHERE roi_id = ?", (roi_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["coordinates"] = json.loads(d.pop("coordinates_json"))
        return d

    # ── Analyses ─────────────────────────────────────────────────────────────

    def create_analysis(self, a: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analyses (
                    analysis_id, video_id, roi_id, zone_id, mode, window_duration_s,
                    stride_s, frames_per_window, max_windows, model_id, status,
                    total_windows, completed_windows, current_window_index,
                    error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    a["analysis_id"], a["video_id"], a["roi_id"], a["zone_id"],
                    a["mode"], a["window_duration_s"], a["stride_s"],
                    a["frames_per_window"], a["max_windows"], a["model_id"],
                    a["status"], a["total_windows"], a["completed_windows"],
                    a["current_window_index"], a.get("error_message"),
                    a["created_at"], a["updated_at"],
                ),
            )

    def update_analysis_progress(
        self,
        analysis_id: str,
        status: str,
        completed_windows: int,
        current_window_index: int,
        error_message: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE analyses
                SET status = ?, completed_windows = ?, current_window_index = ?,
                    error_message = ?, updated_at = ?
                WHERE analysis_id = ?
                """,
                (status, completed_windows, current_window_index, error_message, utc_now_iso(), analysis_id),
            )

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()
        return dict(row) if row else None

    def list_analyses(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM analyses ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    # ── Assessments ──────────────────────────────────────────────────────────

    def insert_assessment(self, a: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO assessments (
                    assessment_id, analysis_id, video_id, source_name, zone_id,
                    window_index, start_seconds, end_seconds, sampled_timestamps_json,
                    sampled_frames_json, assessment_status, risk_level, reason,
                    observable_evidence_json, temporal_observations_json,
                    critical_congestion_indicators_json, dangerous_instability_indicators_json,
                    estimated_headcount, estimated_headcount_range_json, headcount_estimation_note,
                    unobserved_json, limitations_json, model_id, processing_time_s, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    a["assessment_id"], a["analysis_id"], a["video_id"], a["source_name"],
                    a["zone_id"], a["window_index"], a["start_seconds"], a["end_seconds"],
                    json.dumps(a["sampled_timestamps"]), json.dumps(a["sampled_frames"]),
                    a["assessment_status"], a.get("risk_level"), a["reason"],
                    json.dumps(a["observable_evidence"]), json.dumps(a["temporal_observations"]),
                    json.dumps(a.get("critical_congestion_indicators", [])),
                    json.dumps(a.get("dangerous_instability_indicators", [])),
                    a.get("estimated_headcount"),
                    json.dumps(a["estimated_headcount_range"]) if a.get("estimated_headcount_range") is not None else None,
                    a.get("headcount_estimation_note"),
                    json.dumps(a["unobserved_or_unverifiable"]), json.dumps(a["limitations"]),
                    a["model_id"], a["processing_time_s"], a["created_at"],
                ),
            )

    def _hydrate_assessment(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["sampled_timestamps"] = json.loads(d.pop("sampled_timestamps_json"))
        d["sampled_frames"] = json.loads(d.pop("sampled_frames_json"))
        d["observable_evidence"] = json.loads(d.pop("observable_evidence_json"))
        d["temporal_observations"] = json.loads(d.pop("temporal_observations_json"))
        cc_raw = d.pop("critical_congestion_indicators_json", None)
        di_raw = d.pop("dangerous_instability_indicators_json", None)
        hr_raw = d.pop("estimated_headcount_range_json", None)
        d["critical_congestion_indicators"] = json.loads(cc_raw) if cc_raw else []
        d["dangerous_instability_indicators"] = json.loads(di_raw) if di_raw else []
        d["estimated_headcount_range"] = json.loads(hr_raw) if hr_raw else None
        d["unobserved_or_unverifiable"] = json.loads(d.pop("unobserved_json"))
        d["limitations"] = json.loads(d.pop("limitations_json"))
        return d

    def list_assessments(
        self,
        risk_level: str | None = None,
        source_name: str | None = None,
        zone_id: str | None = None,
        search: str | None = None,
        analysis_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM assessments WHERE 1=1"
        params: list[Any] = []
        if risk_level:
            if risk_level == "needs_review":
                query += " AND assessments.assessment_status = 'needs_review'"
            else:
                query += " AND assessments.risk_level = ?"
                params.append(risk_level)
        if source_name:
            query += " AND assessments.source_name LIKE ?"
            params.append(f"%{source_name}%")
        if zone_id:
            query += " AND assessments.zone_id = ?"
            params.append(zone_id)
        if analysis_id:
            query += " AND assessments.analysis_id = ?"
            params.append(analysis_id)
        if search:
            query += " AND (assessments.assessment_id LIKE ? OR assessments.source_name LIKE ? OR assessments.reason LIKE ?)"
            params.extend([f"%{search}%", f"%{search}%", f"%{search}%"])
        query += " ORDER BY assessments.created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(
                query.replace(
                    "SELECT * FROM assessments",
                    """
                    SELECT assessments.*,
                           events.event_id AS event_id,
                           events.delivery_status AS event_delivery_status,
                           rois.roi_type AS roi_type,
                           rois.coordinates_json AS roi_coordinates_json
                    FROM assessments
                    LEFT JOIN events ON events.assessment_id = assessments.assessment_id
                    LEFT JOIN analyses ON analyses.analysis_id = assessments.analysis_id
                    LEFT JOIN rois ON rois.roi_id = analyses.roi_id
                    """,
                ),
                params,
            ).fetchall()
        out = []
        for r in rows:
            d = self._hydrate_assessment(r)
            rc = d.pop("roi_coordinates_json", None)
            d["roi_coordinates"] = json.loads(rc) if rc else []
            out.append(d)
        return out

    def get_assessment(self, assessment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT assessments.*,
                       events.event_id AS event_id,
                       events.delivery_status AS event_delivery_status,
                       rois.roi_type AS roi_type,
                       rois.coordinates_json AS roi_coordinates_json
                FROM assessments
                LEFT JOIN events ON events.assessment_id = assessments.assessment_id
                LEFT JOIN analyses ON analyses.analysis_id = assessments.analysis_id
                LEFT JOIN rois ON rois.roi_id = analyses.roi_id
                WHERE assessments.assessment_id = ?
                """,
                (assessment_id,),
            ).fetchone()
        if not row:
            return None
        d = self._hydrate_assessment(row)
        rc = d.pop("roi_coordinates_json", None)
        d["roi_coordinates"] = json.loads(rc) if rc else []
        return d

    # ── Events ───────────────────────────────────────────────────────────────

    def insert_event(self, e: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO events (
                    event_id, assessment_id, analysis_id, event_type, risk_level,
                    source_name, zone_id, delivery_status, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    e["event_id"], e["assessment_id"], e["analysis_id"], e["event_type"],
                    e.get("risk_level"), e["source_name"], e["zone_id"],
                    e["delivery_status"], json.dumps(e["payload"]), e["created_at"],
                ),
            )

    def list_events(
        self,
        risk_level: str | None = None,
        delivery_status: str | None = None,
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM events WHERE 1=1"
        params: list[Any] = []
        if risk_level:
            if risk_level == "needs_review":
                query += " AND risk_level IS NULL"
            else:
                query += " AND risk_level = ?"
                params.append(risk_level)
        if delivery_status:
            query += " AND delivery_status = ?"
            params.append(delivery_status)
        if event_type:
            query += " AND event_type = ?"
            params.append(event_type)
        query += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["payload"] = json.loads(d.pop("payload_json"))
        return d

    # ── Settings ─────────────────────────────────────────────────────────────

    def get_settings(self) -> dict[str, Any]:
        defaults = {
            "gemini_model": DEFAULT_GEMINI_MODEL,
            "default_window_duration_s": 5.0,
            "default_stride_s": 5.0,
            "default_max_windows": 5,
            "default_roi_mode": "full_frame",
            "module_b_enabled": False,
            "module_b_endpoint_url": None,
            "storage_path": str(self.db_path.parent),
        }
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
        for r in rows:
            defaults[r["key"]] = json.loads(r["value_json"])
        defaults["storage_path"] = str(self.db_path.parent)
        return defaults

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        allowed_keys = {
            "gemini_model",
            "default_window_duration_s",
            "default_stride_s",
            "default_max_windows",
            "default_roi_mode",
            "module_b_enabled",
            "module_b_endpoint_url",
        }
        with self._connect() as conn:
            for k, v in updates.items():
                if k in allowed_keys:
                    conn.execute(
                        "INSERT INTO settings (key, value_json) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                        (k, json.dumps(v)),
                    )
        return self.get_settings()

