"""Background video analysis job runner with cancellation and WebSocket progress."""
from __future__ import annotations

import asyncio
import threading
import uuid
from pathlib import Path
from typing import Any

from app.core.config import FRAMES_DIR, UPLOADS_DIR
from app.database.db import DatabaseRepository, utc_now_iso
from app.events.module_b_adapter import ModuleBAdapter
from app.risk.gemini_service import analyze_window_frames
from app.video.processor import compute_windows, sample_window_frames
from app.websocket.manager import ws_manager


class AnalysisRunner:
    def __init__(self, db: DatabaseRepository, adapter: ModuleBAdapter) -> None:
        self.db = db
        self.adapter = adapter
        self._cancel_flags: dict[str, threading.Event] = {}

    def request_cancel(self, analysis_id: str) -> bool:
        ev = self._cancel_flags.get(analysis_id)
        if ev is not None:
            ev.set()
            return True
        return False

    def start_job(
        self,
        analysis: dict[str, Any],
        video: dict[str, Any],
        roi: dict[str, Any],
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        aid = analysis["analysis_id"]
        cancel_ev = threading.Event()
        self._cancel_flags[aid] = cancel_ev

        t = threading.Thread(
            target=self._run_job,
            args=(analysis, video, roi, cancel_ev, loop),
            daemon=True,
        )
        t.start()

    def _emit(self, loop: asyncio.AbstractEventLoop | None, analysis_id: str, payload: dict[str, Any]) -> None:
        if loop is None or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(ws_manager.broadcast(analysis_id, payload), loop)
        except Exception:
            pass

    def _run_job(
        self,
        analysis: dict[str, Any],
        video: dict[str, Any],
        roi: dict[str, Any],
        cancel_ev: threading.Event,
        loop: asyncio.AbstractEventLoop | None,
    ) -> None:
        aid = analysis["analysis_id"]
        video_path = UPLOADS_DIR / str(video["stored_filename"])
        out_frames_dir = FRAMES_DIR / aid
        is_umn = (video.get("matched_phase6_source") == "UMN")

        windows = compute_windows(
            duration_s=float(video["duration_s"]),
            window_duration_s=float(analysis["window_duration_s"]),
            stride_s=float(analysis["stride_s"]),
            max_windows=int(analysis["max_windows"]),
        )
        total_w = len(windows)
        self.db.update_analysis_progress(aid, "running", 0, 0)
        self._emit(loop, aid, {"type": "started", "analysis_id": aid, "total_windows": total_w})

        completed = 0
        try:
            for w_idx, start_s, end_s, is_incomplete in windows:
                if cancel_ev.is_set():
                    self.db.update_analysis_progress(aid, "cancelled", completed, w_idx)
                    self._emit(
                        loop,
                        aid,
                        {"type": "cancelled", "analysis_id": aid, "completed_windows": completed, "total_windows": total_w},
                    )
                    return

                sampled = sample_window_frames(
                    video_path=video_path,
                    fps=float(video["fps"]),
                    total_frames=int(video["frame_count"]),
                    start_s=start_s,
                    end_s=end_s,
                    frames_per_window=int(analysis["frames_per_window"]),
                    roi_type=str(roi["roi_type"]),
                    coordinates=roi["coordinates"],
                    out_dir=out_frames_dir,
                    analysis_id=aid,
                    window_index=w_idx,
                    is_umn=is_umn,
                )

                gemini_out, proc_time = analyze_window_frames(
                    sampled_frames=sampled,
                    zone_id=str(roi["zone_id"]),
                    start_s=start_s,
                    end_s=end_s,
                    model_id=str(analysis["model_id"]),
                )

                limitations = list(gemini_out.limitations)
                if is_incomplete:
                    limitations.append("Trailing/short video segment (< nominal window duration).")

                assessment_id = str(uuid.uuid4())
                sampled_meta = [
                    {
                        "frame_order": s["frame_order"],
                        "frame_index": s["frame_index"],
                        "timestamp_s": s["timestamp_s"],
                        "image_url": s["image_url"],
                    }
                    for s in sampled
                ]
                assessment_rec = {
                    "assessment_id": assessment_id,
                    "analysis_id": aid,
                    "video_id": str(video["video_id"]),
                    "source_name": str(video["original_filename"]),
                    "zone_id": str(roi["zone_id"]),
                    "window_index": w_idx,
                    "start_seconds": start_s,
                    "end_seconds": end_s,
                    "sampled_timestamps": [s["timestamp_s"] for s in sampled],
                    "sampled_frames": sampled_meta,
                    "assessment_status": gemini_out.assessment_status,
                    "risk_level": gemini_out.risk_level,
                    "reason": gemini_out.reason,
                    "observable_evidence": gemini_out.observable_evidence,
                    "temporal_observations": gemini_out.temporal_observations,
                    "critical_congestion_indicators": gemini_out.critical_congestion_indicators,
                    "dangerous_instability_indicators": gemini_out.dangerous_instability_indicators,
                    "estimated_headcount": gemini_out.estimated_headcount,
                    "estimated_headcount_range": (
                        gemini_out.estimated_headcount_range.model_dump()
                        if gemini_out.estimated_headcount_range is not None
                        else None
                    ),
                    "headcount_estimation_note": gemini_out.headcount_estimation_note,
                    "unobserved_or_unverifiable": gemini_out.unobserved_or_unverifiable,
                    "limitations": limitations,
                    "model_id": str(analysis["model_id"]),
                    "processing_time_s": proc_time,
                    "created_at": utc_now_iso(),
                }
                self.db.insert_assessment(assessment_rec)
                event_rec = self.adapter.create_and_enqueue_event(
                    assessment=assessment_rec,
                    video=video,
                    roi=roi,
                    mode=str(analysis["mode"]),
                )

                completed += 1
                self.db.update_analysis_progress(aid, "running", completed, w_idx + 1)
                self._emit(
                    loop,
                    aid,
                    {
                        "type": "window_completed",
                        "analysis_id": aid,
                        "completed_windows": completed,
                        "total_windows": total_w,
                        "assessment": assessment_rec,
                        "event": event_rec,
                    },
                )

            self.db.update_analysis_progress(aid, "completed", completed, total_w)
            self._emit(
                loop,
                aid,
                {"type": "completed", "analysis_id": aid, "completed_windows": completed, "total_windows": total_w},
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            self.db.update_analysis_progress(aid, "failed", completed, completed, error_message=err)
            self._emit(
                loop,
                aid,
                {"type": "failed", "analysis_id": aid, "completed_windows": completed, "total_windows": total_w, "error": err},
            )
        finally:
            self._cancel_flags.pop(aid, None)

