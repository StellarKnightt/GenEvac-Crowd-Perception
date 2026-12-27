"""Module B integration boundary: versioned 1.0 event builder and local outbox."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from app.core.config import OUTBOX_DIR
from app.database.db import DatabaseRepository, utc_now_iso
from app.schemas.models import (
    EventAssessmentInfo,
    EventProvenanceInfo,
    EventSignalsInfo,
    EventSourceInfo,
    EventWindowInfo,
    EventZoneInfo,
    ModuleBEvent,
)

DEFAULT_DELIVERY_STATUS = "Local event generated | Awaiting Module B integration"


class ModuleBAdapter:
    """
    Prepares and persists versioned Module B events in the local outbox.
    Network delivery remains disabled until Module B's endpoint specification is provided.
    """

    def __init__(self, db: DatabaseRepository, outbox_dir: Path = OUTBOX_DIR) -> None:
        self.db = db
        self.outbox_dir = Path(outbox_dir)
        self.outbox_dir.mkdir(parents=True, exist_ok=True)

    def create_and_enqueue_event(
        self,
        assessment: dict[str, Any],
        video: dict[str, Any],
        roi: dict[str, Any],
        mode: str,
    ) -> dict[str, Any]:
        event_id = str(uuid.uuid4())
        created_at = utc_now_iso()
        source_type = "demo_monitoring" if mode == "live_monitoring_demo" else "uploaded_video"

        payload = ModuleBEvent(
            schema_version="1.0",
            event_id=event_id,
            event_type="crowd_risk_assessment",
            created_at=created_at,
            source=EventSourceInfo(
                source_type=source_type,
                source_id=str(video["video_id"]),
                source_name=str(video["original_filename"]),
            ),
            zone=EventZoneInfo(
                zone_id=str(roi["zone_id"]),
                roi_type=str(roi["roi_type"]),
                roi_coordinates=roi["coordinates"],
            ),
            window=EventWindowInfo(
                start_seconds=float(assessment["start_seconds"]),
                end_seconds=float(assessment["end_seconds"]),
                sampled_timestamps=assessment["sampled_timestamps"],
            ),
            assessment=EventAssessmentInfo(
                status=assessment["assessment_status"],
                risk_level=assessment.get("risk_level"),
                reason=assessment["reason"],
                observable_evidence=assessment["observable_evidence"],
                temporal_observations=assessment["temporal_observations"],
                unobserved_or_unverifiable=assessment["unobserved_or_unverifiable"],
                limitations=assessment["limitations"],
            ),
            provenance=EventProvenanceInfo(
                provider="Google",
                model_id=str(assessment["model_id"]),
                assessment_method="vision_llm_demo",
            ),
            # Unavailable signals must remain null, never 0
            signals=EventSignalsInfo(
                person_count=None,
                crowd_density=None,
                mean_motion=None,
                motion_instability=None,
            ),
        )

        payload_dict = payload.model_dump()
        event_record = {
            "event_id": event_id,
            "assessment_id": str(assessment["assessment_id"]),
            "analysis_id": str(assessment["analysis_id"]),
            "event_type": payload.event_type,
            "risk_level": payload.assessment.risk_level,
            "source_name": str(video["original_filename"]),
            "zone_id": str(roi["zone_id"]),
            "delivery_status": DEFAULT_DELIVERY_STATUS,
            "payload": payload_dict,
            "created_at": created_at,
        }

        self.db.insert_event(event_record)

        # Write individual JSON + append to JSONL outbox
        with open(self.outbox_dir / f"{event_id}.json", "w", encoding="utf-8") as f:
            json.dump(payload_dict, f, indent=2)
        with open(self.outbox_dir / "outbox.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(payload_dict) + "\n")

        return event_record

    def export_outbox_jsonl(self) -> str:
        events = self.db.list_events()
        return "\n".join(json.dumps(e["payload"]) for e in events)

