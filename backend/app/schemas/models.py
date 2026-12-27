"""Pydantic schemas for GenEvac Module A API, assessments, and Module B events."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.config import HEADCOUNT_SAFETY_CEILING


RiskLevel = Literal["Normal", "Moderate", "Dense", "Risky"]
AssessmentStatus = Literal["classified", "needs_review"]
RoiType = Literal["full_frame", "rectangle", "polygon", "phase6_approved"]


class HeadcountRange(BaseModel):
    min: int = Field(ge=0)
    max: int = Field(ge=0)

    @model_validator(mode="after")
    def check_bounds(self) -> "HeadcountRange":
        if self.min > self.max:
            raise ValueError("estimated_headcount_range.min must be <= max")
        return self


class RoiDefinition(BaseModel):
    roi_id: str
    video_id: str
    zone_id: str
    roi_type: RoiType
    coordinates: list[list[float]] = Field(default_factory=list)
    phase6_roi_ref: Optional[str] = None
    roi_version: str = "custom"
    created_at: str


class RoiCreateRequest(BaseModel):
    zone_id: str = Field(min_length=1, max_length=64)
    roi_type: RoiType
    coordinates: list[list[float]] = Field(default_factory=list)
    phase6_roi_ref: Optional[str] = None


class VideoMetadata(BaseModel):
    video_id: str
    original_filename: str
    file_size_bytes: int
    duration_s: float
    fps: float
    width: int
    height: int
    frame_count: int
    estimated_windows_5s: int
    matched_phase6_source: Optional[str] = None
    created_at: str


class AnalysisCreateRequest(BaseModel):
    video_id: str
    roi_id: Optional[str] = None
    window_duration_s: float = Field(default=5.0, ge=2.0, le=30.0)
    stride_s: float = Field(default=5.0, ge=1.0, le=30.0)
    frames_per_window: int = Field(default=5, ge=3, le=10)
    max_windows: int = Field(default=5, ge=1, le=20)
    model_id: str = Field(default="gemini-3.5-flash-lite")
    mode: Literal["video_analysis", "live_monitoring_demo"] = "video_analysis"
    confirmed_external_api: bool = False


class GeminiStructuredOutput(BaseModel):
    assessment_status: AssessmentStatus
    risk_level: Optional[RiskLevel] = None
    reason: str
    observable_evidence: list[str] = Field(default_factory=list)
    temporal_observations: list[str] = Field(default_factory=list)
    critical_congestion_indicators: list[str] = Field(default_factory=list)
    dangerous_instability_indicators: list[str] = Field(default_factory=list)
    estimated_headcount: Optional[int] = Field(default=None)
    estimated_headcount_range: Optional[HeadcountRange] = None
    headcount_estimation_note: Optional[str] = None
    unobserved_or_unverifiable: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @staticmethod
    def _is_valid_headcount_int(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= HEADCOUNT_SAFETY_CEILING

    @model_validator(mode="before")
    @classmethod
    def sanitize_headcount_fields(cls, data: Any) -> Any:
        """
        Validate and sanitize headcount fields without failing an otherwise valid risk assessment.
        Invalid, negative, fractional, contradictory, or implausible values are discarded (set to None).
        """
        if not isinstance(data, dict):
            return data

        hc = data.get("estimated_headcount")
        hr = data.get("estimated_headcount_range")
        if hc is None and hr is None:
            return data

        invalid_reason: str | None = None
        r_min: int | None = None
        r_max: int | None = None

        if hc is not None and not cls._is_valid_headcount_int(hc):
            invalid_reason = (
                f"Discarded invalid or implausible estimated_headcount (must be integer in [0, {HEADCOUNT_SAFETY_CEILING}])."
            )

        if invalid_reason is None and hr is not None:
            if isinstance(hr, HeadcountRange):
                r_min, r_max = hr.min, hr.max
            elif isinstance(hr, dict):
                r_min, r_max = hr.get("min"), hr.get("max")
            else:
                invalid_reason = "Discarded invalid estimated_headcount_range structure."

            if invalid_reason is None:
                if not (cls._is_valid_headcount_int(r_min) and cls._is_valid_headcount_int(r_max)):
                    invalid_reason = (
                        f"Discarded invalid or implausible estimated_headcount_range boundaries "
                        f"(must be integers in [0, {HEADCOUNT_SAFETY_CEILING}])."
                    )
                elif r_min > r_max:  # type: ignore[operator]
                    invalid_reason = "Discarded contradictory estimated_headcount_range (min > max)."

        if invalid_reason is None and hc is not None and hr is not None:
            if not (r_min <= hc <= r_max):  # type: ignore[operator]
                invalid_reason = (
                    "Discarded contradictory headcount: estimated_headcount falls outside estimated_headcount_range."
                )

        if invalid_reason is not None:
            out = dict(data)
            out["estimated_headcount"] = None
            out["estimated_headcount_range"] = None
            out["headcount_estimation_note"] = invalid_reason
            return out

        return data

    @field_validator("risk_level")
    @classmethod
    def check_risk_consistency(cls, v: Optional[RiskLevel], info):
        status = info.data.get("assessment_status")
        if status == "classified" and v is None:
            raise ValueError("risk_level must be set when assessment_status is 'classified'")
        if status == "needs_review" and v is not None:
            return None
        return v

    @model_validator(mode="after")
    def check_risky_dual_condition(self) -> "GeminiStructuredOutput":
        if self.assessment_status == "classified" and self.risk_level == "Risky":
            if not self.critical_congestion_indicators:
                raise ValueError("Risky classification requires critical_congestion_indicators.")
            if not self.dangerous_instability_indicators:
                raise ValueError("Risky classification requires dangerous_instability_indicators.")
        return self


class SampledFrameInfo(BaseModel):
    frame_order: int
    frame_index: int
    timestamp_s: float
    image_url: str


class AssessmentRecord(BaseModel):
    assessment_id: str
    analysis_id: str
    video_id: str
    source_name: str
    zone_id: str
    window_index: int
    start_seconds: float
    end_seconds: float
    sampled_timestamps: list[float]
    sampled_frames: list[SampledFrameInfo]
    assessment_status: AssessmentStatus
    risk_level: Optional[RiskLevel] = None
    reason: str
    observable_evidence: list[str]
    temporal_observations: list[str]
    critical_congestion_indicators: list[str] = Field(default_factory=list)
    dangerous_instability_indicators: list[str] = Field(default_factory=list)
    estimated_headcount: Optional[int] = None
    estimated_headcount_range: Optional[HeadcountRange] = None
    headcount_estimation_note: Optional[str] = None
    unobserved_or_unverifiable: list[str]
    limitations: list[str]
    model_id: str
    processing_time_s: float
    created_at: str
    event_id: Optional[str] = None
    event_delivery_status: Optional[str] = None
    roi_type: Optional[str] = None
    roi_coordinates: list[list[float]] = Field(default_factory=list)


# ── Versioned Module B Event Contract (schema_version = "1.0") ──────────────

class EventSourceInfo(BaseModel):
    source_type: Literal["uploaded_video", "demo_monitoring"] = "uploaded_video"
    source_id: str
    source_name: str


class EventZoneInfo(BaseModel):
    zone_id: str
    roi_type: str
    roi_coordinates: list[list[float]]


class EventWindowInfo(BaseModel):
    start_seconds: float
    end_seconds: float
    sampled_timestamps: list[float]


class EventAssessmentInfo(BaseModel):
    status: AssessmentStatus
    risk_level: Optional[RiskLevel] = None
    reason: str
    observable_evidence: list[str]
    temporal_observations: list[str]
    unobserved_or_unverifiable: list[str]
    limitations: list[str]


class EventProvenanceInfo(BaseModel):
    provider: str = "Google"
    model_id: str
    assessment_method: str = "vision_llm_demo"


class EventSignalsInfo(BaseModel):
    # Unavailable physical/CV signals must remain null, never 0
    person_count: Optional[float] = None
    crowd_density: Optional[float] = None
    mean_motion: Optional[float] = None
    motion_instability: Optional[float] = None


class ModuleBEvent(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    event_id: str
    event_type: Literal["crowd_risk_assessment"] = "crowd_risk_assessment"
    created_at: str
    source: EventSourceInfo
    zone: EventZoneInfo
    window: EventWindowInfo
    assessment: EventAssessmentInfo
    provenance: EventProvenanceInfo
    signals: EventSignalsInfo


class EventRecord(BaseModel):
    event_id: str
    assessment_id: str
    analysis_id: str
    event_type: str
    risk_level: Optional[RiskLevel] = None
    source_name: str
    zone_id: str
    created_at: str
    delivery_status: str
    payload: ModuleBEvent


class AppSettings(BaseModel):
    gemini_model: str = "gemini-3.5-flash-lite"
    default_window_duration_s: float = 5.0
    default_stride_s: float = 5.0
    default_max_windows: int = 5
    default_roi_mode: RoiType = "full_frame"
    module_b_enabled: bool = False
    module_b_endpoint_url: Optional[str] = None
    storage_path: str = ""
