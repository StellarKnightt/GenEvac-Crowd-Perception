export type RiskLevel = "Normal" | "Moderate" | "Dense" | "Risky";
export type AssessmentStatus = "classified" | "needs_review";
export type RoiType = "full_frame" | "rectangle" | "polygon" | "phase6_approved";

export interface SystemStatus {
  backend_status: string;
  gemini_key_configured: boolean;
  gemini_model: string;
  module_b_connected: boolean;
  module_b_status: string;
  last_successful_analysis: string | null;
  timestamp: string;
}

export interface VideoMetadata {
  video_id: string;
  original_filename: string;
  file_size_bytes: number;
  duration_s: number;
  fps: number;
  width: number;
  height: number;
  frame_count: number;
  estimated_windows_5s: number;
  matched_phase6_source: string | null;
  created_at: string;
}

export interface RoiDefinition {
  roi_id: string;
  video_id: string;
  zone_id: string;
  roi_type: RoiType;
  coordinates: number[][];
  phase6_roi_ref: string | null;
  roi_version: string;
  created_at: string;
}

export interface Phase6RoiSuggestion {
  roi_ref: string;
  dataset: string;
  camera_id: string;
  video_id: string;
  zone_id: string;
  image_width: number;
  image_height: number;
  polygon_px: number[][];
}

export interface SampledFrameInfo {
  frame_order: number;
  frame_index: number;
  timestamp_s: number;
  image_url: string;
}

export interface HeadcountRange {
  min: number;
  max: number;
}

export interface AssessmentRecord {
  assessment_id: string;
  analysis_id: string;
  video_id: string;
  source_name: string;
  zone_id: string;
  window_index: number;
  start_seconds: number;
  end_seconds: number;
  sampled_timestamps: number[];
  sampled_frames: SampledFrameInfo[];
  assessment_status: AssessmentStatus;
  risk_level: RiskLevel | null;
  reason: string;
  observable_evidence: string[];
  temporal_observations: string[];
  critical_congestion_indicators?: string[];
  dangerous_instability_indicators?: string[];
  estimated_headcount?: number | null;
  estimated_headcount_range?: HeadcountRange | null;
  headcount_estimation_note?: string | null;
  unobserved_or_unverifiable: string[];
  limitations: string[];
  model_id: string;
  processing_time_s: number;
  created_at: string;
  event_id?: string | null;
  event_delivery_status?: string | null;
  roi_type?: string | null;
  roi_coordinates?: number[][];
}

export interface AnalysisJob {
  analysis_id: string;
  video_id: string;
  roi_id: string;
  zone_id: string;
  mode: "video_analysis" | "live_monitoring_demo";
  window_duration_s: number;
  stride_s: number;
  frames_per_window: number;
  max_windows: number;
  model_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  total_windows: number;
  completed_windows: number;
  current_window_index: number;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  assessments?: AssessmentRecord[];
}

export interface ModuleBEventPayload {
  schema_version: string;
  event_id: string;
  event_type: string;
  created_at: string;
  source: {
    source_type: string;
    source_id: string;
    source_name: string;
  };
  zone: {
    zone_id: string;
    roi_type: string;
    roi_coordinates: number[][];
  };
  window: {
    start_seconds: number;
    end_seconds: number;
    sampled_timestamps: number[];
  };
  assessment: {
    status: AssessmentStatus;
    risk_level: RiskLevel | null;
    reason: string;
    observable_evidence: string[];
    temporal_observations: string[];
    unobserved_or_unverifiable: string[];
    limitations: string[];
  };
  provenance: {
    provider: string;
    model_id: string;
    assessment_method: string;
  };
  signals: {
    person_count: number | null;
    crowd_density: number | null;
    mean_motion: number | null;
    motion_instability: number | null;
  };
}

export interface EventRecord {
  event_id: string;
  assessment_id: string;
  analysis_id: string;
  event_type: string;
  risk_level: RiskLevel | null;
  source_name: string;
  zone_id: string;
  created_at: string;
  delivery_status: string;
  payload: ModuleBEventPayload;
}

export interface AnalyticsOverview {
  total_sessions: number;
  total_assessments: number;
  normal_count: number;
  moderate_count: number;
  dense_count: number;
  risky_count: number;
  needs_review_count: number;
  total_events: number;
  average_latency_s: number;
  last_analysis_at: string | null;
}

export interface AppSettings {
  gemini_model: string;
  default_window_duration_s: number;
  default_stride_s: number;
  default_max_windows: number;
  default_roi_mode: RoiType;
  module_b_enabled: boolean;
  module_b_endpoint_url: string | null;
  storage_path: string;
}

