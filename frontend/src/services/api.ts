import type {
  AnalysisJob,
  AnalyticsOverview,
  AppSettings,
  AssessmentRecord,
  EventRecord,
  Phase6RoiSuggestion,
  RoiDefinition,
  RoiType,
  SystemStatus,
  VideoMetadata,
} from "@/types/api";

const API_BASE = "";

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getSystemStatus: () => apiFetch<SystemStatus>("/api/system/status"),
  testGemini: () =>
    apiFetch<{ connected: boolean; model_id: string; latency_s: number; reply_preview: string | null; error: string | null }>(
      "/api/system/test-gemini",
      { method: "POST" }
    ),

  listVideos: () => apiFetch<VideoMetadata[]>("/api/videos"),
  deleteVideo: (id: string) => apiFetch<{ deleted: boolean }>(`/api/videos/${id}`, { method: "DELETE" }),
  uploadVideo: (file: File, onProgress?: (pct: number) => void): Promise<VideoMetadata> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/videos/upload");
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onProgress) {
          onProgress(Math.round((e.loaded / e.total) * 100));
        }
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText));
        } else {
          try {
            const err = JSON.parse(xhr.responseText);
            reject(new Error(err.detail || `Upload failed (${xhr.status})`));
          } catch {
            reject(new Error(`Upload failed (${xhr.status})`));
          }
        }
      };
      xhr.onerror = () => reject(new Error("Network error during upload."));
      const form = new FormData();
      form.append("file", file);
      xhr.send(form);
    }),

  getVideoRois: (videoId: string) =>
    apiFetch<{ rois: RoiDefinition[]; phase6_suggestions: Phase6RoiSuggestion[] }>(`/api/videos/${videoId}/roi`),
  createVideoRoi: (
    videoId: string,
    body: { zone_id: string; roi_type: RoiType; coordinates: number[][]; phase6_roi_ref?: string | null }
  ) =>
    apiFetch<RoiDefinition>(`/api/videos/${videoId}/roi`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  startAnalysis: (body: {
    video_id: string;
    roi_id?: string;
    window_duration_s: number;
    stride_s: number;
    frames_per_window: number;
    max_windows: number;
    model_id: string;
    mode: "video_analysis" | "live_monitoring_demo";
    confirmed_external_api: boolean;
  }) =>
    apiFetch<AnalysisJob>("/api/analysis", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  listAnalyses: () => apiFetch<AnalysisJob[]>("/api/analysis"),
  getAnalysis: (id: string) => apiFetch<AnalysisJob>(`/api/analysis/${id}`),
  cancelAnalysis: (id: string) => apiFetch<{ cancel_requested: boolean }>(`/api/analysis/${id}/cancel`, { method: "POST" }),

  listAssessments: (params?: { risk_level?: string; source?: string; zone?: string; search?: string }) => {
    const q = new URLSearchParams();
    if (params?.risk_level) q.set("risk_level", params.risk_level);
    if (params?.source) q.set("source", params.source);
    if (params?.zone) q.set("zone", params.zone);
    if (params?.search) q.set("search", params.search);
    const qs = q.toString();
    return apiFetch<AssessmentRecord[]>(`/api/assessments${qs ? `?${qs}` : ""}`);
  },

  listEvents: (params?: { risk_level?: string; delivery_status?: string }) => {
    const q = new URLSearchParams();
    if (params?.risk_level) q.set("risk_level", params.risk_level);
    if (params?.delivery_status) q.set("delivery_status", params.delivery_status);
    const qs = q.toString();
    return apiFetch<EventRecord[]>(`/api/events${qs ? `?${qs}` : ""}`);
  },

  getOutbox: () =>
    apiFetch<{ integration_enabled: boolean; status_message: string; total_events: number; events: EventRecord[] }>(
      "/api/module-b/outbox"
    ),

  getAnalyticsOverview: () => apiFetch<AnalyticsOverview>("/api/analytics/overview"),
  getRiskDistribution: () => apiFetch<{ risk_level: string; count: number }[]>("/api/analytics/risk-distribution"),
  getRiskTrends: () =>
    apiFetch<{ index: number; created_at: string; window_label: string; risk_level: string; severity_score: number; processing_time_s: number }[]>(
      "/api/analytics/risk-trends"
    ),
  getAnalyticsSources: () =>
    apiFetch<{ by_source: { name: string; count: number }[]; by_zone: { name: string; count: number }[] }>(
      "/api/analytics/sources"
    ),

  getSettings: () => apiFetch<AppSettings>("/api/settings"),
  updateSettings: (body: Omit<AppSettings, "storage_path">) =>
    apiFetch<AppSettings>("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
};

