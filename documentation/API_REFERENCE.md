# GenEvac Module A — FastAPI Reference

All endpoints below are implemented in `backend/app/api/routes.py` and served by FastAPI (`backend/app/main.py`) on `http://127.0.0.1:8000` (interactive OpenAPI docs at `/docs`).

> [!NOTE]
> The backend currently has no authentication layer and permits CORS from `http://localhost:5173` and `http://127.0.0.1:5173`. It is intended for local demonstration only.

---

## 1. System & Health

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Liveness check (`{"status": "ok"}`). |
| `GET` | `/api/system/status` | Reports Gemini configuration status (boolean `gemini_configured`, never the key), default model ID, SQLite DB path, outbox path, and summary counts. |
| `POST` | `/api/system/test-gemini` | Runs a minimal connectivity probe against the configured Gemini model (`gemini-3.5-flash-lite` by default) and returns latency/status. |

---

## 2. Video Management

| Method | Path | Description |
| :--- | :--- | :--- |
| `POST` | `/api/videos/upload` | Multipart form upload (`file`). Validates extension, extracts FPS/resolution/duration/frame count with OpenCV, estimates 5 s windows, checks Phase 6 source matching, and saves metadata to SQLite. |
| `GET` | `/api/videos` | Lists all uploaded videos ordered by `created_at` descending. |
| `GET` | `/api/videos/{video_id}` | Returns metadata for one uploaded video (`404` if missing). |
| `GET` | `/api/videos/{video_id}/preview` | Query params: `frame` (int, default `0`), `roi_id` (optional). Returns JPEG preview image with optional ROI polygon overlay and UMN banner mask (`y < 30`) if matched to UMN. |
| `GET` | `/api/videos/{video_id}/stream` | Streams the stored video file with HTTP Range support where applicable. Note: `.wmv` files are stored and decoded via OpenCV on the backend, though browsers cannot natively play WMV in `<video>` tags. |
| `DELETE` | `/api/videos/{video_id}` | Deletes the video record and its stored file. |

---

## 3. Region of Interest (ROI)

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/videos/{video_id}/roi` | Lists saved ROI definitions for `video_id`, plus any matched Phase 6 `roi_definitions_v1_0.json` presets. |
| `POST` | `/api/videos/{video_id}/roi` | Creates/updates an ROI (`zone_id`, `roi_type`: `full_frame` \| `polygon` \| `phase6_preset`, `coordinates_json`, optional `phase6_roi_ref` and `roi_version`). |

---

## 4. Analysis Execution & Frame Retrieval

| Method | Path | Description |
| :--- | :--- | :--- |
| `POST` | `/api/analysis` | Starts background window-by-window Gemini Vision analysis. **Requires** `confirmed_external_api: true` (returns `400` otherwise). Accepts `video_id`, `roi_id`, `mode`, `window_duration_s`, `stride_s`, `frames_per_window`, `max_windows`, `model_id`. Returns `202` / created `analysis` object. |
| `GET` | `/api/analysis` | Lists analysis runs with status and progress counts. |
| `GET` | `/api/analysis/{analysis_id}` | Returns full details for a single analysis run. |
| `GET` | `/api/analysis/{analysis_id}/progress` | Lightweight progress payload (`status`, `total_windows`, `completed_windows`, `current_window_index`, `error_message`). Polled by the React frontend every `1.2s–1.5s`. |
| `POST` | `/api/analysis/{analysis_id}/cancel` | Signals cooperative cancellation for an in-progress analysis run. |
| `GET` | `/api/frames/{analysis_id}/{filename}` | Serves a saved sampled JPEG frame for inspection in `AssessmentDetailDrawer`. |

### WebSocket Progress Endpoint

- `WS /ws/analysis/{analysis_id}` (implemented in `backend/app/api/routes.py` + `backend/app/websocket/manager.py`).
- Broadcasts live window progress events from the background analysis runner.
- **Current frontend usage:** The React UI currently polls `GET /api/analysis/{analysis_id}/progress` via TanStack Query (`1.2s–1.5s`) rather than maintaining a WebSocket connection.

---

## 5. Risk Assessments

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/assessments` | Lists persisted assessments. Supports query filters: `risk_level`, `source`, `zone`, `search`. |
| `GET` | `/api/assessments/{assessment_id}` | Returns a single assessment including sampled frame paths, timestamps, evidence arrays, headcount fields, and limitations. |
| `GET` | `/api/assessments/{assessment_id}/export` | Exports a single assessment as downloadable JSON. |

Assessment statuses returned in `assessment_status`:
- `completed` — valid `Normal`, `Moderate`, `Dense`, or `Risky` classification.
- `needs_review` — returned when Gemini outputs `Risky` without satisfying both critical congestion and independent dangerous instability evidence, or when visual evidence is insufficient.
- `failed` — API or parsing error on that window (never silently fabricated).

---

## 6. Events & Module B Outbox

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/events` | Lists generated Module B events. Supports query filters: `risk_level`, `delivery_status`, `event_type`. |
| `GET` | `/api/events/export` | Exports all stored events as JSON. |
| `GET` | `/api/events/{event_id}` | Returns one event record and its full `payload_json`. |
| `GET` | `/api/module-b/outbox` | Lists local Module B outbox files (`runs/module_a/phase7_react_app/module_b_outbox/`). |
| `GET` | `/api/module-b/outbox/export` | Query param `fmt=jsonl\|json` (default `jsonl`). Downloads the Module B outbox bundle. |

---

## 7. Analytics & Settings

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/analytics/overview` | Aggregate counts of videos, analyses, assessments, events, and needs-review items. |
| `GET` | `/api/analytics/risk-distribution` | Counts grouped by `risk_level` and `assessment_status`. |
| `GET` | `/api/analytics/risk-trends` | Window-ordered risk sequence across assessments. |
| `GET` | `/api/analytics/sources` | Assessment breakdown grouped by `source_name`. |
| `GET` | `/api/settings` | Reads persisted application settings (`default_roi_mode`, `default_window_duration_s`, `default_stride_s`, `default_frames_per_window`, `default_model_id`, etc.). |
| `PUT` | `/api/settings` | Updates persisted application settings in SQLite. Never stores or accepts `GEMINI_API_KEY`. |

