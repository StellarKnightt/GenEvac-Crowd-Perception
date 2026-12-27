# GenEvac Module A — Operational Database Schema

The operational React + FastAPI application persists all runtime state in a local SQLite database at:

`runs/module_a/phase7_react_app/genevac_app.sqlite`

Database initialization, connection management (WAL mode, `foreign_keys = ON`), and additive migrations are implemented in `backend/app/database/db.py`.

> [!IMPORTANT]
> This database is completely separate from the Phase 6 human-annotation database (`runs/module_a/phase6/pilot_annotations/pilot_annotations.sqlite`). Do not merge them or overwrite Phase 6 tables.

---

## Tables

### 1. `videos`
Stores uploaded video metadata and optional matching against Phase 6 source names.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `video_id` | `TEXT PRIMARY KEY` | UUID |
| `original_filename` | `TEXT NOT NULL` | Original uploaded filename |
| `stored_filename` | `TEXT NOT NULL` | Sanitized path inside `runs/module_a/phase7_react_app/uploads/` |
| `file_size_bytes` | `INTEGER` | File size in bytes |
| `duration_s` | `REAL` | Total duration in seconds (`frame_count / fps`) |
| `fps` | `REAL` | Source FPS from OpenCV |
| `width` | `INTEGER` | Frame width in pixels |
| `height` | `INTEGER` | Frame height in pixels |
| `frame_count` | `INTEGER` | Total decoded frame count |
| `estimated_windows_5s` | `INTEGER` | Estimated number of 5 s windows |
| `matched_phase6_source` | `TEXT` | Matched Phase 6 source key if detected, else `NULL` |
| `created_at` | `TEXT NOT NULL` | ISO-8601 UTC timestamp |

### 2. `rois`
Stores user-selected or Phase 6 preset ROI polygons associated with an uploaded video.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `roi_id` | `TEXT PRIMARY KEY` | UUID |
| `video_id` | `TEXT NOT NULL` | FK to `videos.video_id` |
| `zone_id` | `TEXT NOT NULL` | Human-readable zone identifier |
| `roi_type` | `TEXT NOT NULL` | `full_frame`, `polygon`, or `phase6_preset` |
| `coordinates_json` | `TEXT NOT NULL` | JSON list of `[x, y]` pixel vertices (empty for `full_frame`) |
| `phase6_roi_ref` | `TEXT` | Reference to Phase 6 zone if preset used |
| `roi_version` | `TEXT` | e.g., `v1.0` for Phase 6 presets |
| `created_at` | `TEXT NOT NULL` | ISO-8601 UTC timestamp |

### 3. `analyses`
Tracks background analysis jobs and progress.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `analysis_id` | `TEXT PRIMARY KEY` | UUID |
| `video_id` | `TEXT NOT NULL` | FK to `videos.video_id` |
| `roi_id` | `TEXT` | FK to `rois.roi_id` |
| `zone_id` | `TEXT NOT NULL` | Target zone identifier |
| `mode` | `TEXT NOT NULL` | `single_window`, `full_video`, or `live_simulation` |
| `window_duration_s` | `REAL NOT NULL` | Default `5.0` |
| `stride_s` | `REAL NOT NULL` | Default `2.5` |
| `frames_per_window` | `INTEGER NOT NULL` | Default `5` |
| `max_windows` | `INTEGER` | Optional cap on processed windows |
| `model_id` | `TEXT NOT NULL` | Gemini model ID (default `gemini-3.5-flash-lite`) |
| `status` | `TEXT NOT NULL` | `pending`, `running`, `completed`, `cancelled`, `failed` |
| `total_windows` | `INTEGER NOT NULL` | Planned window count |
| `completed_windows` | `INTEGER NOT NULL` | Finished window count |
| `current_window_index` | `INTEGER NOT NULL` | Active window index |
| `error_message` | `TEXT` | Error summary if failed |
| `created_at` | `TEXT NOT NULL` | ISO-8601 UTC timestamp |
| `updated_at` | `TEXT NOT NULL` | ISO-8601 UTC timestamp |

### 4. `assessments`
Stores structured per-window Gemini Vision risk assessments and visual headcount estimates.

| Column | Type | Notes |
| :--- | :--- | :--- |
| `assessment_id` | `TEXT PRIMARY KEY` | UUID |
| `analysis_id` | `TEXT NOT NULL` | FK to `analyses.analysis_id` |
| `video_id` | `TEXT NOT NULL` | FK to `videos.video_id` |
| `source_name` | `TEXT NOT NULL` | Video source name |
| `zone_id` | `TEXT NOT NULL` | Target zone identifier |
| `window_index` | `INTEGER NOT NULL` | Zero-based window index |
| `start_seconds` | `REAL NOT NULL` | Window start timestamp |
| `end_seconds` | `REAL NOT NULL` | Window end timestamp |
| `sampled_timestamps_json` | `TEXT NOT NULL` | JSON array of sampled frame timestamps |
| `sampled_frames_json` | `TEXT NOT NULL` | JSON array of saved JPEG filenames |
| `assessment_status` | `TEXT NOT NULL` | `completed`, `needs_review`, or `failed` |
| `risk_level` | `TEXT` | `Normal`, `Moderate`, `Dense`, `Risky`, or `NULL` |
| `reason` | `TEXT NOT NULL` | Concise explanation |
| `observable_evidence_json` | `TEXT NOT NULL` | JSON array of visible observations |
| `temporal_observations_json` | `TEXT NOT NULL` | JSON array of cross-frame observations |
| `critical_congestion_indicators_json` | `TEXT NOT NULL` | JSON array of critical-congestion evidence |
| `dangerous_instability_indicators_json` | `TEXT NOT NULL` | JSON array of instability evidence |
| `estimated_headcount` | `INTEGER` | Nullable sanitized AI visual headcount (`0..100000`) |
| `estimated_headcount_range_json` | `TEXT` | Nullable JSON `{"min": int, "max": int}` |
| `headcount_estimation_note` | `TEXT` | Explains headcount uncertainty or why null/discarded |
| `unobserved_json` | `TEXT NOT NULL` | JSON array of unobserved/unverifiable factors |
| `limitations_json` | `TEXT NOT NULL` | JSON array of assessment limitations |
| `model_id` | `TEXT NOT NULL` | Gemini model ID used |
| `processing_time_s` | `REAL` | Inference latency in seconds |
| `created_at` | `TEXT NOT NULL` | ISO-8601 UTC timestamp |

> [!NOTE]
> `estimated_headcount`, `estimated_headcount_range_json`, and `headcount_estimation_note` were added via additive `ALTER TABLE` migration in `db.py`. Historical records without those columns remain readable with `NULL` values.

### 5. `events`
Stores locally generated Module B events (`schema_version = "1.0"`).

| Column | Type | Notes |
| :--- | :--- | :--- |
| `event_id` | `TEXT PRIMARY KEY` | UUID matching `module_b_outbox/<event_id>.json` |
| `assessment_id` | `TEXT NOT NULL` | FK to `assessments.assessment_id` |
| `analysis_id` | `TEXT NOT NULL` | FK to `analyses.analysis_id` |
| `event_type` | `TEXT NOT NULL` | Currently `crowd_risk_assessment` |
| `risk_level` | `TEXT` | `Normal`, `Moderate`, `Dense`, `Risky`, or `NULL` |
| `source_name` | `TEXT NOT NULL` | Source video name |
| `zone_id` | `TEXT NOT NULL` | Target zone identifier |
| `delivery_status` | `TEXT NOT NULL` | Currently `"Local event generated | Awaiting Module B integration"` |
| `payload_json` | `TEXT NOT NULL` | Full serialized Module B event JSON |
| `created_at` | `TEXT NOT NULL` | ISO-8601 UTC timestamp |

### 6. `settings`
Key-value JSON store for application preferences (`default_roi_mode`, `default_window_duration_s`, `default_stride_s`, `default_frames_per_window`, `default_model_id`).

---

## Migration Note (PostgreSQL)

All database calls are isolated behind `backend/app/database/db.py` and `backend/app/database/repository.py`. Future PostgreSQL migration only requires replacing the SQLite connection/query layer in those two files while preserving Pydantic schemas in `backend/app/schemas/models.py`.

