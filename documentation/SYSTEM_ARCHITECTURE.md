# System Architecture (Operational React + FastAPI Application)

This document describes the architecture of the operational **GenEvac Module A** demonstration application (`frontend/` + `backend/`). It does **not** describe the preserved Phase 1–6 research pipelines.

---

## High-Level Architecture

```mermaid
flowchart LR
    User["Operator / Researcher (Browser)"] -->|HTTP / React Router| FE["React + Vite + TypeScript Frontend (:5173)"]
    FE -->|REST API / XHR Upload| API["FastAPI Backend (:8000)"]
    FE -.->|Polling 1.2s-1.5s| API
    API -->|Metadata & Frame Sampling| CV["OpenCV + Pillow Video Processor"]
    CV -->|Read/Write| Store["runs/module_a/phase7_react_app/ (uploads, frames)"]
    API -->|Background Thread| Runner["AnalysisRunner"]
    Runner -->|5 Sampled JPEGs + Prompt| Gemini["Google Gemini Vision API (gemini-3.5-flash-lite)"]
    Runner -->|Persist| DB[("SQLite: genevac_app.sqlite")]
    Runner -->|Emit Schema v1.0 Event| Adapter["ModuleBAdapter"]
    Adapter -->|Write .json & outbox.jsonl| Outbox["module_b_outbox/ (Awaiting Module B)"]
```

---

## Component Responsibilities

### 1. Frontend (`frontend/src/`)
- **Framework:** React 18, Vite 6, TypeScript, Tailwind CSS, React Router, TanStack Query, Recharts, Lucide React, React Hook Form + Zod.
- **API Proxy:** `vite.config.ts` proxies `/api/*` to `http://localhost:8000` and `/ws/*` to `ws://localhost:8000`.
- **Pages (8 routes):** Overview (`/`), Live Monitoring Demo (`/monitoring`), Video Analysis (`/analysis`), Risk Assessments (`/assessments`), Event History (`/events`), Analytics (`/analytics`), Module B Integration (`/module-b`), Settings (`/settings`).

### 2. Backend (`backend/app/`)
- **Entry & Routing:** `main.py` configures CORS (`localhost:5173`) and mounts `api/routes.py`.
- **Video Processing (`video/processor.py`):** Validates extensions (`.mp4`, `.avi`, `.mov`, `.mkv`, `.wmv`) and size (≤ 500 MB), extracts OpenCV metadata (`fps`, `width`, `height`, `frame_count`, `duration_s`), computes non-overlapping/strided windows (`compute_windows()`), draws ROI polygons, and applies the UMN `y < 30` banner mask when a UMN filename is matched.
- **Gemini Vision Service (`risk/gemini_service.py`):** Loads `GEMINI_API_KEY` from root `.env` via `python-dotenv` (never exposed to frontend or logs), sends the 5 sampled JPEG frames with the Phase 6 taxonomy prompt to `gemini-3.5-flash-lite`, validates structured JSON against `GeminiStructuredOutput` (including field-level headcount sanitization), and retries up to `GEMINI_MAX_RETRIES = 2` times.
- **Background Runner (`services/analysis_runner.py`):** Runs each analysis job in a background `threading.Thread`, updating window-by-window progress in SQLite (`queued` → `running` → `completed` / `failed` / `cancelled`) and broadcasting updates to `websocket/manager.py`.
  - *Note on frontend progress:* The WebSocket endpoint `/ws/analysis/{analysis_id}` is implemented on the backend, while the React frontend currently polls `GET /api/analysis/{analysis_id}` every `1.2s–1.5s`.
- **Persistence (`database/db.py`):** SQLite database (`runs/module_a/phase7_react_app/genevac_app.sqlite`) with WAL mode, deterministic connection closing, and safe additive schema migrations.
- **Module B Boundary (`events/module_b_adapter.py`):** Builds `ModuleBEvent` (`schema_version = "1.0"`), stores it in SQLite `events`, writes individual `<event_id>.json` and appends to `outbox.jsonl` under `runs/module_a/phase7_react_app/module_b_outbox/`. Network delivery is disabled until the Module B endpoint is agreed.

