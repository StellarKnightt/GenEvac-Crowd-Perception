# Operational Application Guide (React + FastAPI + Gemini Vision)

## 1. Setup & Environment
1. **Python 3.11 virtual environment** (`.\venv\`):
   ```powershell
   .\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
   ```
2. **Frontend dependencies** (`frontend/`):
   ```powershell
   cd frontend; npm install
   ```
3. **Environment variables:** Copy `.env.example` to `.env` in the project root and set `GEMINI_API_KEY`. **Never commit `.env` or expose the key in frontend code or logs.**

## 2. Startup Commands (Windows PowerShell)
Run from the project root (`GenEvac\`):
- **Terminal 1 — FastAPI Backend (`http://localhost:8000`, Docs: `http://localhost:8000/docs`):**
  ```powershell
  .\start_backend.ps1
  ```
- **Terminal 2 — React Frontend (`http://localhost:5173`):**
  ```powershell
  .\start_frontend.ps1
  ```

## 3. Dashboard Pages
1. **Overview (`/`):** KPI cards, risk distribution & trend charts, recent assessments & events.
2. **Live Monitoring (`/monitoring`):** Prerecorded demo video monitoring with ROI overlay, interval/request limits, and risk timeline (not live RTSP/CCTV).
3. **Video Analysis (`/analysis`):** Main upload, ROI selection (`full_frame`, `rectangle`, `polygon`, or `phase6_approved`), processing config (`5s` window, `5s` stride, `5` frames, `max_windows=5`), mandatory `"I confirm"` checkbox, live progress bar, and structured results.
4. **Risk Assessments (`/assessments`):** Searchable/filterable assessment table and formatted `AssessmentDetailDrawer` (with collapsible Raw JSON and JSON export).
5. **Event History (`/events`):** Generated Module B events, payload viewer, JSON export, and delivery status.
6. **Analytics (`/analytics`):** Exploratory charts from stored Gemini assessments (distinct from validated Phase 6 research metrics).
7. **Module B Integration (`/module-b`):** Schema `1.0` contract, local outbox queue, JSON/JSONL exports.
8. **Settings (`/settings`):** Gemini model ID (`gemini-3.5-flash-lite`), backend-only connectivity test, default window/stride/max-windows/ROI mode.

## 4. Video-Analysis Workflow (Actual Implementation)
1. User uploads `.mp4`, `.avi`, `.mov`, `.mkv`, or `.wmv` (≤ 500 MB); OpenCV validates metadata.
2. User selects an ROI (`full_frame`, custom rectangle/polygon, or matched Phase 6 ROI `v1.0`).
3. User sets window duration (default `5s`), stride (default `5s`), and max windows (default `5`), and checks **`I confirm`**.
4. Backend `AnalysisRunner` extracts **5 distinct sampled JPEG frames** per window (`frames_per_window=5`), draws the ROI outline (plus UMN `y < 30` mask if UMN), and sends **only those sampled frames** (never the full video) to `gemini-3.5-flash-lite`.
5. Structured JSON (`GeminiStructuredOutput`) is validated—including field-level headcount sanitization (`0..100,000` ceiling, discarded to `null` if invalid)—and persisted to SQLite (`assessments`) + Module B outbox (`events`).
6. **Headcount note:** `estimated_headcount` is an approximate AI visual estimate, not a validated person-detector count.

## 5. Testing Commands
```powershell
# Backend tests (9 tests, mocked Gemini, zero live API calls)
cd backend; ..\venv\Scripts\python.exe -m pytest app/tests/test_api.py -v

# Frontend TypeScript check & production build
cd frontend; npm run lint; npm run build
```

