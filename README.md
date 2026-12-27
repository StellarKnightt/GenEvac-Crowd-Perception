# GenEvac — Module A: Intelligent Crowd Monitoring & Evacuation Behaviour Analysis

GenEvac Module A analyses crowd conditions, assesses four-level crowd risk (`Normal`, `Moderate`, `Dense`, `Risky`, plus `Needs Review`), and emits structured risk events for future integration with Module B.

> **Important Architectural Distinction:**
> - **Operational Demonstration App (`frontend/` + `backend/`):** React + TypeScript + FastAPI + SQLite + Gemini Vision API (`gemini-3.5-flash-lite`) processing uploaded prerecorded videos. This is the active integration reference for **Module B**.
> - **Preserved Research Pipelines (`module_a/` Phases 1–6):** YOLOv8n, CSRNet, Farneback optical flow, Temporal CNN-LSTM, HERMES trajectory analysis, and the 195-record Phase 6 annotated pilot dataset. Preserved intact for research evaluation and paper reporting; **not** wired into the React dashboard.

## Documentation Entry Point
- Start here: [`documentation/README.md`](documentation/README.md)
- AI coding assistant rules: [`AGENTS.md`](AGENTS.md)
- Module B integration handover: [`documentation/MODULE_B_INTEGRATION.md`](documentation/MODULE_B_INTEGRATION.md)

## Quick Start (Windows PowerShell)

1. Configure `.env` from `.env.example` with your `GEMINI_API_KEY` (never commit `.env`).
2. **Terminal 1 — FastAPI Backend (`http://localhost:8000`, Swagger: `http://localhost:8000/docs`):**
   ```powershell
   .\start_backend.ps1
   ```
3. **Terminal 2 — React Frontend (`http://localhost:5173`):**
   ```powershell
   .\start_frontend.ps1
   ```

## Verification Commands
```powershell
# Backend tests (mocked Gemini, zero live API calls)
cd backend; ..\venv\Scripts\python.exe -m pytest app/tests/test_api.py -v

# Frontend TypeScript check & production build
cd frontend; npm run lint; npm run build
```
