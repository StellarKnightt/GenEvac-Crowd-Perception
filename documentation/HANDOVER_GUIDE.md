# GenEvac Module A — Handover Guide

This guide helps incoming developers, Module B integrators, and paper authors navigate the GenEvac Module A repository safely without breaking preserved research artifacts.

---

## 1. Repository Layout

| Path | Purpose | Status |
| :--- | :--- | :--- |
| `backend/` | FastAPI operational backend, SQLite persistence, Gemini Vision service, Module B outbox adapter, pytest suite | Active application |
| `frontend/` | React + Vite + TypeScript + Tailwind + shadcn/ui dashboard | Active application |
| `module_a/` | Phases 1–6 research scripts, models, PETS/HERMES validation, Phase 6 annotator, and isolated Gemini experiments | **Frozen research** |
| `models/` | Trained checkpoints (`person_detector_crowdhuman_yolov8n.pt`, `crowd_density_best.pth`, temporal CNN-LSTM) | **Frozen research** |
| `data/` | Raw datasets (`CrowdHuman`, `ShanghaiTech`, `UMN`, `PETS-2009`, `HERMES_Bottleneck`) and cleaned splits | **Frozen research** |
| `runs/` | Phase 1–6 outputs/annotations **and** Phase 7 React app runtime state (`runs/module_a/phase7_react_app/`) | Mixed (see rules below) |
| `documentation/` | Project, architecture, research, API, DB, and Module B handover documentation | Active documentation |
| `venv/` | Python 3.11.7 virtual environment for backend and research scripts | Local environment |
| `.env` | Contains `GEMINI_API_KEY` (gitignored, **never commit or print**) | Secret config |

---

## 2. Team Responsibilities

- **Module A Maintainers (Application):** Maintain `backend/` and `frontend/`, improve prompt/pipeline behavior, or wire RTSP/multi-signal fusion.
- **Module B Integrators:** Consume `schema_version = "1.0"` events documented in [MODULE_B_INTEGRATION.md](file:///d:/3rd_Year_BE/5th%20Sem/5th-Sem-Main_EL/GenEvac-ModuleA/GenEvac/documentation/MODULE_B_INTEGRATION.md) via `GET /api/events`, `GET /api/module-b/outbox`, or a new transport client in `backend/app/events/`.
- **Research Paper Authors:** Cite verified metrics from [RESEARCH_RESULTS.md](file:///d:/3rd_Year_BE/5th%20Sem/5th-Sem-Main_EL/GenEvac-ModuleA/GenEvac/documentation/RESEARCH_RESULTS.md) and methodology from [RESEARCH_METHODOLOGY.md](file:///d:/3rd_Year_BE/5th%20Sem/5th-Sem-Main_EL/GenEvac-ModuleA/GenEvac/documentation/RESEARCH_METHODOLOGY.md) and [ANNOTATION_PROTOCOL.md](file:///d:/3rd_Year_BE/5th%20Sem/5th-Sem-Main_EL/GenEvac-ModuleA/GenEvac/documentation/ANNOTATION_PROTOCOL.md).

---

## 3. Quick Setup & Verification Checklist

1. **Verify `.env`:** Ensure `GEMINI_API_KEY` is present in root `.env` (never print it).
2. **Backend Tests:**
   ```powershell
   cd backend
   ..\venv\Scripts\python.exe -m pytest app/tests/test_api.py -v
   ```
3. **Frontend Lint & Build:**
   ```powershell
   cd frontend
   npm run lint
   npm run build
   ```
4. **Run Operational Stack:** See [APPLICATION_GUIDE.md](file:///d:/3rd_Year_BE/5th%20Sem/5th-Sem-Main_EL/GenEvac-ModuleA/GenEvac/documentation/APPLICATION_GUIDE.md) for exact Uvicorn (`8000`) and Vite (`5173`) startup commands.

---

## 4. Strict Preservation Rules

> [!CAUTION]
> Do **not** modify, retrain, overwrite, or delete:
> - `module_a/` (Phases 1–6 scripts and `phase7_gemini_exp/`)
> - `models/` checkpoints
> - `data/` raw or processed datasets
> - `runs/module_a/phase6/` (`pilot_annotations.sqlite`, CSV/JSONL exports, `roi_definitions_v1_0.json`, pilot manifest)
> - `runs/module_a/temporal_analysis/` (`95`, `75`, `12` artifact counts)
> - `.env`

