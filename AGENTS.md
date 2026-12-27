# AGENTS.md — AI Coding Assistant Instructions (GenEvac Module A)

Read this file before inspecting, modifying, or extending any part of this repository.

## Mandatory Reading Order
1. Read [`documentation/README.md`](documentation/README.md) before making project changes.
2. Read [`documentation/SYSTEM_ARCHITECTURE.md`](documentation/SYSTEM_ARCHITECTURE.md) before changing the application architecture.
3. Read [`documentation/MODULE_B_INTEGRATION.md`](documentation/MODULE_B_INTEGRATION.md) before changing the Module B event contract or outbox.

## Strict Separation: Research vs. Operational Demonstration
- **Operational Demonstration Application (`frontend/`, `backend/`):** The React + TypeScript + FastAPI + SQLite + Google Gemini Vision (`gemini-3.5-flash-lite`) application is the **current operational reference** for Module A and the integration target for Module B.
- **Preserved Research Implementation (`module_a/` Phases 1–6, `models/`, `data/`, `runs/module_a/`):** YOLOv8n (`CrowdHuman`), CSRNet (`ShanghaiTech`), Farneback optical flow (`UMN`), Temporal CNN-LSTM (`UMN`), HERMES trajectory analysis, and Phase 6 pilot annotations (`195` records) are **preserved research-paper components**.
- **Never assume** the research models in `models/` or `module_a/` are currently powering the React dashboard.

## Hard Guardrails
1. **Do not retrain or overwrite** existing research checkpoints (`models/*.pt`, `models/*.pth`, `yolov8n.pt`) without explicit user approval.
2. **Do not modify** Phase 6 annotation databases (`runs/module_a/phase6/pilot_annotations/`), manifests (`runs/module_a/phase6/pilot_manifest/`), or frozen ROI definitions (`roi_definitions_v1_0.json`) without explicit approval.
3. **Never expose secrets:** Never print, log, hardcode, or return `GEMINI_API_KEY` or `.env` contents in frontend code, API responses, or documentation.
4. **Preserve Module B event schema version `1.0`:** Do not alter `ModuleBEvent` (`backend/app/schemas/models.py` / `backend/app/events/module_b_adapter.py`) unless the Module B integration team explicitly approves a versioned change. Unavailable `signals` must remain `null` (never `0`).
5. **Do not invent unsupported claims:** Never claim that live RTSP/CCTV streaming, calibrated physical crowd density (`p/m²`), real-world spatial homography, or active Module B network delivery already exists.
6. **Inspect before editing:** Read the relevant source files before modifying behaviour, and keep documentation aligned with the actual code.

