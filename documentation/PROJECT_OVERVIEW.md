# Project Overview

**GenEvac** is an AI-based crowd monitoring and evacuation-behaviour analysis system. **Module A** is responsible for analysing crowd conditions, estimating four-level crowd risk (`Normal`, `Moderate`, `Dense`, `Risky`, or `Needs Review`), and generating structured risk events for downstream consumption by **Module B** (developed separately).

---

## Strict Separation: Research vs. Operational Application

This repository contains **two distinct, intentionally decoupled layers**:

### 1. Preserved Research Implementation (Phases 1–6)
- **Location:** `module_a/`, `models/`, `data/`, `runs/module_a/` (excluding `phase7_react_app/`).
- **Components:**
  - **Phase 2:** YOLOv8n person detection fine-tuned on CrowdHuman (`models/person_detector_crowdhuman_yolov8n.pt`).
  - **Phase 3:** CSRNet-inspired crowd-density estimator trained on ShanghaiTech (`models/crowd_density_best.pth`).
  - **Phase 4:** Farneback dense optical-flow motion analysis on UMN (`module_a/motion_analysis/`).
  - **Phase 5:** Temporal CNN-LSTM behaviour models (Approach A & B) evaluated under LOSO/LOVO on UMN (`module_a/temporal_analysis/`).
  - **Phase 6:** PETS-2009 S2.L1 counting validation, HERMES Bottleneck physical trajectory feature extraction, and the 195-record manually annotated four-level risk pilot dataset (`runs/module_a/phase6/`).
- **Status:** Preserved intact for research-paper documentation and future multi-signal modelling. **Not** connected to the React application.

### 2. Operational Demonstration Application (React + FastAPI + Gemini Vision)
- **Location:** `frontend/`, `backend/`, `runs/module_a/phase7_react_app/`.
- **Components:**
  - **Frontend:** React + Vite + TypeScript + Tailwind CSS + Recharts + TanStack Query (`http://localhost:5173`).
  - **Backend:** FastAPI + Uvicorn + OpenCV + Pillow + SQLite + Google GenAI SDK (`http://localhost:8000`).
  - **Assessment Engine:** Google Gemini Vision API (`gemini-3.5-flash-lite`) operating on 5 sampled JPEG frames per analysis window inside a user-selected ROI.
  - **Module B Boundary:** `ModuleBAdapter` generating versioned `1.0` JSON/JSONL events in a local outbox (`runs/module_a/phase7_react_app/module_b_outbox/`).
- **Status:** Active operational demonstration and **the integration reference for Module B**. Processes uploaded prerecorded videos (does not yet ingest live RTSP/CCTV streams).

