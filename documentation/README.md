# GenEvac Module A Documentation Hub

Welcome to the central documentation for **GenEvac Module A**. Start here to navigate the operational application, Module B integration contract, and preserved research outputs.

> **For AI Coding Assistants:** Read [`AGENTS.md`](../AGENTS.md) and this index before modifying any files.

---

## Documentation Map

### Architecture & Overview
- [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) — Project scope, strict separation between Research (Phases 1–6) and the Operational Demonstration App (React + FastAPI + Gemini Vision).
- [`SYSTEM_ARCHITECTURE.md`](SYSTEM_ARCHITECTURE.md) — Full-stack architecture, Mermaid diagram, background processing, error handling, and security boundaries.

### Operational Application (React + FastAPI + Gemini)
- [`APPLICATION_GUIDE.md`](APPLICATION_GUIDE.md) — Setup, Windows PowerShell startup, 8 dashboard pages, video-analysis workflow, and testing commands.
- [`API_REFERENCE.md`](API_REFERENCE.md) — Complete FastAPI REST & WebSocket endpoint reference verified against `backend/app/api/routes.py`.
- [`DATABASE_SCHEMA.md`](DATABASE_SCHEMA.md) — SQLite tables (`genevac_app.sqlite`), additive migration history, and field definitions.

### Module B Handover
- [`MODULE_B_INTEGRATION.md`](MODULE_B_INTEGRATION.md) — **Primary handover guide for the Module B team:** `schema_version = "1.0"` event contract, real example event, local outbox, delivery status, and open integration questions.
- [`HANDOVER_GUIDE.md`](HANDOVER_GUIDE.md) — Repository map, environment checklist, and team responsibilities.

### Preserved Research Implementation (Phases 1–6)
- [`RESEARCH_RESULTS.md`](RESEARCH_RESULTS.md) — Verified evaluation metrics across YOLOv8n, CSRNet, Farneback optical flow, Temporal CNN-LSTM (LOSO/LOVO), PETS S2.L1 counting validation, HERMES trajectories, and Phase 6 annotations.
- [`RESEARCH_METHODOLOGY.md`](RESEARCH_METHODOLOGY.md) — Datasets, splits, architectures, and methodological constraints.
- [`ANNOTATION_PROTOCOL.md`](ANNOTATION_PROTOCOL.md) — Approved Phase 6.3.1 / 6.3.2 four-level taxonomy, evidence codes, ROI `v1.0`, pilot manifest, and audit summary.
- [`phase6_2_dataset_audit.md`](phase6_2_dataset_audit.md) — Original Phase 6.2 dataset integrity and calibration audit for PETS-2009 and HERMES_Bottleneck.
- [`LIMITATIONS_AND_FUTURE_WORK.md`](LIMITATIONS_AND_FUTURE_WORK.md) — Known system, dataset, and demonstration limitations plus recommended next steps.

