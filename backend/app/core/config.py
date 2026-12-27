"""Application configuration for GenEvac Module A FastAPI backend."""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root: D:\...\GenEvac
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH)

# Isolated runtime directories (never touches Phase 1-6 research outputs)
APP_RUNS_DIR = PROJECT_ROOT / "runs" / "module_a" / "phase7_react_app"
UPLOADS_DIR = APP_RUNS_DIR / "uploads"
FRAMES_DIR = APP_RUNS_DIR / "frames"
OUTBOX_DIR = APP_RUNS_DIR / "module_b_outbox"
LOGS_DIR = APP_RUNS_DIR / "logs"
DB_PATH = APP_RUNS_DIR / "genevac_app.sqlite"

# Read-only Phase 6 ROI reference
PHASE6_ROI_JSON = PROJECT_ROOT / "runs" / "module_a" / "phase6" / "pilot_manifest" / "roi_definitions_v1_0.json"

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
MAX_UPLOAD_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB

DEFAULT_GEMINI_MODEL = os.environ.get("GENEVAC_GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_TIMEOUT_S = 45.0
GEMINI_MAX_RETRIES = 2
# Defensive validation ceiling per sampled assessment window (not a physical crowd-capacity limit)
HEADCOUNT_SAFETY_CEILING = int(os.environ.get("GENEVAC_HEADCOUNT_SAFETY_CEILING", "100000"))

CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def ensure_runtime_dirs() -> None:
    for d in (APP_RUNS_DIR, UPLOADS_DIR, FRAMES_DIR, OUTBOX_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def has_gemini_api_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def get_gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured in root .env.")
    return key

