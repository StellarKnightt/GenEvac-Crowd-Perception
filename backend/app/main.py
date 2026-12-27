"""FastAPI application entry point for GenEvac Module A."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import CORS_ORIGINS, ensure_runtime_dirs

ensure_runtime_dirs()

app = FastAPI(
    title="GenEvac Module A API",
    description="Intelligent Crowd Monitoring & Evacuation Behaviour Analysis System (Module A)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

