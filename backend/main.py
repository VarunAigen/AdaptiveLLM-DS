"""
AdaptiveLLM-DS Backend — FastAPI Application Entry Point

An LLM-Powered Intelligent Data Science Advisor.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import analyze, recommend, train, upload

# ── Logging ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── App ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AdaptiveLLM-DS API",
    description="An LLM-Powered Intelligent Data Science Advisor that reasons, explains, adapts, and generates.",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "AdaptiveLLM-DS",
        "version": "0.1.0",
    }


# ── Register Routers ──────────────────────────────────────────────────
app.include_router(upload.router, prefix="/api/v1")
app.include_router(analyze.router, prefix="/api/v1")
app.include_router(recommend.router, prefix="/api/v1")
app.include_router(train.router, prefix="/api/v1")

logger.info("AdaptiveLLM-DS API v0.1.0 — all routers registered")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
