"""
AdaptiveLLM-DS Backend — FastAPI Application Entry Point

An LLM-Powered Intelligent Data Science Advisor.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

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


# Router imports will be added as modules are built
# from routers import upload, analyze, recommend, train
# app.include_router(upload.router, prefix="/api/v1")
# app.include_router(analyze.router, prefix="/api/v1")
# app.include_router(recommend.router, prefix="/api/v1")
# app.include_router(train.router, prefix="/api/v1")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
