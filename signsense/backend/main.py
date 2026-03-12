"""
SignSense — Real-Time Sign Language Detection Backend
FastAPI server with Capsule Network inference.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from .routes.predict_routes import router as predict_router
from .routes.history_routes import router as history_router
from .ai_model.model_loader import get_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model on startup."""
    print("[SignSense] Starting up — loading Capsule Network model...")
    model = get_model()
    if model.is_loaded:
        print(f"[SignSense] Model ready on device: {model.device}")
    else:
        print("[SignSense] WARNING: Model failed to load. Predictions will not work.")
    yield
    print("[SignSense] Shutting down.")


app = FastAPI(
    title="SignSense API",
    description="Real-Time Sign Language Detection using Capsule Networks with Dynamic Routing",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow the React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(predict_router)
app.include_router(history_router)


@app.get("/")
async def root():
    return {
        "name": "SignSense API",
        "version": "1.0.0",
        "description": "Real-Time Sign Language Detection using Capsule Networks",
        "docs": "/docs",
    }


@app.get("/api/health")
async def health_check():
    model = get_model()
    return {
        "status": "healthy",
        "model_loaded": model.is_loaded,
        "device": model.device,
    }
