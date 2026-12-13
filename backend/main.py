"""
main.py
FastAPI application entry point for ChurnPredictor.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api import data, train, evaluate, predict
import state
from persistence import restore_on_startup


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Restore persisted dataset + model on startup."""
    restored = restore_on_startup(state)
    if restored:
        print("[startup] Previous session restored from disk.")
    else:
        print("[startup] No previous session found — starting fresh.")
    yield


app = FastAPI(
    title="ChurnPredictor API",
    description="Customer churn prediction powered by XGBoost + SHAP",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data.router,     prefix="/api/data",     tags=["Data"])
app.include_router(train.router,    prefix="/api/train",    tags=["Training"])
app.include_router(evaluate.router, prefix="/api/evaluate", tags=["Evaluation"])
app.include_router(predict.router,  prefix="/api/predict",  tags=["Prediction"])


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/session")
def session_info():
    """Return what's currently loaded in memory — useful for the frontend to check on boot."""
    meta_fields = {}
    try:
        from persistence import load_meta
        meta_fields = load_meta()
    except Exception:
        pass
    return {
        "has_data":  state.prepared_data is not None and "X_train" in (state.prepared_data or {}),
        "has_model": state.model is not None,
        **meta_fields,
    }
