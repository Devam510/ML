"""
backend/main.py
---------------
OnchoScan FastAPI application.

Startup:  loads all available .h5 models into app.state.models (cached).
Runtime:  routes /api/* to route handlers; serves /frontend as static HTML.
"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# ── sys.path setup (must run before importing project modules) ─────────────
ROOT    = Path(__file__).resolve().parent.parent   # CancerDetection/
APP_DIR = ROOT / "app"
for _p in [str(ROOT), str(APP_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from predict import load_model

OUTPUTS_DIR = ROOT / "outputs"
MODEL_OPTIONS = {
    "Phase-1 (Base)":        str(OUTPUTS_DIR / "best_model.h5"),
    "Phase-2 (Fine-tuned)":  str(OUTPUTS_DIR / "best_model_finetuned.h5"),
}


# ── Lifespan: load models once at startup ─────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n[OnchoScan] Loading models...")
    loaded = {}
    for name, path in MODEL_OPTIONS.items():
        if Path(path).exists():
            try:
                loaded[name] = load_model(path)
                print(f"  [OK] {name}")
            except Exception as e:
                print(f"  [ERR] {name}: {e}")
        else:
            print(f"  [WARN] {name}: file not found at {path}")
    app.state.models = loaded
    print(f"[OnchoScan] {len(loaded)} model(s) ready.\n")
    yield
    # cleanup - nothing needed for TF models


# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="OnchoScan API",
    description="Cancer Detection System - FastAPI backend",
    version="2.0.0",
    lifespan=lifespan,
)

# Allow all origins in dev (lock down in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── API Routers ────────────────────────────────────────────────────────────
from backend.routes import analyze, validate, report, samples

app.include_router(analyze.router,  prefix="/api", tags=["Analyze"])
app.include_router(validate.router, prefix="/api", tags=["Validate"])
app.include_router(report.router,   prefix="/api", tags=["Report"])
app.include_router(samples.router,  prefix="/api", tags=["Samples"])

# ── Health check ──────────────────────────────────────────────────────────
@app.get("/api/health", tags=["Health"])
def health():
    return {
        "status": "ok",
        "models_loaded": list(app.state.models.keys()),
    }

# ── Serve frontend (must be LAST - catches everything else) ───────────────
FRONTEND_DIR = ROOT / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")
else:
    print(f"[OnchoScan] WARNING: frontend/ not found at {FRONTEND_DIR}")
