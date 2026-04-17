"""
backend/routes/analyze.py
─────────────────────────
POST /api/analyze — runs prediction + Grad-CAM in one call.
Model is pre-loaded in app.state.models at startup (see main.py).
"""
import io
import base64
import backend  # noqa: F401 — triggers sys.path setup

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image as PILImage

from predict import preprocess_image, predict, THRESHOLD
from model.gradcam import generate_gradcam
from backend.models import AnalyzeResponse

router = APIRouter()

MODEL_KEY_MAP = {
    "phase1": "Phase-1 (Base)",
    "phase2": "Phase-2 (Fine-tuned)",
}


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    request: Request,
    file: UploadFile = File(...),
    model_key: str = Form("phase2"),
):
    """
    Accepts an image upload, runs the cancer detection model + Grad-CAM,
    returns JSON with probabilities and the heatmap as base64 PNG.
    """
    # ── Read & open image ─────────────────────────────────────────────
    contents = await file.read()
    try:
        pil_image = PILImage.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot open image: {e}")

    # ── Resolve model ─────────────────────────────────────────────────
    canon_key = MODEL_KEY_MAP.get(model_key, "Phase-2 (Fine-tuned)")
    models: dict = request.app.state.models

    if not models:
        raise HTTPException(status_code=503, detail="No models loaded. Check outputs/ directory.")
    # Fallback to any available model
    model = models.get(canon_key) or next(iter(models.values()))

    # ── Predict ───────────────────────────────────────────────────────
    arr    = preprocess_image(pil_image)
    result = predict(model, arr)

    # ── Grad-CAM ─────────────────────────────────────────────────────
    overlay_b64: str | None = None
    try:
        overlay_bgr = generate_gradcam(
            image_input=pil_image,
            model=model,
            output_path="",
            alpha=0.4,
        )
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
        overlay_pil = PILImage.fromarray(overlay_rgb)
        buf = io.BytesIO()
        overlay_pil.save(buf, format="PNG")
        overlay_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        pass  # Grad-CAM is best-effort; prediction still returned

    # ── Encode original for report use ────────────────────────────────
    orig_buf = io.BytesIO()
    pil_image.save(orig_buf, format="JPEG", quality=90)
    original_b64 = base64.b64encode(orig_buf.getvalue()).decode("utf-8")

    return AnalyzeResponse(
        label=result["label"],
        display_label=result["label"].replace("Model Assessment: ", ""),
        probability=result["probability"],
        non_cancer_prob=result["non_cancer_prob"],
        confidence_level=result["confidence_level"],
        confidence_pct=result["confidence_pct"],
        non_cancer_pct=result["non_cancer_pct"],
        threshold=THRESHOLD,
        overlay_b64=overlay_b64,
        original_b64=original_b64,
    )
