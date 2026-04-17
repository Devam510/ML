"""
backend/routes/report.py
────────────────────────
POST /api/report — generates a PDF report from prediction results.
Expects JSON body with base64-encoded images and the prediction dict.
Returns the PDF as a binary download.
"""
import io
import base64
import backend  # noqa: F401

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from PIL import Image as PILImage

from report import generate_pdf_report
from backend.models import ReportRequest

router = APIRouter()

METRICS = {
    "accuracy":  "73.70%",
    "precision": "73.01%",
    "recall":    "75.20%",
}


@router.post("/report")
async def create_report(body: ReportRequest):
    """
    Decodes the base64 original image + Grad-CAM overlay sent by the frontend,
    calls the existing generate_pdf_report(), and streams the PDF back.
    """
    # ── Decode original image ─────────────────────────────────────────
    try:
        orig_bytes = base64.b64decode(body.original_b64)
        pil_image  = PILImage.open(io.BytesIO(orig_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot decode original image: {e}")

    # ── Decode Grad-CAM overlay (RGB PNG → BGR ndarray for report.py) ─
    overlay_bgr = None
    if body.overlay_b64:
        try:
            ov_bytes    = base64.b64decode(body.overlay_b64)
            ov_pil      = PILImage.open(io.BytesIO(ov_bytes)).convert("RGB")
            ov_rgb      = np.array(ov_pil)
            overlay_bgr = cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            overlay_bgr = None  # best-effort; report still generated

    # ── Build prediction dict ─────────────────────────────────────────
    prediction = body.prediction.model_dump()

    # ── Generate PDF ──────────────────────────────────────────────────
    try:
        pdf_bytes = generate_pdf_report(
            image=pil_image,
            prediction=prediction,
            heatmap=overlay_bgr,
            metrics=METRICS,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {e}")

    if not isinstance(pdf_bytes, (bytes, bytearray)):
        raise HTTPException(status_code=500, detail="PDF generation returned unexpected type.")

    return Response(
        content=bytes(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=oncoscan_report.pdf"},
    )
