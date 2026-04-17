"""
backend/models.py
─────────────────
Pydantic request/response schemas for all API endpoints.
"""
from pydantic import BaseModel
from typing import Optional


class PredictionResult(BaseModel):
    label: str
    display_label: str
    probability: float
    non_cancer_prob: float
    confidence_level: str
    confidence_pct: float
    non_cancer_pct: float
    threshold: float


class AnalyzeResponse(PredictionResult):
    overlay_b64: Optional[str] = None    # base64 PNG (RGB) Grad-CAM overlay
    original_b64: str                    # base64 JPEG — stored for report use


class ValidateResponse(BaseModel):
    is_valid: bool
    label: str
    confidence: float
    skipped: bool


class ReportRequest(BaseModel):
    original_b64: str
    overlay_b64: Optional[str] = None
    prediction: PredictionResult


class SamplesResponse(BaseModel):
    samples: list[str]
