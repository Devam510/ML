"""
backend/routes/validate.py
──────────────────────────
POST /api/validate — checks if uploaded image is a histopathology image
using NVIDIA NIM (meta/llama-3.2-11b-vision-instruct).
Fail-open: if no API key or timeout, returns skipped=True.
"""
import io
import os
import backend  # noqa: F401

from fastapi import APIRouter, File, UploadFile, HTTPException
from PIL import Image as PILImage

from validator import validate_image as ai_validate_image
from backend.models import ValidateResponse

router = APIRouter()


@router.post("/validate", response_model=ValidateResponse)
async def validate(file: UploadFile = File(...)):
    """
    Validates whether the uploaded image is a medical histopathology image.
    Reads AI_API_KEY from environment variable (set in .streamlit/secrets.toml
    or as an env var). Fail-open if key is missing.
    """
    contents = await file.read()
    try:
        pil_image = PILImage.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot open image: {e}")

    api_key = os.environ.get("AI_API_KEY", "")

    # Try to read from .streamlit/secrets.toml as fallback
    if not api_key:
        try:
            from pathlib import Path
            import tomllib
            secrets_path = Path(__file__).resolve().parent.parent.parent / ".streamlit" / "secrets.toml"
            if secrets_path.exists():
                with open(secrets_path, "rb") as f:
                    secrets = tomllib.load(f)
                api_key = secrets.get("AI_API_KEY", "")
        except Exception:
            pass

    result = ai_validate_image(pil_image, api_key or None)

    return ValidateResponse(
        is_valid=result["is_valid"],
        label=result["label"],
        confidence=result["confidence"],
        skipped=result["skipped"],
    )
