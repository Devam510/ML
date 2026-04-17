"""
backend/routes/samples.py
─────────────────────────
GET /api/samples        — lists available test image filenames
GET /api/samples/{name} — streams a test image file
"""
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.models import SamplesResponse

router = APIRouter()

TEST_IMAGES_DIR = Path(__file__).resolve().parent.parent.parent / "test_images"


@router.get("/samples", response_model=SamplesResponse)
def list_samples():
    if not TEST_IMAGES_DIR.exists():
        return SamplesResponse(samples=[])
    files = sorted(
        f.name
        for f in TEST_IMAGES_DIR.iterdir()
        if f.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    return SamplesResponse(samples=files)


@router.get("/samples/{filename}")
def get_sample(filename: str):
    # Sanitise — prevent path traversal
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    path = TEST_IMAGES_DIR / filename
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Sample not found.")
    media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(str(path), media_type=media)
