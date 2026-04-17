import os
import sys
from pathlib import Path
from PIL import Image as PILImage
import numpy as np

ROOT = Path(__file__).resolve().parent

from app.predict import load_model, preprocess_image, predict
from model.gradcam import generate_gradcam

model_path = str(ROOT / "outputs/best_model_finetuned.h5")
img_path = list((ROOT / "test_images").glob("*.png"))[0]

print(f"Loading {model_path}...")
model = load_model(model_path)
print("Model loaded!")

pil_image = PILImage.open(img_path).convert("RGB")
arr = preprocess_image(pil_image)
result = predict(model, arr)
print(f"Prediction: {result}")

print("Running gradcam...")
overlay_bgr = generate_gradcam(
    image_input=pil_image,
    model=model,
    output_path="",
    alpha=0.4,
)
print("Finished!")
