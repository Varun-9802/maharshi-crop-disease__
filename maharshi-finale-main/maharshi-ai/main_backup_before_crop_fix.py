
import os
import json
import io
from pathlib import Path

import numpy as np
import tensorflow as tf

from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.applications import mobilenet_v2

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_mnv2_pv_original.keras"
LABEL_PATH = BASE_DIR / "models" / "labels_pv_original.json"

# Default preprocessing for MobileNetV2.
# Can be changed after validating the original training pipeline.
PREPROCESS_MODE = os.getenv("MAHARSHI_PREPROCESS", "mobilenet_v2")

MAX_FILE_SIZE = 10 * 1024 * 1024
# Reject predictions when the model assigns too little probability to the
# crop selected by the user. This avoids confidently presenting a different crop.
MIN_CROP_PROBABILITY = float(os.getenv("MAHARSHI_MIN_CROP_PROBABILITY", "0.15"))
# Raw softmax probabilities below this level are presented as uncertain in the UI.
# This is a conservative display threshold, not a calibrated probability guarantee.
LOW_CONFIDENCE_THRESHOLD = float(os.getenv("MAHARSHI_LOW_CONFIDENCE_THRESHOLD", "0.35"))

# Maharshi's public crop workflow is intentionally limited to these five crops.
# The retained 38-class model remains the baseline classifier underneath.
SUPPORTED_CROPS = {
    "apple": "Apple",
    "tomato": "Tomato",
    "potato": "Potato",
    "grape": "Grape",
    "corn": "Corn",
}

CROP_ALIASES = {
    "apple": "apple",
    "blueberry": "blueberry",
    "cherry": "cherry",
    "corn": "corn",
    "maize": "corn",
    "grape": "grape",
    "orange": "orange",
    "peach": "peach",
    "pepper": "pepper",
    "bell pepper": "pepper",
    "potato": "potato",
    "raspberry": "raspberry",
    "soybean": "soybean",
    "soy": "soybean",
    "squash": "squash",
    "strawberry": "strawberry",
    "tomato": "tomato",
}


def crop_key(value: str) -> str:
    """Convert common crop names and PlantVillage label prefixes to one key."""
    value = (value or "").strip().lower().replace("_", " ").replace(",", " ")
    value = " ".join(value.split())
    if value.startswith("corn "):
        return "corn"
    if value.startswith("cherry "):
        return "cherry"
    if value.startswith("pepper "):
        return "pepper"
    return CROP_ALIASES.get(value, value)


def label_crop_key(label: str) -> str:
    return crop_key(label.split("___", 1)[0])

app = FastAPI(
    title="Maharshi AI API",
    description="Plant disease detection and crop risk assessment",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading Maharshi AI model...")

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    compile=False
)

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    labels = json.load(f)

if isinstance(labels, dict):
    labels = [labels[str(i)] for i in range(len(labels))]

if len(labels) != model.output_shape[-1]:
    raise ValueError("Number of labels does not match model outputs")

print("Maharshi AI model loaded successfully!")
print("Number of disease classes:", len(labels))


def prepare_image(image_bytes):
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize((160, 160))

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image"
        )

    image_array = np.asarray(image, dtype=np.float32)

    if PREPROCESS_MODE == "mobilenet_v2":
        image_array = mobilenet_v2.preprocess_input(image_array)

    elif PREPROCESS_MODE == "zero_one":
        image_array = image_array / 255.0

    elif PREPROCESS_MODE == "raw":
        pass

    else:
        raise RuntimeError("Invalid preprocessing configuration")

    return np.expand_dims(image_array, axis=0)


@app.get("/")
def home():
    return {
        "message": "Welcome to Maharshi AI",
        "status": "running"
    }


@app.get("/health")
def health():
    supported_crops = list(SUPPORTED_CROPS.values())
    return {
        "status": "healthy",
        "service": "Maharshi AI",
        "model_loaded": model is not None,
        "classes": len(labels),
        "supported_crops": supported_crops,
        "preprocessing": PREPROCESS_MODE,
        "crop_aware_prediction": True,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...), crop: str = Form(default="")):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPG, PNG or WEBP image"
        )

    image_bytes = await file.read(MAX_FILE_SIZE + 1)

    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must be below 10 MB"
        )

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty"
        )

    processed_image = prepare_image(image_bytes)

    try:
        predictions = model.predict(
            processed_image,
            verbose=0
        )[0]

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Model prediction failed"
        )

    # Keep the model's original softmax probabilities intact. Crop selection
    # may narrow which disease is displayed, but must never renormalize scores.
    requested_crop = crop_key(crop)
    if crop.strip() and requested_crop not in SUPPORTED_CROPS:
        raise HTTPException(
            status_code=422,
            detail="Maharshi currently supports Apple, Tomato, Potato, Grape and Corn."
        )

    crop_indices = [
        i for i, label in enumerate(labels)
        if requested_crop and label_crop_key(label) == requested_crop
    ]

    if crop.strip() and not crop_indices:
        supported = sorted({label.split("___", 1)[0] for label in labels})
        raise HTTPException(
            status_code=422,
            detail=(f"The current AI model does not support '{crop}'. "
                    f"Supported crops: {', '.join(supported)}.")
        )

    crop_match_confidence = 1.0
    if crop_indices:
        crop_match_confidence = float(np.sum(predictions[crop_indices]))
        if crop_match_confidence < MIN_CROP_PROBABILITY:
            model_top = labels[int(np.argmax(predictions))].split("___", 1)[0]
            raise HTTPException(
                status_code=422,
                detail=(f"The photo does not strongly match the selected crop '{crop}'. "
                        f"The model assigns {crop_match_confidence * 100:.1f}% total probability "
                        f"to this crop; its strongest class belongs to '{model_top}'. "
                        "Check the crop selection and upload a clear leaf photo.")
            )
        candidate_indices = np.asarray(crop_indices, dtype=np.int64)
    else:
        candidate_indices = np.arange(len(labels), dtype=np.int64)

    # Choose the top class among the selected crop, but report its unmodified
    # probability from the original 38-class model output.
    candidate_scores = predictions[candidate_indices]
    predicted_index = int(candidate_indices[int(np.argmax(candidate_scores))])
    raw_confidence = float(predictions[predicted_index])
    crop_total = float(np.sum(predictions[candidate_indices]))
    conditional_confidence = raw_confidence / crop_total if crop_total > 0 else 0.0

    disease_label = labels[predicted_index]
    predicted_crop, disease = disease_label.split("___", 1)

    top_indices = candidate_indices[np.argsort(predictions[candidate_indices])[-3:][::-1]]
    top_predictions = [
        {
            "label": labels[int(index)],
            "confidence": round(float(predictions[index]) * 100, 2),
            "crop_conditional_confidence": round(
                float(predictions[index] / crop_total) * 100, 2
            ) if crop_total > 0 else 0.0,
        }
        for index in top_indices
    ]

    return {
        "success": True,
        "crop": predicted_crop,
        "disease": disease,
        "confidence": round(raw_confidence * 100, 2),
        "raw_model_confidence": round(raw_confidence * 100, 2),
        "crop_conditional_confidence": round(conditional_confidence * 100, 2),
        "predicted_class": disease_label,
        "top_predictions": top_predictions,
        "crop_match_confidence": round(crop_match_confidence * 100, 2),
        "crop_filter_applied": bool(crop_indices),
        "is_uncertain": raw_confidence < LOW_CONFIDENCE_THRESHOLD,
        "confidence_status": (
            "uncertain" if raw_confidence < LOW_CONFIDENCE_THRESHOLD else "candidate"
        ),
        "confidence_threshold": round(LOW_CONFIDENCE_THRESHOLD * 100, 2),
        "confidence_note": (
            "Raw 38-class model probability; not calibrated and not a guarantee of correctness. "
            "Low scores should be treated as uncertain, not as a confirmed diagnosis."
        ),
    }
