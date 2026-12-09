# Maharshi AI model notes

## Model

- Existing trained MobileNetV2 `.keras` model is retained; no training or weight changes are performed by the application.
- Input shape: 160 × 160 × 3; output: 38 PlantVillage classes.
- The model graph has no explicit input rescaling/normalization layer. The API currently uses `mobilenet_v2.preprocess_input` by default (`[-1, 1]`). The original training pipeline is not included, so this preprocessing choice is not independently confirmed.
- `labels_pv_original.json` has 38 lexicographically sorted class names. The original class-index mapping is not included, so exact training-time index correspondence remains unverified.

## Prediction confidence

The API preserves the model's original 38-class softmax probabilities. `confidence` is the selected disease class's raw model probability. `crop_match_confidence` is the total probability assigned to the selected crop. `crop_conditional_confidence` is shown separately for diagnostics and must not be interpreted as the raw model probability.

Softmax probabilities are not calibrated confidence and do not guarantee correctness.

## Supported crops

Apple, Blueberry, Cherry, Corn (maize), Grape, Orange, Peach, Pepper (bell), Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato. Paddy/Rice, Chilli, Cotton, Ragi, and Sugarcane are not represented in this 38-class model.

## Dataset limitation

The dataset copy included in this archive is a text-path dataset, not the image files themselves. It cannot be used here for image-level accuracy validation. See `AI_MODEL_AUDIT.md` for the audit details.

## Run

```powershell
.\venv\Scripts\Activate.ps1
python -m uvicorn main:app --reload
```

Check `http://127.0.0.1:8000/health` and use `http://127.0.0.1:8000/docs` to test an image.
