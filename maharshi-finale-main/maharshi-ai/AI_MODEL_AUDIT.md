# Maharshi AI model audit

## Findings from the uploaded archive

- The saved model is a Keras Functional model with input shape `(None, 160, 160, 3)` and a 38-unit Dense softmax output.
- Its backbone is MobileNetV2 (`mobilenetv2_1.00_160`), followed by GlobalAveragePooling2D, Dropout(0.3), and Dense(38, softmax).
- The top-level model graph contains no explicit Rescaling or Normalization layer. This does not establish which preprocessing was used by the training data pipeline.
- `labels_pv_original.json` contains 38 entries and is lexicographically sorted. Its names align with the standard PlantVillage 38-class naming convention. The archive does not include the original training class-index mapping, so exact output-index correspondence cannot be proven from this archive alone.
- The included `plantvillage_dataset` is a Hugging Face `text` dataset: its Arrow feature is a single string column containing image paths such as `raw/color/<class>/<filename>`. The archive does not include the actual referenced image files, so no labelled-image accuracy test can be run from this dataset copy.
- The saved Keras metadata reports Keras 3.13.2. Runtime inference was not executed in this audit environment because TensorFlow is not installed here.

## API correction in this build

The previous API normalized the selected crop's class scores to sum to 100% and returned that normalized value as `confidence`. That is a conditional score, not the original model probability, and can overstate confidence.

The updated API:
- Leaves the original 38-class softmax probabilities unchanged.
- Uses the selected crop only to choose the best disease class within that crop.
- Returns `confidence` and `raw_model_confidence` as the original model probability for that class.
- Returns `crop_match_confidence` as the sum of the original model probabilities for the selected crop.
- Returns `crop_conditional_confidence` separately for diagnostic comparison.
- Returns top predictions with raw probabilities and their conditional equivalents.

## What this audit does not prove

This correction does not improve the model weights or prove disease accuracy. The training preprocessing and exact class-index mapping remain unverified. Do not describe the confidence as calibrated or the model as validated on field photographs. A true accuracy test requires the original labelled images plus the original training class mapping/preprocessing or a reliable independent test protocol.
