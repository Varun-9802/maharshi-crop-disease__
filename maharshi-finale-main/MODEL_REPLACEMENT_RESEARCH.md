# Maharshi AI replacement-model research (9 December 2026)

## Recommendation: evaluate a field-oriented ViT-B/16 checkpoint as a challenger; do not replace MobileNetV2 yet.

Candidate: `amritrajbhagat31/plant-disease-vit`
- Model card: https://huggingface.co/amritrajbhagat31/plant-disease-vit
- Architecture: ViT-B/16 (`vit_base_patch16_224.augreg2_in21k_ft_in1k`)
- Classes: 38 PlantVillage crop/disease classes across 14 crops, including Apple, Tomato, Potato, Grape and Corn.
- Model card reports 99.1% Top-1 on its PlantVillage test and 69.1% Top-1 on a 236-image held-out PlantDoc field test with test-time augmentation (Top-5 97.0%).
- Model card states MIT license.
- Checkpoint formats listed: PyTorch FP16 and ONNX INT8.
- Input contract: 224x224 RGB, resize shorter side to 256, center crop 224, ImageNet mean/std normalization.

Why this is the best initial challenger for Maharshi:
- It reports both controlled and field-dataset results, unlike the current archive's MobileNetV2 whose training mapping and preprocessing are undocumented in this project.
- It includes the five requested crops without needing five unrelated architectures immediately.
- It can be compared side-by-side with the existing MobileNetV2, which must remain untouched as baseline/fallback.

Important limitations:
- The 69.1% field result is reported by the model publisher on only 236 PlantDoc field images; it is not an independent reproduction or a guarantee for Indian farm conditions.
- The model card does not establish that all 5 target crops have enough balanced field samples.
- 99.1% PlantVillage accuracy is not a 99% real-world field-accuracy claim.
- No checkpoint has been downloaded, integrated, or independently tested in this project archive.

## Evidence about the lab-to-field gap

A 2025 Frontiers study, “Plant disease classification in the wild using vision transformers and mixture of experts,” reports 74% on PlantDoc in its study setup and 68% when trained on a PlantVillage subset and tested cross-dataset on PlantDoc. This supports prioritizing field data, but it is a research architecture, not a verified drop-in checkpoint for this project:
https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1522985/full

A 2026 study reports a frozen DINOv2 feature approach at 51.1% on PlantDoc when trained only on PlantVillage, outperforming the compared EfficientNet-B0 and MobileViT baselines in that specific experiment:
https://www.sciencedirect.com/science/article/pii/S2772375526007562

A separate cross-domain evaluation documents a severe PlantVillage-to-PlantDoc accuracy drop and warns that lab benchmark scores alone are misleading:
https://github.com/Dekac123/plant-disease-generalization

## Required validation before promotion

1. Keep `best_mnv2_pv_original.keras` and its labels unchanged.
2. Verify the candidate's exact class list and inference preprocessing from its checkpoint.
3. Build a crop-aligned 5-crop evaluation set with no duplicate/near-duplicate images across splits.
4. Evaluate each of the five crops separately and report per-class precision, recall, macro-F1, confusion matrix, and calibration.
5. Use an independent field-photo test set; report field metrics separately from PlantVillage metrics.
6. Add an abstain/uncertain path for out-of-scope images and low-confidence predictions.
7. Promote the candidate only if it improves field metrics without unacceptable regressions for any of the five crops.

## Changes made in this project revision

- Removed alternative/top-3 disease predictions from the live analysis screen.
- Removed alternative/top-3 disease predictions from saved observation detail pages.
- Limited both the crop selection step and API crop allowlist to Apple, Tomato, Potato, Grape, and Corn.
- Kept the existing MobileNetV2 model and backend model weights unchanged.
- Did not claim a 99% field accuracy result.
