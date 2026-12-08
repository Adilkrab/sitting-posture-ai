# Report Outline

> Owners per section are listed in `docs/team_roles.md`. Put figures in `reports/figures/` and reference them by file name.

## Abstract
- Problem, approach (two models), headline result, main contribution. (~200 words)

## 1. Introduction
- Background: prolonged sitting & poor posture → musculoskeletal problems.
- Motivation for camera-based, low-cost posture monitoring.
- Objectives:
  1. Build a labelled multi-participant sitting-posture dataset.
  2. Develop Model A (MediaPipe + MLP) and Model B (MediaPipe + MobileNetV3 + MLP).
  3. Compare accuracy, generalisation, robustness and efficiency.
  4. Deliver a real-time application with corrective recommendations.

## 2. Methodology
### 2.1 Data collection
- Participants, labels, conditions, protocol, dataset statistics table.
### 2.2 Preprocessing & feature extraction
- MediaPipe Pose: 33 landmarks, visibility filtering, geometric features (neck/trunk angles, shoulder tilt, head offset, ratios).
- MobileNetV3: ImageNet pre-training, transfer learning, fine-tuning strategy, embedding extraction.
### 2.3 Feature engineering
- Normalisation, PCA (variance retained), feature fusion, participant-based splitting (leakage prevention).
### 2.4 Model development
- MLP architecture, loss, optimiser, regularisation, hyper-parameter search, early stopping.

## 3. Results & Discussion
- Per-class precision / recall / F1, confusion matrices.
- Generalisation: leave-one-participant-out results.
- Robustness: accuracy per condition (lighting, angle, clothing).
- Efficiency: params, model size, inference latency, FPS.
- Model A vs Model B comparison table + discussion.

## 4. Verification & Validation
- How correctness of the pipeline was verified (unit tests, leakage checks, sanity checks).
- How the models were validated (held-out participants, real-time test sessions).

## 5. Application & Recommendation Engine
- UI screenshots, rule set mapping detected problems → recommendations.

## 6. Conclusion & Future Work

## 7. Experience Reflection
- One paragraph per member: contribution + what was learned.

## References
