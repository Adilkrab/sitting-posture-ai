# Team Roles & Ownership

Fill in names / GitHub handles in the **Owner(s)** column. Each owner is the default reviewer for PRs touching their area (see `.github/CODEOWNERS`).

## Technical work

| Area | Pax | Owner(s) | Code / folders | Deliverables |
|------|-----|----------|----------------|--------------|
| Data collection | All | everyone | `src/posture/data/collect.py`, `docs/data_collection_protocol.md` | Labelled images from every participant under all conditions |
| Feature extraction – MediaPipe | 2 | | `src/posture/features/mediapipe_features.py` | `data/interim/mediapipe_features.csv` |
| Feature extraction – MobileNetV3 | 2 | | `src/posture/features/mobilenet_features.py` | Fine-tuned backbone + `data/interim/mobilenet_embeddings.npz` |
| Feature engineering | 1 | | `src/posture/features/engineering.py` | Normalised / PCA / fused features + participant splits in `data/processed/` |
| Model A (MediaPipe + MLP) | 2 | | `src/posture/models/`, `src/posture/training/` (`--model A`) | Trained model + tuning log |
| Model B (MediaPipe + MobileNetV3 + MLP) | 2 | | `src/posture/models/`, `src/posture/training/` (`--model B`) | Trained model + tuning log |
| Model comparison | 1 | | `src/posture/evaluation/compare.py` | Comparison table + figures in `reports/figures/` |
| UI & recommendation engine | 1 | | `src/posture/app/` | Real-time demo app |

## Report & presentation

| Section | Owner(s) |
|---------|----------|
| Abstract, Introduction & Conclusion | |
| Methodology – preprocessing & feature extraction | MediaPipe + MobileNetV3 members |
| Methodology – feature engineering | Feature engineering member |
| Methodology – model development | Model A + Model B members |
| Results discussion & verification / validation | Model evaluation + comparison members |
| Experience reflection | All (one paragraph each) |
| Report compilation & formatting, slides | 2 pax (incl. 1 shared technical member) |

The report skeleton lives in [`reports/report_outline.md`](../reports/report_outline.md).
