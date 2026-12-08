# Sitting Posture AI

Real-time sitting posture classification with corrective recommendations, comparing two models:

| Model | Input features | Classifier |
|-------|----------------|------------|
| **Model A** | MediaPipe Pose landmarks + geometric features (angles, distances, ratios) | MLP |
| **Model B** | MediaPipe features **fused with** MobileNetV3 visual embeddings | MLP |

Both models are compared on **accuracy, generalisation (unseen participants), robustness (lighting / angle / clothing conditions) and computational efficiency (latency, params, model size)**.

---

## Pipeline

```
 Data collection ──► Preprocessing & feature extraction ──► Feature engineering ──► Training ──► Evaluation ──► Comparison
 (images per          ├─ MediaPipe: landmarks + geometry      normalisation, PCA,     Model A      metrics per     accuracy, LOPO
  participant,        └─ MobileNetV3: CNN embeddings           fusion, participant-    Model B      participant     generalisation,
  label, condition)      (transfer learning / fine-tune)       based split                                         robustness, speed
                                                                                                     │
                                                                          Real-time app + recommendation engine ◄┘
```

## Repository layout

```
configs/                 Experiment configuration (labels, paths, hyper-parameters)
data/
  raw/                   Images: raw/<participant_id>/<label>/<condition>_<n>.jpg  (git-ignored)
  interim/               Extracted features (.npz / .csv)                          (git-ignored)
  processed/             Engineered features + splits                              (git-ignored)
docs/                    Team roles, data-collection protocol, Git workflow
models/                  Trained weights (git-ignored)
notebooks/               Exploration notebooks (EDA, error analysis)
reports/                 Report outline, figures, presentation slides
scripts/                 Thin CLI entry points (one per pipeline stage)
src/posture/
  data/                  Webcam capture + labelling tool, dataset indexing
  features/              MediaPipe extraction, MobileNetV3 extraction/fine-tuning, feature engineering
  models/                MLP definition
  training/              Training loop for Model A and Model B
  evaluation/            Metrics, robustness, efficiency, model comparison
  app/                   Real-time posture app + recommendation engine
tests/                   Unit tests (run in CI)
```

## Getting started

```bash
git clone https://github.com/Adilkrab/sitting-posture-ai.git
cd sitting-posture-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

> Python 3.10–3.12 is recommended (MediaPipe wheels lag behind the newest Python releases).

## Running the pipeline

Each stage reads/writes paths defined in [`configs/default.yaml`](configs/default.yaml).

```bash
# 1. Collect & label images (webcam). Press the number keys shown on screen to save a labelled frame.
python scripts/collect_data.py --participant P01 --condition bright_front

# 2. Build the dataset index (scans data/raw into data/interim/index.csv)
python scripts/build_index.py

# 3. MediaPipe landmarks + geometric features
python scripts/extract_mediapipe.py

# 4. Participant-based train / val / test split (fixed once, reused by every later stage)
python scripts/make_split.py

# 5. MobileNetV3 embeddings (optional fine-tuning uses TRAIN participants only)
python scripts/finetune_mobilenet.py      # optional
python scripts/extract_mobilenet.py

# 6. Feature engineering: normalisation, PCA, fusion (fitted on train participants only)
python scripts/engineer_features.py

# 7. Train
python scripts/train.py --model A
python scripts/train.py --model B

# 8. Evaluate & compare (add --lopo for leave-one-participant-out)
python scripts/evaluate.py --model A
python scripts/evaluate.py --model B
python scripts/compare_models.py

# 9. Real-time app with recommendations
python scripts/run_app.py --model A
```

## Posture classes

Defined in `configs/default.yaml` (edit there; everything else reads from it):

`upright`, `slouched`, `forward_head`, `lean_left`, `lean_right`, `lean_back`

## Avoiding data leakage

All splits are **participant-based** (`GroupShuffleSplit` / leave-one-participant-out). No participant ever appears in both train and test. Normalisation and PCA are **fitted on the training split only** and then applied to validation/test.

## Team

See [`docs/team_roles.md`](docs/team_roles.md) for ownership of each module and report section, and [`docs/workflow.md`](docs/workflow.md) for the branching / PR workflow.

## Shortcuts

```bash
make install    # deps + editable install
make test       # unit tests
make features   # index -> MediaPipe -> split -> MobileNet -> engineering
make train      # Model A and Model B
make compare    # evaluate both + comparison table/figures
make app        # real-time demo
```
