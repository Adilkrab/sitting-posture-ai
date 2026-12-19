# Sitting Posture AI

## Project Overview

This project classifies four sitting postures: good, side lean, slouching and slumping.

- **Model A:** 21 MediaPipe geometric features and a multilayer perceptron (MLP).
- **Model B:** MediaPipe features combined with PCA-reduced MobileNetV3 visual features and an MLP.

Both trained models are included. Model A is used in the BeAligned web application for live posture feedback. The submission also includes the original and augmented feature tables, recorded test videos, and evaluation results.

> **Private academic submission.** This ZIP contains webcam recordings and feature tables that may identify participants. Restrict access to authorized team members and assessors. Keep the recordings and participant tables out of public repositories.

## Live Web Application

BeAligned, the web-based posture feedback app, is hosted online. You don't need to install anything:

**https://dwarf-move-32878011.figma.site/**

Open the link in a current browser, select **Enable camera**, grant camera permission and sit facing the webcam. Select **End session** to stop. The app uses Model A for live feedback.

## How to Run

Extract the ZIP and open a terminal in the `sitting-posture-ai` folder. Do not move individual files out of their folders. No Git clone or access to the team's Drive is required for the workflows below.

### 1. Web application (recommended demonstration)

Install **Node.js 24 LTS**, then run:

```sh
cd web_app
npm ci
npm run dev -- --host 127.0.0.1
```

Open the local URL displayed in the terminal (normally http://localhost:8443). Select **Enable camera**, grant camera permission and sit facing the webcam. Select **End session** to stop. No Python environment or model training is required for the web application.

An internet connection is required to install dependencies and load the browser's MediaPipe runtime. Use a current browser with webcam access. Press Ctrl+C in the terminal to stop the server.

### 2. Python environment

To run the Python models, use **64-bit Python 3.11**. Open a new terminal in the extracted project root.

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
```

If activation is blocked, replace `python` in subsequent commands with `.\.venv\Scripts\python.exe`.

**macOS and Linux (Terminal)**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
```

Use native ARM64 Python on Apple Silicon. The requirements file selects compatible package versions automatically for Intel Macs. On Ubuntu, install `libgl1` and `libportaudio2` if the native-library imports fail. Python webcam commands need a desktop graphical environment.

### 3. Data preparation and feature engineering

```sh
python feature_engineering/preprocess.py
python feature_engineering/feature_engineering.py
python model_A/model_a.py train --check
python model_B/model_b.py train --check
```

The included feature tables and augmentation cache allow reconstruction of the training, validation and test inputs. Original participant photographs are not included; they are only needed to regenerate image-level feature extraction or augmentation.

**Optional Make shortcuts.** If GNU Make is installed, `make features` runs the first two commands above. It reads the bundled tables, including the 1,196 accepted training variants. No photographs are needed. The two `train --check` commands remain separate.

Only use `make augment IMAGES_ROOT="path/to/participant-folders"` with the original photos. It verifies them against an existing cache or builds variants when the cache is absent. The equivalent Python command is `python feature_engineering/preprocess.py --images-root "path/to/participant-folders" --augment`. Keep a backup of the supplied cache if you plan to rebuild it.

### 4. Evaluate the included trained models

```sh
python model_A/model_a.py evaluate
python model_B/model_b.py evaluate
```

The commands evaluate the released checkpoints and regenerate image evaluation results in `outputs/model_A/` and `outputs/model_B/`. Keep the original ZIP if you wish to preserve the published outputs.

To evaluate the four included session 2 videos without opening a webcam:

```sh
python model_B/predict_b.py videos data/interim/videos/manifest.csv --model A --session 2
python model_B/predict_b.py videos data/interim/videos/manifest.csv --model B --session 2
```

Each command saves a summary and four per-frame CSVs in the printed output folder. The first visual inference with Model B downloads the pretrained MobileNetV3 weights if they are not cached; internet access is required. The video evaluator preserves existing results by using a new timestamped folder. Processing speed and predictions can vary by device.

To verify and summarize the original packaged video results:

```sh
python scripts/video_summary.py
```

### 5. Live Python webcam prediction

Run either command separately and press **Q** to close the webcam.

```sh
python model_B/predict_b.py webcam --model A
python model_B/predict_b.py webcam --model B
```

To collect new recordings (optional), run these commands and use the camera with the participant's consent:

```sh
python model_B/make_test_videos.py record --label good --seconds 20
python model_B/make_test_videos.py record --label side_lean --seconds 20
python model_B/make_test_videos.py record --label slouching --seconds 20
python model_B/make_test_videos.py record --label slumping --seconds 20
```

Recordings and the updated manifest are saved in `data/interim/videos/`. Use a separate manifest for the desired clips if their take numbers differ.

### 6. Optional retraining

Complete Step 3 first. The following commands train new models without replacing the released checkpoints:

```sh
python model_A/model_a.py train
python model_A/model_a.py evaluate --bundle models/retrained/model_A
python model_B/model_b.py train
python model_B/model_b.py evaluate --bundle models/retrained/model_B
```

Use a different `--out` folder for a subsequent training run.

### 7. Automated verification (optional)

From the project root, with the Python environment activated:

```sh
python -m pip install --only-binary=:all: -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
python model_B/check_live_path.py
```

Run the last command after Step 3. To verify the web application, from its folder after installing npm dependencies:

```sh
cd web_app
npm test
npm exec -- tsc --noEmit
npm run build
```

For additional implementation details and advanced commands, see [Technical reference](docs/TECHNICAL_REFERENCE.md).
