# Technical reference (detailed implementation and historical results)

## Project Overview

This project classifies a seated person's upper-body posture as **good**, **side_lean**, **slouching** or **slumping**. The team compares a pose-only MLP with a second MLP that also sees image appearance. Both use the selected E4 configuration. **Start with Model A for the demo.** On the four session 2 clips, A achieved 98.21% smoothed accuracy at 26.97 FPS and B achieved 50.00% at 12.67 FPS. Performance varied across sessions. See the [recorded video results](#recorded-videos) alongside the [historical image results](#historical-images) when assessing generalization.

The checkpoints are included. For a webcam demonstration, complete [Environment Setup](#environment-setup) and go directly to [Live prediction](#live-prediction). No training, private photographs or experiment scripts are needed.

## Submission ZIP — start here

This private merged submission is based on the released `updated_modelA_B` snapshot. It combines the original source feature tables (baseline commit `9889b3a`) with the final Model A and B bundles and the BeAligned browser application in [web_app/](../web_app/). The released checkpoints, transformers and evaluation files have not been changed.

### Run the web application (Model A)

Install Node.js 24 LTS (tested: 24.24.0). From the extracted project root, use these commands on Windows PowerShell, macOS Terminal or Linux:

```sh
cd web_app
npm ci
npm run dev -- --host 127.0.0.1
```

Open the local address printed by Vite (normally http://localhost:8443). Enable the camera and grant permission. The web application uses the exported 21-feature Model A directly in the browser; no Python server, private training data or Model B is needed. It provides class-specific feedback. An internet connection is needed for the pinned MediaPipe Pose browser runtime. View example displays illustrative, canned feedback only.

To test and build the frontend, run `npm test`, `npm exec -- tsc --noEmit` and `npm run build` from `web_app/`. The browser now uses the **same exponential moving average (EMA)** as Python: each new probability vector receives weight 0.3, the preceding smoothed vector receives weight 0.7, and the predicted class is the maximum smoothed probability. Both reset their history after 15 missed detections. The app hides feedback immediately when no valid posture is visible, and starts new EMA state for every camera session.

The browser uses its own MediaPipe runtime and approximately 200 ms polling plus processing time. Even with matching EMA logic and classifier weights, landmark values, sampling frequency and effective response time can differ. The published 98.21% accuracy, flip rate and FPS were measured using the Python recorded-video evaluation, not the browser application.

Camera failure handling: on a frozen feed (5 seconds without a new decoded frame), analyser loading timeout, inference timeout, disconnect or camera error, the app stops processing, releases the camera and returns to setup with an actionable message. Older browsers without decoded-frame callbacks use video time as a fallback. Enable the camera again to retry. A compatible browser, camera permission, localhost or HTTPS and access to the pinned MediaPipe CDN are required. The CDN dependency is intentionally unchanged.

### Run the Python pipeline from this ZIP

Skip the Git clone command below; use the extracted project root. Install the root Python 3.11 requirements and then run:
```powershell
python feature_engineering/preprocess.py
python model_A/model_a.py evaluate
python model_B/model_b.py evaluate
python scripts/video_summary.py
```
The five original feature/metadata CSVs are included in `data/processed/source/`, so preprocessing and held-out image evaluation do not require Git history. Image evaluation rewrites the corresponding output files; use a separate copy if preserving the original evaluated artifacts is important.

The verified E4 augmentation feature cache is included in `data/processed/augmentation/`. Rebuild all training, validation and test feature tables with `python feature_engineering/feature_engineering.py`; run the two `train --check` commands before optional retraining. No original photographs or augmented PNG files are required for feature-only reconstruction. The cache contains 1,232 attempts from 616 training originals, of which 1,196 were accepted and 36 rejected. The rebuilt transforms match the released bundles to numerical precision. Raw photographs and augmented PNGs are not bundled. The four original session 2 MP4 recordings and their manifest are included in `data/interim/videos/` for independent video evaluation. The original cleaning evidence remains in `data/processed/source_evidence/`. These tables contain identifying paths; keep this combined submission private.

See [the merge audit and missing-file checklist](../docs/MERGE_AUDIT.md). The two duplicate Python training modules supplied with the web application are preserved unchanged in [docs/archive/model_a_training/](../docs/archive/model_a_training/), not alternative active training commands. Use the primary root training modules.

## Model Architecture

| Component | Model A | Model B |
|---|---|---|
| MediaPipe Pose | 21 standardized geometric inputs | Same 21 inputs |
| Image features | None | Frozen ImageNet MobileNetV3-Small, 576 pooled values |
| Visual transform | None | Standardization, then PCA retaining 90.075% of training variance |
| MLP input width | 21 | 155 (21 + 134) |
| ReLU hidden layer | 64 units | 256 units |
| Input noise / dropout / L2 | 0.1 / 0.3 / 0.003 | 0 / 0.4 / 0.0001 |
| Trainable parameters | 1,668 | 40,964 |
| Restored epoch / last epoch | 3 / 28 | 1 / 26 |

Both MLPs use four softmax outputs in the class order above, Adam at 0.001, batch size 32, balanced training weights, no batch normalization and seed 42. Training restores minimum validation loss, halves the learning rate after 10 stagnant epochs and stops after 25, with a 300-epoch limit.

Each [Model A](../models/model_A) or [Model B](../models/model_B) bundle contains a Keras checkpoint, a fitted `transformer.joblib` and a JSON configuration with SHA-256 checksums. Load trusted bundles only. Model A never builds MobileNet. Model B converts OpenCV BGR to RGB, resizes to 224 × 224 and passes values in 0–255 to the backbone's built-in rescaling layer.

## Dataset and Preprocessing

The original participant split has **8 training, 2 validation and 2 historical test participants**. Of 972 indexed photographs, 961 have usable original pose features. The split is frozen before augmentation.

| Split | Original | Accepted variants | Total |
|---|---:|---:|---:|
| Training | 616 | 1,196 | 1,812 |
| Validation | 132 | 0 | 132 |
| Historical test | 213 | 0 | 213 |

- [MediaPipe preprocessing](../mediapipe_group/mediapipe_preprocessing.py) retains the original landmark, visibility and geometry calculations. The ordered [GEOMETRIC list](../feature_engineering/feature_engineering.py) selects shoulder width and center, face offsets and ratios, head and shoulder angles, neck lean, vertical span and pitch. The extracted landmark coordinates remain available to the overlay and crop checks.
- [Augmentation](../feature_engineering/augmentation.py) attempts two deterministic variants per eligible training source. It uses horizontal flips with probability 0.5, brightness and contrast factors 0.8–1.2, zoom 0.9–1.1, translations up to 5% per axis and Gaussian noise with standard deviation up to 3 pixel levels. Source image ID, variant number and seed 42 determine each draw.
- The pipeline checks crop margins, exposure, contrast, blur, unchanged or duplicate variants, pose detection, landmark bounds, finite geometry and valid embeddings. Of 1,232 attempts, 30 failed the crop check, 3 failed image quality checks, 2 lacked a detected pose and 1 had a landmark outside the frame. Both feature extractors run on the transformed pixels.
- IDs, source relationships, participant assignments and split counts are checked before fitting. Training rows alone determine the geometric medians, both standardizers and B's PCA. The same fitted objects transform validation, test and live inputs. No expanded photographs enter these models.

## Environment Setup

Use **64-bit Python 3.11**. Extract the submission ZIP and work in its project root. If using a Git checkout instead, clone the `updated_modelA_B` branch and obtain the private input files separately. Do not copy another computer's virtual environment.

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
```

If PowerShell disables activation, use `.\.venv\Scripts\python.exe` instead of `python`.

**macOS or Linux (Terminal)**

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
```

On Apple Silicon, use a native ARM64 Python installation, not an Intel/Rosetta Python. On Ubuntu, install system OpenCV/audio libraries if missing (`sudo apt-get install libgl1 libportaudio2`). Use a GUI-enabled environment for the Python webcam interface.

| Environment | TensorFlow / JAX | Verification |
|---|---|---|
| Windows x64 | 2.19.1 / 0.7.1 | Previously run on Windows; updated dependency resolution checked |
| Linux x64 | 2.19.1 / 0.7.1 | Clean Python 3.11 installation and automated tests passed |
| macOS ARM64 | 2.19.1 / 0.7.1 | Compatible binary dependency resolution checked; CI configured |
| macOS Intel | 2.16.2 / 0.4.28 | Compatible binary dependency resolution checked; CI configured; actual Mac runtime not yet verified |

The main runtime requirements preserve the released Keras 3.10.0, scikit-learn 1.7.2, NumPy 1.26.4 and MediaPipe 0.10.21 pins. Intel macOS uses a conditional TensorFlow/JAX/JAXlib combination because newer TensorFlow and JAXlib wheels do not support that architecture; the older TensorFlow also requires older compatible ML-dtypes dependencies. Do not override model/scaler package versions casually. Successful dependency resolution does not establish correct inference on an untested operating system.

For tests and lint, install `python -m pip install --only-binary=:all: -r requirements-dev.txt`, which includes the runtime file. The optional web Python analyser/exporter references the shared root requirements; the browser itself needs Node.js 24, not Python. B's first frame and image-level augmentation require access to Keras ImageNet weights unless already cached.

## How to Run

### 1. Dataset preprocessing

For image evaluation alone, recover the team's original metadata, split, eligible IDs and both untransformed feature tables. This reads the five existing CSVs from baseline commit `9889b3a` using local Git history. It leaves the checkout unchanged and stores private tables under ignored `data/processed/source/`. A shallow clone or ZIP without that commit requires the same five tables supplied privately by the team. This private merged submission already includes all five tables under `data/processed/source/`; no Git access is required. See `TABLES` in [preprocess.py](../feature_engineering/preprocess.py).

```powershell
python feature_engineering/preprocess.py
```

To regenerate or verify augmentation against the original photographs (optional; not necessary with the included cache), put the original participant folders directly under `data/raw/` or replace that path below with the Drive extraction root. Use the original folder containing all 961 eligible photographs. Path matching tolerates differences in capitalization and trailing spaces. It preserves original IDs and refuses ambiguous matches.

```powershell
python feature_engineering/preprocess.py --images-root data/raw --check
python feature_engineering/preprocess.py --images-root data/raw --augment
```

The original CSVs preserve the team's exact source measurements. The included augmentation feature cache permits proceeding directly to step 2 without raw images. For an image-level rebuild, only augmented frames need new extraction. Allow several GB for the generated PNGs. A complete existing cache in `data/processed/augmentation/` is verified and reused. Keep a separate copy before rebuilding or replacing an incomplete cache. The published models do not read this cache.

### 2. Feature engineering

```powershell
python feature_engineering/feature_engineering.py
```

This writes private A/B train, validation and test tables and fitted training transforms to `data/processed/features/`. It does not replace the released transformers.

### 3–4. Training and image evaluation

To evaluate the **included** checkpoints after step 1, run the following commands. Each loads its matching bundle and scores the 213 original held-out images. The outputs contain class labels and probabilities without participant names or filenames.

```powershell
python model_A/model_a.py evaluate
python model_B/model_b.py evaluate
```

After step 2, check inputs and compare precomputed test rows with the live feature interface.

```powershell
python model_A/model_a.py train --check
python model_B/model_b.py train --check
python model_B/check_live_path.py
```

Optional training from scratch uses the released settings. Each training command requires a fresh output directory. Use `--out` to choose another directory for a subsequent run. The evaluations below write into the new bundles.

```powershell
python model_A/model_a.py train
python model_A/model_a.py evaluate --bundle models/retrained/model_A
python model_B/model_b.py train
python model_B/model_b.py evaluate --bundle models/retrained/model_B
```

### Live prediction

Run one command at a time. Press **Q** in the window to exit. Use `--camera 1` for a second camera. Both display the skeleton, class, confidence and pipeline FPS. Exponential smoothing gives the current probability vector a weight of 0.3 by default. Use `--alpha 1` for raw predictions. The state resets after 15 missed frames.

```powershell
python model_B/predict_b.py webcam --model A
python model_B/predict_b.py webcam --model B
```

### Recording four 20-second clips

These commands turn on the camera. Run them only to collect a new consented session. The original comparison needs no recording. The recorder uses the camera's reported FPS, appends numbered filenames to `data/interim/videos/manifest.csv` and allows early exit with Q. It validates inputs and releases camera, writer and window resources on failure; the manifest is updated atomically after a successful recording.

```powershell
python model_B/make_test_videos.py record --label good --seconds 20
python model_B/make_test_videos.py record --label side_lean --seconds 20
python model_B/make_test_videos.py record --label slouching --seconds 20
python model_B/make_test_videos.py record --label slumping --seconds 20
```

### Offline video evaluation

The private submission ZIP includes the four original `webcam_<label>_2.mp4` files and their manifest under `data/interim/videos/`. If using a checkout without the private files, obtain them from the team and keep them together in that folder. The CSV uses `video_path,label,condition`. A missing original absolute path falls back to the filename beside the manifest. The evaluator validates selected clip names, labels and file availability before model inference. Use `--session 2` to reproduce the published comparison. Omit that option to process the entire manifest.

```powershell
python model_B/predict_b.py videos data/interim/videos/manifest.csv --model A --session 2
python model_B/predict_b.py videos data/interim/videos/manifest.csv --model B --session 2
python scripts/video_summary.py
```

Each evaluator produces one `*_frames.csv` per clip and `video_results.csv`. Existing result folders are protected by writing reruns into a timestamped subfolder. Use `--out` for a different destination. The summary script verifies and summarizes the published session at the top level of each `video_eval/` folder. No camera is opened during evaluation.

### Recordings with different session numbers

When one posture has been recorded more times than the others, select the exact files in a separate manifest. This example uses takes 4, 3, 3 and 3. Edit the filenames to match your clips. Keep the MP4 files beside the CSV. The commands preserve both the original manifest and any existing `manifest_new.csv`. To select different takes later, change the new manifest filename or edit its four rows.

```powershell
$videos = "data/interim/videos"
$manifest = Join-Path $videos "manifest_new.csv"
if (-not (Test-Path -LiteralPath $manifest)) {
    @(
        "video_path,label,condition"
        "webcam_good_4.mp4,good,webcam"
        "webcam_side_lean_3.mp4,side_lean,webcam"
        "webcam_slouching_3.mp4,slouching,webcam"
        "webcam_slumping_3.mp4,slumping,webcam"
    ) | Set-Content -LiteralPath $manifest -Encoding utf8
}
Import-Csv -LiteralPath $manifest | ForEach-Object {
    Get-Item -LiteralPath (Join-Path $videos $_.video_path) -ErrorAction Stop
}
python model_B/predict_b.py videos $manifest --model A --out outputs/model_A/video_eval/new_session
python model_B/predict_b.py videos $manifest --model B --out outputs/model_B/video_eval/new_session
```

Omit `--session` here so the evaluator follows the four manifest rows directly. Use the same manifest for both models. Additional sessions stay local and are excluded from the published comparison.

### Find the generated results

The evaluator prints the exact destination at startup. For each model, `evaluation_test.json` contains the image metrics and per-class report. `predictions_test.csv` contains image probabilities. `confusion_matrix_test.csv` has true classes in rows and predicted classes in columns. Each video folder contains `video_results.csv` and one `*_frames.csv` per input clip. These commands list every result directory and display the most recent video summary for each model, including timestamped reruns.

```powershell
foreach ($model in "model_A","model_B") {
    $folder = Join-Path "outputs" $model
    Get-ChildItem -LiteralPath $folder -File -Recurse | Select-Object FullName
    $latest = Get-ChildItem -LiteralPath "$folder/video_eval" -Filter video_results.csv -Recurse |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $latest.FullName
    Import-Csv -LiteralPath $latest.FullName | Format-Table clip,accuracy_raw,accuracy_smoothed,detection_rate,flip_rate_raw,flip_rate_smoothed,ms_total,pipeline_fps
}
```

## Final Results

### Historical images

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Good F1 | Side lean F1 | Slouching F1 | Slumping F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [A](../outputs/model_A/evaluation_test.json) | 63.38% | 0.636 | 0.624 | 0.610 | 0.717 | 0.608 | 0.579 | 0.537 |
| [B](../outputs/model_B/evaluation_test.json) | 42.72% | 0.576 | 0.463 | 0.418 | 0.440 | 0.444 | 0.429 | 0.360 |

[Model A training curves](../outputs/model_A/training_curves.png) · [A confusion matrix](../outputs/model_A/confusion_matrix_test.png) · [Model B training curves](../outputs/model_B/training_curves.png) · [B confusion matrix](../outputs/model_B/confusion_matrix_test.png)

### Recorded videos

**Session 2** uses only `webcam_good_2.mp4`, `webcam_side_lean_2.mp4`, `webcam_slouching_2.mp4` and `webcam_slumping_2.mp4`. Each clip contains 600 frames at 30 FPS. The published CSVs come from A's `run_20261216_000713` and B's `run_20261216_001027`. Both models detected a person in all 2,400 frames. Mean raw confidence was 74.40% for A and 85.83% for B.

Accuracy and pooled macro F1 use labelled detected frames. Flip rate measures consecutive label changes within each clip on detected frames, averaged across the four clips before rounding. FPS is 1,000 divided by mean total pipeline milliseconds. It excludes playback and display. A retains a zero MobileNet timing column to preserve the common schema.

| Model | Raw → smoothed accuracy | Raw → smoothed macro F1 | Raw → smoothed flip rate | ms/frame | FPS |
|---|---:|---:|---:|---:|---:|
| [A](../outputs/model_A/video_eval/video_results.csv) | 98.21% → 98.21% | 0.9823 → 0.9823 | 0.25% → 0.25% | 37.07 | 26.97 |
| [B](../outputs/model_B/video_eval/video_results.csv) | 50.04% → 50.00% | 0.3759 → 0.3750 | 0.08% → 0.00% | 78.96 | 12.67 |

| Smoothed accuracy | Good | Side lean | Slouching | Slumping |
|---|---:|---:|---:|---:|
| A | 100.00% | 96.67% | 97.17% | 99.00% |
| B | 0.00% | 0.00% | 100.00% | 100.00% |

**Session comparison.** With the same E4 models, smoothed accuracy rose from 63.25% to 98.21% for A and from 27.75% to 50.00% for B between the previous session and session 2. Slumping recognition rose from 5.67% to 99.00% for A and from 0.00% to 100.00% for B. B's good and side lean scores fell to zero. Differences between recording conditions can affect performance, and these clips alone cannot isolate the cause.

## Changes from Original Implementation

Baseline comparison against [model_A at 9889b3a](https://github.com/Adilkrab/sitting-posture-ai/tree/9889b3af8c393912be13936e5d57454c9a66def2).

| Component | Original implementation | Updated implementation | Files modified | Reason for modification |
|---|---|---|---|---|
| MediaPipe preprocessing | Upper-body landmarks, visibility checks, geometry and overlay with Drive-specific defaults | Same extraction and overlay, project-relative paths and eligible-ID checks | `mediapipe_group/mediapipe_preprocessing.py`, `feature_engineering/preprocess.py` | Preserve source measurements and remove local paths |
| MobileNetV3 preprocessing | Pretrained and fine-tuned alternatives | Same frozen Small backbone, resizing, RGB conversion and pooling for B, unused fine-tuning path retired | `posture_mobilenet.py` | Match the 576-dimensional pretrained features |
| Feature engineering | 66 pose inputs, comparison of visual variants, 161 fused inputs in B | Fixed ordered 21 geometry columns, same training median/scaling method, refitted visual PCA with 134 components | `feature_engineering/feature_engineering.py` | Match both released bundles and isolate held-out people |
| Data augmentation | No shared, checked training variants in the released MLP tables | Two seeded attempts per training image, crop and quality filters, paired extraction and source checks | `feature_engineering/augmentation.py`, `preprocess.py` | Increase training variety without mixing people across splits |
| Model A | Pose MLP with tuning and training | Same MLP builder and balanced fit, 21 inputs, fixed parameters, paired checkpoint and evaluation | `model_A/model_a.py`, `model_B/workflow.py`, `models/model_A/` | Reproduce the selected compact classifier |
| Model B | Fused MLP with tuning, evaluation and plots | Same MLP builder, fitting callbacks, metrics and plotting, 155 inputs, paired E4 bundle | `model_B/model_b.py`, `workflow.py`, `models/model_B/` | Use the selected fusion setup consistently |
| Webcam prediction | Model B camera loop, overlay, EMA and quit handling | Same loop for either model, validated bundle hashes and class/feature order, A skips MobileNet | `model_B/predict_b.py`, `check_live_path.py` | Share inference without duplicate demos |
| Recording and evaluation | 20-second recorder, manifest, per-frame timing, accuracy and flip-rate calculations | Same recording and scoring definitions, safer numbering, optional session selection and separate model outputs | `model_B/make_test_videos.py`, `predict_b.py`, `scripts/video_summary.py` | Compare identical recordings and protect existing results |

**Why this configuration?** On Model A, reducing 66 pose inputs to 21 raised validation macro F1 from 0.588 to 0.628. Adding training augmentation raised it to 0.667. The historical F1 change from geometry alone to geometry plus augmentation was small (0.6099 to 0.6103). The original full-feature augmented A scored 0.641 on that historical set. The team selected a compact, common geometry representation for the comparison. E4 is not the highest historical score across all variants.

E9 used 21,956 trainable parameters against E4 A's 1,668. Its matched fixed-schedule CV macro F1 rose from 0.639 to 0.646, but five-seed validation F1 fell from 0.677 to 0.671 and historical F1 fell to 0.564. E4 B likewise carries a trade-off. Its historical F1 of 0.418 was below the original full-feature B control's 0.472. No experiment runner is required for this release.

## Code organization and verification

The Model A and Model B command files keep the original entry points and choose the layer naming conventions for their respective networks. Both use `posture_mlp.py` for building dense layers, setting seeds, balancing classes and fitting with early stopping. The released JSON configurations still supply the training parameters. `model_B/workflow.py` handles input tables, artifact writing and evaluation.

`PosturePredictor` is the shared inference class. The former name `ModelBPredictor` remains an alias for existing callers. Selecting A bypasses the visual extractor.

The Python and web tests share `tests/fixtures/pose_reference.json`. Three synthetic poses exercise different frame aspect ratios and lateral offsets. Each test compares the 21 raw geometric measurements and four probability values with a common reference. The Python tests also compare both reconstructed networks with their saved counterparts using identical weights and synthetic inputs. These checks do not test camera hardware or the accuracy of landmark detection.

The Makefile separates cached preparation (`make features`) from optional photo verification or generation (`make augment`). The [README](../README.md) lists the equivalent Python commands. The merge audit records the earlier integration and is retained as historical documentation.

## Project Structure

| Path | Purpose |
|---|---|
| `mediapipe_group/`, `posture_mobilenet.py` | Pose extraction, drawing and B's visual encoder |
| `feature_engineering/` | Source preparation, augmentation, split checks and transforms |
| `model_A/`, `model_B/` | Original MLPs, shared workflow, predictor, recording and parity checks |
| `models/model_A/`, `models/model_B/` | Released model, configuration and matching transformer |
| `outputs/model_A/`, `outputs/model_B/` | Anonymized image predictions, metrics, plots, training history and video CSVs |
| `scripts/`, `tests/`, `src/posture/` | Video summary, automated checks and retained team utilities |
| `docs/archive/model_a_training/` | Unmodified historical training copies; not active application modules |
| `web_app/` | BeAligned browser interface; geometric extraction, exported Model A inference, shared EMA algorithm, camera lifecycle and class-specific feedback |
| `data/raw/`, `data/interim/`, `data/processed/` | Private original session 2 videos and manifest, source tables, E4 augmentation feature cache and cleaning evidence; raw photos and augmented PNGs are not bundled |

After installing `requirements-dev.txt`, run `python -m pytest -q` and `python -m ruff check .` from the repository root. Run `npm test` in `web_app/` for browser logic tests. The shared EMA fixture is tested in both Python and JavaScript. The release tests use anonymous results, model artifacts and synthetic inputs. Required geometric feature columns must exist without duplicates before fitting or transformation; median imputation remains available for missing individual values. Video tests cover malformed manifests, missing clips, failing camera/writer operations and cleanup. CI is configured for Windows x64, Linux x64, Apple Silicon macOS and Intel macOS. It installs binary wheels, checks dependencies, imports MediaPipe/OpenCV, runs Python lint/tests/released-model inference and web-analyser verification; the web jobs install the lockfile, run the EMA and camera lifecycle tests, type-check and build. These remote jobs run after the branch is pushed; no remote pass is claimed here. The live parity script additionally requires the prepared feature tables.

## Known Limitations

In session 2, B labelled every good and side lean frame as slouching after smoothing. Its zero flip rate therefore includes two consistently wrong clips. A correctly classified 2,357 of 2,400 frames, but adjacent frames are correlated and each posture was recorded only once in this session. High accuracy in one session does not establish generalization to unseen participants.

Held-out image accuracy was 62.96% and 63.81% for A across two people, versus 50.00% and 35.24% for B. The historical set was used in previous comparisons. More participants, varied camera positions and repeated recordings under different lighting conditions would help measure how reliably the models distinguish all four postures.

Timing varies with CPU load and includes feature extraction. The integrated webcam paths were checked with recorded frames and simulated Q input. The supplied session 2 videos were decoded in full (600 frames each); both released models were smoke-tested on ten frames from each recording. The full published video metrics were preserved rather than recalculated. Physical camera capture and recording were not tested during integration.
