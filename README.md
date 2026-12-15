# Sitting Posture AI

## Project Overview

This project classifies a seated person's upper-body posture as **good**, **side_lean**, **slouching** or **slumping**. The team compares a pose-only MLP with a second MLP that also sees image appearance. Both use the selected E4 configuration. **Start with Model A for the demo.** On the four session 2 clips, A achieved 98.21% smoothed accuracy at 26.97 FPS and B achieved 50.00% at 12.67 FPS. Performance varied across sessions. See the [recorded video results](#recorded-videos) alongside the [historical image results](#historical-images) when assessing generalization.

The checkpoints are included. For a webcam demonstration, complete [Environment Setup](#environment-setup) and go directly to [Live prediction](#live-prediction). No training, private photographs or experiment scripts are needed.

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

Each [Model A](models/model_A) or [Model B](models/model_B) bundle contains a Keras checkpoint, a fitted `transformer.joblib` and a JSON configuration with SHA-256 checksums. Load trusted bundles only. Model A never builds MobileNet. Model B converts OpenCV BGR to RGB, resizes to 224 × 224 and passes values in 0–255 to the backbone's built-in rescaling layer.

## Dataset and Preprocessing

The original participant split has **8 training, 2 validation and 2 historical test participants**. Of 972 indexed photographs, 961 have usable original pose features. The split is frozen before augmentation.

| Split | Original | Accepted variants | Total |
|---|---:|---:|---:|
| Training | 616 | 1,196 | 1,812 |
| Validation | 132 | 0 | 132 |
| Historical test | 213 | 0 | 213 |

- [MediaPipe preprocessing](mediapipe_group/mediapipe_preprocessing.py) retains the original landmark, visibility and geometry calculations. The ordered [GEOMETRIC list](feature_engineering/feature_engineering.py) selects shoulder width and center, face offsets and ratios, head and shoulder angles, neck lean, vertical span and pitch. The extracted landmark coordinates remain available to the overlay and crop checks.
- [Augmentation](feature_engineering/augmentation.py) attempts two deterministic variants per eligible training source. It uses horizontal flips with probability 0.5, brightness and contrast factors 0.8–1.2, zoom 0.9–1.1, translations up to 5% per axis and Gaussian noise with standard deviation up to 3 pixel levels. Source image ID, variant number and seed 42 determine each draw.
- The pipeline checks crop margins, exposure, contrast, blur, unchanged or duplicate variants, pose detection, landmark bounds, finite geometry and valid embeddings. Of 1,232 attempts, 30 failed the crop check, 3 failed image quality checks, 2 lacked a detected pose and 1 had a landmark outside the frame. Both feature extractors run on the transformed pixels.
- IDs, source relationships, participant assignments and split counts are checked before fitting. Training rows alone determine the geometric medians, both standardizers and B's PCA. The same fitted objects transform validation, test and live inputs. No expanded photographs enter these models.

## Environment Setup

Use **64-bit Python 3.11** and a full clone of `updated_modelA_B`. For a fresh checkout, run these PowerShell commands in a parent directory. If you already have this branch checked out, start at the virtual environment step in the repository root.

```powershell
git clone --branch updated_modelA_B https://github.com/Adilkrab/sitting-posture-ai.git
Set-Location sitting-posture-ai
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

If activation is disabled, substitute `.\.venv\Scripts\python.exe` for `python`. The verified runtime used Python 3.11.9, TensorFlow 2.19.1, Keras 3.10.0, MediaPipe 0.10.21 and scikit-learn 1.7.2. Use the pinned versions in [requirements.txt](requirements.txt) for the saved sklearn objects. B's first frame and a fresh augmentation run need access to Keras ImageNet weights unless cached. Use GUI-enabled OpenCV for the camera.

## How to Run

### 1. Dataset preprocessing

For image evaluation alone, recover the team's original metadata, split, eligible IDs and both untransformed feature tables. This reads the five existing CSVs from baseline commit `9889b3a` using local Git history. It leaves the checkout unchanged and stores private tables under ignored `data/processed/source/`. A shallow clone or ZIP without that commit requires the same five tables supplied privately by the team. See `TABLES` in [preprocess.py](feature_engineering/preprocess.py).

```powershell
python feature_engineering/preprocess.py
```

For a training rebuild, put the original participant folders directly under `data/raw/` or replace that path below with the Drive extraction root. Use the original folder containing all 961 eligible photographs. Path matching tolerates differences in capitalization and trailing spaces. It preserves original IDs and refuses ambiguous matches.

```powershell
python feature_engineering/preprocess.py --images-root data/raw --check
python feature_engineering/preprocess.py --images-root data/raw --augment
```

The original CSVs preserve the team's exact source measurements. Only augmented frames need new extraction. Allow several GB for the generated PNGs. A complete existing cache in `data/processed/augmentation/` is verified and reused. Keep a separate copy before rebuilding or replacing an incomplete cache. The published models do not read this cache.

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

These commands turn on the camera. Run them only to collect a new consented session. The original comparison needs no recording. The recorder uses the camera's reported FPS, appends numbered filenames to `data/interim/videos/manifest.csv` and allows early exit with Q.

```powershell
python model_B/make_test_videos.py record --label good --seconds 20
python model_B/make_test_videos.py record --label side_lean --seconds 20
python model_B/make_test_videos.py record --label slouching --seconds 20
python model_B/make_test_videos.py record --label slumping --seconds 20
```

### Offline video evaluation

Obtain the four `webcam_<label>_2.mp4` files and the private manifest from the team. Keep them together under `data/interim/videos/`. The CSV needs `video_path,label,condition`. A missing original absolute path falls back to the filename beside the manifest. Use `--session 2` to reproduce the published comparison. Omit that option to process the entire manifest.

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
| [A](outputs/model_A/evaluation_test.json) | 63.38% | 0.636 | 0.624 | 0.610 | 0.717 | 0.608 | 0.579 | 0.537 |
| [B](outputs/model_B/evaluation_test.json) | 42.72% | 0.576 | 0.463 | 0.418 | 0.440 | 0.444 | 0.429 | 0.360 |

[Model A training curves](outputs/model_A/training_curves.png) · [A confusion matrix](outputs/model_A/confusion_matrix_test.png) · [Model B training curves](outputs/model_B/training_curves.png) · [B confusion matrix](outputs/model_B/confusion_matrix_test.png)

### Recorded videos

**Session 2** uses only `webcam_good_2.mp4`, `webcam_side_lean_2.mp4`, `webcam_slouching_2.mp4` and `webcam_slumping_2.mp4`. Each clip contains 600 frames at 30 FPS. The published CSVs come from A's `run_20261216_000713` and B's `run_20261216_001027`. Both models detected a person in all 2,400 frames. Mean raw confidence was 74.40% for A and 85.83% for B.

Accuracy and pooled macro F1 use labelled detected frames. Flip rate measures consecutive label changes within each clip on detected frames, averaged across the four clips before rounding. FPS is 1,000 divided by mean total pipeline milliseconds. It excludes playback and display. A retains a zero MobileNet timing column to preserve the common schema.

| Model | Raw → smoothed accuracy | Raw → smoothed macro F1 | Raw → smoothed flip rate | ms/frame | FPS |
|---|---:|---:|---:|---:|---:|
| [A](outputs/model_A/video_eval/video_results.csv) | 98.21% → 98.21% | 0.9823 → 0.9823 | 0.25% → 0.25% | 37.07 | 26.97 |
| [B](outputs/model_B/video_eval/video_results.csv) | 50.04% → 50.00% | 0.3759 → 0.3750 | 0.08% → 0.00% | 78.96 | 12.67 |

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

## Project Structure

| Path | Purpose |
|---|---|
| `mediapipe_group/`, `posture_mobilenet.py` | Pose extraction, drawing and B's visual encoder |
| `feature_engineering/` | Source preparation, augmentation, split checks and transforms |
| `model_A/`, `model_B/` | Original MLPs, shared workflow, predictor, recording and parity checks |
| `models/model_A/`, `models/model_B/` | Released model, configuration and matching transformer |
| `outputs/model_A/`, `outputs/model_B/` | Anonymized image predictions, metrics, plots, training history and video CSVs |
| `scripts/`, `tests/`, `src/posture/` | Video summary, automated checks and retained team utilities |
| `data/raw/`, `data/interim/`, `data/processed/` | Private photographs, videos, manifests and generated tables, excluded from submission |

Run `python -m pytest -q` and `python -m ruff check .` from the repository root. The release tests use anonymous results, model artifacts and synthetic inputs. The live parity script additionally requires the prepared feature tables.

## Known Limitations

In session 2, B labelled every good and side lean frame as slouching after smoothing. Its zero flip rate therefore includes two consistently wrong clips. A correctly classified 2,357 of 2,400 frames, but adjacent frames are correlated and each posture was recorded only once in this session. High accuracy in one session does not establish generalization to unseen participants.

Held-out image accuracy was 62.96% and 63.81% for A across two people, versus 50.00% and 35.24% for B. The historical set was used in previous comparisons. More participants, varied camera positions and repeated recordings under different lighting conditions would help measure how reliably the models distinguish all four postures.

Timing varies with CPU load and includes feature extraction. The integrated webcam paths were checked with recorded frames and simulated Q input. Physical camera capture and recording were not tested during integration.
