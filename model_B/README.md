# Model B: MediaPipe + MobileNetV3 + MLP

| Deliverable | File(s) |
|---|---|
| Training code (tuning, training, evaluation) | `model_B/model_b.py` |
| Reusable prediction functions (frame, features, video, smoothing) | `model_B/predict_b.py` |
| Live-path check (real-time code = offline results) | `model_B/check_live_path.py` |
| Test-video builder + webcam recorder | `model_B/make_test_videos.py` |
| Video-based evaluation results | `outputs/model_B/video_eval/video_results.csv` (+ per-frame CSVs) |
| Pinned environment (MediaPipe + TF) | `model_B/requirements.txt` |
| Trained model + config | `models/model_B/model_B_mlp.keras`, `models/model_B/model_B_config.json` (`models/` is git-ignored: share via team drive or `git add -f`) |
| Tuning log | `outputs/model_B/tuning_results.csv`, `outputs/model_B/best_params.json` |
| Evaluation results | `outputs/model_B/evaluation_test.json`, `predictions_test.csv`, `confusion_matrix_test.png`, `training_curves.png` |

## 1. How to run it

Python 3.10–3.12. Training needs `tensorflow scikit-learn pandas numpy joblib matplotlib opencv-python`;
webcam/video/photo prediction also needs MediaPipe. Tested setup (macOS, Python 3.11):

```bash
uv venv -p 3.11 .venv && uv pip install -p .venv -r model_B/requirements.txt
```

```bash
python feature_engineering/feature_engineering.py   # once: creates the saved scaler/PCA (models/ is git-ignored)
python model_B/model_b.py all                        # tune (40 trials) -> train -> evaluate on test
python model_B/check_live_path.py                    # real-time path gives identical predictions
```

Single steps: `python model_B/model_b.py tune --trials 40`, `... train`, `... evaluate --split val`.

> On macOS, TensorFlow must be imported **before** scikit-learn, otherwise the process hangs
> (OpenMP clash). Both scripts already do this; keep that order if you import them in a notebook.

## 2. Method (for the report)

**Input.** Set B from feature engineering: 66 standardised MediaPipe features + 95 PCA components
(90 % variance) of the pretrained MobileNetV3-Small 576-d embedding = **161 features**.
Same image IDs and the same participant split as Set A
(train 8 people / 616 images, val 2 people / 132, test 2 people / 213).

**Classifier.** Fully-connected MLP (Keras): `GaussianNoise → [Dense → BatchNorm → ReLU → Dropout] × k → Softmax(4)`.

**Overfitting prevention.**
- dropout, L2 weight decay, Gaussian noise on the input features (acts as data augmentation)
- early stopping on validation loss (patience 25, best weights restored) + learning-rate halving on plateau
- balanced class weights (`good` is ~48 % of the data)
- hyper-parameters chosen on **unseen people**, not on the test set

**Hyper-parameter tuning.** Random search, 40 configurations over hidden layers, dropout, L2, learning rate,
input noise, batch norm and batch size. Each configuration is scored by **4-fold GroupKFold over the
8 train participants** (2 held-out people per fold), mean macro-F1. The scaler and PCA are **re-fitted inside
every fold** on that fold's training people, so the held-out people never leak into them.
The val participants (adilkhan, weiming) are used only for early stopping of the final model;
the test participants (qiyang, xinning) are used once, for the final numbers.

**Evaluation.**
- Image-based (test split): accuracy, macro / weighted precision, recall, F1, per-class report,
  confusion matrix, per-participant accuracy, good-vs-bad binary accuracy.
- Inference speed: MLP latency per frame; MobileNetV3 extractor latency (`check_live_path.py`);
  full pipeline incl. MediaPipe from `predict_b.evaluate_video`.
- Prediction stability (images): share of test predictions that stay the same when small Gaussian noise
  (σ = 0.05 / 0.1 / 0.2 in standardised units) is added to the features, like frame-to-frame jitter.
- Prediction stability (video): `evaluate_video` reports the flip rate (share of consecutive frames
  whose label changes) before and after temporal smoothing, plus accuracy if the clip has one known posture.

## 3. Results

Chosen by CV: **1 hidden layer of 256, dropout 0.4, L2 1e-4, lr 1e-3, no input noise, no batch norm, batch 32**
(CV macro-F1 0.647 ± 0.010; next best 0.590). 42.5 k parameters, 525 KB file.

| | accuracy | macro precision | macro recall | macro-F1 |
|---|---|---|---|---|
| Val (adilkhan, weiming; early stopping only) | 0.629 | | | 0.566 |
| **Test (qiyang, xinning; unseen)** | **0.521** | **0.531** | **0.506** | **0.472** |

Val macro-F1 over 5 random seeds: 0.566 / 0.572 / 0.637 / 0.572 / 0.594 → the seed alone moves the score by ~0.07.

Test per class:

| class | precision | recall | F1 | n |
|---|---|---|---|---|
| good | 0.68 | 0.57 | 0.62 | 92 |
| side_lean | 0.37 | 0.57 | 0.45 | 44 |
| slouching | 0.47 | 0.74 | 0.58 | 38 |
| slumping | 0.60 | **0.15** | 0.24 | 39 |

- Per participant accuracy: qiyang 0.565, xinning 0.476. Good-vs-bad (binary) accuracy: 0.695.
- Slumping is mostly predicted as good / side_lean / slouching: it is the weakest class.
- Speed: MLP 0.10 ms/frame; MobileNetV3-Small extractor ≈ 6 ms/frame; scaler + PCA + MLP ≈ 2.4 ms/frame
  (Mac CPU). Full pipeline incl. MediaPipe: ≈ 48 ms/frame, ≈ 20 FPS (see video-based testing).
- Stability under feature noise: 97.5 % (σ 0.05), 95.8 % (σ 0.1), 92.9 % (σ 0.2) of predictions unchanged.
- Real-time path check: feeding the raw MediaPipe + MobileNet values of all 213 test images through
  `predict_features()` gives the same labels as the offline evaluation (max probability difference 3.6e-7).

**Overfitting.** `training_curves.png`: validation loss is lowest at epoch 3 and then rises while training
accuracy approaches 100 %; early stopping restores the epoch-3 weights. The network memorises 616 images quickly,
so more participants would help more than a bigger network.

**Discussion points.** The test score (0.47) is well below CV (0.65) and val (0.57): with 8 training people,
the model partly learns who/where the photo was taken (MobileNet features capture background, clothing, camera),
which does not transfer to new people. This matches feature engineering's observation that Set B's
linear check was below Set A's. The final Model A vs Model B verdict belongs to the comparison step
(same splits, same image IDs).

### Video-based testing

**Test clips.** There are no recorded posture videos yet, so `make_test_videos.py` builds webcam-like clips
(720×480, 15 FPS) from Adilkhan's 100 labelled photos. Adilkhan is a val participant, so these photos were
never used to fit the weights, but they did decide when early stopping happened. Each photo is held for 1 s while
the frame drifts and zooms slightly, brightness flickers and sensor noise is added. There are two conditions:
**normal** and **low light** (55 % brightness, blur, more noise). For each condition there is one clip per posture plus a
**mixed** clip that changes posture every 4 s (12 segments) to measure how fast the label reacts.
Every frame goes through the full live pipeline: MediaPipe tracking mode → MobileNetV3 → scaler/PCA → MLP,
then EMA smoothing (α = 0.3).

| clip | frames | acc raw | acc smoothed | flip rate raw | flip rate smoothed |
|---|---|---|---|---|---|
| normal / good | 750 | 0.729 | 0.741 | 0.072 | 0.032 |
| normal / side_lean | 285 | 0.375 | 0.390 | 0.155 | 0.056 |
| normal / slouching | 255 | 0.902 | 0.933 | 0.067 | 0.028 |
| normal / slumping | 210 | 0.824 | 0.848 | 0.038 | 0.029 |
| normal / mixed | 720 | 0.704 | 0.707 | 0.085 | 0.029 |
| low light / good | 750 | 0.832 | 0.859 | 0.075 | 0.021 |
| low light / side_lean | 285 | 0.095 | **0.060** | 0.120 | 0.046 |
| low light / slouching | 255 | 0.788 | 0.855 | 0.114 | 0.035 |
| low light / slumping | 210 | 1.000 | 1.000 | 0.000 | 0.000 |
| low light / mixed | 720 | 0.676 | 0.656 | 0.052 | 0.018 |

- **Overall:** frame accuracy on the single-posture clips is 0.72 (normal) and 0.73 (low light). The same photos
  as still images give 0.73, so the video pipeline agrees with the image-based results.
  Person detection worked on 100 % of frames.
- **Stability:** smoothing cuts label flips by about 2–3× (e.g. 8.5 % → 2.9 % of consecutive frames on the mixed clip)
  and adds about 1–2 % accuracy on single-posture clips.
- **Reaction:** on the mixed clips the smoothed label reaches the new posture in 6 of 9 changes, with a median of about 0.1 s.
  In the other changes the model never predicts that posture correctly, which is a model problem, not a smoothing one.
- **Robustness:** low light pushes predictions toward **slumping**. 91 % of low-light side-lean frames become
  slumping (49 % in normal light), so low-light slumping's 100 % is a bias, not robustness.
  The weakest class on video is **side_lean**, mostly confused with slumping.
- **Speed (Mac CPU, per frame):** MediaPipe ≈ 22 ms, MobileNetV3 ≈ 19 ms, scaler + PCA + MLP ≈ 8 ms,
  total ≈ 48 ms → **≈ 20 FPS** for the whole Model B pipeline. MobileNet is about 40 % of the cost, which is
  Model B's extra price compared with Model A.

**Limitations.** These are synthetic clips of one person: the camera motion is simulated and the posture never
moves between photos. Real webcam clips from several people (especially test participants) are needed for final
numbers. To record and evaluate them:
`python model_B/make_test_videos.py record --label slouching --seconds 20` (adds the clip to the manifest), then
`python model_B/predict_b.py videos data/interim/videos/manifest.csv`.

## 4. How teammates use it

```python
import sys; sys.path.insert(0, "model_B")
import predict_b                                  # imports TensorFlow first

predictor = predict_b.ModelBPredictor()           # MLP + scaler/PCA + MediaPipe + MobileNetV3
smoother  = predict_b.TemporalSmoother(alpha=0.3) # EMA over class probabilities

r = predictor.predict_frame(frame_bgr)            # dict: person_found, label, confidence, probs, timings_ms, pose_landmarks
if r["person_found"]:
    label, probs = smoother.update(r["probs"])
else:
    smoother.missed()                             # resets after 15 frames without a person
```

- **Real-time app (Jesse):** the above, per frame. `r["pose_landmarks"]` can be drawn with
  `mediapipe_preprocessing.draw_pose_overlay`. `python model_B/predict_b.py webcam` is a minimal demo.
- **Video-based testing:** `predict_b.evaluate_video("clip.mp4", true_label="slouching")`, or for many clips
  `python model_B/predict_b.py videos manifest.csv` (columns `video_path,label`) → `outputs/model_B/video_eval/`.
- **Model comparison (Weiming):** `outputs/model_B/predictions_test.csv` has one row per test `image_id`
  (true, predicted, class probabilities), the same IDs as Set A. `evaluation_test.json` has all metrics.
  `python model_B/model_b.py all --set A` trains the **identical** MLP recipe on Set A, if a like-for-like
  baseline is needed.
- **MobileNet extractor:** if `models/mnv3_pretrained_extractor.keras` is not present, the predictor rebuilds
  the frozen ImageNet MobileNetV3-Small (no training was involved, so it is identical).
