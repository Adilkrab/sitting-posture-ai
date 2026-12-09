# Feature Engineering

It takes the two feature files the preprocessing team made and produces:

| Deliverable | File(s) |
|---|---|
| Processed datasets: **Set A** (Model A, MediaPipe only) | `outputs/feature_engineering/set_A_{train,val,test}.csv` |
| Processed datasets: **Set B** (Model B, MediaPipe + MobileNetV3) | `outputs/feature_engineering/set_B_{train,val,test}.csv` |
| Split records | `outputs/feature_engineering/split_record.csv`, `split_participants.csv` |
| Saved scaler + PCA (fitted transformations) | `models/feature_engineering/set_A_transformer.joblib`, `set_B_transformer.joblib` |
| Reusable transformation functions | `feature_engineering/feature_engineering.py` |
| PCA-vs-fine-tuning comparison (for the report) | `outputs/feature_engineering/set_B_variant_comparison.csv`, `figures/*.png` |
| Summary of everything | `outputs/feature_engineering/feature_engineering_summary.json` |

---

## 1. How to run it

You need Python 3.10–3.12 with `numpy pandas scikit-learn joblib matplotlib`
(MediaPipe and TensorFlow are **not** needed to run this step: it reads your teammates' CSVs).

```powershell
cd "C:\Users\B2C\Downloads\bad posture\areesha classified\LAB"
py -3.11 -m pip install numpy pandas scikit-learn joblib matplotlib
py -3.11 feature_engineering\feature_engineering.py
```

Expected output:

```
961 images
  train: areesha, cynjyie, jesse, junpei, karwai, kevin, moaaz, yisha
  val  : adilkhan, weiming
  test : qiyang, xinning
Set A: 66 features, val acc 0.6439, val F1 0.6191
Set B PCA 80% var (pretrained 576-d)    : 114 features, val acc 0.5076, val F1 0.503
Set B PCA 90% var (pretrained 576-d)    : 161 features, val acc 0.6136, val F1 0.5512
Set B PCA 95% var (pretrained 576-d)    : 217 features, val acc 0.5985, val F1 0.5389
Set B Fine-tuned 128-d (no PCA)         : 194 features, val acc 0.5833, val F1 0.5111
Set B chosen: PCA 90% var (pretrained 576-d)
```

### How the code is organised
| Function | What it does |
|---|---|
| `load_data()` | Reads the 4 input files, keeps images both methods have, checks labels match and no participant is in two splits |
| `fit_mediapipe()` / `apply_mediapipe()` | Picks columns, fills missing values with train medians, fits/applies the StandardScaler |
| `fit_mobilenet()` / `apply_mobilenet()` | StandardScaler (+ PCA if a variance % is given) for the MobileNet features |
| `build_set()` | Fits on the train rows, applies to all rows. Set A = MediaPipe only; Set B = MediaPipe + MobileNet joined side by side |
| `val_score()` | Quick logistic-regression check on val, used to choose the Set B option |
| `main()` | Runs everything and saves the files |
| `load_set()`, `transform_live()` | Helpers for teammates (see section 3) |

Re-run it whenever the preprocessing team updates `mediapipe_features.csv`, the MobileNet feature files or `split.csv`.

Input files it reads (must exist):
- `mediapipe_group/outputs/mediapipe_features.csv`
- `outputs/mobilenet_pretrained_features.csv`
- `outputs/mobilenet_finetuned_features.csv`
- `outputs/split.csv`

---

## 2. What it does, step by step (for report section)

### Step 1: Participant-based split, done **before** any fitting
- We reuse the split in `outputs/split.csv`: **8 train / 2 val / 2 test participants**.
  No participant appears in two splits (the code checks this and stops if it's broken).
- Why reuse it instead of making a new one: the fine-tuned MobileNetV3 was trained on exactly these train participants.
  A new random split would put people the fine-tuned network has already seen into val/test, which is data leakage.
- `make_participant_split()` (GroupShuffleSplit) is also provided in case the team re-collects data,
  but then the MobileNet fine-tuning must be re-run on the new train split.
- Only images that **both** methods processed are kept (961 of 972; MediaPipe could not find a person in 11).
  Set A and Set B therefore contain **identical image IDs in every split**, which the model-comparison task needs
  for a fair comparison.

| split | participants | good | side_lean | slouching | slumping | total |
|---|---|---|---|---|---|---|
| train | 8 | 297 | 115 | 109 | 95 | 616 |
| val | 2 | 58 | 31 | 26 | 17 | 132 |
| test | 2 | 92 | 44 | 38 | 39 | 213 |

### Step 2: Set A (Method 1 only → Model A)
1. Remove non-posture columns: `filepath`, `image_width`, `image_height`. The camera resolution identifies
   *whose phone/webcam* took the photo, not the posture.
2. Drop columns that are more than 50% missing **in the training split**: `min_wrist_to_nose_dist`,
   `left/right_elbow_angle_deg` (arms are visible in only ~10% of images). Drop constant columns.
3. Fill the remaining missing values with the **training median** (`SimpleImputer`).
4. **StandardScaler** fitted on training rows only, then applied to val/test.
5. Result: **66 features**, no PCA (66 features is already small).

### Step 3: Set B (Method 1 + Method 2 → Model B)
- MediaPipe block: exactly as Set A (66 features).
- MobileNetV3 block, two options compared (the task says "PCA **or** fine-tuning"):
  - **PCA**: pretrained 576-d features → StandardScaler → PCA keeping 80% / 90% / 95% of variance (fitted on train only)
  - **Fine-tuning**: the 128-d fine-tuned embedding → StandardScaler
- The two blocks are concatenated (early/feature-level fusion).
- The variant with the best **validation** macro-F1 (quick logistic-regression check, trained on train, scored on val;
  test is never touched) is saved as Set B. Currently: **PCA 90% → 95 components, 161 features in total**.

| Set B variant | MobileNet dims | total dims | val acc | val macro-F1 |
|---|---|---|---|---|
| PCA 80% (pretrained) | 48 | 114 | 0.508 | 0.503 |
| **PCA 90% (pretrained)** | **95** | **161** | **0.614** | **0.551** |
| PCA 95% (pretrained) | 151 | 217 | 0.599 | 0.539 |
| Fine-tuned 128-d | 128 | 194 | 0.583 | 0.511 |

> Observation worth putting in the report: with a simple linear check, Set A (MediaPipe only, val macro-F1 0.62)
> scores higher than Set B (0.55). With only 616 training images, adding ~100 appearance features lets the model
> pick up on background, clothing and camera instead of posture. Whether Model B's MLP beats Model A is for the
> training/comparison team to test. Validation has only 2 people, so these numbers are noisy.

### Step 4: Save every fitted transformation
`set_A_transformer.joblib` / `set_B_transformer.joblib` contain the column list, the train medians, the scaler and (for B) the PCA.
The real-time app loads these, so live webcam frames go through **exactly** the same transformation as training data.

---

## 3. How teammates use your part

Put this at the top of their notebook/script:

```python
import sys
sys.path.insert(0, r"C:\...\LAB\feature_engineering")   # path to this folder
import feature_engineering as fe
```

**Model training (Model A / Model B MLP):**
```python
X_train, y_train, groups_train = fe.load_set("A", "train")   # or "B"
X_val,   y_val,   _            = fe.load_set("A", "val")
X_test,  y_test,  _            = fe.load_set("A", "test")
# y values are 0..3 -> fe.CLASSES = ['good', 'side_lean', 'slouching', 'slumping']
# groups = participant_id, for GroupKFold inside the train split during tuning
```

**Generalisation test (leave-one-participant-out):** rebuild the set with one person as "test" each time,
so the scaler/PCA is fitted again without that person.
```python
info, mp, pre, ft = fe.load_data()
for person in info["participant_id"].unique():
    fold = info.copy()
    fold["split"] = ["test" if p == person else "train" for p in fold["participant_id"]]
    data, _ = fe.build_set(fold, mp)                    # Set A
    # data, _ = fe.build_set(fold, mp, pre, 0.90)       # Set B
    features = [c for c in data.columns if c not in fe.INFO_COLS]
    train, test = data[data["split"] == "train"], data[data["split"] == "test"]
    # model.fit(train[features], train["label"]); model.score(test[features], test["label"])
```

**Real-time app / final evaluation on video:**
```python
import mediapipe_preprocessing as mpp     # Method 1 code
import posture_mobilenet as pm            # Method 2 code (Set B only)

pose = mpp.create_pose_detector(static_image_mode=False)
mobilenet = pm.PostureFeatureExtractor("models/mnv3_pretrained_extractor.keras")   # Set B uses the pretrained one

mp_features, info = mpp.extract_features_from_image(frame_bgr, pose=pose)
if mp_features is not None:                                   # None = no person found
    x = fe.transform_live("B", mp_features, mobilenet(frame_bgr))   # Set A: fe.transform_live("A", mp_features)
    probs = mlp.predict(x)
```

**Model comparison (weiming):** `set_A_*.csv` and `set_B_*.csv` share the same `image_id`s in every split,
so results can be compared image by image.

---

## 4. Checks already done
- No participant in more than one split (the code stops with an error if this happens) ✔
- Medians / scaler / PCA fitted on the 616 training rows only ✔
- No missing values in any split after processing ✔
- `transform_live()` on one image's features gives exactly the same row as the saved CSV ✔
- The live webcam part was **not** tested with a real camera (needs MediaPipe + TensorFlow): test it on the machine that runs the app.
