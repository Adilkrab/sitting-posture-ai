# Model A: MediaPipe + MLP

| Deliverable | File(s) |
|---|---|
| Training code (tuning + final training) | `model_A/model_a.py` |
| Trained model + config | `models/model_A/model_A_mlp.keras`, `models/model_A/model_A_config.json` (`models/` is git-ignored: share via team drive or `git add -f`) |
| Tuning log | `outputs/model_A/tuning_results.csv`, `outputs/model_A/best_params.json` |
| Training log | `outputs/model_A/training_history.csv`, `outputs/model_A/training_curves.png` |

## 1. How to run it

Python 3.10–3.12 with `tensorflow scikit-learn pandas numpy joblib matplotlib` (MediaPipe is not needed for training).

```bash
python feature_engineering/feature_engineering.py   # once: creates Set A and its saved scaler
python model_A/model_a.py all                        # tune (40 trials) -> train, about 15-25 min on a laptop CPU
```

Single steps: `python model_A/model_a.py tune --trials 40`, `python model_A/model_a.py train`.

## 2. Method

**Input.** Set A from feature engineering: **66 standardised MediaPipe features** (22 geometric posture features
such as neck lean, shoulder tilt and head roll, plus x / y / z / visibility of 11 upper-body landmarks).
Same participant split and image IDs as Set B: train 8 people / 616 images, val 2 people / 132, test 2 people / 213.

**Classifier.** Fully-connected MLP (Keras): `GaussianNoise → (Dense → [BatchNorm] → ReLU → Dropout) × k → Softmax(4)`.
Batch norm and the input noise are hyper-parameters, so the search can switch them off.

**Overfitting prevention.** Dropout, L2 weight decay, Gaussian noise on the input features (imitates landmark
jitter between frames), early stopping on validation loss (patience 25, best weights restored),
learning-rate halving on plateau, balanced class weights (`good` is about 48 % of the training data).

**Hyper-parameter tuning.** Random search, 40 configurations over hidden layers, dropout, L2, learning rate,
input noise, batch norm and batch size. Each configuration is scored by **4-fold GroupKFold over the
8 train participants** (2 held-out people per fold), mean macro-F1. Set A's median imputation and scaler are
**re-fitted inside every fold** on that fold's training people. The val participants (adilkhan, weiming) are
used only for early stopping of the final model; the test participants (qiyang, xinning) are not used here.

**Fair comparison with Model B.** Same split, same CV folds, same search space, same number of trials and
same training settings as `model_B/model_b.py`. Only the input features differ.

## 3. Results

Chosen by CV: **1 hidden layer of 64, dropout 0.3, L2 3e-3, lr 1e-3, input noise 0.1, no batch norm, batch 32**
(CV macro-F1 0.668 ± 0.054). 4,548 parameters.

| | accuracy | macro-F1 |
|---|---|---|
| CV (4 folds, train participants) | | 0.668 ± 0.054 |
| Val (adilkhan, weiming; early stopping only) | 0.659 | 0.637 |

- Val macro-F1 over 5 random seeds: 0.637 / 0.594 / 0.633 / 0.630 / 0.637.
- Training curves: validation loss levels off at about 1.2 after epoch 5 while training loss keeps falling.
  Early stopping restored the weights of epoch 29 (54 epochs run).
- The top 5 configurations are within 0.012 CV macro-F1 of each other, so the result is not sensitive
  to the exact architecture. A small single-layer network is enough for 66 features and 616 images.
- Test-set evaluation and the comparison with Model B are done by the evaluation / comparison members.

## 4. How teammates use it

```python
import sys; sys.path.insert(0, "model_A"); sys.path.insert(0, "feature_engineering")
import model_a                                    # imports TensorFlow first
import feature_engineering as fe

model = model_a.load_model()
X_test, y_test, people = fe.load_set("A", "test")
probs = model.predict(X_test)                     # columns follow fe.CLASSES

# real-time app: one webcam frame
x = fe.transform_live("A", mediapipe_features)    # dict from extract_features_from_image()
probs = model.predict(x)
```
