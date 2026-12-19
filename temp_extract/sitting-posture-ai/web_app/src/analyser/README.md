# Model A posture analyser

`model_a.py` runs the updated **E4 geometric** release: the attached Keras checkpoint, joblib transformer, and JSON configuration. It uses the saved medians, scaler, and class order. The original 66-feature trainer and the updated training module are preserved separately under [docs/archive/model_a_training/](../../../docs/archive/model_a_training/); they are not needed for inference and still depend on the broader lab repository.

## Run on prepared features

The optional Python analyser uses the shared root **Python 3.11** runtime requirements. From the project root:

```sh
python -m pip install --only-binary=:all: -r requirements.txt
python web_app/src/analyser/model_a.py verify
python web_app/src/analyser/model_a.py columns
python web_app/src/analyser/model_a.py predict path/to/raw_features.csv
```

The CSV needs one row per sample and the 21 columns printed by `columns`. Supply the **raw, unscaled** geometric features from training. The runner orders columns by name, imputes partial missing values, and scales the features before inference. Rows without any measured features return no prediction. Joblib uses pickle; only run inference with trusted model files. The hash check confirms that the artifacts match the configuration, not that they are safe to execute.

## Live webcam

Enable the camera in the app to start E4 inference. The browser downloads the pinned MediaPipe Pose runtime (complexity 1), reads the unmirrored camera frames, and calculates the 21 geometric inputs from the supplied `mediapipe_preprocessing.py`. Low-visibility poses are not classified. The browser then applies the exported training medians, scaler, dense weights and class order. The pose runtime is the browser build, so landmark values need not be bit-identical to Python. OpenCV's image loading and color conversion are not needed for native browser video.

### Post-processing and camera lifecycle

- `browser.ts` extracts raw 21-dimensional geometry, loads the existing CDN runtime, and returns raw model probabilities and landmarks.
- `temporalSmoother.ts` implements Python's EMA on the four probability values (alpha 0.3, reset after 15 missed detections). The first frame initializes the vector; each subsequent prediction uses the highest smoothed probability. No training or weight changes are required.
- `liveAnalysis.ts` owns one cancellable analysis loop and separate timeouts for detector loading, inference and fresh video frames. It prefers decoded-frame callbacks; a playback-time fallback supports older browsers. A 5-second stall, timeout or exception ends the analysis and the parent releases the camera. A missed pose hides feedback rather than displaying stale posture.
- `App.tsx` manages webcam permission, reconnection, UI state, recommendations and track cleanup. New sessions reset the EMA state.

Run `npm test` from `web_app/` to exercise the shared Python reference sequence, raw/EMA transitions, reset behaviour and simulated camera failure paths. Python tests exercise the same fixture. These tests do not establish browser video accuracy: the browser MediaPipe runtime and frame sampling differ from the Python evaluator.

Frames and results stay in the browser. An internet connection is needed to fetch the pose runtime. The example screen still uses canned feedback.

To regenerate `model-a-browser.json` after updating the trusted release bundle, install the Python requirements above and run `python web_app/src/analyser/export_browser.py`. Python and the original checkpoint are not needed at browser runtime.

## Shared inference checks

Run `npm test` from `web_app/` and `python -m pytest -q` from the project root. Both suites use the same synthetic poses in `tests/fixtures/pose_reference.json`. If a future release changes the geometry or classifier, review any differences before updating the reference values.
