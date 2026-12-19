.PHONY: install install-dev test lint features augment train evaluate app

install:
	python -m pip install -r requirements.txt

install-dev:
	python -m pip install -r requirements-dev.txt

test:
	python -m pytest -q

lint:
	python -m ruff check .

# Use the included tables and augmentation cache. No source photos needed.
features:
	python feature_engineering/preprocess.py
	python feature_engineering/feature_engineering.py

# Optional raw-photo workflow. Existing caches are verified and reused.
IMAGES_ROOT ?= data/raw
augment:
	python feature_engineering/preprocess.py --images-root "$(IMAGES_ROOT)" --augment

train:
	python model_A/model_a.py train
	python model_B/model_b.py train

evaluate:
	python feature_engineering/preprocess.py
	python model_A/model_a.py evaluate
	python model_B/model_b.py evaluate

app:
	python model_B/predict_b.py webcam --model A
