.PHONY: install test lint features train evaluate app

install:
	python -m pip install -r requirements.txt

test:
	python -m pytest -q

lint:
	python -m ruff check .

features:
	python feature_engineering/preprocess.py --augment
	python feature_engineering/feature_engineering.py

train:
	python model_A/model_a.py train
	python model_B/model_b.py train

evaluate:
	python feature_engineering/preprocess.py
	python model_A/model_a.py evaluate
	python model_B/model_b.py evaluate

app:
	python model_B/predict_b.py webcam --model A
