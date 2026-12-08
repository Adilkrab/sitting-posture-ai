.PHONY: install test lint features train evaluate compare app

install:
	pip install -r requirements.txt && pip install -e .

test:
	pytest -q

lint:
	ruff check src scripts tests

features:
	python scripts/build_index.py
	python scripts/extract_mediapipe.py
	python scripts/make_split.py
	python scripts/extract_mobilenet.py
	python scripts/engineer_features.py

train:
	python scripts/train.py --model A
	python scripts/train.py --model B

evaluate:
	python scripts/evaluate.py --model A
	python scripts/evaluate.py --model B

compare: evaluate
	python scripts/compare_models.py

app:
	python scripts/run_app.py --model A
