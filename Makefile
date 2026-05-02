.PHONY: install eda features train submit test lint format clean help

PY := uv run python

help:
	@echo "Available targets:"
	@echo "  install     uv sync (install all dependencies)"
	@echo "  eda         run the EDA script"
	@echo "  features    build feature parquet from raw data"
	@echo "  train       train baseline model"
	@echo "  submit      generate Zindi submission CSV"
	@echo "  test        run unit tests"
	@echo "  lint        ruff check + format check"
	@echo "  format      ruff format"
	@echo "  clean       wipe interim, processed, and submissions"

install:
	uv sync --all-extras

eda:
	$(PY) notebooks/01_eda.py

features:
	$(PY) -m tahmo.features

train:
	$(PY) -m tahmo.models

submit:
	$(PY) -m tahmo.predict

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

clean:
	rm -rf data/interim/* data/processed/* submissions/*.csv
	@touch data/interim/.gitkeep data/processed/.gitkeep submissions/.gitkeep
	@echo "Cleaned interim, processed, and submissions."
