.PHONY: synthetic install test clean all

## Generate synthetic Sensory Profile data
synthetic:
	python data/synthetic/make_synthetic.py

## Install the package in editable mode
install:
	pip install -e ".[dev]"

## Run all tests against synthetic data
test:
	pytest tests/ -v

## Run the full paper-reproduction pipeline on synthetic data
all: synthetic
	python scripts/01_run_clustering.py \
		--asd-csv data/synthetic/synthetic_sensory_asd.csv \
		--ctl-csv data/synthetic/synthetic_sensory_control.csv \
		--out-dir outputs/clustering
	python scripts/02_run_spectral_embedding.py \
		--asd-csv data/synthetic/synthetic_sensory_asd.csv \
		--ctl-csv data/synthetic/synthetic_sensory_control.csv \
		--out-dir outputs/embedding
	python scripts/03_feature_importance.py \
		--asd-csv data/synthetic/synthetic_sensory_asd.csv \
		--ctl-csv data/synthetic/synthetic_sensory_control.csv \
		--out-dir outputs/feature_importance

## Remove generated outputs (not data/)
clean:
	rm -rf outputs/
	find . -name "__pycache__" -type d -exec rm -rf {} +
	find . -name "*.pyc" -delete
