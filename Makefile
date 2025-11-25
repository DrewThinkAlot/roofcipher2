PYTHON ?= python
DB ?= warranty.duckdb

.PHONY: dallas-ml train-roof-model test

dallas-ml:
	$(PYTHON) pipeline_dallas.py --db $(DB)

train-roof-model:
	$(PYTHON) ml/train_roof_model.py --db $(DB)

test:
	$(PYTHON) -m pytest -q
