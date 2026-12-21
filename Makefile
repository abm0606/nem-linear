# Shortcuts. On Windows without `make`, run the commands on the right directly.

install:
	pip install -e ".[dev]"

test:
	pytest

test-network:
	pytest -m network

download:
	python scripts/01_download_data.py

clean-data:
	python scripts/02_clean_data.py

features:
	python scripts/03_build_features.py

backtest:
	python scripts/04_run_backtest.py --model arx --split val

lint:
	ruff check src tests scripts

report:
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
	cp report/build/main.pdf report/report.pdf

.PHONY: install test test-network download clean-data features backtest lint report
