PY ?= .venv/bin/python

.PHONY: setup data notebook backtest risk all test lint

setup:     ## create the virtual environment and install the package
	python3 -m venv .venv && $(PY) -m pip install -e ".[dev]"

data:      ## download daily prices from Yahoo Finance into data/raw/ (cached: delete the folder to refresh)
	$(PY) -c "from mvport import data; data.load_prices(); data.load_tbill()"

notebook:  ## reproduce every number the course notebook printed, then fix its issues one at a time
	$(PY) scripts/reproduce_notebook.py

backtest:  ## rebuilt walk-forward backtest, 2026 holdout, trend overlay and robustness checks
	$(PY) scripts/run_backtest.py

risk:      ## rolling one-day VaR backtests, and the 6-month projection against what happened
	$(PY) scripts/run_risk.py

all: data notebook backtest risk

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src scripts tests && $(PY) -m ruff format --check src scripts tests
