PY := .venv/bin/python

.PHONY: setup test run report quick all

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e ".[dev]"

test:
	$(PY) -m pytest -q

run:
	$(PY) scripts/run_all.py

report:
	$(PY) scripts/report.py

quick:
	$(PY) scripts/run_all.py --quick
	$(PY) scripts/report.py --quick

all: test run report
