PY ?= python

.PHONY: install test quick check full timing figures tables docs

install:            ## CPU-only PyTorch first keeps the install small on Linux
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

quick:              ## every experiment at small scale, a few minutes
	$(PY) -m lab.reproduce --quick --out results/quick_run

check: quick        ## compare the quick run with the committed quick results (what CI does)
	$(PY) -m lab.check results/quick_run results/quick

full:               ## the numbers in the README; hours, see results/full/run_meta.json
	$(PY) -m lab.reproduce

timing:
	$(PY) -m lab.timing results/full/timing.json

figures:
	$(PY) -m lab.plots results/full docs

tables:
	$(PY) -m lab.tables results/full > docs/tables.md

docs: figures tables
