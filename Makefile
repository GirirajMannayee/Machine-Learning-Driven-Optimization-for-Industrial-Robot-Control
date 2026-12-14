PY ?= python
.PHONY: test figures all clean
test:
	$(PY) -m pytest -q tests
figures:
	$(PY) run_all.py --skip-experiments
all:
	$(PY) run_all.py
clean:
	rm -rf build .pytest_cache
