# Lint, tests and the offline analysis need only Python with numpy and matplotlib.
# `make run` needs an OpenAI-compatible server (default: Ollama on localhost).
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := src

.PHONY: test lint reproduce run

lint:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests

test: lint
	$(PY) -m pytest

reproduce:
	$(PY) -m review_vs_resolve.report --results results --figures figures

run:
	@echo "see the run commands in README.md (sizes are recorded in PREDICTIONS.md)"
