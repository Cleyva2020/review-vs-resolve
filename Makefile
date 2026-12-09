# Lint, tests and the offline analysis need only Python with numpy and matplotlib.
# `make run` replays the experiment (PREDICTIONS.md, addendum). Cached requests are never
# sent again, so with the committed transcripts it sends nothing; anything missing goes to an
# OpenAI-compatible server (default: Ollama on localhost).
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := src
RUN = $(PY) -m review_vs_resolve.run

.PHONY: test lint reproduce run items

lint:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests

test: lint
	$(PY) -m pytest

reproduce:
	$(PY) -m review_vs_resolve.report --results results --figures figures

items:
	$(RUN) items --seed 20261209 --n 40 --cells neg-rate neg-spec two-spec --out results/items.json

run:
	$(RUN) run --model qwen3.5:4b --phases fresh seeded --ops review --kf 6 --ks 2
	# gemma4:12b ran 175 of these 240 requests (PREDICTIONS.md, addendum 3); the rest would be sent.
	$(RUN) run --model gemma4:12b --phases fresh seeded --ops review --kf 2 --ks 1
	$(RUN) run --model qwen3.5:4b --phases chains --chain-ops review --chains 2 --rounds 2
	$(RUN) run --model qwen3.5:4b --phases seeded --ops pushback --ks 1
	$(RUN) run --model qwen3.5:4b --phases probes --ks 1
	$(RUN) run --model qwen3.5:4b --phases seeded --ops gated --ks 2
