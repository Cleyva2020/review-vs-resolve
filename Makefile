# Lint, tests and the offline analysis need only Python with numpy and matplotlib.
# `make run` checks the run plan (PREDICTIONS.md, addenda) against the committed transcripts and
# reports how many requests are missing; it sends nothing and needs no model server. Only
# `make send-gemma4-12b` and `make send-second-batch` send requests. Any line of `run` sends what
# it is missing when it is run by hand with --send.
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := src
RUN = $(PY) -m review_vs_resolve.run
BATCH2 = --model qwen3.5:4b --items results/batch2/items.json --results results/batch2

.PHONY: test lint reproduce run items send-gemma4-12b send-second-batch

lint:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests

test: lint
	$(PY) -m pytest

reproduce:
	$(PY) -m review_vs_resolve.report --results results --figures figures

items:
	$(RUN) items --seed 20261209 --n 40 --cells neg-rate neg-spec two-spec --out results/items.json
	$(RUN) items --seed 20261210 --n 120 --cells neg-rate neg-spec two-spec \
		--exclude results/pilot/items.json results/items.json --out results/batch2/items.json

run:
	$(RUN) run --model qwen3.5:4b --phases fresh seeded --ops review --kf 6 --ks 2
	$(RUN) run --model gemma4:12b --phases fresh seeded --ops review --kf 2 --ks 1
	$(RUN) run --model qwen3.5:4b --phases chains --chain-ops review --chains 2 --rounds 2
	$(RUN) run --model qwen3.5:4b --phases seeded --ops pushback --ks 1
	$(RUN) run --model qwen3.5:4b --phases probes --ks 1
	$(RUN) run --model qwen3.5:4b --phases seeded --ops gated --ks 2
	$(RUN) run $(BATCH2) --phases fresh --kf 6
	$(RUN) run $(BATCH2) --phases chains --chain-ops review --chains 2 --rounds 1

# Sends the 65 gemma4:12b requests missing from results/transcripts (PREDICTIONS.md, addendum 3)
# to the Ollama server on localhost, one at a time. The model needs roughly 9 GB of memory: its
# weights are 7.7 GB on disk (qwen3.5:4b: 4.0 GB on disk, 4.8 GB loaded with a 4096-token
# context). Start the server with OLLAMA_NUM_PARALLEL=1 and OLLAMA_CONTEXT_LENGTH=4096; with four
# requests in flight, an 8192-token context and a draft model, it grew to about 38 GB.
send-gemma4-12b:
	$(RUN) run --model gemma4:12b --phases fresh seeded --ops review --kf 2 --ks 1 --send

# Sends the 880 requests of the second batch (PREDICTIONS.md, addendum 4) to qwen3.5:4b on the
# Ollama server on localhost, one at a time: 6 fresh attempts and one `review` round after fresh
# attempts 0 and 1, on each of 110 problems. It runs in three parts (the first 48 problems, the
# first 96, then all), so that a stop leaves whole problems. The model needs about 4.8 GB of
# memory loaded with a 4096-token context. Start the server with OLLAMA_NUM_PARALLEL=1,
# OLLAMA_MAX_LOADED_MODELS=1 and OLLAMA_CONTEXT_LENGTH=4096.
send-second-batch:
	for n in 48 96 110; do \
		$(RUN) run $(BATCH2) --phases fresh --kf 6 --first $$n --send && \
		$(RUN) run $(BATCH2) --phases chains --chain-ops review --chains 2 --rounds 1 \
			--first $$n --send || exit 1; \
	done
