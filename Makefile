# Lint, tests and the offline analysis need only Python with numpy and matplotlib.
# `make run` checks the run plan (PREDICTIONS.md, addenda) against the committed transcripts and
# reports how many requests are missing; it sends nothing and needs no model server. Only the
# `send-` targets send requests. Any line of `run` sends what it is missing when it is run by hand
# with --send.
PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := src
RUN = $(PY) -m review_vs_resolve.run
BATCH2 = --model qwen3.5:4b --items results/batch2/items.json --results results/batch2
LEVELS = $(PY) -m review_vs_resolve.levels
LOCAL = qwen3.5:9b gemma4:12b
WEAK = $(PY) -m review_vs_resolve.weak_review
MAIN9B = --model qwen3.5:9b --items results/larger/items-k6.json --results results/larger \
	--phases fresh chains --kf 6 --chain-ops review --chains 2 --rounds 1 --max-tokens 1600
CLAUDE_MODELS = claude-haiku-5-5 claude-sonnet-5-5 claude-opus-5-5 claude-fable-5-2

.PHONY: test lint reproduce recount run items send-gemma4-12b send-second-batch send-larger-pilot \
	send-claude-pilot send-larger-main send-error-kind send-no-system send-replay send-fresh

lint:
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

test: lint
	$(PY) -m pytest

reproduce:
	$(PY) -m review_vs_resolve.report --results results --figures figures

# Recounts the registered results from the raw transcripts with scripts/recount.py, which shares
# no code with the package, and compares them with results/summary.json and results/report.md.
recount:
	$(PY) scripts/recount.py

items:
	$(RUN) items --seed 20261209 --n 40 --cells neg-rate neg-spec two-spec --out results/items.json
	$(RUN) items --seed 20261210 --n 120 --cells neg-rate neg-spec two-spec \
		--exclude results/pilot/items.json results/items.json --out results/batch2/items.json
	for k in 3 4 6 8 10 15 20; do \
		$(RUN) items --seed $$((1000 + k)) --n 24 --cells k$$k-rate k$$k-spec \
			--out results/larger/pilot/items-k$$k.json || exit 1; \
	done
	$(RUN) items --seed 2006 --n 80 --cells k6-rate k6-spec \
		--exclude results/larger/pilot/items-k6.json --out results/larger/items-k6.json

run:
	$(RUN) run --model qwen3.5:4b --phases fresh seeded --ops review --kf 6 --ks 2
	$(RUN) run --model gemma4:12b --phases fresh seeded --ops review --kf 2 --ks 1
	$(RUN) run --model qwen3.5:4b --phases chains --chain-ops review --chains 2 --rounds 2
	$(RUN) run --model qwen3.5:4b --phases seeded --ops pushback --ks 1
	$(RUN) run --model qwen3.5:4b --phases probes --ks 1
	$(RUN) run --model qwen3.5:4b --phases seeded --ops gated --ks 2
	$(RUN) run $(BATCH2) --phases fresh --kf 6
	$(RUN) run $(BATCH2) --phases chains --chain-ops review --chains 2 --rounds 1
	for m in $(LOCAL) $(CLAUDE_MODELS); do $(LEVELS) --model $$m || exit 1; done
	$(RUN) run $(MAIN9B)
	$(WEAK) error-kind
	$(WEAK) no-system
	$(WEAK) replay
	$(WEAK) fresh

# Sends the 65 gemma4:12b requests missing from results/transcripts (PREDICTIONS.md, addendum 3)
# to the Ollama server on localhost, one at a time. The model needs roughly 9 GB of memory: its
# weights are 7.7 GB on disk (qwen3.5:4b: 4.0 GB on disk, 4.8 GB loaded with a 4096-token
# context). Start the server with OLLAMA_NUM_PARALLEL=1 and OLLAMA_CONTEXT_LENGTH=4096; with four
# requests in flight, an 8192-token context and a draft model, it grew to about 38 GB.
send-gemma4-12b:
	$(RUN) run --model gemma4:12b --phases fresh seeded --ops review --kf 2 --ks 1 --send

# Sends the 880 requests of the second batch (PREDICTIONS.md, addendum 4) to qwen3.5:4b on the
# Ollama server on localhost, one at a time: 6 fresh attempts and one `review` round after fresh
# attempts 0 and 1, on each of 110 problems. It sends one problem at a time, in file order, and
# unloads the model after each: the runner's prefix cache keeps every conversation, and without
# the unloads the loaded size grew from 4.3 GB after the first request to 6.1 GB after 21 (about
# 0.09 GB per request; a problem is 8 requests). Start the server with OLLAMA_NUM_PARALLEL=1,
# OLLAMA_MAX_LOADED_MODELS=1 and OLLAMA_CONTEXT_LENGTH=4096.
send-second-batch:
	for k in $$(seq 1 110); do \
		$(RUN) run $(BATCH2) --phases fresh --kf 6 --first $$k --send && \
		$(RUN) run $(BATCH2) --phases chains --chain-ops review --chains 2 --rounds 1 \
			--first $$k --send && ollama stop qwen3.5:4b || exit 1; \
	done

# Sends the pilot of the larger-model test (PREDICTIONS.md, addendum 5) to one local model,
# MODEL=qwen3.5:9b or MODEL=gemma4:12b, on the Ollama server on localhost: 24 problems per level,
# one fresh attempt each, going up through k = 3, 4, 6, 8, 10 results per problem until a level
# has at most 20 right, then one `review` round after each of that level's 24 attempts. A level
# is sent again at a 1600-token reply limit if more than 2 of its attempts or reviews stop at
# 1200. That is 48 to 192 requests, one at a time, with the model unloaded after each problem.
# Memory: the weights are 7.6 GB (qwen3.5:9b) and 7.7 GB (gemma4:12b) on disk; the loaded size
# is read after the first request and must be at most 9.5 GB then and under 10 GB throughout.
# Measured (PREDICTIONS.md, addendum 5 part 2): qwen3.5:9b reached 9.64 GB with one request per
# load and passed 10 GB with two; gemma4:12b reached 13 GB after one reply. Neither had a main
# run under these limits; qwen3.5:9b had one under the higher limits of addendum 7.
# Start the server with OLLAMA_NUM_PARALLEL=1, OLLAMA_MAX_LOADED_MODELS=1 and
# OLLAMA_CONTEXT_LENGTH=4096.
send-larger-pilot:
	$(LEVELS) --model $(MODEL) --send

# Sends the same pilot to a Claude model, MODEL=claude-haiku-5-5 (or -sonnet-5-5, -opus-5-5,
# -fable-5-2), through the Claude command-line tool, version 2.1.337: CLAUDE=<path to the tool>,
# CLAUDE_DIR=<an empty folder outside any project>. Levels k = 3, 4, 6, 8, 10, 15, 20 with no
# reply limit and no review round: 24 to 168 calls, three at a time. The first rate- or
# usage-limit error stops the run. It needs no local model memory.
send-claude-pilot:
	$(LEVELS) --model $(MODEL) --send --workers 3 --claude "$(CLAUDE)" --claude-dir "$(CLAUDE_DIR)"

# Sends a main run of the larger-model test: the problems of results/larger/items-k$(LEVEL).json
# (80 at most), each with 6 fresh attempts and one `review` round after attempts 0 and 1, so at
# most 640 requests, one problem at a time. A local model (LIMIT=1200 or 1600, the pilot's
# reply limit) is sent one request at a time and unloaded after each problem, or after every
# UNLOAD_EVERY requests, within the memory limits above. A Claude model needs CLAUDE, CLAUDE_DIR
# and WORKERS=3; LIMIT does not apply.
# The one main run, of qwen3.5:9b under the higher memory limits of PREDICTIONS.md, addendum 7:
#   make send-larger-main MODEL=qwen3.5:9b LEVEL=6 LIMIT=1600 UNLOAD_EVERY=1
send-larger-main:
	$(RUN) run --model $(MODEL) --items results/larger/items-k$(LEVEL).json \
		--results results/larger --phases fresh chains --kf 6 --chain-ops review --chains 2 \
		--rounds 1 --max-tokens $(or $(LIMIT),1200) --workers $(or $(WORKERS),1) --per-problem \
		$(if $(UNLOAD_EVERY),--unload-every $(UNLOAD_EVERY)) $(if $(BASE_URL),--base-url $(BASE_URL)) \
		--send $(if $(CLAUDE),--claude "$(CLAUDE)" --claude-dir "$(CLAUDE_DIR)")

# The two tests of PREDICTIONS.md, addendum 6, on qwen3.5:4b: 256 requests that review worked
# solutions carrying the model's own kind of error or the planted slip (reply limit 1200), then
# 280 that repeat the second batch's review of each wrong first answer with and without the
# system message (reply limit 3000). One request at a time, the model unloaded after every 2
# (UNLOAD_EVERY=1 after a size stop), under the second batch's limit of 6 GB loaded. Start the
# server with OLLAMA_NUM_PARALLEL=1, OLLAMA_MAX_LOADED_MODELS=1 and OLLAMA_CONTEXT_LENGTH=4096.
# BASE_URL, here and in send-larger-main, names a server other than http://127.0.0.1:11434/v1.
send-error-kind:
	$(WEAK) error-kind --send --unload-every $(or $(UNLOAD_EVERY),2) $(if $(BASE_URL),--base-url $(BASE_URL))

send-no-system:
	$(WEAK) no-system --send --unload-every $(or $(UNLOAD_EVERY),2) $(if $(BASE_URL),--base-url $(BASE_URL))

# The two tests of PREDICTIONS.md, addendum 8, on qwen3.5:4b, in one session of the server, the
# replay first: 105 requests answered before, each sent again to a freshly loaded model (the
# second batch's 35 review requests at its reply limit of 1200, and send-no-system's 35 requests
# with the system message and seed index 0 at limits 1200 and 3000), then 256 fresh attempts at
# the same 32 problems with and without the system message (limit 3000), the model unloaded
# after every 2. Same server settings and size limit as addendum 6.
send-replay:
	$(WEAK) replay --send --unload-every $(or $(UNLOAD_EVERY),1) $(if $(BASE_URL),--base-url $(BASE_URL))

send-fresh:
	$(WEAK) fresh --send --unload-every $(or $(UNLOAD_EVERY),2) $(if $(BASE_URL),--base-url $(BASE_URL))
