PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
UVICORN := .venv/bin/uvicorn
DATA ?= $(HOME)/.config/prismgraph/data/catalog.csv

.PHONY: run test eval eval-tags judge enrich export-tags load scale audit loadbed load-http

run:
	PRISM_DATA_CSV="$(DATA)" $(UVICORN) app.main:app --host 0.0.0.0 --port 8005

test:
	PRISM_OFFLINE_TESTS=1 PRISM_DATA_CSV="$(DATA)" $(PYTEST) -q

eval:
	PRISM_OFFLINE_TESTS=1 PRISM_DATA_CSV="$(DATA)" $(PYTHON) -m evals.run_eval --data "$(DATA)"

judge:
	PRISM_DATA_CSV="$(DATA)" $(PYTHON) -m evals.llm_judge

eval-tags:
	PRISM_DATA_CSV="$(DATA)" $(PYTHON) -m evals.eval_tags --data "$(DATA)"

enrich:
	PRISM_DATA_CSV="$(DATA)" $(PYTHON) -m prismgraph.enrichment.batch --data "$(DATA)" --limit $(or $(LIMIT),757)

export-tags:
	PRISM_DATA_CSV="$(DATA)" $(PYTHON) -m prismgraph.enrichment.export_tags --data "$(DATA)"

load:
	PRISM_DATA_CSV="$(DATA)" $(PYTHON) -m evals.load_test --concurrency $(or $(N),50)

scale:
	PRISM_DATA_CSV="$(DATA)" $(PYTHON) -m evals.scale_test

audit:
	@echo "Checking repo for accidental secrets or raw catalog data..."
	@! git grep -n -iE "sk-proj-|sk-ant-|AKIA[0-9A-Z]{16}|glpat-|SYN-C[0-9]+" -- ':!Makefile' ':!STATUS.md' ':!.github'
	@echo "AUDIT PASSED: zero secrets or customer IDs in tracked files."

# Real HTTP load + concurrency correctness against a THROWAWAY server copy (does not touch :8005)
#   make loadbed                 one worker      make loadbed WORKERS=4      four workers
loadbed:
	WORKERS=$(or $(WORKERS),1) PRISM_DATA_CSV="$(DATA)" ./scripts/loadbed.sh $(ARGS)

# Same test against an already running server (writes real traces and staff items there)
load-http:
	$(PYTHON) -m evals.http_load_test --base $(or $(BASE),http://localhost:8005) $(ARGS)
