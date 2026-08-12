PYTHON ?= python

.PHONY: help install install-eval bootstrap check start stop import smoke benchmark-small evaluate report compare test test-integration test-e2e full integrity secrets

help:
	@echo "make install          Install runner and development dependencies"
	@echo "make bootstrap        Clone pinned read-only upstreams and verify dataset"
	@echo "make check            Check local tools, configuration, and upstream integrity"
	@echo "make start            Start the pinned official RAGFlow Compose stack"
	@echo "make import           Idempotently import and parse the MultiHop corpus"
	@echo "make smoke            Run five samples end-to-end"
	@echo "make benchmark-small  Run the fixed 100-sample, five-experiment benchmark"
	@echo "make evaluate         Run retrieval and RAGChecker evaluation"
	@echo "make report           Generate Markdown/CSV/JSON reports and figures"
	@echo "make compare          Compare two result directories (BASE=... CANDIDATE=...)"
	@echo "make full             Run all 2,556 queries only with explicit cost approval"

install:
	$(PYTHON) -m pip install -e ".[dev]"

install-eval:
	$(PYTHON) -m pip install -e ".[eval]"
	$(PYTHON) -m spacy download en_core_web_sm

bootstrap:
	$(PYTHON) -m rag_benchmark.bootstrap

check:
	$(PYTHON) -m rag_benchmark.ops check

start:
	$(PYTHON) -m rag_benchmark.ops start

stop:
	$(PYTHON) -m rag_benchmark.ops stop

import:
	$(PYTHON) -m rag_benchmark.ingestion.importer

smoke:
	$(PYTHON) -m rag_benchmark.run_all --stage smoke

benchmark-small:
	$(PYTHON) -m rag_benchmark.run_all --stage small

evaluate:
	$(PYTHON) -m rag_benchmark.evaluation.cli

report:
	$(PYTHON) -m rag_benchmark.reporting.report

compare:
	$(PYTHON) -m rag_benchmark.evaluation.regression --baseline "$(BASE)" --candidate "$(CANDIDATE)"

test:
	$(PYTHON) -m pytest -m "not integration and not e2e"

test-integration:
	$(PYTHON) -m pytest -m integration

test-e2e:
	$(PYTHON) -m pytest -m e2e

integrity:
	$(PYTHON) -m rag_benchmark.ops integrity

secrets:
	$(PYTHON) -m rag_benchmark.ops secrets

full:
	$(PYTHON) -m rag_benchmark.run_all --stage full --require-full-approval
