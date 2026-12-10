PYTHON ?= .venv/bin/python

.DEFAULT_GOAL := help
.PHONY: help setup format format-check lint lint-fix spellcheck test check

help:
	@printf '%s\n' \
	  'make setup         Install locked dependencies and the editable package' \
	  'make format        Format all project Python files with Ruff' \
	  'make format-check  Check formatting without changing files' \
	  'make lint          Check Python code with Ruff' \
	  'make lint-fix      Apply safe Ruff fixes, then format' \
	  'make spellcheck    Check spelling in source and project text files' \
	  'make test          Run the test suite' \
	  'make check         Check formatting, lint, spelling, and tests'

setup:
	$(PYTHON) -m pip install -r requirements.lock -e ".[dev]"

format:
	$(PYTHON) -m ruff format .

format-check:
	$(PYTHON) -m ruff format --check .

lint:
	$(PYTHON) -m ruff check .

lint-fix:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

spellcheck:
	$(PYTHON) -m codespell_lib .

test:
	$(PYTHON) -m pytest tests -q

check: format-check lint spellcheck test
