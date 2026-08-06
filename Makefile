.PHONY: install test lint inventory static pilot clean

install:
	python -m pip install -e '.[dev]'

test:
	python -m pytest -q

lint:
	ruff check src scripts tests

inventory:
	python scripts/build_prior_agent_inventory.py --static-evidence ""

static:
	python scripts/build_exchange_evidence_registry.py

pilot:
	python scripts/run_pilot.py --organ blood --state healthy

clean:
	rm -rf registry/processed registry/review registry/cache __pycache__ \
	       src/**/__pycache__ .pytest_cache .ruff_cache
