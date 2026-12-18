.PHONY: setup-hooks lint format typecheck hygiene test demo check

setup-hooks:
	pre-commit install

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

typecheck:
	mypy src

hygiene:
	python3 scripts/check_hygiene.py --all

test:
	pytest -v

demo:
	mysky demo

check: lint typecheck hygiene test demo
