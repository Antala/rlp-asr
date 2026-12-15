.PHONY: test test-train coverage

test:
	uv run pytest

test-train:
	uv run --extra train pytest -m train

coverage:
	uv run pytest --cov --cov-report=term --cov-report=xml
