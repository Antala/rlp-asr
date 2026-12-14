.PHONY: test coverage

test:
	uv run pytest

coverage:
	uv run pytest --cov --cov-report=term --cov-report=xml
