.PHONY: test test-train coverage no-workspace-refs

test: no-workspace-refs
	uv run pytest

test-train:
	uv run --extra train pytest -m train

coverage:
	uv run pytest --cov --cov-report=term --cov-report=xml

# The public repositories never name the private planning workspace. The name is split so that this file does not.
no-workspace-refs:
	@! git grep -n -i "rlp-""software"
