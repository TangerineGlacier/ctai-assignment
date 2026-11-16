check:
	ruff check src tests
	pytest -q

.PHONY: check
