check:
	ruff check src tests benchmarks
	pytest -q

.PHONY: check
