check:
	ruff check src tests benchmarks
	pytest -q

setup:
	python3 scripts/setup_checkout.py $(if $(DATA_DIR),--data-dir $(DATA_DIR)) \
		$(if $(PREFIXSIM_DIR),--prefixsim-dir $(PREFIXSIM_DIR))

.PHONY: check setup
