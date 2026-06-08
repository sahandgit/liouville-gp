.PHONY: install test smoke realistic-subset realistic-svgp realistic-both clean

install:
	python -m pip install -e .[dev]

test:
	python -m pytest tests/

smoke:
	python scripts/run_quartic_density.py --config configs/smoke.yaml

realistic-subset:
	python scripts/run_realistic_validation.py --subset-only

realistic-svgp:
	python scripts/run_realistic_validation.py --svgp-only

realistic-both:
	python scripts/run_realistic_validation.py --both

clean:
	rm -rf results outputs .pytest_cache .ruff_cache build dist *.egg-info
