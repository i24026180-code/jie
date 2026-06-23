.PHONY: install test lint demo train evaluate clean

install:
	python -m pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check .

demo:
	python scripts/generate_demo_data.py

train:
	msf-train --config configs/demo.yaml

evaluate:
	msf-evaluate --config configs/demo.yaml --checkpoint artifacts/demo_best.pt

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
