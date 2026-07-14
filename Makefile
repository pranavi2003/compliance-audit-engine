.PHONY: install dev test lint run demo data docker

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

data:
	python scripts/generate_contracts.py --count 25

demo:
	PYTHONPATH=src python scripts/demo.py

test:
	PYTHONPATH=src pytest tests/ -v --cov=compliance_engine --cov-report=term-missing

lint:
	ruff check src tests scripts

run:
	PYTHONPATH=src uvicorn compliance_engine.api.main:app --reload --port 8000

docker:
	docker compose up --build
